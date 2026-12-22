# Forward mode, part 2: tape-free transform of `StructuredIRCode`, plans and public API
#
# The generated closure computes values and tangents in a single pass, with the calling convention
#     oc(f, x1, ..., xn, df, dx1, ..., dxn) -> (y, dy)
# A value is active exactly when it has a tangent of static type other than `Nothing`; for values carried
# by loops this is decided by propagating known tangent dependencies before emission, with retries for unknown rules.

#=============================================================================
 Plans
=============================================================================#

"""
    _ForwardClosure(oc)

Calls `oc` with a trailing `true`, which every generated closure takes and ignores.

Julia 1.13 miscompiles statically dispatched calls to an `OpaqueClosure` when neither its return value nor any
of its arguments is stored unboxed (the callee uses the generic calling convention, the caller the specialized
one), which corrupts the arguments. An isbits argument rules this case out.
"""
struct _ForwardClosure{O<:Core.OpaqueClosure} <: _AbstractForwardClosure
    oc::O
end
@inline (c::_ForwardClosure)(args::Vararg{Any,N}) where {N} = c.oc(args..., true)

# Type of the result of a `_ForwardClosure` or `_RecursiveClosure`
function _closure_result_type(C::TypeRef)::Type
    while !(C.type <: Core.OpaqueClosure)
        C = TypeRef(_params(C.type)[1])
    end
    return _params(C.type)[2]
end

_flags(@nospecialize(mask::Tuple)) = Bool[getfield(mask, i)::Bool for i in 1:nfields(mask)]

# Type of the closure that differentiates a function `F(types...)::R` with respect to the arguments in `mask`
function _forward_closure_type(
        types::TypeList, @nospecialize(mask::Tuple), @nospecialize(R), width::Int = 1)
    flags = _flags(mask)
    tangent_types = _map_types(
        i -> flags[i] ? forward_tangent_type(types[i].type, width) : Nothing, eachindex(types))
    return _ForwardClosure{Core.OpaqueClosure{
        Tuple{_raw_types(types)...,_raw_types(tangent_types)...,Bool},
        Tuple{R,forward_tangent_type(R, width)}}}
end

"""
    ForwardADPlan

Compiled forward-mode plan for one call signature and one set of active arguments
(`mask[1]` refers to the function itself).
"""
struct ForwardADPlan{C<:_ForwardClosure,Mask<:Tuple} <: AbstractForwardADPlan
    tt::TypeRef
    world_age::UInt
    mask::Mask
    config::IRDiffConfig
    closure::C
    tangent_closure::C
    mc::MistyClosure          # `closure` with its IR, for inspection
    ret_type::TypeRef
end

const _FWD_PLAN_CACHE = Dict{_Key,_CachedPlan}()

# Filled once the enclosing plan is compiled: lets a recursive function call its own forward plan.
mutable struct _RecursiveClosure{C<:_ForwardClosure}
    used::Bool
    closure::C
    _RecursiveClosure{C}() where {C} = new{C}(false)
end
@inline (c::_RecursiveClosure{C})(args::Vararg{Any,N}) where {C,N} = (c.closure::C)(args...)

# Which arguments are active
const _Mask = Tuple{Vararg{Bool}}

# By signature or source of an opaque closure, and activity of the arguments
const _InProgress = Dict{_Key,_RecursiveClosure}

#=============================================================================
 Emission context
=============================================================================#

# Optional diagnostics for one compilation, keyed by original region identity.
const _EmissionCounts = Union{Nothing,IdDict{Block,Int}}

mutable struct FwdBuilder
    emissions::_EmissionCounts
    source::Block
    next_ssa::Int
    next_barg::Int
    ssa_types::TypeMap          # types of the emitted statements
    arg_types::TypeList            # types of the arguments of the generated closure
    index::_AnalysisIndex
    orig_arg_types::TypeList
    read_only::Set{Int}               # freshly allocated values that are never written to
    lost::Dict{Int,String}            # statements that lose a derivative (see `_lost_derivatives`)
    maybe_undef::Set{IRKey}           # original values that may hold `Undef`
    materialized::Set{IRKey}          # emitted tangents already in materialized form (or `Undef`)
    ret_type::TypeRef
    config::IRDiffConfig
    world::UInt
    in_progress::_InProgress
    active::BitSet                    # original arguments that have a tangent
    loses_stored::Union{Nothing,Bool} # see `_loses_stored_memory`; `nothing` until a statement asks for it
end

# Whether a value is defined: known now, or given by a `Bool` of the emitted code
const _DefFlag = Union{Bool,IRRef}

# Original value => emitted value / tangent / definedness flag, for the block being emitted
struct FwdEnv
    vals::IRMap{Operand}
    tangents::IRMap{Operand}
    defined::IRMap{_DefFlag}                # original maybe-undef value => emitted `Bool` (or `true`/`false`)
    cf_positions::Dict{Int,Vector{Int}}     # control-flow op => position of the tangent of each output (0: none)
    cf_def_positions::Dict{Int,Vector{Int}} # control-flow op => position of the definedness flag (0: none)
end
function FwdEnv()
    FwdEnv(IRMap{Operand}(), IRMap{Operand}(), IRMap{_DefFlag}(),
        Dict{Int,Vector{Int}}(), Dict{Int,Vector{Int}}())
end
function Base.copy(e::FwdEnv)
    FwdEnv(copy(e.vals), copy(e.tangents), copy(e.defined),
        copy(e.cf_positions), copy(e.cf_def_positions))
end

# A terminator whose tangent and definedness operands are appended once the active outputs are known
struct PendingTerm
    block::Block
    term::Union{YieldOp,ContinueOp,BreakOp,ConditionOp}
    origs::Vector{Operand}
    vals::Vector{Operand}
    tangents::Vector{Operand}
    defined::Vector{_DefFlag}
end

struct LoopTerms
    continues::Vector{PendingTerm}
    breaks::Vector{PendingTerm}
end
LoopTerms() = LoopTerms(PendingTerm[], PendingTerm[])

function _emit!(
        b::FwdBuilder, block::Block, @nospecialize(stmt::Statement), typ::TypeRef)::SSAValue
    b.next_ssa += 1
    push!(block, b.next_ssa, _raw_statement(stmt), typ.type)
    b.ssa_types[b.next_ssa] = typ.type
    return SSAValue(b.next_ssa)
end

function _new_barg!(b::FwdBuilder, typ::TypeRef)::BlockArgument
    b.next_barg += 1
    return BlockArgument(b.next_barg, typ.type)
end

function _child_block(args::Vector{BlockArgument}, parent::Block)
    Block(
        args, IRStructurizer.SSAMap(), nothing, parent)
end

function _emitted_type(b::FwdBuilder, v::Operand)
    _raw(v) isa SSAValue && return TypeRef(b.ssa_types[_id(v)])
    _raw(v) isa BlockArgument && return TypeRef(_barg_type(v).type)
    _raw(v) isa Argument && return b.arg_types[_id(v)]
    _raw(v) isa QuoteNode && return TypeRef(Core.Typeof(_quote_value(v)))
    _raw(v) isa GlobalRef && return TypeRef(_global_type(_raw(v)))
    return TypeRef(Core.Typeof(_raw(v)))
end

# The type of a constant is that of its value; a mutable global only guarantees its declared type
function _global_type(g::GlobalRef)
    isdefined(g.mod, g.name) && isconst(g) ?
    Core.Typeof(getglobal(g.mod, g.name)) :
    Core.get_binding_type(g.mod, g.name)
end

function _orig_type(b::FwdBuilder, v::Operand)
    _raw(v) isa PiNode ? TypeRef(widen_type(_pi_typ(v))) :
    _raw(v) isa GlobalRef ? TypeRef(_global_type(_raw(v))) :
    _orig_type(v, b.orig_arg_types, b.index.types)
end

function _val(e::FwdEnv, v::Operand)
    (_raw(v) isa SSAValue || _raw(v) isa BlockArgument || _raw(v) isa Argument) &&
        return Operand(get(e.vals, v, _raw(v)))
    _raw(v) isa PiNode && return _val(e, _pi_val(v))
    return v
end
function _tangent(e::FwdEnv, v::Operand)
    _raw(v) isa PiNode && return _tangent(e, _pi_val(v))
    return Operand(get(e.tangents, v, nothing))
end
function _is_defined(e::FwdEnv, v::Operand)::_DefFlag
    _raw(v) isa Undef && return false
    _raw(v) isa PiNode && return _is_defined(e, _pi_val(v))
    return get(e.defined, v, true)
end

# Tangents whose static type is `Nothing` are dropped, which is what makes activity propagate
function _set_tangent!(b::FwdBuilder, e::FwdEnv, orig::Operand, d::Operand)
    if _raw(d) !== nothing && _emitted_type(b, d).type !== Nothing
        e.tangents[orig] = d
    end
    return nothing
end

function _is_lazy_tangent(T::TypeRef)
    T.type isa DataType &&
        (T.type <: StructTangent || T.type <: Tuple || T.type <: NamedTuple)
end

function _mark_materialized!(b::FwdBuilder, v::IRRef)
    (push!(b.materialized, _ir_key(v)::IRKey); nothing)
end

function _is_materialized(b::FwdBuilder, d::Operand, ct::TypeRef)::Bool
    _raw(d) === nothing && return false
    dt = _emitted_type(b, d)
    return (dt.type === ct.type && Base.isconcretetype(ct.type)) ||
           (_ir_key(d) in b.materialized && dt.type <: ct.type)
end

@inline _is_batched(b::FwdBuilder)::Bool = b.config.width > 1
@inline _width_val(b::FwdBuilder)::Operand = Operand(_construct(Val, b.config.width))

function _to_tangent_expr(b::FwdBuilder, val::Operand, d::Operand)::Expr
    # Reinference can widen tuple fields to unions even when their original
    # types are concrete. Select the lazy tuple method before that happens.
    if _is_batched(b) && _emitted_type(b, val).type <: Tuple &&
       _emitted_type(b, d).type <: Tuple
        return Expr(:call, invoke, to_tangent_batch, Tuple{Val,Tuple,Tuple},
            _raw(_width_val(b)), _raw(val), _raw(d))
    end
    _is_batched(b) ?
    Expr(:call, to_tangent_batch, _raw(_width_val(b)), _raw(val), _raw(d)) :
    Expr(:call, to_tangent, _raw(val), _raw(d))
end

function _emit_zero_tangent!(b::FwdBuilder, block::Block, y::Operand)::SSAValue
    _is_batched(b) ?
    _emit_helper!(b, block, zero_tangent_batch, Operand[_width_val(b), y]) :
    _emit_helper!(b, block, zero_tangent, Operand[y])
end

function _emit_guarded_to_tangent!(
        b::FwdBuilder, block::Block, val::Operand, d::Operand,
        isdef::_DefFlag, ct::TypeRef)::Operand
    if isdef === true
        res = _emit!(b, block, _to_tangent_expr(b, val, d), ct)
        _mark_materialized!(b, res)
        return Operand(res)
    end
    then_b = _child_block(BlockArgument[], block)
    td = _emit!(b, then_b, _to_tangent_expr(b, val, d), ct)
    then_b.terminator = YieldOp(Any[td])
    else_b = _child_block(BlockArgument[], block)
    else_b.terminator = YieldOp(Any[Undef(ct.type)])
    if_ssa = _emit!(b, block, IfOp(isdef, then_b, else_b), TypeRef(Tuple{ct.type}))
    res = _emit!(b, block, Expr(:call, Core.getfield, if_ssa, 1), ct)
    _mark_materialized!(b, res)
    return Operand(res)
end

"""
Emit the conversion of the tangent `d` of `orig` to its materialized type, unless it already has it.
"""
function _emit_materialized!(b::FwdBuilder, block::Block, e::FwdEnv, orig::Operand,
        T::TypeRef, d::Operand)
    ct = TypeRef(forward_tangent_type(T.type, b.config.width))
    ct.type === Nothing && return Operand(nothing)
    _is_materialized(b, d, ct) && return d
    return _emit_guarded_to_tangent!(b, block, _val(e, orig), d, _is_defined(e, orig), ct)
end

function _infer(b::FwdBuilder, @nospecialize(f), tt::TypeRef)
    T = TypeRef(infer_return_type(FuncRef(f), tt.type, b.world))
    return T.type === Union{} ? Any : T.type
end

function _emit_helper!(b::FwdBuilder, block::Block, @nospecialize(f), args::Vector{Operand})
    tt = TypeRef(Tuple{_raw_types(_map_types(
        (a) -> _emitted_type(b, a).type, args))...})
    return _emit!(b, block, Expr(:call, f, _raws(args)...), TypeRef(_infer(b, f, tt)))
end

#=============================================================================
 Blocks and terminators
=============================================================================#

"""
Emit `orig` into `block`. Returns the `PendingTerm` of a `YieldOp`/`ConditionOp` terminator; `ContinueOp` and
`BreakOp` terminators are registered in `loop`.
"""
function _forward_block!(b::FwdBuilder, e::FwdEnv, orig::Block, block::Block,
        loop::Union{Nothing,LoopTerms})::Union{Nothing,PendingTerm}
    counts = b.emissions
    counts === nothing || (counts[orig] = get(counts, orig, 0) + 1)
    for inst in instructions(orig)
        n = length(block.body)
        _forward_stmt!(
            b, e, inst.ssa_idx, _statement(inst), _result_type(inst), block, loop)
        if _inbounds_flag(inst) != 0 && _statement(inst) isa Expr
            for k in (n + 1):length(block.body)
                block.body.flags[k] |= _IR_FLAG_INBOUNDS
            end
        end
    end
    term = terminator(orig)
    if term isa ReturnNode
        if isdefined(term, :val)
            R = TypeRef(b.ret_type.type)
            out = TypeRef(Tuple{R.type,forward_tangent_type(R.type, b.config.width)})
            ret_expr = _is_batched(b) ?
                       Expr(:call, _forward_return_batch, _raw(_width_val(b)), out.type,
                _raw(_val(e, Operand(term.val))), _raw(_tangent(e, Operand(term.val)))) :
                       Expr(:call, _forward_return, out.type,
                _raw(_val(e, Operand(term.val))), _raw(_tangent(e, Operand(term.val))))
            r = _emit!(b, block, ret_expr, out)
            block.terminator = ReturnNode(r)
        else
            block.terminator = ReturnNode()
        end
        return nothing
    elseif term === nothing
        return nothing
    elseif term isa LeaveOp
        throw(ArgumentError("IRDiff forward mode does not support `try`/`catch`"))
    end
    origs = _operands(operands(term))
    cond = term isa ConditionOp ? ConditionOp(_raw(_val(e, Operand(term.condition)))) : term
    pending = PendingTerm(block, cond, origs, Operand[_val(e, v) for v in origs],
        Operand[_tangent(e, v) for v in origs], _DefFlag[_is_defined(e, v) for v in origs])
    if term isa ContinueOp
        push!(loop.continues, pending)
    elseif term isa BreakOp
        push!(loop.breaks, pending)
    else
        return pending
    end
    return nothing
end

@inline _forward_return(::Type{Tuple{R,D}}, y, dy) where {R,D} = (
    y::R, to_tangent(y, dy)::D)
@inline _forward_return_batch(::Val{B}, ::Type{Tuple{R,D}}, y, dy) where {B,R,D} = (
    y::R, to_tangent_batch(Val(B), y, dy)::D)

# Whether output `k` (of primal type `T`) carries a tangent in one of the terminators
function _is_active_output(terms::Vector{PendingTerm}, k::Int, T::TypeRef)
    forward_tangent_type(T.type) !== Nothing &&
        any(t -> !_is_nothing(t.tangents[k]), terms)
end

# Whether output `k` can be `#undef` in one of the terminators
_needs_def_flag(terms::Vector{PendingTerm}, k::Int) = any(t -> t.defined[k] !== true, terms)

# Write the terminator, appending the materialized tangents of the `active` outputs
# and the definedness flags of the `def_tracked` outputs
function _finish_term!(
        b::FwdBuilder, p::PendingTerm, active::Vector{Int}, def_tracked::Vector{Int},
        types::TypeList)
    # A `break` may carry more values than the loop has results: the tangents must directly follow the results
    vals = p.vals[1:min(end, length(types))]
    for k in active
        ct = TypeRef(forward_tangent_type(types[k].type, b.config.width))
        isdef = p.defined[k]
        if _raw(p.origs[k]) isa Undef || isdef === false
            push!(vals, Operand(Undef(ct.type)))
            continue
        end
        d = p.tangents[k]
        if !_is_materialized(b, d, ct)
            d = _emit_guarded_to_tangent!(b, p.block, p.vals[k], d, isdef, ct)
        end
        push!(vals, d)
    end
    for k in def_tracked
        push!(vals, Operand(p.defined[k]))
    end
    p.block.terminator = if p.term isa ConditionOp
        ConditionOp(p.term.condition, _raws(vals))
    else
        typeof(p.term)(_raws(vals))
    end
    return nothing
end

# Emit a control-flow op whose results are its original outputs, followed by the `active` tangents,
# followed by the `Bool` definedness flags of `def_tracked`
function _emit_cf!(b::FwdBuilder, e::FwdEnv, idx::Int, block::Block, op::ControlFlowOp,
        typ::TypeRef, active::Vector{Int}, def_tracked::Vector{Int},
        types::TypeList)
    new_typ = isempty(active) && isempty(def_tracked) ? typ :
              TypeRef(Tuple{_raw_types(types)...,
        _raw_types(_map_types(
            k -> forward_tangent_type(types[k].type, b.config.width), active))...,
        Any[Bool for _ in def_tracked]...})
    e.vals[SSAValue(idx)] = Operand(_emit!(b, block, op, new_typ))
    positions = zeros(Int, length(types))
    for (j, k) in enumerate(active)
        positions[k] = length(types) + j
    end
    e.cf_positions[idx] = positions
    if !isempty(def_tracked)
        dpos = zeros(Int, length(types))
        base = length(types) + length(active)
        for (j, k) in enumerate(def_tracked)
            dpos[k] = base + j
        end
        e.cf_def_positions[idx] = dpos
    end
    return nothing
end

function _forward_if!(b::FwdBuilder, e::FwdEnv, idx::Int, op::IfOp, typ::TypeRef,
        block::Block, loop::Union{Nothing,LoopTerms})
    types = _output_types(typ)
    then_b = _child_block(BlockArgument[], block)
    else_b = _child_block(BlockArgument[], block)
    terms = PendingTerm[]
    for (orig, new) in ((op.then_region, then_b), (op.else_region, else_b))
        p = _forward_block!(b, copy(e), orig, new, loop)
        p === nothing || push!(terms, p)
    end
    active = Int[k for k in eachindex(types) if _is_active_output(terms, k, types[k])]
    def_tracked = Int[k for k in eachindex(types) if _needs_def_flag(terms, k)]
    foreach(p -> _finish_term!(b, p, active, def_tracked, types), terms)
    _emit_cf!(
        b, e, idx, block, IfOp(_raw(_val(e, Operand(op.condition))), then_b, else_b),
        typ, active, def_tracked, types)
    return nothing
end

# Arguments of a loop region: the original ones, then the tangents of the active ones,
# then the definedness flags of the potentially-`#undef` ones
function _bind_region_args!(
        b::FwdBuilder, e::FwdEnv, args::Vector{BlockArgument},
        active::Vector{Int}, def_tracked::Vector{Int})
    new = BlockArgument[_new_barg!(b, TypeRef(a.type)) for a in args]
    for (a, n) in zip(args, new)
        e.vals[a] = Operand(n)
    end
    for k in active
        d = _new_barg!(b, TypeRef(forward_tangent_type(args[k].type, b.config.width)))
        _mark_materialized!(b, d)
        e.tangents[args[k]] = Operand(d)
        push!(new, d)
    end
    for k in def_tracked
        df = _new_barg!(b, TypeRef(Bool))
        e.defined[args[k]] = df
        push!(new, df)
    end
    return new
end

function _init_active(e::FwdEnv, init::Vector{Operand}, args)
    Int[k
        for k in eachindex(args)
        if forward_tangent_type(args[k].type) !== Nothing &&
        _raw(_tangent(e, init[k])) !== nothing]
end

function _loop_inits!(
        b::FwdBuilder, e::FwdEnv, block::Block, init::Vector{Operand}, args,
        active::Vector{Int}, def_tracked::Vector{Int})
    vals = Operand[_val(e, v) for v in init]
    for k in active
        ct = TypeRef(forward_tangent_type(args[k].type, b.config.width))
        isdef = _is_defined(e, init[k])
        push!(vals,
            _raw(init[k]) isa Undef || isdef === false ? Operand(Undef(ct.type)) :
            _emit_materialized!(
                b, block, e, init[k], TypeRef(args[k].type), _tangent(e, init[k])))
    end
    for k in def_tracked
        push!(vals, Operand(_is_defined(e, init[k])))
    end
    return vals
end

function _arg_types(args::Vector{BlockArgument})
    _map_types(a -> widen_type(a.type), args)
end

# Add to `active` the carries that turn out to receive a tangent; true if there was any
function _grow_active!(
        active::Vector{Int}, terms::Vector{PendingTerm}, types::TypeList)::Bool
    n = length(active)
    for k in eachindex(types)
        k in active || !_is_active_output(terms, k, types[k]) || push!(active, k)
    end
    return length(active) > n
end

# Only add implications for rules known to produce a tangent. In particular,
# an arbitrary frule may return Nothing even with active inputs. Its actual
# emitted result remains authoritative in _grow_active!.
function _tangent_call_edges!(flow::_FlowQuery, b::FwdBuilder, dst::_FlowKey,
        fn::FuncRef, args::Vector{Operand}, typ::TypeRef)
    typ.type <: Base.IEEEFloat || return nothing
    if fn.f === Core.ifelse
        _flow_edge!(flow, args[2], dst)
        _flow_edge!(flow, args[3], dst)
    elseif fn.f isa Core.IntrinsicFunction
        rule = FuncRef(get(_INTRINSIC_RULES, fn.f, nothing))
        if _among(rule.f, (+, -, *, /, sqrt, abs, fma, muladd)) ||
           fn.f === Core.Intrinsics.fpext || fn.f === Core.Intrinsics.fptrunc
            for v in args
                _flow_edge!(flow, v, dst)
            end
        end
    elseif (fn.f === getindex && !isempty(args) &&
            _orig_type(b, args[1]).type <: Array{<:Base.IEEEFloat}) ||
           (length(args) == 1 && _is_scalar_unary_func(fn.f) &&
            _orig_type(b, args[1]).type <: Base.IEEEFloat)
        types = _map_types(a -> _orig_type(b, a).type, args)
        resolve_forward_rule(fn, _tuple_type(types), b.config) === :jvp &&
            _flow_edge!(flow, args[1], dst)
    end
    return nothing
end

# Seed the same argument positions that _bind_region_args! will bind. Only
# inactive, differentiable carries need a graph. A while loop passes these
# positions unchanged to its after region, as required by _check_while_loops.
function _carry_activity(b::FwdBuilder, e::FwdEnv, cs::IRStructurizer.LoopCarries,
        active::Vector{Int}, types::TypeList)
    any(k -> !(k in active) && forward_tangent_type(types[k].type) !== Nothing,
        eachindex(types)) || return nothing
    op = cs.op
    body = op isa WhileOp ? op.after : op.body
    index = b.index
    region = index.regions[body]
    flow = _FlowQuery()
    for i in region.transfers
        edge = index.transfers[i]
        guard = edge.guard
        guard !== nothing && forward_tangent_type(guard.type) === Nothing && continue
        _add_transfer!(flow, edge)
    end
    for i in region.expressions
        inst = index.expressions[i]
        id = inst.ssa_idx
        id in index.dead && continue
        typ = TypeRef(index.types[id])
        forward_tangent_type(typ.type) === Nothing && continue
        stmt = _statement(inst)::Expr
        (stmt.head === :call || stmt.head === :invoke) || continue
        is_inactive_call(stmt) && continue
        (; fn, args) = _extract_call(stmt)
        _tangent_call_edges!(flow, b, _FlowKey(_ssa_key(id), 0), fn, args, typ)
    end
    for i in index.feedback[body]
        edge = index.transfers[i]
        _is_barg_key(edge.target.value) || continue
        guard = edge.guard
        guard !== nothing && forward_tangent_type(guard.type) === Nothing && continue
        _add_transfer!(flow, edge)
    end
    # Undef is a definedness fact, never evidence of a tangent.
    empty!(flow.seeds)
    for key in keys(e.tangents.dict)
        src = _FlowKey(key, 0)
        haskey(flow.users, src) && push!(flow.seeds, src)
    end
    return flow
end

function _close_activity!(
        active::Vector{Int}, flow::Union{Nothing,_FlowQuery}, args::Vector{BlockArgument})
    flow === nothing && return nothing
    for k in active
        push!(flow.seeds, _FlowKey(_barg_key(args[k].id), 0))
    end
    reached = _reachable_values!(flow)
    for k in eachindex(args)
        _barg_key(args[k].id) in reached && !(k in active) && push!(active, k)
    end
    return nothing
end

function _forward_for!(
        b::FwdBuilder, e::FwdEnv, idx::Int, op::ForOp, typ::TypeRef, block::Block)
    args = op.body.args
    types = _arg_types(args)
    def_tracked = Int[k for k in eachindex(args) if _ir_key(args[k]) in b.maybe_undef]
    cs = b.index.loops[idx]
    inits = _carry_inits(cs)
    active = _init_active(e, inits, args)
    flow = _carry_activity(b, e, cs, active, types)
    while true
        _close_activity!(active, flow, args)
        be = copy(e)
        iv = _new_barg!(b, TypeRef(op.iv_arg.type))
        be.vals[op.iv_arg] = Operand(iv)
        body = _child_block(_bind_region_args!(b, be, args, active, def_tracked), block)
        loop = LoopTerms()
        _forward_block!(b, be, op.body, body, loop)
        _grow_active!(active, loop.continues, types) && continue
        foreach(p -> _finish_term!(b, p, active, def_tracked, types), loop.continues)
        init = _loop_inits!(
            b, e, block, inits, args, active, def_tracked)
        new = ForOp(_raw(_val(e, Operand(op.lower))), _raw(_val(e, Operand(op.upper))),
            _raw(_val(e, Operand(op.step))), iv, body, _raws(init))
        return _emit_cf!(b, e, idx, block, new, typ, active, def_tracked, types)
    end
end

function _forward_loop!(
        b::FwdBuilder, e::FwdEnv, idx::Int, op::LoopOp, typ::TypeRef, block::Block)
    args = op.body.args
    types = _arg_types(args)
    out_types = _output_types(typ)
    carry_def = Int[k for k in eachindex(args) if _ir_key(args[k]) in b.maybe_undef]
    cs = b.index.loops[idx]
    inits = _carry_inits(cs)
    active = _init_active(e, inits, args)
    flow = _carry_activity(b, e, cs, active, types)
    while true
        _close_activity!(active, flow, args)
        be = copy(e)
        body = _child_block(_bind_region_args!(b, be, args, active, carry_def), block)
        loop = LoopTerms()
        _forward_block!(b, be, op.body, body, loop)
        _grow_active!(active, loop.continues, types) && continue
        foreach(p -> _finish_term!(b, p, active, carry_def, types), loop.continues)
        out = Int[k
                  for k in eachindex(out_types)
                  if _is_active_output(loop.breaks, k, out_types[k])]
        out_def = Int[k for k in eachindex(out_types) if _needs_def_flag(loop.breaks, k)]
        foreach(p -> _finish_term!(b, p, out, out_def, out_types), loop.breaks)
        init = _loop_inits!(b, e, block, inits, args, active, carry_def)
        return _emit_cf!(
            b, e, idx, block, LoopOp(body, _raws(init)), typ, out, out_def, out_types)
    end
end

function _forward_while!(
        b::FwdBuilder, e::FwdEnv, idx::Int, op::WhileOp, typ::TypeRef, block::Block)
    args = op.before.args
    types = _arg_types(args)
    after_types = _arg_types(op.after.args)
    before_def = Int[k for k in eachindex(args) if _ir_key(args[k]) in b.maybe_undef]
    cs = b.index.loops[idx]
    inits = _carry_inits(cs)
    active = _init_active(e, inits, args)
    flow = _carry_activity(b, e, cs, active, types)
    while true
        _close_activity!(active, flow, op.after.args)
        be = copy(e)
        before = _child_block(_bind_region_args!(b, be, args, active, before_def), block)
        cond = _forward_block!(b, be, op.before, before, nothing)::PendingTerm
        # The condition gives its variables as it received them (see `lower_to_ir`): so must be the tangents
        out, out_def = active, before_def
        ae = copy(e)
        after = _child_block(
            _bind_region_args!(b, ae, op.after.args, out, out_def), block)
        loop = LoopTerms()
        p = _forward_block!(b, ae, op.after, after, loop)
        p === nothing || push!(loop.continues, p)
        _grow_active!(active, loop.continues, types) && continue
        foreach(t -> _finish_term!(b, t, active, before_def, types), loop.continues)
        _finish_term!(b, cond, out, out_def, after_types)
        init = _loop_inits!(
            b, e, block, inits, args, active, before_def)
        return _emit_cf!(
            b, e, idx, block, WhileOp(before, after, _raws(init)),
            typ, out, out_def, after_types)
    end
end

#=============================================================================
 Statements
=============================================================================#

function _remap_expr(e::FwdEnv, ex::Expr)
    Expr(ex.head, Any[_raw(_val(e, a)) for a in _operands(ex.args)]...)
end

function _forward_stmt!(
        b::FwdBuilder, e::FwdEnv, idx::Int, @nospecialize(stmt::Statement), typ::TypeRef,
        block::Block, loop::Union{Nothing,LoopTerms})
    ssa = SSAValue(idx)
    # `_forward_foreigncall!` handles the foreign calls whose arguments have tangents
    if haskey(b.lost, idx)
        call = stmt::Expr
        (call.head !== :foreigncall ||
         all(a -> _raw(_tangent(e, a)) === nothing, _operands(call.args))) &&
            _emit_unsupported!(b, block, b.lost[idx])
    end
    if stmt isa ControlFlowOp
        if stmt isa IfOp
            _forward_if!(b, e, idx, stmt, typ, block, loop)
        elseif stmt isa ForOp
            _forward_for!(b, e, idx, stmt, typ, block)
        elseif stmt isa WhileOp
            _forward_while!(b, e, idx, stmt, typ, block)
        elseif stmt isa LoopOp
            _forward_loop!(b, e, idx, stmt, typ, block)
        else
            throw(ArgumentError("IRDiff forward mode does not support `try`/`catch`"))
        end
    elseif stmt isa PiNode
        # Reinference strips PiNodes. Preserve the scalar type selected from a
        # mixed tuple, without asserting a type on possibly undefined values.
        isdef = _is_defined(e, Operand(stmt.val))
        val = _val(e, Operand(stmt.val))
        refined = isdef === true && typ.type <: Number ?
                  Expr(:call, Core.typeassert, _raw(val), typ.type) :
                  PiNode(_raw(val), stmt.typ)
        e.vals[ssa] = Operand(_emit!(b, block, refined, typ))
        isdef === true || (e.defined[ssa] = isdef)
        d = _tangent(e, Operand(stmt.val))
        ct = TypeRef(forward_tangent_type(typ.type, b.config.width))
        if _raw(d) !== nothing && ct.type !== Nothing
            # The tangent must be narrowed along with the value
            dt = _emitted_type(b, d)
            if !(Base.isconcretetype(dt.type) || dt.type === ct.type)
                d = _emit_materialized!(b, block, e, Operand(ssa), typ, d)
            end
            _set_tangent!(b, e, Operand(ssa), d)
        end
    elseif stmt isa Expr
        if stmt.head === :call || stmt.head === :invoke
            _forward_call!(b, e, idx, stmt, typ, block)
        elseif stmt.head === :new || stmt.head === :splatnew
            _forward_new!(b, e, idx, stmt, typ, block)
        elseif stmt.head === :foreigncall
            _forward_foreigncall!(b, e, idx, stmt, typ, block)
        elseif stmt.head === :gc_preserve_begin
            # Tangents may be accessed through pointers too
            shadows = filter!(d -> _raw(d) !== nothing,
                Operand[_tangent(e, a) for a in _operands(stmt.args)])
            args = Operand[_val(e, a) for a in _operands(stmt.args)]
            e.vals[ssa] = Operand(_emit!(
                b, block, Expr(stmt.head, _raws(args)..., _raws(shadows)...), typ))
        elseif _assigned_global(stmt) !== nothing &&
               _raw(_tangent(e, Operand(stmt.args[2]))) !== nothing
            # The global has no tangent, and the program may read it afterwards
            _emit_unsupported!(b, block,
                "the assignment to a global variable of a value that depends on the differentiated arguments")
            e.vals[ssa] = _val(e, Operand(stmt.args[2]))
        else
            e.vals[ssa] = Operand(_emit!(b, block, _remap_expr(e, stmt), typ))
        end
    elseif stmt isa Operand && _is_ref(stmt)
        e.vals[ssa] = _val(e, Operand(stmt))
        _set_tangent!(b, e, Operand(ssa), _tangent(e, Operand(stmt)))
        isdef = _is_defined(e, Operand(stmt))
        isdef === true || (e.defined[ssa] = isdef)
    else
        e.vals[ssa] = Operand(_emit!(b, block, stmt, typ))
        stmt isa Operand && _is_undef(stmt) && (e.defined[ssa] = false)
    end
    return nothing
end

@inline function _splatnew_tangent_batch(w::Val{B}, y::T, d::TangentBatch{B}) where {B,T}
    return TangentBatch(ntuple(i -> to_tangent(y, new_tangent(y, d[i])), w))
end
@inline function _splatnew_tangent_batch(w::Val{B}, y::T, d::Tuple) where {B,T}
    return new_tangent_batch(w, y, d)
end

function _forward_new!(
        b::FwdBuilder, e::FwdEnv, idx::Int, stmt::Expr, typ::TypeRef, block::Block)
    ssa = SSAValue(idx)
    y = _emit!(b, block, _remap_expr(e, stmt), typ)
    e.vals[ssa] = Operand(y)
    idx in b.index.dead && return nothing
    forward_tangent_type(typ.type) === Nothing && return nothing
    ds = Operand[_tangent(e, a) for a in _operands(stmt.args[2:end])]
    if all(_is_nothing, ds)
        if !(typ.type isa DataType && !ismutabletype(typ.type)) && !(idx in b.read_only)
            d = Operand(_emit_zero_tangent!(b, block, Operand(y)))
            _mark_materialized!(b, _raw(d))
            _set_tangent!(b, e, Operand(ssa), d)
        end
        return nothing
    end
    if stmt.head === :splatnew
        d = _emit_materialized!(
            b, block, e, Operand(stmt.args[2]), _orig_type(b, Operand(stmt.args[2])), ds[1])
        _set_tangent!(b, e, Operand(ssa),
            Operand(_is_batched(b) ?
                    _emit_helper!(b, block, _splatnew_tangent_batch,
                Operand[_width_val(b), Operand(y), d]) :
                    _emit_helper!(b, block, new_tangent, Operand[Operand(y), d])))
        return nothing
    end
    tup = _emit!(b, block, Expr(:call, Core.tuple, _raws(ds)...),
        TypeRef(Tuple{_raw_types(_map_types(
            (d) -> _emitted_type(b, d).type, ds))...}))
    _set_tangent!(b, e, Operand(ssa),
        Operand(_is_batched(b) ?
                _emit_helper!(b, block, new_tangent_batch,
            Operand[_width_val(b), Operand(y), Operand(tup)]) :
                _emit_helper!(b, block, new_tangent, Operand[Operand(y), Operand(tup)])))
    return nothing
end

# They only read and return an integer, which has no derivative: `objectid` in `Base.mightalias`, or `memcmp`, a
# comparison, whose result is constant between two jumps
const _INTEGER_FOREIGN_CALLS = (:jl_object_id, :jl_type_hash, :memcmp)

const _MEMORY_COPY_CALLS = (
    :memmove, :memcpy, :jl_genericmemory_copyto, :jl_genericmemory_copy_slice,
    :jl_genericmemory_copy)

# `:name`, `(:name, library)` or the same as an `Expr`, quoted or not
function _symbol_name(@nospecialize(t))::Symbol
    t isa Symbol && return t
    t isa String && return Symbol(t)
    t isa QuoteNode && return _symbol_name(t.value)
    t isa Tuple && !isempty(t) && return _symbol_name(getfield(t, 1))
    t isa Expr && t.head === :tuple && !isempty(t.args) && return _symbol_name(t.args[1])
    return :unknown
end
function _foreigncall_name(stmt::Expr)
    return _symbol_name(stmt.args[1])
end

function _emit_batch_lane!(
        b::FwdBuilder, block::Block, d::Operand, T::TypeRef, j::Int)::Operand
    dt = _emitted_type(b, d)
    if dt.type isa DataType && dt.type <: TangentBatch && Base.isconcretetype(dt.type)
        vals = _emit!(b, block, Expr(:call, Core.getfield, _raw(d), QuoteNode(:vals)),
            TypeRef(fieldtype(dt.type, :vals)))
        return Operand(_emit!(b, block, Expr(:call, Core.getfield, vals, j),
            TypeRef(_params(dt.type)[2])))
    end
    return Operand(_emit!(b, block, Expr(:call, Base.getindex, _raw(d), j), T))
end

function _emit_foreigncall_batch!(
        b::FwdBuilder, e::FwdEnv, ssa::SSAValue, stmt::Expr, typ::TypeRef, block::Block)
    B = b.config.width
    orig_args = _operands(stmt.args)
    lane_results = Operand[]
    for j in 1:B
        lane_args = Operand[]
        for a in orig_args
            d = _tangent(e, a)
            if _raw(d) === nothing
                push!(lane_args, _val(e, a))
            else
                push!(lane_args, _emit_batch_lane!(b, block, d, _orig_type(b, a), j))
            end
        end
        push!(lane_results,
            Operand(_emit!(b, block, Expr(stmt.head, _raws(lane_args)...), typ)))
    end
    if forward_tangent_type(typ.type, B) !== Nothing
        ct = TypeRef(forward_tangent_type(typ.type, B))
        tup_t = TypeRef(_tuple_type(_map_types(_ -> typ.type, 1:B)))
        tup = _emit!(b, block, Expr(:call, Core.tuple, _raws(lane_results)...), tup_t)
        tb = _emit!(b, block, Expr(:call, TangentBatch, tup), ct)
        _mark_materialized!(b, tb)
        _set_tangent!(b, e, Operand(ssa), Operand(tb))
    end
    return nothing
end

function _forward_foreigncall!(
        b::FwdBuilder, e::FwdEnv, idx::Int, stmt::Expr, typ::TypeRef, block::Block)
    ssa = SSAValue(idx)
    if !(idx in b.index.dead) && !(_foreigncall_name(stmt) in _MEMORY_COPY_CALLS) &&
       !(_foreigncall_name(stmt) in _INTEGER_FOREIGN_CALLS) &&
       any(a -> _raw(_tangent(e, a)) !== nothing, _operands(stmt.args))
        if haskey(b.lost, idx)
            # `_lost_derivatives` found that the result depends on the differentiated arguments: an error at compile
            # time, even if the call is on a branch that this input does not take, where the derivative would
            # otherwise depend on the input. The exceptions are the exact intrinsics that
            # `_active_foreigncall_decision` knows; `:lazy` keeps the error at run time emitted below.
            value_ops = _operands(stmt.args[6:end])
            flags = Bool[_raw(_tangent(e, a)) !== nothing for a in value_ops]
            # The field `argtypes` of a foreign call may be any value of the IR: it is checked here, so that only
            # concrete types reach the handler (test/static.jl). An unknown signature gives `:error`.
            sig_ok = stmt.args[3] isa Core.SimpleVector && _svec_sig_ok(stmt.args[3])
            if _active_foreigncall_decision(
                _foreigncall_name(stmt), typ, flags, sig_ok) === :error
                throw(ArgumentError(
                    "IRDiff forward mode cannot differentiate the foreign call \`$(_foreigncall_name(stmt))\`. \\
                    Define an `EnzymeRules.forward` or `ChainRulesCore.frule` rule for the function that contains it."))
            end
        end
        _emit_unsupported!(b, block, "the foreign call `$(_foreigncall_name(stmt))`")
    end
    y = _emit!(b, block, _remap_expr(e, stmt), typ)
    e.vals[ssa] = Operand(y)
    idx in b.index.dead && return nothing
    if all(a -> _raw(_tangent(e, a)) === nothing, _operands(stmt.args))
        if forward_tangent_type(typ.type) !== Nothing && !isbitstype(typ.type) &&
           !(idx in b.read_only)
            d = Operand(_emit_zero_tangent!(b, block, Operand(y)))
            _mark_materialized!(b, _raw(d))
            _set_tangent!(b, e, Operand(ssa), d)
        end
    elseif _foreigncall_name(stmt) in _MEMORY_COPY_CALLS
        # A raw memory copy applies unchanged to the tangent memory, provided both sides have one
        args = Operand[]
        n_ptr = 0
        for a in _operands(stmt.args)
            d = _tangent(e, a)
            n_ptr += _raw(d) !== nothing
            push!(args, _raw(d) === nothing ? _val(e, a) : d)
        end
        needed = count(
            (a) -> forward_tangent_type(_orig_type(b, a).type) !== Nothing, _operands(stmt.args[6:end]))
        if n_ptr >= min(needed, 2)
            if _is_batched(b)
                _emit_foreigncall_batch!(b, e, ssa, stmt, typ, block)
            else
                d = Operand(_emit!(b, block, Expr(stmt.head, _raws(args)...), typ))
                forward_tangent_type(typ.type) === Nothing ||
                    _set_tangent!(b, e, Operand(ssa), d)
            end
        else
            _emit_unsupported!(
                b, block, "a raw memory copy between active and constant memory")
        end
    end
    return nothing
end

function _emit_unsupported!(b::FwdBuilder, block::Block, what::String)
    _emit!(
        b, block, Expr(:call, _throw_unsupported_forward, what), TypeRef(Union{}))
end

const _INTRINSIC_RULES = IdDict{Any,Any}(
    Core.Intrinsics.add_float => +, Core.Intrinsics.sub_float => -,
    Core.Intrinsics.mul_float => *, Core.Intrinsics.div_float => /,
    Core.Intrinsics.add_float_fast => +, Core.Intrinsics.sub_float_fast => -,
    Core.Intrinsics.mul_float_fast => *, Core.Intrinsics.div_float_fast => /,
    Core.Intrinsics.neg_float => -, Core.Intrinsics.neg_float_fast => -,
    Core.Intrinsics.abs_float => abs, Core.Intrinsics.copysign_float => copysign,
    Core.Intrinsics.sqrt_llvm => sqrt, Core.Intrinsics.sqrt_llvm_fast => sqrt,
    Core.Intrinsics.max_float => max, Core.Intrinsics.min_float => min,
    Core.Intrinsics.max_float_fast => max, Core.Intrinsics.min_float_fast => min,
    Core.Intrinsics.fma_float => fma, Core.Intrinsics.muladd_float => muladd
)

# Piecewise constant, or converting from an integer: no derivative
const _ZERO_INTRINSICS = _functions([
    Core.Intrinsics.floor_llvm, Core.Intrinsics.ceil_llvm, Core.Intrinsics.trunc_llvm,
    Core.Intrinsics.rint_llvm, Core.Intrinsics.sitofp, Core.Intrinsics.uitofp
])

# Linear in the arguments that carry a tangent: the same call applies to the tangents
const _LINEAR_INTRINSICS = _functions([
    Core.Intrinsics.fpext, Core.Intrinsics.fptrunc, Core.Intrinsics.bitcast,
    Core.Intrinsics.add_ptr, Core.Intrinsics.sub_ptr, Core.Intrinsics.pointerref
])

function _forward_call!(
        b::FwdBuilder, e::FwdEnv, idx::Int, stmt::Expr, typ::TypeRef, block::Block)
    ssa = SSAValue(idx)
    call = _extract_call(stmt)
    fn, fn_raw, args, mi = call.fn, call.callee, call.args, call.mi
    df = _tangent(e, fn_raw)
    ds = Operand[_tangent(e, a) for a in args]
    fargs = Operand[_val(e, a) for a in args]
    primal!() = e.vals[ssa] = Operand(_emit!(b, block, _remap_expr(e, stmt), typ))

    if idx in b.index.dead
        primal!()
        return nothing
    end

    # Outputs of structured control flow
    cf = fn.f === Core.getfield && length(args) >= 2 ? args[1] : Operand(nothing)
    k = _raw(cf) === nothing ? Operand(nothing) : args[2]
    if _raw(cf) isa SSAValue && _raw(k) isa Int && haskey(e.cf_positions, _id(cf))
        primal!()
        pos = e.cf_positions[_id(cf)][_int(k)]
        if pos > 0
            T = TypeRef(_params(_emitted_type(b, fargs[1]).type)[pos])
            d = _emit!(b, block, Expr(:call, Core.getfield, _raw(fargs[1]), pos), T)
            _mark_materialized!(b, d)
            _set_tangent!(b, e, Operand(ssa), Operand(d))
        end
        dpositions = get(e.cf_def_positions, _id(cf), nothing)
        if dpositions !== nothing
            dpos = dpositions[_int(k)]
            if dpos > 0
                e.defined[ssa] = _emit!(
                    b, block, Expr(:call, Core.getfield, _raw(fargs[1]), dpos), TypeRef(Bool))
            end
        end
        return nothing
    end

    ct = TypeRef(forward_tangent_type(typ.type, b.config.width))

    # Nothing active: run the primal. A fresh mutable result still needs a zero tangent, because active
    # values may be written into it later.
    if _raw(df) === nothing && all(_is_nothing, ds)
        y = primal!()
        is_alias = _is_alias_call(fn, args) || fn.f === Core.getfield ||
                   fn.f === Core.tuple ||
                   fn.f === Base.getindex || fn.f === Core.memoryrefget ||
                   fn.f === Core.typeassert ||
                   fn.f === Core.ifelse || fn.f === Core.setfield! ||
                   fn.f === Core.memoryrefset! ||
                   _among(fn.f,
                       (_getindex_inbounds, get_stack, _return_shadow,
                           pop_tape!, peek_tape, _tape_data, _load_entry,
                           _acquire_shadow!, _buffered_broadcast, zero_shadow!,
                           _BCShadow))
        is_write = _has_known_targets(fn)
        if ct.type !== Nothing && !isbitstype(typ.type) && !is_alias && !is_write &&
           !(idx in b.read_only) && !_may_return_shared(b, fn, fn_raw, args)
            d = _emit_zero_tangent!(b, block, y)
            _mark_materialized!(b, d)
            _set_tangent!(b, e, Operand(ssa), Operand(d))
        end
        return nothing
    end

    if is_inactive_call(stmt)
        y = primal!()
        if ct.type !== Nothing && !isbitstype(typ.type) && !(idx in b.read_only) &&
           (fn.f === zero_tangent || fn.f === zero_component || fn.f === zero_tangent_batch)
            d = _emit_zero_tangent!(b, block, y)
            _mark_materialized!(b, d)
            _set_tangent!(b, e, Operand(ssa), Operand(d))
        end
        return nothing
    end

    if fn.f isa Core.IntrinsicFunction
        return _forward_intrinsic!(
            b, e, idx, fn, args, fargs, ds, typ, ct, block, primal!)
    elseif fn.f isa Core.Builtin
        return _forward_builtin!(b, e, idx, fn, args, fargs, ds, typ, ct, block, primal!)
    end

    # No derivative can leave through the result or through memory, constant memory included: writing an active value
    # into it must throw
    holds_numbers(T::TypeRef) = !isbitstype(T.type) && _activity(T.type) != ACT_CONST
    if ct.type === Nothing && _raw(df) === nothing &&
       !holds_numbers(_orig_type(b, fn_raw)) &&
       !any(a -> holds_numbers(_orig_type(b, a)), args)
        primal!()
        return nothing
    end

    return _forward_function!(b, e, idx, fn, fn_raw, args, fargs, df, ds, typ, mi, block)
end

function _forward_intrinsic!(
        b::FwdBuilder, e::FwdEnv, idx::Int, fn::FuncRef, args::Vector{Operand},
        fargs::Vector{Operand}, ds::Vector{Operand},
        typ::TypeRef, ct::TypeRef, block::Block, primal!)
    ssa = SSAValue(idx)
    rule = FuncRef(get(_INTRINSIC_RULES, fn.f, nothing))
    if fn.f === Core.Intrinsics.pointerset
        primal!()
        if _raw(ds[1]) === nothing
            _emit_unsupported!(b, block, "a write through a pointer to constant memory")
        elseif _is_batched(b)
            _set_tangent!(b, e, Operand(ssa),
                Operand(_emit_helper!(b, block, tangent_pointerset_batch!,
                    Operand[_width_val(b), ds[1], fargs[2], ds[2], fargs[3:end]...])))
        else
            v = _emit_helper!(b, block, to_component, Operand[fargs[2], ds[2]])
            _emit!(b, block, Expr(:call, fn.f, _raw(ds[1]), v, _raws(fargs[3:end])...),
                _emitted_type(b, ds[1]))
            _set_tangent!(b, e, Operand(ssa), ds[1])
        end
    elseif ct.type === Nothing || fn in _ZERO_INTRINSICS
        primal!()
    elseif rule.f !== nothing
        if _is_batched(b)
            _emit_rule!(b, e, idx, jvp_batch, Operand[_width_val(b), Operand(rule.f)],
                fargs, ds, typ, block)
        else
            _emit_rule!(b, e, idx, jvp, Operand[Operand(rule.f)], fargs, ds, typ, block)
        end
    elseif fn in _LINEAR_INTRINSICS
        primal!()
        if _is_batched(b)
            xs = _emit!(b, block, Expr(:call, Core.tuple, _raws(fargs)...),
                TypeRef(Tuple{_raw_types(_map_types(
                    (a) -> _emitted_type(b, a).type, fargs))...}))
            dxs = _emit!(b, block, Expr(:call, Core.tuple, _raws(ds)...),
                TypeRef(Tuple{_raw_types(_map_types(
                    (d) -> _emitted_type(b, d).type, ds))...}))
            _set_tangent!(b, e, Operand(ssa),
                Operand(_emit_helper!(b, block, tangent_linear_intrinsic_batch,
                    Operand[_width_val(b), Operand(fn.f), Operand(xs), Operand(dxs)])))
        else
            dargs = Operand[_raw(d) === nothing ? a : d for (a, d) in zip(fargs, ds)]
            _set_tangent!(b, e, Operand(ssa),
                Operand(_emit!(b, block, Expr(:call, fn.f, _raws(dargs)...), typ)))
        end
    else
        primal!()
        _emit_unsupported!(b, block, "the intrinsic `$(fn.f)`")
    end
    return nothing
end

# Whether a call without active arguments may return memory that it did not allocate, such as a global buffer. A new zero
# tangent would hide that this memory has none: what is written there would then be lost when it is read another way.
function _may_return_shared(
        b::FwdBuilder, fn::FuncRef, fn_raw::Operand, args::Vector{Operand})::Bool
    (fn.f isa Core.Builtin || _is_alloc_fn(fn)) && return false
    FT = fn.f === nothing ? _orig_type(b, fn_raw) : TypeRef(Core.Typeof(fn.f))
    # What a constant dictionary holds
    _among(fn.f,
        (_dict_get, _dict_getindex, _dict_get_call, _dict_get!,
            _dict_get!_call, _dict_pop!, _dict_iterate)) &&
        return true
    # The functions of IRDiff in the code of a reverse pass manage their memory themselves
    FT.type isa DataType && (FT.type.name::Core.TypeName).module === IRDiff && return false
    types = vcat(TypeList[FT.type], _map_types((a) -> _orig_type(b, a).type, args))
    all(T -> _is_library_type(T) && !_holds_memory(T), types.refs) && return false
    tt = TypeRef(Tuple{_raw_types(types)...})
    Base.isdispatchtuple(tt.type) || return false
    summary = _memory_summary(tt, b.config, b.world)
    return !isempty(summary.returned) || any(!isempty, values(summary.fields))
end

# An array stored in memory without tangent, and written afterwards: the tangent written is not seen from there
function _check_stored_memory!(
        b::FwdBuilder, block::Block, dest::Operand, value::Operand, dvalue::Operand)
    (_is_nothing(dest) && !_is_nothing(dvalue) && _is_memory_arg(_orig_type(b, value))) ||
        return nothing
    if b.loses_stored === nothing
        b.loses_stored = _loses_stored_memory(
            b.source, b.active, b.orig_arg_types, b.config, b.world, b.index)
    end
    b.loses_stored === true && _emit_unsupported!(b, block,
        "a function that stores an array in a global or in constant memory, when this array may receive derivatives \
        afterwards. Give this buffer to the function as an argument and pass it as `DI.Cache`, or")
    return nothing
end

function _forward_builtin!(
        b::FwdBuilder, e::FwdEnv, idx::Int, fn::FuncRef, args::Vector{Operand},
        fargs::Vector{Operand}, ds::Vector{Operand},
        typ::TypeRef, ct::TypeRef, block::Block, primal!)
    ssa = SSAValue(idx)
    set!(d) = _set_tangent!(b, e, Operand(ssa), Operand(d))
    if fn.f === Core.setfield!
        _check_stored_memory!(b, block, ds[1], args[3], ds[3])
        primal!()
        if _is_batched(b)
            set!(_emit_helper!(b, block, tangent_setfield_batch!,
                Operand[_width_val(b), ds[1], fargs[2], fargs[3], ds[3], fargs[4:end]...]))
        else
            set!(_emit_helper!(b, block, tangent_setfield!,
                Operand[ds[1], fargs[2], fargs[3], ds[3], fargs[4:end]...]))
        end
    elseif fn.f === Core.memoryrefset!
        _check_stored_memory!(b, block, ds[1], args[2], ds[2])
        primal!()
        if _is_batched(b)
            set!(_emit_helper!(b, block, tangent_memoryrefset_batch!,
                Operand[_width_val(b), ds[1], fargs[2], ds[2], fargs[3:end]...]))
        else
            set!(_emit_helper!(
                b, block, tangent_memoryrefset!,
                Operand[ds[1], fargs[2], ds[2], fargs[3:end]...]))
        end
    elseif fn.f === Core._apply_iterate
        conts = _emit!(b, block, Expr(:call, Core.tuple, _raws(fargs[3:end])...),
            TypeRef(Tuple{_raw_types(_map_types(
                (a) -> _emitted_type(b, a).type, fargs[3:end]))...}))
        dconts = _emit!(b, block, Expr(:call, Core.tuple, _raws(ds[3:end])...),
            TypeRef(Tuple{_raw_types(_map_types(
                (d) -> _emitted_type(b, d).type, ds[3:end]))...}))
        r = _emit!(b, block,
            Expr(
                :call, forward_apply, b.config, _raw(fargs[2]), _raw(ds[2]), conts, dconts), TypeRef(Any))
        _unpack_result!(b, e, idx, r, typ, ct, block)
    elseif ct.type === Nothing
        primal!()
    elseif fn.f === Core.getfield
        y = primal!()
        fld = Operand(_unwrap_quote(_raw(args[2])))
        obj = ds[1]
        obj_t = _emitted_type(b, obj)
        if _raw(fld) isa Symbol || _raw(fld) isa Int
            # A dynamic call can return a tuple with a known array field
            # alongside an abstract field. Preserve its type across reinference.
            narrow = _is_batched(b) && obj_t.type === Any &&
                     Base.isconcretetype(typ.type) && typ.type <: Array &&
                     _ir_key(obj) in b.materialized
            if narrow
                y = Operand(_emit!(
                    b, block, Expr(:call, Core.typeassert, _raw(y), typ.type), typ))
                e.vals[ssa] = y
            end
            d = _emit_static_getfield!(
                b, block, y, fargs, obj, obj_t, _orig_type(b, args[1]), fld, ct)
            if narrow
                d = _emit!(b, block, Expr(:call, Core.typeassert, d, ct.type), ct)
            end
            set!(d)
        else
            m = _emit_materialized!(b, block, e, args[1], _orig_type(b, args[1]), obj)
            if _is_batched(b)
                set!(_emit_helper!(b, block, tangent_getfield_batch,
                    Operand[_width_val(b), y, m, fargs[2:end]...]))
            else
                set!(_emit_helper!(b, block, tangent_getfield,
                    Operand[y, m, fargs[2:end]...]))
            end
        end
    elseif fn.f === Core.tuple
        primal!()
        set!(_emit!(b, block, Expr(:call, Core.tuple, _raws(ds)...),
            TypeRef(Tuple{_raw_types(_map_types(
                (d) -> _emitted_type(b, d).type, ds))...})))
    elseif fn.f === Core.memoryrefget
        y = primal!()
        if _is_batched(b)
            set!(_emit_helper!(
                b, block, tangent_memoryrefget_batch,
                Operand[_width_val(b), y, ds[1], fargs[2:end]...]))
        else
            set!(_emit_helper!(
                b, block, tangent_memoryrefget, Operand[y, ds[1], fargs[2:end]...]))
        end
    elseif fn.f === Core.memoryrefnew
        primal!()
        if _is_batched(b)
            set!(_emit_helper!(
                b, block, tangent_memoryrefnew_batch,
                Operand[_width_val(b), ds[1], fargs[2:end]...]))
        else
            set!(_emit!(
                b, block, Expr(:call, fn.f, _raw(ds[1]), _raws(fargs[2:end])...), typ))
        end
    elseif fn.f === Core.typeassert
        y = primal!()
        d = Operand(_is_batched(b) ?
                    _emit_helper!(
            b, block, to_tangent_batch, Operand[_width_val(b), y, ds[1]]) :
                    _emit_helper!(b, block, to_tangent, Operand[y, ds[1]]))
        # Narrow the materialized tangent as well as the primal.
        if _is_batched(b) && Base.isconcretetype(ct.type)
            d = Operand(_emit!(
                b, block, Expr(:call, Core.typeassert, _raw(d), ct.type), ct))
        end
        _mark_materialized!(b, _raw(d))
        set!(_raw(d))
    elseif fn.f === Core.ifelse
        r = _is_batched(b) ?
            _emit_helper!(b, block, jvp_ifelse_batch,
            Operand[_width_val(b), fargs[1], fargs[2], fargs[3], ds[2], ds[3]]) :
            _emit_helper!(
            b, block, jvp_ifelse, Operand[fargs[1], fargs[2], fargs[3], ds[2], ds[3]])
        _unpack_result!(b, e, idx, r, typ, ct, block)
    else
        primal!()
        _emit_unsupported!(b, block, "the builtin `$(fn.f)`")
    end
    return nothing
end

function _emit_static_getfield!(
        b::FwdBuilder, block::Block, y::Operand, fargs::Vector{Operand}, obj::Operand,
        obj_t::TypeRef, T::TypeRef, fld::Operand, ct::TypeRef)
    if !_is_batched(b) && Base.isconcretetype(obj_t.type) && obj_t.type === T.type &&
       Base.isconcretetype(ct.type)
        return _emit!(
            b, block, Expr(:call, Core.getfield, _raw(obj), _raws(fargs[2:end])...), ct)
    end
    named = _raw(fld) isa Symbol
    if obj_t.type isa DataType && obj_t.type <: StructTangent &&
       Base.isconcretetype(obj_t.type)
        i = named ? Base.fieldindex(T.type, _raw(fld)::Symbol) : _int(fld)
        D = TypeRef(fieldtype(obj_t.type, :fields))
        flds = _emit!(
            b, block, Expr(:call, Core.getfield, _raw(obj), QuoteNode(:fields)), D)
        return _emit!(
            b, block, Expr(:call, Core.getfield, flds, i), TypeRef(fieldtype(D.type, i)))
    end
    rest = obj_t.type isa DataType && obj_t.type <: Tuple ? Operand[] : fargs[3:end]
    if obj_t.type isa DataType && obj_t.type <: Tuple && Base.isconcretetype(obj_t.type) &&
       !named
        return _emit!(
            b, block, Expr(:call, Core.getfield, _raw(obj), _int(fld)),
            TypeRef(fieldtype(obj_t.type, _int(fld))))
    end
    if _is_batched(b)
        fld_val = Operand(_construct(Val, _raw(fld)))
        return _emit_helper!(
            b, block, tangent_getfield_batch,
            Operand[_width_val(b), y, obj, fld_val, rest...])
    end
    return _emit_helper!(
        b, block, tangent_getfield,
        Operand[y, obj, named ? Operand(QuoteNode(_raw(fld))) : fld, rest...])
end

# `rule(prefix..., (args...,), (tangents...,))`, returning `(y, dy)`
function _emit_rule!(
        b::FwdBuilder, e::FwdEnv, idx::Int, @nospecialize(rule), prefix::Vector{Operand},
        fargs::Vector{Operand}, ds::Vector{Operand}, typ::TypeRef, block::Block)
    xs = _emit!(b, block, Expr(:call, Core.tuple, _raws(fargs)...),
        TypeRef(Tuple{_raw_types(_map_types(
            (a) -> _emitted_type(b, a).type, fargs))...}))
    dxs = _emit!(b, block, Expr(:call, Core.tuple, _raws(ds)...),
        TypeRef(Tuple{_raw_types(_map_types(
            (d) -> _emitted_type(b, d).type, ds))...}))
    r = _emit_helper!(b, block, rule, Operand[prefix..., Operand(xs), Operand(dxs)])
    _unpack_result!(
        b, e, idx, r, typ, TypeRef(forward_tangent_type(typ.type, b.config.width)), block)
    return nothing
end

function _unpack_result!(
        b::FwdBuilder, e::FwdEnv, idx::Int, r::SSAValue, typ::TypeRef,
        ct::TypeRef, block::Block)
    ssa = SSAValue(idx)
    rt = TypeRef(b.ssa_types[r.id])
    y = _emit!(b, block, Expr(:call, Core.getfield, r, 1), typ)
    e.vals[ssa] = Operand(y)
    ct.type === Nothing && return nothing
    dt = TypeRef(_tuple_element_type(rt, 2))
    dt.type === Nothing && return nothing
    d = _emit!(b, block, Expr(:call, Core.getfield, r, 2), dt)
    if !Base.isconcretetype(dt.type)
        d = _emit!(b, block, _to_tangent_expr(b, Operand(y), Operand(d)), ct)
        _mark_materialized!(b, d)
    elseif dt.type === ct.type && Base.isconcretetype(ct.type)
        _mark_materialized!(b, d)
    end
    _set_tangent!(b, e, Operand(ssa), Operand(d))
    return nothing
end

function _is_unit_triangular_tangent(T::TypeRef)::Bool
    T.type isa DataType || return false
    T.type <: _UnitTriangular && return true
    return T.type <: TangentBatch && length(_params(T.type)) == 2 &&
           _params(T.type)[2] isa Type && _params(T.type)[2] <: _UnitTriangular
end

_method_instance(::Nothing) = nothing
_method_instance(mi::MethodInstance) = mi
_method_instance(ci::Core.CodeInstance)::MethodInstance = CC.get_ci_mi(ci)
function _forward_function!(
        b::FwdBuilder, e::FwdEnv, idx::Int, fn::FuncRef, fn_raw::Operand,
        args::Vector{Operand}, fargs::Vector{Operand}, df::Operand, ds::Vector{Operand},
        typ::TypeRef,
        mi::Union{Nothing,MethodInstance,Core.CodeInstance}, block::Block)
    precision = fn.f === _with_precision ? fargs[1] : Operand(nothing)
    if !_is_nothing(precision)
        fn_raw, df = args[2], ds[2]
        args, fargs, ds = args[3:end], fargs[3:end], ds[3:end]
        fn = _resolve_fn_obj(_raw(fn_raw))
    end
    fval = _val(e, fn_raw)
    FT = fn.f === nothing ? _orig_type(b, fn_raw) : TypeRef(Core.Typeof(fn.f))
    if fn.f === nothing
        if Base.issingletontype(FT.type)
            fn = FuncRef(FT.type.instance)
        elseif Base.isType(FT.type)
            fn = FuncRef(_params(FT.type)[1])
        end
    end
    argts = _map_types((a) -> _orig_type(b, a).type, args)
    rounding = _rounding_call(fn, argts)
    if rounding !== nothing
        fn, rest = rounding
        fval = fn_raw = Operand(fn.f)
        FT = TypeRef(typeof(fn.f))
        args, fargs, ds, argts = args[rest], fargs[rest], ds[rest], argts[rest]
    end
    # The first argument of a differentiated opaque call is the original
    # closure. Its type alone cannot identify its source. Use the actual
    # generated closure and preserve the trailing flag of _ForwardClosure.
    if FT.type isa DataType && FT.type <: _ForwardClosure && !isempty(argts) &&
       argts[1].type <: Core.OpaqueClosure
        FT = TypeRef(_params(FT.type)[1])
        if fn.f isa _ForwardClosure
            fn = FuncRef(getfield(fn.f::_ForwardClosure, :oc))
            fval = Operand(fn.f)
        else
            fval = Operand(_emit!(b, block, Expr(:call, Core.getfield, _raw(fval), 1), FT))
        end
        return _forward_opaque!(b, e, idx, fn, fval, FT, Operand[args..., Operand(true)],
            vcat(argts, TypeList[Bool]), Operand[fargs..., Operand(true)],
            Operand[ds..., Operand(nothing)], typ, block, precision)
    end

    if FT.type isa DataType && FT.type <: Core.OpaqueClosure
        return _forward_opaque!(
            b, e, idx, fn, fval, FT, args, argts, fargs, ds, typ, block, precision)
    end

    tt = TypeRef(Tuple{FT.type,_raw_types(argts)...})
    if fn.f !== Base.Broadcast.materialize && fn.f !== Base.Broadcast.materialize!
        ds = Operand[_raw(ds[i]) !== nothing && _is_lazy_tangent(_emitted_type(b, ds[i])) ?
                     _emit_materialized!(b, block, e, args[i], argts[i], ds[i]) : ds[i]
                     for i in eachindex(ds)]
    end

    rule = fn.f === nothing ? :recurse :
           resolve_forward_rule(fn, Tuple{_raw_types(argts)...}, b.config, b.world)
    # A rule of ChainRules for abstract types may hide a better one for the types met at run time
    rule === :chainrule && !Base.isdispatchtuple(tt.type) && (rule = :recurse)
    if !_is_nothing(precision)
        Base.isdispatchtuple(tt.type) ||
            _throw_unsupported_forward("`setprecision` of a function whose type is not inferred")
        rule = :recurse
    end
    if rule === :inactive
        e.vals[SSAValue(idx)] = Operand(_emit!(
            b, block, Expr(:call, _raw(fval), _raws(fargs)...), typ))
    elseif rule === :jvp
        unit = any(
            d -> _raw(d) !== nothing && _is_unit_triangular_tangent(_emitted_type(b, d)), ds)
        if _is_batched(b)
            _emit_rule!(
                b, e, idx, unit ? _entry_jvp_batch : jvp_batch,
                Operand[_width_val(b), fval], fargs, ds, typ, block)
        else
            _emit_rule!(
                b, e, idx, unit ? _entry_jvp : jvp, Operand[fval], fargs, ds, typ, block)
        end
    elseif rule === :enzyme
        active = Bool[!_is_nothing(df)]
        append!(active, Bool[!_is_nothing(d) for d in ds])
        rule = _enzyme_forward_dispatch(fn, TypeRef(Tuple{_raw_types(argts)...}),
            typ, active, b.config.width, b.world)
        if _is_batched(b)
            _emit_rule!(
                b, e, idx,
                rule === :enzyme_scalar ? _enzyme_forward_lanes : enzyme_forward_batch,
                Operand[_width_val(b), fval, df, Operand(typ.type)], fargs, ds, typ, block)
        else
            _emit_rule!(
                b, e, idx, enzyme_forward,
                Operand[fval, df, Operand(typ.type)], fargs, ds, typ, block)
        end
    elseif rule === :chainrule
        _warn_chainrule(b.config, fn, TypeRef(Tuple{_raw_types(argts)...}))
        if _is_batched(b)
            _emit_rule!(
                b, e, idx, chainrule_forward_batch,
                Operand[
                    _width_val(b), Operand(IRDiffForwardRuleConfig(b.config)), fval, df],
                fargs, ds, typ, block)
        else
            _emit_rule!(
                b, e, idx, chainrule_forward,
                Operand[Operand(IRDiffForwardRuleConfig(b.config)), fval, df],
                fargs, ds, typ, block)
        end
    elseif Base.isdispatchtuple(tt.type)
        m = _method_instance(mi)
        if m isa MethodInstance && m.def !== resolve_method_instance(tt.type, b.world).def
            _emit_unsupported!(b, block, "`invoke` of `$(m.def)`")
        end
        if any((T) -> T.type === BigFloat, argts) && m isa MethodInstance &&
           m.def.module === Base.MPFR &&
           _calls_foreign_code(m.def)
            _emit_unsupported!(b, block, "`$(m.def.name)` of a `BigFloat`")
        end
        _raw(df) === nothing || (df = _emit_materialized!(b, block, e, fn_raw, FT, df))
        ds = Operand[_raw(ds[i]) === nothing ? Operand(nothing) :
                     _emit_materialized!(b, block, e, args[i], argts[i], ds[i])
                     for i in eachindex(ds)]
        callee = _child_closure(
            b, tt.type, (_raw(df) !== nothing, (_raw(d) !== nothing for d in ds)...))
        r = _emit!(b, block,
            _child_call(
                _is_nothing(precision) ? nothing : _with_precision, _raw(precision),
                callee, _raw(fval), _raws(fargs)..., _raw(df), _raws(ds)...),
            TypeRef(_closure_result_type(
                TypeRef(typeof(callee)))))
        _unpack_result!(
            b, e, idx, r, typ, TypeRef(forward_tangent_type(typ.type, b.config.width)), block)
    elseif _is_nothing(precision) && _is_split_call(FT, argts, b.world)
        # Argument types are a small `Union` of concrete types: one plan for each signature, chosen with `isa`
        sigs = _split_signatures(FT, argts)
        active = Bool[_raw(df) !== nothing]
        for d in ds
            push!(active, _raw(d) !== nothing)
        end
        closures = Operand[]
        for sig in sigs
            push!(closures,
                Operand(_child_closure(b, sig.type,
                    (_raw(df) !== nothing, (_raw(d) !== nothing for d in ds)...))))
        end
        plans = Operand(_construct(_split_plans, sigs, active, closures))
        # The two tuples can contain more combinations of unions than Julia
        # splits. Select the dispatcher explicitly before it checks each signature.
        _emit_rule!(b, e, idx, invoke,
            Operand[Operand(forward_split), Operand(_SPLIT_ARGS),
                plans, _width_val(b), fval, df], fargs, ds, typ, block)
    else
        # Argument types are not concrete: resolve the rule at run time
        _emit_rule!(b, e, idx, forward_call,
            Operand[Operand(b.config), fval, df], fargs, ds, typ, block)
    end
    return nothing
end

# Is every type of the call concrete or a `Union` of concrete types, with at most 4 signatures as in the union splitting
# of Julia? Not for closures of Julia and `BigFloat`, nor if a signature has no method: `forward_call` only fails if it
# is met
function _is_split_call(FT::TypeRef, argts::TypeList, world::UInt)::Bool
    FT.type <: Core.OpaqueClosure && return false
    n = 1
    for U in TypeList((FT.type, _raw_types(argts)...))
        members = _union_members(U)
        for m in members
            (Base.isdispatchelem(m.type) && !(m.type <: Core.OpaqueClosure) &&
             m.type !== BigFloat) || return false
        end
        n *= length(members)
        n <= 4 || return false
    end
    for sig in _split_signatures(FT, argts)
        Base._which(sig.type; world, raise = false) === nothing && return false
    end
    return true
end
function _split_signatures(FT::TypeRef, argts::TypeList)::Vector{TypeRef}
    sigs = TypeRef[]
    for m in _union_members(FT)
        push!(sigs, TypeRef(Tuple{m.type}))
    end
    for U in argts
        next = TypeRef[]
        for s in sigs, m in _union_members(U)
            push!(next, TypeRef(Tuple{_params(s.type)...,m.type}))
        end
        sigs = next
    end
    return sigs
end

# Call of a closure generated by IRDiff (derivative of higher order)
function _forward_opaque!(
        b::FwdBuilder, e::FwdEnv, idx::Int, fn::FuncRef, fval::Operand,
        FT::TypeRef, args::Vector{Operand}, argts::TypeList, fargs::Vector{Operand},
        ds::Vector{Operand}, typ::TypeRef, block::Block,
        precision::Operand)
    ds = Operand[_raw(ds[i]) === nothing ? Operand(nothing) :
                 _emit_materialized!(b, block, e, args[i], TypeRef(argts[i]), ds[i])
                 for i in eachindex(ds)]
    mask = (false, (_raw(d) !== nothing for d in ds)...)
    if fn.f === nothing
        _is_nothing(precision) ||
            _throw_unsupported_forward("`setprecision` of a function only known when it runs")
        discard = typ.type <: Base.IEEEFloat && _count_uses(b.source, _ssa_key(idx)) == 0
        cfg = _with_discarded_result(b.config, discard)
        r = _emit_helper!(b, block, _call_opaque,
            Operand[Operand(cfg), Operand(Val(mask)), _width_val(b),
                fval, fargs..., Operand(nothing), ds...])
    else
        callee = get(
            b.in_progress, _Key(((fn.f::Core.OpaqueClosure).source, mask)), nothing)
        callee === nothing && (callee = _opaque_plan(
            fn.f, mask, b.config; world = b.world, in_progress = b.in_progress).closure)
        r = _emit!(b, block,
            _child_call(
                _is_nothing(precision) ? nothing : _with_precision, _raw(precision),
                callee, _raw(fval), _raws(fargs)..., nothing, _raws(ds)...),
            TypeRef(_closure_result_type(TypeRef(typeof(callee)))))
    end
    _unpack_result!(
        b, e, idx, r, typ, TypeRef(forward_tangent_type(typ.type, b.config.width)), block)
    return nothing
end

const _OPAQUE_PLAN_CACHE = Dict{_Key,_CachedPlan}()

function _opaque_plan(@nospecialize(oc::Core.OpaqueClosure),
        @nospecialize(mask::_Mask), config::IRDiffConfig;
        world::UInt = get_world_counter(), in_progress::_InProgress = _InProgress())
    key = _Key((oc.source, mask, config))
    cached = _cached_plan(_OPAQUE_PLAN_CACHE, key, world)
    cached === nothing || return cached::ForwardADPlan
    ps = _params(typeof(oc))
    A, R = TypeRef(ps[1]), TypeRef(ps[2])
    sci = closure_source(oc)
    # A gradient may only use the tape of the forward pass. Keep the calling
    # convention but let the compiler remove dead scalar reductions.
    if config.discard_result && R.type <: Base.IEEEFloat &&
       sci.entry.terminator isa ReturnNode
        sci = copy(sci)
        sci.entry.terminator = ReturnNode(R.type === Float64 ? 0.0 :
                                          R.type === Float32 ? 0.0f0 : Float16(0))
    end
    cis = Core.CodeInstance[]
    plan = @_collect_cis cis begin
        _compile_forward_plan(
            _Key((oc.source, mask)), TypeRef(Tuple{
                typeof(oc),_raw_types(_params_from(A.type, 1))...}), mask,
            sci, nothing, R, _with_discarded_result(config, false), world, in_progress)
    end
    _store_plan!(_OPAQUE_PLAN_CACHE, key, plan, world, cis)
    _propagate_cis!(cis)
    return plan
end

struct _OpaqueSlot{C}
    source::Method
    config::IRDiffConfig
    world::UInt
    closure::C
end

mutable struct _OpaqueFastCache{C}
    @atomic slot::Union{Nothing,_OpaqueSlot{C}}
    _OpaqueFastCache{C}() where {C} = new{C}(nothing)
end

const _OPAQUE_FAST_CACHES = Vector{Any}()

function _new_opaque_fast_cache(::Type{C}) where {C}
    c = _OpaqueFastCache{C}()
    lock(_PLAN_CACHE_LOCK) do
        push!(_OPAQUE_FAST_CACHES, c)
    end
    return c
end

@noinline function _call_opaque_slow(
        cache::_OpaqueFastCache{C}, config::IRDiffConfig, ::Val{Mask},
        oc::Core.OpaqueClosure, args::Vararg{Any,N}) where {C,Mask,N}
    w = Base.get_world_counter()
    plan = _opaque_plan(oc, Mask, config; world = w)
    cl = plan.closure::C
    @atomic cache.slot = _OpaqueSlot{C}(oc.source::Method, config, w, cl)
    return cl(oc, args...)
end

# The plan is looked up at run time, but the type of its closure follows from the type of `oc`.
# A lock-free atomic 1-slot cache per `(Mask, W, A, R)` avoids locking and allocating `_Key` on hot paths.
@generated function _call_opaque(
        config::IRDiffConfig, ::Val{Mask}, ::Val{W}, oc::Core.OpaqueClosure{A,R},
        args::Vararg{Any,N}) where {Mask,W,A,R,N}
    C = _forward_closure_type(vcat(TypeList[oc], _params_from(A, 1)), Mask, R, W)
    cache = _new_opaque_fast_cache(C)
    return quote
        Base.@_inline_meta
        s = @atomic $(cache).slot
        w = Base.get_world_counter()
        if s !== nothing && s.source === oc.source && s.config === config && s.world == w
            return s.closure(oc, args...)
        end
        return _call_opaque_slow($cache, config, Val(Mask), oc, args...)
    end
end
@inline function _call_opaque(
        config::IRDiffConfig, mask::Val, oc::Core.OpaqueClosure,
        args::Vararg{Any,N}) where {N}
    return _call_opaque(config, mask, Val(config.width), oc, args...)
end

function _child_closure(b::FwdBuilder, @nospecialize(tt), @nospecialize(mask::_Mask))
    rec = get(b.in_progress, _Key((tt, mask)), nothing)
    if rec !== nothing
        rec.used = true
        return rec
    end
    return get_or_compile_forward_plan(
        tt, mask, b.config; world = b.world, in_progress = b.in_progress).closure
end

#=============================================================================
 Run-time rule resolution (dynamic dispatch)
=============================================================================#

@inline _entry_jvp(f::F, xs::Tuple, dxs::Tuple) where {F} = jvp(
    f, xs, _entry_tangents(f, dxs))

if !@isdefined(_entry_jvp_batch)
    @inline _entry_tangent_batch(d) = _entry_tangent(d)
    @inline _entry_tangent_batch(d::TangentBatch{B,<:_UnitTriangular}) where {B} = TangentBatch(
        map(_natural, d.vals))
    @inline _entry_tangents_batch(f, dxs::Tuple) = map(_entry_tangent_batch, dxs)
    @inline _entry_tangents_batch(
    ::Union{typeof(copyto!),typeof(LinearAlgebra.lmul!),typeof(LinearAlgebra.rmul!),
    typeof(LinearAlgebra.ldiv!),typeof(LinearAlgebra.rdiv!)},
    dxs::Tuple) = dxs
    @inline _entry_jvp_batch(w::Val{B}, f::F, xs::Tuple, dxs::Tuple) where {B,F} = jvp_batch(
        w, f, xs, _entry_tangents_batch(f, dxs))
end

const _FWD_RULE_CACHE = Dict{Tuple{Type,IRDiffConfig},Tuple{Symbol,UInt}}()

@inline _to_tangent_or_nothing_batch(::Val{B}, x, ::Nothing) where {B} = nothing
@inline _to_tangent_or_nothing_batch(w::Val{B}, x, dx) where {B} = to_tangent_batch(
    w, x, dx)

function _forward_call_jvp(config::IRDiffConfig, f, xs::Tuple, d::Tuple)
    config.width == 1 ? jvp(f, xs, _entry_tangents(f, d)) :
    _entry_jvp_batch(Val(config.width), f, xs, d)
end
function _forward_call_enzyme(
        config::IRDiffConfig, f, dfm, R, xs::Tuple, d::Tuple, world::UInt)
    rule = _select_enzyme_forward(f, Tuple{map(Core.Typeof, xs)...},
        R, (dfm !== nothing, map(!isnothing, d)...), config.width, world)
    rule === :enzyme_scalar &&
        return _enzyme_forward_lanes(Val(config.width), f, dfm, R, xs, d)
    config.width == 1 ? enzyme_forward(f, dfm, R, xs, d) :
    enzyme_forward_batch(Val(config.width), f, dfm, R, xs, d)
end
function _forward_call_chainrule(config::IRDiffConfig, f, dfm, xs::Tuple, d::Tuple)
    rcfg = IRDiffForwardRuleConfig(config)
    config.width == 1 ? chainrule_forward(rcfg, f, dfm, xs, d) :
    chainrule_forward_batch(Val(config.width), rcfg, f, dfm, xs, d)
end

# The plans of a call whose argument types are a small `Union`: its concrete signatures (`Val`s), which of the function and
# the arguments are active (`Val`s), and one closure for each signature. `forward_split` chooses one with `isa` in
# code that the compiler sees, as `@unionsplit` of WrappedUnions does for a wrapped type
struct _SplitPlans{S<:Tuple,M<:Tuple,C<:Tuple}
    sigs::S
    mask::M
    closures::C
end

const _SPLIT_ARGS = Tuple{_SplitPlans,Val,Any,Any,Tuple,Tuple}

function _split_plans(
        sigs::Vector{TypeRef}, active::Vector{Bool}, closures::Vector{Operand})
    return _SplitPlans(Tuple(Val(s.type) for s in sigs), Tuple(Val(a) for a in active),
        Tuple(_raw(c) for c in closures))
end

@noinline _throw_split() = throw(ArgumentError(
    "IRDiff: the run-time types of a call are none of those it was compiled for"))

@inline _split_tangent(::Val{false}, w, x, d) = nothing
@inline _split_tangent(::Val{true}, ::Val{1}, x, d) = to_tangent(x, d)
@inline _split_tangent(::Val{true}, w::Val, x, d) = to_tangent_batch(w, x, d)

# Tuple construction widens type objects. T isa Type{T} holds even when
# (T,) isa Tuple{Type{T}} does not, so check and narrow each argument.
@inline _split_matches(t, ::Val{S}) where {S} = all(map(isa, t, fieldtypes(S)))
@inline function _split_call(c, ::Val{S}, mask, w, t, dt) where {S}
    u = map(Core.typeassert, t, fieldtypes(S))
    return c(u..., map((m, x, dx) -> _split_tangent(m, w, x, dx), mask, u, dt)...)
end
# Without recursion, which the types of the closures would make too deep for inference (at most 4 signatures)
@inline function forward_split(p::_SplitPlans, w::Val, f, df, xs::Tuple, dxs::Tuple)
    t, dt = (f, xs...), (df, dxs...)
    s, c = p.sigs, p.closures
    n = length(s)
    _split_matches(t, s[1]) && return _split_call(c[1], s[1], p.mask, w, t, dt)
    n >= 2 && _split_matches(t, s[2]) && return _split_call(c[2], s[2], p.mask, w, t, dt)
    n >= 3 && _split_matches(t, s[3]) && return _split_call(c[3], s[3], p.mask, w, t, dt)
    n >= 4 && _split_matches(t, s[4]) && return _split_call(c[4], s[4], p.mask, w, t, dt)
    return _throw_split()
end

"""
    forward_call(config, f, df, xs::Tuple, dxs::Tuple) -> (y, dy)

Differentiate `f(xs...)` with the rule or plan selected from the run-time types. Used when the argument types
are not known at compile time.
"""
function forward_call(config::IRDiffConfig, f, df, xs::Tuple, dxs::Tuple)
    B = config.width
    d = B == 1 ? map(to_tangent_or_nothing, xs, dxs) :
        map((x, dx) -> _to_tangent_or_nothing_batch(Val(B), x, dx), xs, dxs)
    if f isa Core.OpaqueClosure
        return _call_opaque(
            config, Val((false, map(!isnothing, d)...)), Val(B), f, xs..., nothing, d...)
    end
    dfm = B == 1 ? to_tangent_or_nothing(f, df) :
          _to_tangent_or_nothing_batch(Val(B), f, df)
    if dfm === nothing && all(isnothing, d)
        y = f(xs...)
        return (y, B == 1 ? zero_tangent(y) : zero_tangent_batch(Val(B), y))
    end
    tt = Tuple{Core.Typeof(f),map(Core.Typeof, xs)...}
    world = get_world_counter()
    rule = lock(_PLAN_CACHE_LOCK) do
        rule_world = _latest_rule_world_locked(world)
        entry = get(_FWD_RULE_CACHE, (tt, config), nothing)
        if entry !== nothing && entry[2] >= rule_world
            return entry[1]
        end
        r = resolve_forward_rule(FuncRef(f), Tuple{map(Core.Typeof, xs)...}, config)
        _FWD_RULE_CACHE[(tt, config)] = (r, world)
        return r
    end
    if rule === :inactive
        return (f(xs...), nothing)
    elseif rule === :jvp
        return Base.invokelatest(_forward_call_jvp, config, f, xs, d)
    elseif rule === :enzyme || rule === :enzyme_scalar
        R = infer_return_type(FuncRef(f), Tuple{map(Core.Typeof, xs)...}, world)
        return Base.invokelatest(_forward_call_enzyme, config, f, dfm, R, xs, d, world)
    elseif rule === :chainrule
        return Base.invokelatest(_forward_call_chainrule, config, f, dfm, xs, d)
    end
    plan = get_or_compile_forward_plan(
        tt, (dfm !== nothing, map(!isnothing, d)...), config; world = world)
    return plan.closure(f, xs..., dfm, d...)
end

@inline to_tangent_or_nothing(x, ::Nothing) = nothing
@inline to_tangent_or_nothing(x, dx) = to_tangent(x, dx)

_component_tangents(t::Tuple, ::Nothing) = map(Returns(nothing), t)
_component_tangents(t::Tuple, dc) = map(_component_tangent, t, Tuple(dc))
function _component_tangents_batch(::Val{B}, t::Tuple, ::Nothing) where {B}
    map(Returns(nothing), t)
end
function _component_tangents_batch(w::Val{B}, t::Tuple, dc::TangentBatch{B}) where {B}
    lanes = map(Tuple, dc.vals)
    return ntuple(length(t)) do j
        _is_fwd_inactive(typeof(t[j])) ? nothing :
        TangentBatch(ntuple(b -> lanes[b][j], w))
    end
end

# A second forward pass must differentiate the selected computation, never cache
# lookup (locks, world ages, atomic slots). Specializing this call on the runtime
# types lets the ordinary transform select the inner rule, including custom JVPs.
_nested_apply(f, xs...) = f(xs...)

function _nested_forward(w::Val{B}, ::typeof(forward_call), args, ds) where {B}
    config, f, df, xs, dxs = args
    tt = Tuple{typeof(_nested_apply),Core.Typeof(f),map(Core.Typeof, xs)...}
    mask = (false, df !== nothing, map(!isnothing, dxs)...)
    plan = get_or_compile_forward_plan(tt, mask, config)
    d = B == 1 ? _component_tangents(xs, ds[4]) : _component_tangents_batch(w, xs, ds[4])
    dd = B == 1 ? _component_tangents(dxs, ds[5]) : _component_tangents_batch(w, dxs, ds[5])
    return _pushforward_plan(
        w, config, plan, (_nested_apply, f, xs..., nothing, df, dxs...),
        (nothing, ds[2], d..., nothing, ds[3], dd...))
end

function _nested_forward(w::Val, ::typeof(_call_opaque), args, ds)
    config, mask, _, oc = args
    plan = _opaque_plan(oc, _opaque_mask(mask), config)
    return _pushforward_plan(w, config, plan, args[4:end], ds[4:end])
end
_opaque_mask(::Val{M}) where {M} = M

function _pushforward_plan(::Val{B}, config, plan, xs, ds) where {B}
    # The inner plan has already handled discarded results. The outer width
    # is independent of the inner one. Include _ForwardClosure's trailing flag.
    outer = _with_discarded_result(_with_width(config, B), false)
    return forward_call(
        outer, _opaque_closure(plan), nothing, (xs..., true), (ds..., nothing))
end

for f in (forward_call, _call_opaque)
    @eval jvp(::typeof($f), args::Tuple, ds::Tuple) = _nested_forward(Val(1), $f, args, ds)
    @eval jvp_batch(w::Val, ::typeof($f), args::Tuple, ds::Tuple) = _nested_forward(
        w, $f, args, ds)
end

# `f(conts[1]..., conts[2]..., ...)`
function forward_apply(config::IRDiffConfig, f, df, conts::Tuple, dconts::Tuple)
    xs, dxs = (), ()
    B = config.width
    for (c, dc) in zip(conts, dconts)
        t = Tuple(c)
        xs = (xs..., t...)
        if dc === nothing
            dxs = (dxs..., map(Returns(nothing), t)...)
        elseif B == 1
            dxs = (dxs..., _component_tangents(t, to_tangent(c, dc))...)
        else
            dxs = (dxs...,
                _component_tangents_batch(Val(B), t, to_tangent_batch(Val(B), c, dc))...)
        end
    end
    return forward_call(config, f, df, xs, dxs)
end

#=============================================================================
 Plan compilation
=============================================================================#

# Functions with a rule have no IR worth differentiating: wrap the single call
function _single_call_sci(f::FuncRef, tt::TypeRef, R::TypeRef)
    types = _params_from(tt.type, 1)
    n = length(types)
    entry = Block()
    push!(entry, 1, Expr(:call, f.f, Any[Argument(i) for i in 2:n]...), R.type)
    entry.terminator = ReturnNode(SSAValue(1))
    return StructuredIRCode(Any[_raw_types(types)...], Any[], entry, 1)
end

function _is_fwd_rewritable_dict(
        f::FuncRef, types::TypeList, R::TypeRef)::Bool
    _is_dict_type(f) && return _is_inactive_key_dict(R)
    _is_iddict_iteration(f, types) && return true
    f in _DICT_CALLS || return false
    any(_is_dict, types) || return false
    return all(T -> !_is_dict(T) || _is_inactive_key_dict(T), types) &&
           (!_is_dict(R) || _is_inactive_key_dict(R))
end

function _rewrite_forward_calls!(
        sci::StructuredIRCode, arg_types::TypeList, verify::Bool = true)
    _rewrite_splats!(sci, arg_types)
    verify && _verify_structured_ir(sci)
    ssa_types = TypeMap()
    _collect_ssa_types!(ssa_types, sci.entry)
    _rewrite_forward_block!(sci.entry, arg_types, ssa_types)
    verify && _verify_structured_ir(sci)
    return sci
end

function _rewrite_forward_block!(
        block::Block, arg_types::TypeList, ssa_types::TypeMap)
    for inst in collect(instructions(block))
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            _walk_child_blocks(b -> _rewrite_forward_block!(b, arg_types, ssa_types), stmt)
            continue
        end
        call = _extract_call(stmt)
        f, callee, args = call.fn, call.callee, call.args
        _raw(callee) === nothing && continue
        if f.f === nothing
            T = _orig_type(callee, arg_types, ssa_types)
            if Base.issingletontype(T.type)
                f = FuncRef(T.type.instance)
            elseif Base.isType(T.type)
                f = FuncRef(_params(T.type)[1])
            end
        end
        f.f === nothing && continue
        types = _map_types(
            (a) -> widen_type(_orig_type(a, arg_types, ssa_types).type), args)
        R = _result_type(inst)
        new = if f.f === _mapslices_body
            _rewrite_mapslices(block, inst, ssa_types, args, types)
        elseif _is_fwd_rewritable_dict(f, types, R)
            _rewritten_dict_call(f, args, types, R)
        elseif (c = _rewritten_qr_call(f, args, types)) !== nothing
            c
        elseif _is_sort_call(f, types) && types[2].type === typeof(sort)
            Expr(:call, _sort_loop, _raws(args)...)
        elseif _is_precision_call(f, types)
            Expr(:call, _with_precision, _raw(args[end]), _raw(args[1]))
        elseif f.f === Base.sum && length(args) == 2 &&
               _is_sum_over_arrays(types[1], types[2])
            Expr(:call, _sum_loop, _raws(args)...)
        elseif f.f === Base.Broadcast.materialize && length(args) == 1 &&
               _is_array_broadcast(types[1]) &&
               _has_struct_elements(types[1], TypeRef(Number))
            # Differentiate the element constructor once for the whole batch.
            Expr(:call, _broadcast_loop, _raw(args[1]))
        elseif f.f === Base.map && length(args) in (2, 3) &&
               ((_is_active_function(types[1]) &&
                 all(_is_plain_array, @view types[2:end])) ||
                (length(args) == 2 && types[2].type <: Array &&
                 _is_struct_array(types[2], TypeRef(Number))) ||
                (length(args) == 2 && types[2].type <: StridedArray &&
                 _is_mapped_sum(types[1], types[2])))
            # A loop calls the plan directly. The generic map rule looks it up per lane.
            Expr(:call, _map_loop, _raws(args)...)
        elseif f.f === Base.mapreduce && length(args) == 3 &&
               _is_mapreduce_redirectable(types[3])
            # The same sequential
            # loops as the reverse pass (see src/call_rewrites.jl, note above
            # `_irc_mapreduce`), so both modes share the summation order.
            Expr(:call, _irc_mapreduce, _raws(args)...)
        elseif f.f === Core.kwcall && length(args) == 5 &&
               types[1].type <: NamedTuple{(:init,)} &&
               types[2].type === typeof(Base.mapreduce) &&
               _is_mapreduce_redirectable(types[5])
            # `mapreduce(f, op, itr; init=v)` : same redirect, Base init semantics.
            Expr(:call, _irc_mapreduce_init,
                _raw(args[1]), _raw(args[3]), _raw(args[4]), _raw(args[5]))
        else
            nothing
        end
        new === nothing || _replace_statement!(block, inst.ssa_idx, new)
    end
    return nothing
end

function _capture_forward(tt::TypeRef, config::IRDiffConfig, world::UInt)
    F = TypeRef(_params(tt.type)[1])
    f = F.type isa DataType && isdefined(F.type, :instance) ? FuncRef(F.type.instance) :
        (F.type isa DataType && F.type <: Type && !(_params(F.type)[1] isa TypeVar) ?
         FuncRef(_params(F.type)[1]) :
         FuncRef(nothing))
    argt = TypeRef(Tuple{_raw_types(_params_from(tt.type, 2))...})
    if f.f isa Core.Builtin ||
       (f.f !== nothing && resolve_forward_rule(f, argt.type, config, world) !== :recurse)
        if !(f.f isa Core.Builtin)
            mi_rule = try
                resolve_method_instance(tt.type, world)
            catch
                nothing
            end
            mi_rule !== nothing &&
                _track_code_instance!(mi_rule, IRDiffInterpreter(config; world = world))
        end
        R = TypeRef(infer_return_type(f, argt.type, world))
        return _single_call_sci(f, tt, R), nothing, R
    end
    if F.type isa Type && F.type <: _ForwardClosure
        sci, R = _forward_closure_source(tt.type, config, world)
        return sci, nothing, R
    end
    mi, sci, R = capture_structured_ir_by_type(tt.type, config; world = world)
    _rewrite_forward_calls!(sci, _map_types(widen_type, sci.argtypes), config.verify_ir)
    _hoist_invariants!(sci, config.verify_ir, false)
    return sci, mi, R
end

"""
    compile_forward_plan(tt, mask, config; world) -> ForwardADPlan

Capture the structured IR of the call signature `tt = Tuple{typeof(f), argtypes...}`, differentiate it with
respect to the arguments selected by `mask` and compile the result.
"""
function compile_forward_plan(
        @nospecialize(tt::Type{<:Tuple}), @nospecialize(mask::_Mask), config::IRDiffConfig;
        world::UInt = get_world_counter(), in_progress::_InProgress = _InProgress(), emissions::_EmissionCounts = nothing)
    n = length(_params(tt))
    length(mask) == n ||
        throw(ArgumentError("expected $n activity flags for $tt, got $(length(mask))"))
    sci, mi, R = _capture_forward(TypeRef(tt), config, world)
    return _compile_forward_plan(
        _Key((tt, mask)), TypeRef(tt), mask, sci, mi, R, config, world, in_progress, emissions)
end

# `Tuple{Type{T}, ...}` never matches a runtime tuple `(T, ...)` because `typeof(T)` is `DataType`/`UnionAll`/etc.
function _widen_tuple_type(T::TypeRef)
    Base.isType(T.type) &&
        return (_params(T.type)[1] isa TypeVar ? Type : typeof(_params(T.type)[1]))
    T.type isa Union && return Union{
        _widen_tuple_type(TypeRef(T.type.a)),_widen_tuple_type(TypeRef(T.type.b))}
    if T.type isa DataType && T.type <: Tuple
        return Tuple{_raw_types(_map_types(_widen_tuple_type, _params_from(T.type, 1)))...}
    end
    return T.type
end

# `key` identifies the plan among those being compiled
function _compile_forward_plan(
        key::_Key, tt::TypeRef, @nospecialize(mask::_Mask), sci::StructuredIRCode,
        mi::Union{Nothing,MethodInstance}, R::TypeRef, config::IRDiffConfig, world::UInt,
        in_progress::_InProgress, emissions::_EmissionCounts = nothing,
        index::_AnalysisIndex = _analysis_index(sci))
    _check_index(index, sci)
    types = _params_from(tt.type, 1)
    n = length(types)
    R.type === Union{} && (R = TypeRef(Any))
    R = TypeRef(_widen_tuple_type(R))
    D = TypeRef(forward_tangent_type(R.type, config.width))
    flags = _flags(mask)
    tangent_types = _map_types(
        i -> flags[i] ? forward_tangent_type(types[i].type, config.width) : Nothing, 1:n)
    closure_types = vcat(TypeList[Tuple{}], types, tangent_types, TypeList[Bool])
    C = TypeRef(_forward_closure_type(types, mask, R.type, config.width))
    rec = _construct(_RecursiveClosure{C.type})::_RecursiveClosure
    _put!(in_progress, key, rec)

    m = mi isa MethodInstance ? mi.def : nothing
    isva = m isa Method && m.isva
    n_fixed = m isa Method && m.isva ? Int(m.nargs) - 1 : n
    active_args = Bool[i <= n_fixed ? flags[i] : any(@view flags[i:end])
                       for i in 1:length(sci.argtypes)]
    sci_types = _map_types(widen_type, sci.argtypes)
    lost = _lost_derivatives(sci, active_args, (), index.dead, sci_types, index.types)
    b = FwdBuilder(emissions, sci.entry, 0, 0, TypeMap(), closure_types, index,
        sci_types, _read_only_allocations(index), lost,
        _maybe_undef_values(index), Set{IRKey}(), R, config, world, in_progress,
        BitSet(i for i in eachindex(active_args) if active_args[i]), nothing)
    entry = Block()
    e = FwdEnv()
    for i in 1:n_fixed
        e.vals[Argument(i)] = Operand(Argument(i + 1))
        d = Argument(i + 1 + n)
        if _emitted_type(b, Operand(d)).type !== Nothing
            _mark_materialized!(b, d)
            _set_tangent!(b, e, Operand(Argument(i)), Operand(d))
        end
    end
    if isva
        rest = (n_fixed + 1):n
        va = Argument(n_fixed + 1)
        e.vals[va] = Operand(_emit!(b, entry,
            Expr(:call, Core.tuple, Any[Argument(i + 1) for i in rest]...), TypeRef(Tuple{_raw_types(types[rest])...})))
        if any(i -> tangent_types[i].type !== Nothing, rest)
            _set_tangent!(b,
                e,
                Operand(va),
                Operand(_emit!(b, entry,
                    Expr(:call, Core.tuple, Any[Argument(i + 1 + n) for i in rest]...),
                    TypeRef(Tuple{_raw_types(tangent_types[rest])...}))))
        end
    end
    _forward_block!(b, e, sci.entry, entry, nothing)
    delete!(in_progress, key)

    sci_fwd = StructuredIRCode(Any[_raw_types(b.arg_types)...], Any[], entry, b.next_ssa)
    _prune_ad!(sci_fwd)
    # Forcing a wider return type than Julia infers can leave the opaque
    # closure interpreted. Recursive calls and opaque caches need the exact
    # signature promised before emission. Otherwise, inference may narrow the
    # return, including unions, while keeping each primal/tangent pair together.
    narrow = mi !== nothing && !rec.used && !Base.isconcretetype(R.type)
    mc = make_misty_closure(
        lower_to_ir(sci_fwd, config.verify_ir); verify = config.verify_ir,
        narrow_return = narrow, world = world, rettype = Tuple{
            R.type,D.type})
    register_closure_source!(mc.oc, sci_fwd)
    _check_strict(mc, "forward plan", tt)
    closure = _construct(_ForwardClosure, mc.oc)::_ForwardClosure
    rec.used && Core.setfield!(rec, :closure, closure)
    tangent_mc = _derivative_closure(sci_fwd, FuncRef(mc), R, true, config, world)
    tangent_closure = FuncRef(_construct(
        typeof(closure), _closure(tangent_mc.f::MistyClosure)))
    return _construct(
        ForwardADPlan, tt, world, mask, config, closure, tangent_closure.f, mc, R)::ForwardADPlan
end

function _fwd_cache_key(tt::TypeRef, world::UInt)
    F = TypeRef(_params(tt.type)[1])
    if F.type isa Type && F.type <: _ForwardClosure
        return tt.type
    end
    f = F.type isa DataType && isdefined(F.type, :instance) ? FuncRef(F.type.instance) :
        FuncRef(nothing)
    f.f isa Core.Builtin && return tt.type
    try
        return resolve_method_instance(tt.type, world)
    catch
        return tt.type
    end
end

"""
    get_or_compile_forward_plan(tt, mask, config; world) -> ForwardADPlan

Cached [`compile_forward_plan`](@ref).
"""
function get_or_compile_forward_plan(
        @nospecialize(tt::Type{<:Tuple}), @nospecialize(mask::_Mask), config::IRDiffConfig;
        world::UInt = get_world_counter(), in_progress::_InProgress = _InProgress())
    key = _Key((_fwd_cache_key(TypeRef(tt), world), mask, config))
    cached = _cached_plan(_FWD_PLAN_CACHE, key, world)
    cached === nothing || return cached::ForwardADPlan
    cis = Core.CodeInstance[]
    plan = @_collect_cis cis compile_forward_plan(
        tt, mask, config; world = world, in_progress = in_progress)
    _store_plan!(_FWD_PLAN_CACHE, key, plan, world, cis)
    _propagate_cis!(cis)
    return plan
end

#=============================================================================
 Forward mode inside code differentiated by IRDiff

 The plan of a derivative is looked up at run time, but its arguments follow from types: the inference of the
 outer differentiation finds the plan, and then differentiates its closure like any other function.
=============================================================================#

# They return new memory filled with zeros
@inline function jvp(::typeof(_arbitrary_value), xs::Tuple{Type}, dxs::Tuple)
    y = _arbitrary_value(xs[1])
    return (
        y, forward_tangent_type(typeof(y)) === Nothing ? nothing : _arbitrary_value(xs[1]))
end
# Entries of arrays that become undefined
for f in _UNSETINDEX_FUNCTIONS
    @eval @inline function jvp(::typeof($f), xs::Tuple, dxs::Tuple)
        y = _unsetindex!(xs...)
        dxs[1] === nothing || _unsetindex!(dxs[1], xs[2:end]...)
        return (y, dxs[1])
    end
end
# Constant memory recorded by a reverse pass, then written back: the tangent of this memory is recorded and written
# back with it, without reading the `IdDict` that holds the objects through forward mode
@inline _save_tangent(x, dx) = _save_content(to_component(x, dx))
@inline function jvp(::typeof(_save_memory), xs::Tuple, dxs::Tuple)
    return (_save_memory(xs...), map(_save_tangent, xs, dxs))
end
@inline function jvp(::typeof(_restore_memory!), xs::Tuple{Tuple}, dxs::Tuple)
    _restore_memory!(xs[1])
    dxs[1] === nothing || _restore_tangents!(dxs[1])
    return (nothing, nothing)
end
function _restore_tangents!(saved::Tuple)
    foreach(s -> s === nothing || _restore_memory!(s), saved)
    return nothing
end
@inline jvp(::typeof(make_shadow), xs::Tuple{Any}, dxs::Tuple) = (
y = make_shadow(xs[1]); (y, zero_tangent(y)))
for f in (zero_tangent, zero_component, _zero_shared, _is_fwd_inactive, zero_tangent_batch,
    _check_const_write, _is_zero_tangent)
    push!(_INACTIVE_CALLS, FuncRef(f))
    @eval EnzymeRules.inactive(::typeof($f), args...) = nothing
end

@noinline _forward_plan(@nospecialize(tt), @nospecialize(mask::Tuple), config::IRDiffConfig) = get_or_compile_forward_plan(
    tt, mask, config)

# Julia 1.14 also passes the world of the inference
@static if hasmethod(CC.update_valid_age!, Tuple{CC.AbsIntState,UInt,CC.WorldRange})
    function _update_valid_age!(sv::CC.AbsIntState, world::UInt)
        CC.update_valid_age!(
            sv, world, CC.WorldRange(world, world))
    end
else
    function _update_valid_age!(sv::CC.AbsIntState, world::UInt)
        CC.update_valid_age!(
            sv, CC.WorldRange(world, world))
    end
end
# What IRDiff infers itself, `nothing` for the other calls
function _known_call(interp::IRDiffInterpreter, @nospecialize(f), arginfo::CC.ArgInfo,
        sv::CC.AbsIntState)
    if f === _forward_plan && length(arginfo.argtypes) == 4
        tt, mask, config = _constant_value(arginfo.argtypes[2]),
        _constant_value(arginfo.argtypes[3]), _constant_value(arginfo.argtypes[4])
        if tt !== nothing && mask !== nothing && config !== nothing
            plan = get_or_compile_forward_plan(
                something(tt)::Type{<:Tuple}, something(mask)::_Mask,
                something(config)::IRDiffConfig; world = interp.world)
            # The plan is only valid in this world
            _update_valid_age!(sv, interp.world)
            return CC.Future(CC.CallMeta(
                CC.Const(plan), Union{}, CC.EFFECTS_TOTAL, CC.MethodResultPure()))
        end
    end
    # Reverse mode over reverse mode is refused (`_check_nested_reverse`): do not infer the whole compiler first
    if !interp.config.forward && _is_reverse_preparation(f, arginfo.argtypes)
        return CC.Future(CC.CallMeta(Any, Any, CC.Effects(), CC.NoCallInfo()))
    end
    return nothing
end
# Julia 1.14 passes the types of the variables, `vtypes`, before `sv`
@static if hasmethod(CC.abstract_call_known,
    Tuple{CC.AbstractInterpreter,Any,CC.ArgInfo,CC.StmtInfo,Nothing,CC.AbsIntState,Int})
    function CC.abstract_call_known(
            interp::IRDiffInterpreter, @nospecialize(f), arginfo::CC.ArgInfo,
            si::CC.StmtInfo, vtypes::Union{CC.VarTable,Nothing}, sv::CC.AbsIntState,
            max_methods::Int = CC.get_max_methods(interp, f, sv))
        known = _known_call(interp, f, arginfo, sv)
        known === nothing || return known
        return @invoke CC.abstract_call_known(
            interp::CC.AbstractInterpreter, f::Any, arginfo::CC.ArgInfo,
            si::CC.StmtInfo, vtypes::Union{CC.VarTable,Nothing}, sv::CC.AbsIntState,
            max_methods::Int)
    end
else
    function CC.abstract_call_known(
            interp::IRDiffInterpreter, @nospecialize(f), arginfo::CC.ArgInfo,
            si::CC.StmtInfo, sv::CC.AbsIntState, max_methods::Int = CC.get_max_methods(
                interp, f, sv))
        known = _known_call(interp, f, arginfo, sv)
        known === nothing || return known
        return @invoke CC.abstract_call_known(
            interp::CC.AbstractInterpreter, f::Any, arginfo::CC.ArgInfo,
            si::CC.StmtInfo, sv::CC.AbsIntState, max_methods::Int)
    end
end

function _is_reverse_preparation(@nospecialize(f), argtypes::Vector{Any})::Bool
    if f === Core.kwcall && length(argtypes) >= 3
        g = _constant_value(argtypes[3])
        g === nothing && return false
        f = something(g)
    end
    return f === prepare_ad || f === get_or_compile_plan
end

function _constant_value(@nospecialize(T))::Union{Nothing,Some{Any}}
    T isa CC.Const && return Some{Any}(T.val)
    T isa DataType && T <: Type && !(T.parameters[1] isa TypeVar) &&
        return Some{Any}(T.parameters[1])
    T isa DataType && isdefined(T, :instance) && return Some{Any}(T.instance)
    if T isa CC.PartialStruct
        fields = Any[]
        for field in T.fields
            val = _constant_value(field)
            val === nothing && return nothing
            push!(fields, something(val))
        end
        typ = widen_type(T)
        return Some{Any}(typ <: Tuple ? (fields...,) : _construct(typ, fields...))
    end
    return nothing
end

function _tangent_batch_width(T::TypeRef)::Int
    T.type isa DataType && T.type <: TangentBatch && length(_params(T.type)) >= 1 &&
        _params(T.type)[1] isa Int && return _params(T.type)[1]::Int
    return 1
end

# Inference can correlate the primal and tangent components of a forward
# closure result into a union of pairs. Reverse-over-forward must instead see
# independent components: runtime activity can select a different path from
# the one suggested by the static tangent types.
function _independent_forward_result(@nospecialize(T))
    T isa Union || return nothing
    members = Base.uniontypes(T)
    isempty(members) && return nothing
    primals = Any[]
    tangents = Any[]
    for member in members
        member isa DataType && member <: Tuple || return nothing
        params = _params(member)
        length(params) == 2 || return nothing
        push!(primals, params[1])
        push!(tangents, params[2])
    end
    return Tuple{Union{primals...},Union{tangents...}}
end

function _widen_forward_call_results!(sci::StructuredIRCode)
    IRStructurizer.walk(sci) do inst, _
        stmt = inst[:stmt]
        stmt isa Expr || return nothing
        stmt.head === :call || return nothing
        isempty(stmt.args) && return nothing
        callee = stmt.args[1]
        callee isa _AbstractForwardClosure || return nothing
        wide = _independent_forward_result(inst[:type])
        wide === nothing || (inst[:type] = wide)
        return nothing
    end
    return sci
end

# Structured IR and return type of the call `tt` of a `_ForwardClosure`
function _forward_closure_source(@nospecialize(tt), config::IRDiffConfig, world::UInt)
    C = TypeRef(_params(tt)[1])
    types = _params_from(tt, 2)
    n = length(types) ÷ 2
    mask = ntuple(i -> types[n + i].type !== Nothing, n)
    inner_width = 1
    for i in 1:n
        w = _tangent_batch_width(types[n + i])
        w > 1 && (inner_width = w; break)
    end
    inner = IRDiffConfig(chainrules_fallback = config.chainrules_fallback,
        verify_ir = config.verify_ir, forward = true, width = inner_width,
        enzyme_rules = config.enzyme_rules, chainrules_warn = config.chainrules_warn)
    plan = types[1].type <: Core.OpaqueClosure ? nothing :
           get_or_compile_forward_plan(
        Tuple{_raw_types(types[1:n])...}, mask, inner; world = world)
    if plan === nothing || !(plan.closure isa C.type)
        config.forward && throw(ArgumentError(
            "IRDiff forward mode could not recover the inner forward closure from its signature"))
        throw(ArgumentError(
            "IRDiff reverse mode cannot differentiate this derivative computed by `AutoIRDiffForward`: use \
            `SecondOrder(AutoIRDiffForward(), AutoIRDiff())`"))
    end
    sci = copy(closure_source(_opaque_closure(plan)))
    sci.argtypes[1] = C.type
    resize!(sci.argtypes, 2n + 1)   # without the trailing argument of `_ForwardClosure`
    # In a second forward pass, keep each possible result paired with its
    # own materialized tangent. A tuple of independent unions loses that
    # information, e.g. for a reduction with an inactive initial value.
    if config.forward && plan.ret_type.type isa Union
        result = TypeRef(Union{})
        for m in _union_members(plan.ret_type)
            result = TypeRef(Union{
                result.type,Tuple{m.type,forward_tangent_type(m.type, inner_width)}})
        end
        return sci, result
    end
    result = TypeRef(_closure_result_type(C))
    if !config.forward
        _widen_forward_call_results!(sci)
        wide = _independent_forward_result(result.type)
        wide === nothing || (result = TypeRef(wide))
    end
    return sci, result
end
_opaque_closure(plan::ForwardADPlan) = getfield(plan.closure, 1)::Core.OpaqueClosure

#=============================================================================
 Public API
=============================================================================#

"""
    ForwardADPrep

Result of `prepare_pushforward`: a compiled plan and the tangent buffers of the mutable contexts.
Not thread-safe when contexts are mutated; use one per task.
"""
struct ForwardADPrep{InPlace,P<:AbstractForwardADPlan,S<:Tuple}
    plan::P
    context_tangents::S
end
function ForwardADPrep{I}(plan::P, s::S) where {I,P<:AbstractForwardADPlan,S<:Tuple}
    ForwardADPrep{I,P,S}(plan, s)
end

# Select a cached entry point without copying the context buffers.
struct _TangentOnly{C<:_AbstractForwardClosure} <: AbstractForwardADPlan
    closure::C
end
@inline _tangent_prep(p::ForwardADPrep{true}) = p
@inline _tangent_prep(p::ForwardADPrep{false,<:_TangentOnly}) = p
@inline _tangent_prep(p::ForwardADPrep{false}) = ForwardADPrep{false}(
    _TangentOnly(p.plan.tangent_closure), p.context_tangents)

# Contexts are constant, but a mutable one may be used as a scratch buffer and then needs a tangent
@inline _context_tangent(c) = isbits(c) ? nothing : zero_tangent(c)
@inline _context_tangent(::EnzymeCore.Const) = nothing
@inline _context_tangent_batch(::Val{B}, c) where {B} = isbits(c) ? nothing :
                                                        zero_tangent_batch(Val(B), c)
@inline _context_tangent_batch(::Val{B}, ::EnzymeCore.Const) where {B} = nothing

# Stacks of a reverse pass: the tangents are pushed on and popped from the tangent stacks
@inline function jvp(::typeof(push_tape!), xs::Tuple{Stack,Any}, dxs::Tuple)
    push_tape!(xs[1], xs[2])
    if dxs[1] === nothing
        dxs[2] === nothing || _throw_const_write()
    else
        push_tape!(dxs[1], to_component(xs[2], dxs[2]))
    end
    return (nothing, nothing)
end
@inline jvp(::typeof(_getindex_inbounds), xs::Tuple{AbstractArray,Vararg}, dxs::Tuple) = @inbounds jvp(
    getindex, xs, dxs)
for f in (pop_tape!, peek_tape)
    @eval @inline function jvp(::typeof($f), xs::Tuple{Stack}, dxs::Tuple)
        x = $f(xs[1])
        return (x, dxs[1] === nothing ? nothing : _component_tangent(x, $f(dxs[1])))
    end
end
for f in (:_advance_tape!, :_retreat_tape!)
    @eval @inline function jvp(::typeof($f), xs::Tuple{Stack,Int}, dxs::Tuple)
        dxs[1] === nothing || $f(dxs[1], xs[2])
        return ($f(xs...), nothing)
    end
end
@inline jvp(::typeof(_tape_data), xs::Tuple{Stack}, dxs::Tuple) = (
    _tape_data(xs[1]), dxs[1] === nothing ? nothing : _tape_data(dxs[1]))
@inline function jvp(
        ::typeof(_store_entry!), xs::Tuple{Vector,Int,Int,Int,Int,Any}, dxs::Tuple)
    _store_entry!(xs...)
    if dxs[1] === nothing
        dxs[6] === nothing || _throw_const_write()
    else
        _store_entry!(dxs[1], xs[2:5]..., to_component(xs[6], dxs[6]))
    end
    return (nothing, nothing)
end
@inline function jvp(::typeof(_load_entry), xs::Tuple{Vector,Int,Int,Int}, dxs::Tuple)
    x = _load_entry(xs...)
    return (x,
        dxs[1] === nothing ? nothing :
        _component_tangent(x, _load_entry(dxs[1], Base.tail(xs)...)))
end
@inline function jvp(::typeof(sizehint_tape!), xs::Tuple{Stack,Int}, dxs::Tuple)
    sizehint_tape!(xs...)
    dxs[1] === nothing || sizehint_tape!(dxs[1], xs[2])
    return (xs[1], dxs[1])
end
@inline function jvp(::typeof(_acquire_subtape!), xs::Tuple{Stack,TapeLayout}, dxs::Tuple)
    t = _acquire_subtape!(xs...)
    return (t,
        dxs[1] === nothing ? nothing :
        _component_tangent(t, _acquire_subtape!(dxs[1], xs[2])))
end

# The buffers of a prepared object are reset by the evaluation itself
@inline reset_tangent(dx::Union{ADPrep,ForwardADPrep}) = dx

Base.@constprop :aggressive function _prepare_forward(
        inplace::Val{I}, f, args::Tuple, contexts::Tuple, config::IRDiffConfig) where {I}
    ctx = map(_unwrap_arg, contexts)
    ctx_tangents = config.width == 1 ? map(_context_tangent, contexts) :
                   map(c -> _context_tangent_batch(Val(config.width), c), contexts)
    tt = Tuple{Core.Typeof(f),map(Core.Typeof, args)...,map(Core.Typeof, ctx)...}
    mask = (false, map(a -> !_is_fwd_inactive(typeof(a)), args)...,
        map(!isnothing, ctx_tangents)...)
    plan = _forward_plan(tt, mask, config)
    return ForwardADPrep{I}(plan, ctx_tangents)
end

"""
    prepare_pushforward(f, x, contexts...; backend = AutoIRDiffForward(), width = 1) -> ForwardADPrep

Compile the forward-mode derivative of `f(x, contexts...)` with respect to `x`. Pass `width > 1` to
propagate `width` tangent directions simultaneously in a single pass. Wrap a mutable context in
`Const` if `f` never writes into it.
"""
function prepare_pushforward(
        f, x, contexts...;
        backend::AutoIRDiffForward = AutoIRDiffForward(),
        width::Int = 1)
    width >= 1 || throw(ArgumentError("IRDiff forward mode width must be >= 1, got $width"))
    return _prepare_forward(
        Val(false), f, (x,), contexts, _with_width(IRDiffConfig(backend), width))
end

"""
    prepare_pushforward_inplace(f!, y, x, contexts...; backend = AutoIRDiffForward(), width = 1) -> ForwardADPrep

Same as [`prepare_pushforward`](@ref) for a function `f!(y, x, contexts...)` writing its result into `y`.
"""
function prepare_pushforward_inplace(
        f!, y, x, contexts...;
        backend::AutoIRDiffForward = AutoIRDiffForward(),
        width::Int = 1)
    width >= 1 || throw(ArgumentError("IRDiff forward mode width must be >= 1, got $width"))
    return _prepare_forward(
        Val(true), f!, (y, x), contexts, _with_width(IRDiffConfig(backend), width))
end

@inline _check_tangent(x, dx) = nothing
@inline _check_tangent(x::AbstractArray, dx::AbstractArray) = axes(x) == axes(dx) ?
                                                              nothing :
                                                              _throw_tangent_axes(x, dx)
@noinline _throw_tangent_axes(x, dx) = throw(DimensionMismatch(
    "tangent of axes $(axes(dx)) for a value of axes $(axes(x))"))
@inline _check_tangent_batch(x, dx::TangentBatch) = (map(
    d -> _check_tangent(x, d), dx.vals);
nothing)

_forward_contexts(p, ctx) = ctx
@inline function execute_forward!(
        prep::ForwardADPrep{false}, f::F, x, dx, contexts::Vararg{Any,N}) where {F,N}
    _check_tangent(x, dx)
    ctx = _forward_contexts(prep, map(_unwrap_arg, contexts))
    s = map(reset_tangent, prep.context_tangents)
    return prep.plan.closure(f, x, ctx..., nothing, to_tangent(x, dx), s...)
end

# `dy` is the tangent of `y` on input and is overwritten by the result
@inline function execute_forward_inplace!(
        prep::ForwardADPrep{true}, f!::F, y, dy, x, dx, contexts::Vararg{Any,N}) where {F,N}
    _check_tangent(y, dy)
    _check_tangent(x, dx)
    ctx = _forward_contexts(prep, map(_unwrap_arg, contexts))
    s = map(reset_tangent, prep.context_tangents)
    prep.plan.closure(f!, y, x, ctx..., nothing, dy, to_tangent(x, dx), s...)
    return nothing
end

@inline function execute_forward_batch!(
        prep::ForwardADPrep{false}, f::F, x, dx::TangentBatch{B},
        contexts::Vararg{Any,N}) where {B,F,N}
    _check_tangent_batch(x, dx)
    ctx = _forward_contexts(prep, map(_unwrap_arg, contexts))
    s = map(c -> reset_tangent_batch(Val(B), c), prep.context_tangents)
    return prep.plan.closure(f, x, ctx..., nothing, to_tangent_batch(Val(B), x, dx), s...)
end

@inline function execute_forward_inplace_batch!(
        prep::ForwardADPrep{true}, f!::F, y, dy::TangentBatch{B}, x, dx::TangentBatch{B},
        contexts::Vararg{Any,N}) where {B,F,N}
    _check_tangent_batch(y, dy)
    _check_tangent_batch(x, dx)
    ctx = _forward_contexts(prep, map(_unwrap_arg, contexts))
    s = map(c -> reset_tangent_batch(Val(B), c), prep.context_tangents)
    prep.plan.closure(f!, y, x, ctx..., nothing, dy, to_tangent_batch(Val(B), x, dx), s...)
    return nothing
end

@inline _output_tangent(y, dy) = dy
@inline function _output_tangent(y, ::Nothing)
    y isa Number && return zero(y)
    t = zero_tangent(y)
    # B1: a non-scalar primal output that carries no tangent used to silently produce
    # `nothing` as the pushforward tangent (e.g. `f(x::Int) = (x,)`), which violates the
    # DifferentiationInterface contract. Fail explicitly instead.
    (t === nothing && y !== nothing) && _throw_inactive_output_tangent(y)
    return t
end
@noinline _throw_inactive_output_tangent(y) = throw(ArgumentError(
    "IRDiff forward mode: the primal returned a value of type $(typeof(y)) that carries no \\
    tangent (its tangent type is `Nothing`), so the pushforward tangent is undefined. \\
    Differentiate a function with an active scalar output, or define a rule for it."))
@inline _output_tangent_batch(::Val{B}, y, dy::TangentBatch{B}) where {B} = dy.vals
@inline _output_tangent_batch(w::Val{B}, y, ::Nothing) where {B} = ntuple(
    _ -> _output_tangent(y, nothing), w)

"""
    value_and_pushforward(prep, f, x, dx, contexts...) -> (y, dy)
    value_and_pushforward(prep, f!, y, x, dx, contexts...) -> (y, dy)

Value of `f` at `x` and its directional derivative along `dx`. The second form applies to a `prep` built by
[`prepare_pushforward_inplace`](@ref). Pass `dx::TangentBatch{B}` with a `prep` built with `width = B` to
evaluate `B` directional derivatives simultaneously.
"""
@inline function value_and_pushforward(
        prep::ForwardADPrep{false}, f::F, x, dx, contexts::Vararg{Any,N}) where {F,N}
    y, dy = execute_forward!(prep, f, x, dx, contexts...)
    return (y, _output_tangent(y, dy))
end
@inline function value_and_pushforward(
        prep::ForwardADPrep{true}, f!::F, y, x, dx, contexts::Vararg{Any,N}) where {F,N}
    dy = zero_tangent(y)
    execute_forward_inplace!(prep, f!, y, dy, x, dx, contexts...)
    return (y, dy)
end
@inline function value_and_pushforward(
        prep::ForwardADPrep{false}, f::F, x, dx::TangentBatch{B},
        contexts::Vararg{Any,N}) where {B,F,N}
    y, ty = value_and_pushforward_batch(prep, f, x, dx.vals, contexts...)
    return (y, TangentBatch(ty))
end
@inline function value_and_pushforward(
        prep::ForwardADPrep{true}, f!::F, y, x, dx::TangentBatch{B},
        contexts::Vararg{Any,N}) where {B,F,N}
    _, ty = value_and_pushforward_batch(prep, f!, y, x, dx.vals, contexts...)
    return (y, TangentBatch(ty))
end

"""
    value_and_pushforward!(prep, dy, f, x, dx, contexts...) -> (y, dy)
    value_and_pushforward!(prep, dy, f!, y, x, dx, contexts...) -> (y, dy)

Same as [`value_and_pushforward`](@ref), writing the derivative into `dy`.
"""
@inline function value_and_pushforward!(
        prep::ForwardADPrep{false}, dy, f::F, x, dx, contexts::Vararg{Any,N}) where {F,N}
    y, d = execute_forward!(prep, f, x, dx, contexts...)
    _copy_tangent!(dy, d)
    return (y, dy)
end
@inline function value_and_pushforward!(
        prep::ForwardADPrep{true}, dy, f!::F, y, x, dx, contexts::Vararg{Any,N}) where {F,N}
    if typeof(dy) === typeof(y)
        execute_forward_inplace!(prep, f!, y, reset_tangent(dy), x, dx, contexts...)
    else
        d = zero_tangent(y)
        execute_forward_inplace!(prep, f!, y, d, x, dx, contexts...)
        _copy_tangent!(dy, d)
    end
    return (y, dy)
end
@inline function value_and_pushforward!(
        prep::ForwardADPrep{false}, dy::TangentBatch{B}, f::F, x, dx::TangentBatch{B},
        contexts::Vararg{Any,N}) where {B,F,N}
    y, _ = value_and_pushforward_batch!(prep, dy.vals, f, x, dx.vals, contexts...)
    return (y, dy)
end
@inline function value_and_pushforward!(
        prep::ForwardADPrep{true}, dy::TangentBatch{B}, f!::F, y, x, dx::TangentBatch{B},
        contexts::Vararg{Any,N}) where {B,F,N}
    value_and_pushforward_batch!(prep, dy.vals, f!, y, x, dx.vals, contexts...)
    return (y, dy)
end

@inline _copy_tangent!(dst::AbstractArray, ::Nothing) = fill!(dst, zero(eltype(dst)))
@inline _copy_tangent!(dst::AbstractArray, src::AbstractArray) = copyto!(dst, src)
@inline _copy_tangent!(dst::Base.RefValue, src) = (dst[] = src; dst)
@inline _copy_tangent!(dst::Base.RefValue, src::Base.RefValue) = (dst[] = src[]; dst)
@inline _copy_tangent!(dst::Union{Tuple,NamedTuple}, src) = (map(_copy_tangent!, dst, src); dst)
@inline _copy_tangent!(dst, src) = (reset_tangent(dst); accumulate_tangent!(dst, src))

@inline _copy_tangent_batch!(ty::Tuple, ::Nothing) = (map(
    dst -> _copy_tangent!(dst, nothing), ty);
ty)
@inline _copy_tangent_batch!(ty::Tuple, d::TangentBatch) = (map(
    _copy_tangent!, ty, d.vals);
ty)

"""
    value_and_pushforward_batch(prep, f, x, tx::NTuple{B}, contexts...) -> (y, ty)
    value_and_pushforward_batch(prep, f!, y, x, tx::NTuple{B}, contexts...) -> (y, ty)

Value of `f` at `x` and `B` directional derivatives along `tx` computed simultaneously in a single pass.
`prep` must have been prepared with `width = B`.
"""
@inline function value_and_pushforward_batch(
        prep::ForwardADPrep{false}, f::F, x, tx::NTuple{B,Any},
        contexts::Vararg{Any,N}) where {B,F,N}
    if B == 0
        return (f(x, map(_unwrap_arg, contexts)...), ())
    elseif B == 1
        y, dy = value_and_pushforward(prep, f, x, tx[1], contexts...)
        return (y, (dy,))
    end
    y, dy = execute_forward_batch!(prep, f, x, TangentBatch(tx), contexts...)
    return (y, _output_tangent_batch(Val(B), y, dy))
end
@inline function value_and_pushforward_batch(
        prep::ForwardADPrep{true}, f!::F, y, x, tx::NTuple{B,Any},
        contexts::Vararg{Any,N}) where {B,F,N}
    if B == 0
        f!(y, x, map(_unwrap_arg, contexts)...)
        return (y, ())
    elseif B == 1
        _, dy = value_and_pushforward(prep, f!, y, x, tx[1], contexts...)
        return (y, (dy,))
    end
    dy = zero_tangent_batch(Val(B), y)
    execute_forward_inplace_batch!(prep, f!, y, dy, x, TangentBatch(tx), contexts...)
    return (y, dy.vals)
end
function value_and_pushforward_batch(
        f, x, tx, contexts...; backend::AutoIRDiffForward = AutoIRDiffForward())
    tx isa Tuple || throw(ArgumentError("expected a tuple of tangents, got $(typeof(tx))"))
    B = length(tx)
    B == 0 && return (f(x, map(_unwrap_arg, contexts)...), ())
    prep = prepare_pushforward(f, x, contexts...; backend = backend, width = B)
    return value_and_pushforward_batch(prep, f, x, tx, contexts...)
end

"""
    value_and_pushforward_batch!(prep, ty::NTuple{B}, f, x, tx::NTuple{B}, contexts...) -> (y, ty)
    value_and_pushforward_batch!(prep, ty::NTuple{B}, f!, y, x, tx::NTuple{B}, contexts...) -> (y, ty)

Same as [`value_and_pushforward_batch`](@ref), writing the `B` directional derivatives into `ty`.
"""
@inline function value_and_pushforward_batch!(
        prep::ForwardADPrep{false}, ty::NTuple{B,Any}, f::F, x, tx::NTuple{B,Any},
        contexts::Vararg{Any,N}) where {B,F,N}
    if B == 0
        return (f(x, map(_unwrap_arg, contexts)...), ty)
    elseif B == 1
        y, _ = value_and_pushforward!(prep, ty[1], f, x, tx[1], contexts...)
        return (y, ty)
    end
    y, d = execute_forward_batch!(prep, f, x, TangentBatch(tx), contexts...)
    _copy_tangent_batch!(ty, d)
    return (y, ty)
end
@inline function value_and_pushforward_batch!(
        prep::ForwardADPrep{true}, ty::NTuple{B,Any}, f!::F, y, x, tx::NTuple{B,Any},
        contexts::Vararg{Any,N}) where {B,F,N}
    if B == 0
        f!(y, x, map(_unwrap_arg, contexts)...)
        return (y, ty)
    elseif B == 1
        value_and_pushforward!(prep, ty[1], f!, y, x, tx[1], contexts...)
        return (y, ty)
    end
    if ty isa NTuple{B,typeof(y)}
        dy = TangentBatch(map(reset_tangent, ty))
        execute_forward_inplace_batch!(prep, f!, y, dy, x, TangentBatch(tx), contexts...)
    else
        d = zero_tangent_batch(Val(B), y)
        execute_forward_inplace_batch!(prep, f!, y, d, x, TangentBatch(tx), contexts...)
        _copy_tangent_batch!(ty, d)
    end
    return (y, ty)
end

"""
    pushforward_batch([prep], f, x, tx::NTuple{B}, contexts...)

Batched directional derivatives of `f` at `x` along `tx`; see [`value_and_pushforward_batch`](@ref).
"""
@inline pushforward_batch(prep::ForwardADPrep, args::Vararg{Any,N}) where {N} = value_and_pushforward_batch(
    _tangent_prep(prep), args...)[2]
function pushforward_batch(
        f, x, tx, contexts...; backend::AutoIRDiffForward = AutoIRDiffForward())
    tx isa Tuple || throw(ArgumentError("expected a tuple of tangents, got $(typeof(tx))"))
    isempty(tx) && return value_and_pushforward_batch(f, x, tx, contexts...; backend)[2]
    prep = prepare_pushforward(f, x, contexts...; backend, width = length(tx))
    return pushforward_batch(prep, f, x, tx, contexts...)
end

"""
    pushforward_batch!(prep, ty::NTuple{B}, f, x, tx::NTuple{B}, contexts...)

In-place version of [`pushforward_batch`](@ref).
"""
@inline pushforward_batch!(prep::ForwardADPrep, ty, args::Vararg{Any,N}) where {N} = value_and_pushforward_batch!(
    _tangent_prep(prep), ty, args...)[2]

function value_and_pushforward(
        f, x, dx, contexts...; backend::AutoIRDiffForward = AutoIRDiffForward())
    width = dx isa TangentBatch ? max(1, length(dx)) : 1
    prep = prepare_pushforward(f, x, contexts...; backend = backend, width = width)
    return value_and_pushforward(prep, f, x, dx, contexts...)
end

"""
    pushforward([prep], f, x, dx, contexts...)

Directional derivative of `f` at `x` along `dx`; see [`value_and_pushforward`](@ref).
"""
@inline pushforward(prep::ForwardADPrep, args::Vararg{Any,N}) where {N} = value_and_pushforward(
    _tangent_prep(prep), args...)[2]
function pushforward(
        f, x, dx, contexts...; backend::AutoIRDiffForward = AutoIRDiffForward())
    width = dx isa TangentBatch ? max(1, length(dx)) : 1
    prep = prepare_pushforward(f, x, contexts...; backend, width)
    return pushforward(prep, f, x, dx, contexts...)
end

"""
    pushforward!(prep, dy, f, x, dx, contexts...)

In-place version of [`pushforward`](@ref).
"""
@inline pushforward!(prep::ForwardADPrep, dy, args::Vararg{Any,N}) where {N} = value_and_pushforward!(
    _tangent_prep(prep), dy, args...)[2]
