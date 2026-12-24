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
        resolve_forward_rule(fn, _tuple_type(types), b.config) === :rule &&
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
