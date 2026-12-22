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
    sums::Set{Int}                    # original statements that add a term to a loop variable
    tangent_sums::Vector{Int}         # emitted additions of their tangents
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
