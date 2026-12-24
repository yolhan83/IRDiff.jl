#=============================================================================
 Primal values that the reverse of a block reads
=============================================================================#

# For each value defined in the block: the position of its statement, and of the last statement whose reverse needs it
struct _PrimalNeeds
    ctx::DiffContext
    defined::Dict{Int,Int}
    last_use::Dict{Int,Int}
end
# A statement, at the position `pos` of the block
struct _NeedSite
    needs::_PrimalNeeds
    idx::Int
    pos::Int
end

function _need!(n::_PrimalNeeds, id::Int, pos::Int)
    haskey(n.defined, id) && (n.last_use[id] = max(get(n.last_use, id, 0), pos))
    return nothing
end
function _need!(u::_NeedSite, a::Operand)
    ctx = u.needs.ctx
    # A mutating call may need an inactive loop carry, e.g.
    # the destination offset of copyto! inside stack. Only
    # counted induction variables are reconstructed in reverse.
    if _raw(a) isa BlockArgument && !(_id(a) in ctx.index.ivs)
        push!(ctx.analysis.tbr_blockargs, _id(a))
    elseif _raw(a) isa SSAValue
        _need!(u.needs, _id(a), u.pos)
    end
    return nothing
end
_has_shadow(u::_NeedSite, a::Operand) = _has_shadow(_orig_activity(a, u.needs.ctx.analysis))
_is_varied(u::_NeedSite, a::Operand) = _orig_activity(a, u.needs.ctx.analysis) != ACT_CONST
function _need_shadowed!(u::_NeedSite, args::AbstractVector{Operand})
    for a in args
        _has_shadow(u, a) && _need!(u, a)
    end
    return nothing
end

"""
    _compute_block_primal_needs(ctx, block, outer_needed) -> (reads, recorded)

`recorded` are the values defined in `block` that the forward pass must keep for the reverse of `block`, nested regions
included. `reads[pos]` are those to read back before the reverse of the statement at the position `pos`; the terminator
is after the last statement. `outer_needed` are values that the code around the block needs too.
"""
function _compute_block_primal_needs(ctx::DiffContext, block::Block,
        outer_needed::Set{Int})::Tuple{Dict{Int,Vector{Int}},Set{Int}}
    insts = collect(instructions(block))
    needs = _PrimalNeeds(ctx, Dict{Int,Int}(), Dict{Int,Int}())
    for (pos, inst) in enumerate(insts)
        needs.defined[inst.ssa_idx] = pos
    end
    for (pos, inst) in enumerate(insts)
        inst.ssa_idx in ctx.analysis.dead_throw_ssas ||
            _need_operands!(_NeedSite(needs, inst.ssa_idx, pos), inst)
    end
    for id in outer_needed
        _need!(needs, id, length(insts) + 1)
    end
    _need_sources!(needs, insts)

    recorded = Set{Int}()
    reads = Dict{Int,Vector{Int}}()
    for (id, pos) in needs.defined
        T = TypeRef(widen_type(get(ctx.ssa_types, id, Any)))
        _is_empty_value(T) && continue
        if haskey(needs.last_use, id) ||
           id in ctx.analysis.tbr_ssas && !(id in ctx.recomputed)
            push!(recorded, id)
            push!(get!(reads, get(needs.last_use, id, pos), Int[]), id)
        elseif _has_shadow(_orig_activity(Operand(SSAValue(id)), ctx.analysis))
            # The reverse of the statement that defines an array reads its shadow
            push!(get!(reads, pos, Int[]), id)
        end
    end
    return reads, recorded
end
# A type with a single value, which is never recorded
function _is_empty_value(T::TypeRef)::Bool
    return T.type === Nothing || isbitstype(T.type) && sizeof(T.type) == 0
end

function _need_operands!(u::_NeedSite, inst::Instruction)
    ctx = u.needs.ctx
    stmt = _statement(inst)
    if stmt isa ControlFlowOp
        stmt isa IfOp && _is_inactive_if(ctx, u.idx, stmt) && return nothing
        used = Set{IRRef}()
        _collect_used_values!(used, stmt)
        for v in used
            v isa SSAValue && _need!(u.needs, v.id, u.pos)
        end
        return nothing
    elseif stmt isa PiNode
        a = Operand(stmt.val)
        _raw(a) isa SSAValue && _need_shadowed!(u, Operand[a])
        return nothing
    end
    (; fn, args) = _extract_call(stmt)
    u.idx in ctx.bc_arg_tuples && any(a -> _is_active_scalar(ctx, a), args) &&
        _need!(u.needs, u.idx, u.pos)
    _is_varied(u, Operand(SSAValue(u.idx))) || _modifies_memory(ctx, u.idx, fn) ||
        return nothing
    if _among(fn.f, _LINEAR_FUNCTIONS)
        # Of numbers, the derivative depends on nothing
        _need_shadowed!(u, args)
    elseif _among(fn.f, _PRODUCTS) && length(args) == 2 &&
           !any(a -> _has_shadow(u, a), args) ||
           _among(fn.f, _MULTIPLY_ADDS) && length(args) == 3
        # Each factor is needed only for the derivative with respect to the other
        _is_varied(u, args[2]) && _need!(u, args[1])
        _is_varied(u, args[1]) && _need!(u, args[2])
    elseif !_with_function(_need_arguments!, fn, _PARTIAL_NEEDS, false, u, args) &&
           # Broadcasted is a pure wrapper; materialize consumes the outer tree + _BCShadow
           !_is_new_broadcasted(ctx.plain_broadcasts, u.idx, stmt, _result_type(inst))
        foreach(a -> _need!(u, a), args)
        # Where the maximum is, and the determinant itself
        res = Operand(SSAValue(u.idx))
        _among(fn.f, (Base.maximum, Base.minimum, LinearAlgebra.det)) &&
            length(args) == 1 && _orig_activity(res, ctx.analysis) == ACT_ACTIVE &&
            _need!(u, res)
    end
    return nothing
end

const _LINEAR_FUNCTIONS = (Base.add_float, Base.sub_float, Base.neg_float, Base.fpext,
    Base.fptrunc, Base.real, Base.imag, Base.conj, Base.complex, Float64, Float32, Float16,
    BigFloat, Base.:+, Base.:-)
const _PRODUCTS = (Base.mul_float, Base.:*)
const _MULTIPLY_ADDS = (Base.fma_float, Base.muladd_float, Base.fma, Base.muladd)

# Functions whose reverse needs only some of the arguments. A method returns `false` for the calls that need all.
const _PARTIAL_NEEDS = (Core.tuple, Core.getfield, Base.setindex!, Core.setfield!)

function _need_arguments!(::typeof(Core.tuple), u::_NeedSite, args::Vector{Operand})::Bool
    ctx = u.needs.ctx
    for a in args
        # The outer broadcast already carries its nested trees and their shadows.
        u.idx in ctx.bc_arg_tuples &&
            _orig_type(a, ctx.arg_types, ctx.ssa_types).type <:
            Base.Broadcast.Broadcasted &&
            continue
        _has_shadow(u, a) && _need!(u, a)
    end
    return true
end
function _need_arguments!(
        ::typeof(Core.getfield), u::_NeedSite, args::Vector{Operand})::Bool
    _need!(u, args[2])
    _need_shadowed!(u, args)
    return true
end
function _need_arguments!(
        ::typeof(Base.setindex!), u::_NeedSite, args::Vector{Operand})::Bool
    ctx = u.needs.ctx
    length(args) >= 3 && _is_array_type(TypeRef(widen_type(
        _orig_type(args[1], ctx.arg_types, ctx.ssa_types).type))) || return false
    _need!(u, args[1])
    _need_shadowed!(u, args[2:2])
    foreach(a -> _need!(u, a), args[3:end])
    return true
end
function _need_arguments!(
        ::typeof(Core.setfield!), u::_NeedSite, args::Vector{Operand})::Bool
    length(args) >= 3 || return false
    _need!(u, args[1])
    _need!(u, args[2])
    _need_shadowed!(u, args[3:3])
    return true
end
