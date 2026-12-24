#=============================================================================
 What the reverse pass computes again, outside of the kernels

 In a loop, each recorded value is a store and a load for each iteration, and beyond a dozen of them the loops are not vectorized any
 more. So the forward pass records as few numbers as possible: those that cannot be found again (an element of an array that is
 written later, a variable of the loop) and those that are expensive (`exp`, `sin`...). The reverse pass computes the others from
 them. `test/recomputed_values.jl` checks which values are recorded.

 A value is computed again only where the program computed it, from the same numbers: it cannot throw.
=============================================================================#

# The operations to compute again for one value that is not recorded, those shared with other values being counted once. Measured on
# arrays of 1e3 to 1e6 numbers: 32 additions cost at most 10 % more than a record, 4 divisions as much as a record.
const _MAX_RECOMPUTED_COST = 32
const _DIVISION_COST = 8

const _CHEAP_FUNCTIONS = _functions([+, -, *, muladd, fma, min, max, abs, abs2, ifelse,
    Core.ifelse, ===, <, <=, ==, !=, isnan, signbit, copysign, flipsign, sign, clamp, round,
    floor, ceil, trunc, unsafe_trunc, Base.literal_pow, real, imag, conj, complex,
    Float64, Float32, Float16])
const _DIVISION_FUNCTIONS = _functions([/, inv, sqrt])

_is_plain_number(T::TypeRef)::Bool = T.type <: Union{
    Base.IEEEFloat,Base.BitInteger,Bool,Complex{Float64},Complex{Float32},Complex{Float16}} &&
                                     isbitstype(T.type)

# What a number costs to compute from the arguments of its operation, 0 if it is not computed again
function _operation_cost(fn::FuncRef)::Int
    if fn.f isa Core.IntrinsicFunction
        _is_pure_intrinsic(fn) || return 0
        name = _intrinsic_name(fn)
        startswith(name, "checked") && return 0
        return any(w -> occursin(w, name), ("div", "rem", "sqrt")) ? _DIVISION_COST : 1
    end
    fn in _CHEAP_FUNCTIONS && return 1
    return fn in _DIVISION_FUNCTIONS ? _DIVISION_COST : 0
end

struct _RecomputedValue
    op::_RematOp
    cost::Int
    is_read::Bool      # `x[i]`, from an array that is never written
end

# The choice for the values of one block
struct _RecordChoice
    ctx::DiffContext
    block::Block
    undefined::Set{IRKey}      # what may be undefined is not recorded
    again::Dict{Int,_RecomputedValue}
    recorded::Set{IRKey}
    # Values recorded only to compute others from them, with the number of these, and those that would not serve enough
    sources::Dict{IRKey,Int}
    refused::Set{IRKey}
    # For a value computed again, its sources that serve a single value so far
    unsure::Dict{Int,Vector{IRKey}}
end
function _RecordChoice(ctx::DiffContext, block::Block, undefined::Set{IRKey},
        refused::Set{IRKey})
    return _RecordChoice(ctx, block, undefined, Dict{Int,_RecomputedValue}(),
        Set{IRKey}(), Dict{IRKey,Int}(), refused, Dict{Int,Vector{IRKey}}())
end

function _recomputed_value(ctx::DiffContext, id::Int)::Union{Nothing,_RecomputedValue}
    inst = IRStructurizer.def(ctx.index.defs, SSAValue(id))
    inst isa Instruction || return nothing
    stmt, T = _statement(inst), TypeRef(widen_type(_result_type(inst).type))
    _is_plain_number(T) || return nothing
    stmt isa Expr && (stmt.head === :call || stmt.head === :invoke) || return nothing
    call = _extract_call(stmt)
    (; fn, args) = call
    if fn.f === Base.getindex
        length(args) >= 2 || return nothing
        # `(1:n)[i]`, which `@simd` writes
        if length(args) == 2 && T.type === Int &&
           _orig_type(args[1], ctx.arg_types, ctx.ssa_types).type === Base.OneTo{Int}
            return _RecomputedValue(
                _RematOp(FuncRef(Base.identity), args[2:2], T), 1, false)
        end
        # A caller keeps the content of the arrays that it differentiates, not that of constants
        _orig_activity(Operand(SSAValue(id)), ctx.analysis) == ACT_ACTIVE &&
            _is_unwritten_array(ctx, args[1]) &&
            all(a -> _orig_type(a, ctx.arg_types, ctx.ssa_types).type === Int,
                args[2:end]) ||
            return nothing
        return _RecomputedValue(_RematOp(fn, copy(args), T), 1, true)
    end
    cost = _operation_cost(fn)
    cost == 0 && return nothing
    # `invoke(abs, Tuple{Real}, x)` may call another method than `abs(x)`
    call.is_invoke &&
        _invokes_other_method(call.mi,
            _call_signature(fn,
                TypeRef(_tuple_type(_map_types(
                    a -> _orig_type(a, ctx.arg_types, ctx.ssa_types).type, args)))), ctx.world) &&
        return nothing
    return _RecomputedValue(_RematOp(fn, copy(args), T), cost, false)
end

# An array that the reverse pass reads as the forward pass did: an argument, or a field of an argument
function _is_unwritten_array(ctx::DiffContext, a::Operand)::Bool
    _orig_type(a, ctx.arg_types, ctx.ssa_types).type <: Array || return false
    _raw(a) isa Argument && return _id(a) in ctx.remat_safe_args
    _raw(a) isa SSAValue || return false
    inst = IRStructurizer.def(ctx.index.defs, SSAValue(_id(a)))
    inst isa Instruction || return false
    (; fn, args) = _extract_call(_statement(inst))
    return fn.f === Core.getfield && length(args) >= 2 &&
           _is_remat_getfield(
               ctx, args[1], args[2], _orig_type(args[1], ctx.arg_types, ctx.ssa_types),
               _result_type(inst), false)
end

_is_local(c::_RecordChoice, a::Operand)::Bool = _raw(a) isa SSAValue &&
                                                haskey(c.block.body, _id(a))
function _number_type(c::_RecordChoice, a::Operand)::Bool
    return _is_plain_number(TypeRef(widen_type(_orig_type(
        a, c.ctx.arg_types, c.ctx.ssa_types).type)))
end

# Whether the reverse pass has this operand without any other record
function _is_available(c::_RecordChoice, a::Operand)::Bool
    ctx = c.ctx
    if _raw(a) isa Argument
        return _number_type(c, a)
    elseif _raw(a) isa Union{SSAValue,BlockArgument}
        is_variable = _raw(a) isa BlockArgument
        is_variable && _id(a) in ctx.index.ivs && return true
        !is_variable && _is_known!(ctx, a) && return true
        key = _ir_key(a)::IRKey
        key in c.undefined && return false
        key in c.recorded && return true
        is_variable && return _id(a) in ctx.analysis.tbr_blockargs
        return _is_local(c, a) ? haskey(c.again, _id(a)) :
               _id(a) in ctx.analysis.tbr_ssas
    elseif _raw(a) isa GlobalRef
        g = _raw(a)::GlobalRef
        return isconst(g.mod, g.name)
    end
    return !(_raw(a) isa Expr || _raw(a) isa PiNode || _is_undef(a))
end

const _TOO_EXPENSIVE = _MAX_RECOMPUTED_COST + 1
# Adds to `chain` the operations that give the value `id`, and to `missing` the values that they lack. Returns their cost.
function _chain!(c::_RecordChoice, id::Int, chain::Dict{Int,_RecomputedValue},
        missing::Vector{Operand})::Int
    v = _recomputed_value(c.ctx, id)
    v === nothing && return _TOO_EXPENSIVE
    chain[id] = v
    cost = v.cost
    for a in (v.is_read ? v.op.args[2:end] : v.op.args)
        _is_available(c, a) && continue
        _raw(a) isa Union{SSAValue,BlockArgument} || return _TOO_EXPENSIVE
        if _is_local(c, a)
            haskey(chain, _id(a)) && continue
            if _recomputed_value(c.ctx, _id(a)) !== nothing
                cost += _chain!(c, _id(a), chain, missing)
                cost >= _TOO_EXPENSIVE && return _TOO_EXPENSIVE
                continue
            end
        end
        key = _ir_key(a)::IRKey
        any(m -> _ir_key(m) === key, missing) && continue
        # One value recorded for another is no gain, two are a loss
        isempty(missing) && _number_type(c, a) && !(key in c.undefined) &&
            !(key in c.refused) || return _TOO_EXPENSIVE
        push!(missing, a)
    end
    return cost
end

# `needed`: the values of the block that the reverse pass reads, in the order of the program. The tape holds the conditions of the
# branches apart, where no other value finds them.
function _choose!(c::_RecordChoice, needed::Vector{Int}, conditions::Set{Int})
    for id in needed
        a = Operand(SSAValue(id))
        key = _ir_key(a)::IRKey
        (haskey(c.again, id) || key in c.recorded || _is_known!(c.ctx, a)) && continue
        chain, missing = Dict{Int,_RecomputedValue}(), Operand[]
        if _chain!(c, id, chain, missing) <= _MAX_RECOMPUTED_COST
            for source in missing
                push!(c.recorded, _ir_key(source)::IRKey)
                c.sources[_ir_key(source)::IRKey] = 0
            end
            _count_sources!(c, chain)
            merge!(c.again, chain)
        elseif !(id in conditions)
            push!(c.recorded, key)
        end
    end
    return nothing
end

# One more value, given by `chain`, comes from these sources
function _count_sources!(c::_RecordChoice, chain::Dict{Int,_RecomputedValue})
    found = IRKey[]
    function add!(key::IRKey)
        get(c.sources, key, 2) < 2 && !(key in found) && push!(found, key)
        return nothing
    end
    for v in values(chain), a in v.op.args
        _raw(a) isa Union{SSAValue,BlockArgument} || continue
        add!(_ir_key(a)::IRKey)
        _raw(a) isa SSAValue && haskey(c.unsure, _id(a)) && foreach(add!, c.unsure[_id(a)])
    end
    for key in found
        c.sources[key] += 1
    end
    filter!(key -> c.sources[key] < 2, found)
    isempty(found) || foreach(id -> c.unsure[id] = found, keys(chain))
    return nothing
end

"""
    _choose_recomputed!(ctx, block, needed)

Choose, for the numbers of `block` and of the blocks inside that the reverse pass reads, those that it computes again:
`ctx.recomputed`. The others are recorded. `needed` are values read whatever the analysis says.
"""
function _choose_recomputed!(ctx::DiffContext, block::Block, needed::Set{Int})
    undefined = _maybe_undef_values(ctx.index)
    _choose_recomputed!(ctx, block, needed, undefined)
    return nothing
end
function _choose_recomputed!(
        ctx::DiffContext, block::Block, needed::Set{Int}, undefined::Set{IRKey})
    read = Int[]
    for inst in instructions(block)
        idx, stmt = inst.ssa_idx, _statement(inst)
        idx in ctx.analysis.dead_throw_ssas && continue
        if stmt isa ControlFlowOp
            stmt isa IfOp && _is_inactive_if(ctx, idx, stmt) && continue
            # What the inner blocks need of this one is then known
            for b in _child_blocks(stmt)
                _choose_recomputed!(ctx, b, Set{Int}(), undefined)
            end
        end
    end
    conditions = _conditions(ctx, block)
    for inst in instructions(block)
        idx = inst.ssa_idx
        if idx in ctx.analysis.tbr_ssas || idx in needed
            delete!(conditions, idx)
        elseif !(idx in conditions)
            continue
        end
        _is_plain_number(TypeRef(widen_type(_result_type(inst).type))) && push!(read, idx)
    end
    isempty(read) && return nothing
    refused = Set{IRKey}()
    first_choice = _RecordChoice(ctx, block, undefined, refused)
    _choose!(first_choice, read, conditions)
    # A source that serves a single value is worth recording only as this value
    for (key, uses) in first_choice.sources
        uses > 1 || push!(refused, key)
    end
    if isempty(refused)
        _apply_choice!(first_choice)
    else
        choice = _RecordChoice(ctx, block, undefined, refused)
        _choose!(choice, read, conditions)
        _apply_choice!(choice)
    end
    return nothing
end
function _apply_choice!(c::_RecordChoice)
    ctx = c.ctx
    for key in keys(c.sources)
        push!(_is_ssa_key(key) ? ctx.analysis.tbr_ssas : ctx.analysis.tbr_blockargs, key.id)
    end
    for (id, value) in c.again
        push!(ctx.recomputed, id)
        (; args, type) = value.op
        if value.is_read
            ctx.remat_getindex[id] = _RematGetindex(args[1], args[2:end], type)
        else
            ctx.remat_ops[id] = value.op
        end
    end
    return nothing
end

# The conditions of the branches of the block, which are recorded too
function _conditions(ctx::DiffContext, block::Block)::Set{Int}
    out = Set{Int}()
    for inst in instructions(block)
        stmt = _statement(inst)
        stmt isa IfOp && !_is_inactive_if(ctx, inst.ssa_idx, stmt) || continue
        cond = Operand(stmt.condition)
        _raw(cond) isa SSAValue && push!(out, _id(cond))
    end
    return out
end

# The numbers that an operation computed again reads must be there where its result is read
function _need_sources!(n::_PrimalNeeds, insts::Vector{Instruction})
    ctx = n.ctx
    for inst in Iterators.reverse(insts)
        id = inst.ssa_idx
        haskey(n.last_use, id) || continue
        args = haskey(ctx.remat_ops, id) ? ctx.remat_ops[id].args :
               haskey(ctx.remat_getindex, id) ? ctx.remat_getindex[id].indices : continue
        for a in args
            _raw(a) isa SSAValue && _is_plain_number(TypeRef(widen_type(
                _orig_type(a, ctx.arg_types, ctx.ssa_types).type))) || continue
            _need!(n, _id(a), n.last_use[id])
        end
    end
    return nothing
end
