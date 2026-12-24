#=
 Cheap values that depend only on loop indices, constants and arrays that are never written are computed again by the
 reverse pass: it costs less than a store and a load, and leaves the loops without memory traffic.
=#
const _REMAT_INT_OPS = (Base.add_int, Base.sub_int, Base.mul_int)
const _REMAT_FLOAT_OPS = (Base.add_float, Base.sub_float, Base.mul_float, Base.neg_float)
const _MAX_REMAT_SIZE = 6
# Count each SSA definition once, as _remat_val! caches it in the local
# adjoint map. Loads and products cost two units, simple arithmetic one.
_remat_weight(fn::FuncRef) = fn.f === Base.mul_float || fn.f === Base.mul_int ? 2 : 1
function _remat_cost(ctx::DiffContext, a::Operand)::Int
    if _raw(a) isa SSAValue
        id = _id(a)
        id in ctx.remat_seen && return 0
        length(ctx.remat_seen) >= _MAX_REMAT_SIZE - 1 && return typemax(Int)
        push!(ctx.remat_seen, id)
        if haskey(ctx.remat_ops, id)
            op = ctx.remat_ops[id]
            return _remat_cost(ctx, op.args, _remat_weight(op.fn))
        elseif haskey(ctx.remat_getindex, id)
            return _remat_cost(ctx, ctx.remat_getindex[id].indices, 2)
        end
        return typemax(Int)
    elseif _raw(a) isa BlockArgument || _raw(a) isa Argument
        return _index_leaf(ctx, a) ? 0 : typemax(Int)
    end
    return _raw(a) isa Union{Int,Float64,Float32,Float16} ? 0 : typemax(Int)
end
function _remat_cost(ctx::DiffContext, args::Vector{Operand}, cost::Int)::Int
    for a in args
        n = _remat_cost(ctx, a)
        n == typemax(Int) && return n
        cost += n
    end
    return cost
end

# Repeated tape traffic makes a loop a better candidate. Cap the bonus
# after two levels and reserve one unit for each additional consumer
# (up to two) since distinct regions may have to replay independently.
function _remat_budget(depth::Int, uses::Int)
    _MAX_REMAT_SIZE + 2 * min(depth, 2) - clamp(uses - 1, 0, 2)
end

# Loop indices, integer arguments and total arithmetic on them are available
# in reverse, even inside a branch that was inactive in the primal.
function _index_leaf(ctx::DiffContext, a::Operand)
    _raw(a) isa Int && return true
    _raw(a) isa Argument && return ctx.arg_types[_id(a)].type === Int
    _raw(a) isa SSAValue && return _is_known!(ctx, a) &&
           _orig_type(a, ctx.arg_types, ctx.ssa_types).type === Int
    return _raw(a) isa BlockArgument && _id(a) in ctx.index.ivs
end

#=
 Integers and conditions known from the arguments alone: sizes of arrays that are never written, bounds of loops, tests of
 empty ranges. The reverse pass computes them again once, outside of the loops.
=#

# None of them can throw: they may be computed where the function did not
const _KNOWN_OPS = (Base.add_int, Base.sub_int, Base.mul_int, Base.neg_int, Base.slt_int,
    Base.sle_int, Base.ult_int, Base.ule_int, Base.eq_int, Base.ne_int, Base.not_int,
    Base.and_int, Base.or_int, Base.xor_int, ===, Core.ifelse)
const _MAX_KNOWN_SIZE = 32
_is_known_type(T::TypeRef)::Bool = _among(widen_type(T.type), (Int, UInt, Bool))

"""
    _is_known!(ctx, a)::Bool

Whether the reverse pass can compute `a` from the arguments alone. Its operations are then in `ctx.remat_ops`.
"""
_is_known!(ctx::DiffContext, a::Operand)::Bool = _known_size!(ctx, a) >= 0

# Number of operations, -1 if the value is not known
function _known_size!(ctx::DiffContext, a::Operand)::Int
    _raw(a) isa Union{Int,UInt,Bool} && return 0
    in_kernel = _is_kernel(ctx)
    in_kernel && !(_raw(a) isa SSAValue) && return _is_kernel_leaf(ctx, a) ? 0 : -1
    _raw(a) isa Argument && return _is_known_type(ctx.arg_types[_id(a)]) ? 0 : -1
    _raw(a) isa SSAValue || return -1
    id = _id(a)
    haskey(ctx.known_sizes, id) && return ctx.known_sizes[id]
    ctx.known_sizes[id] = -1
    # The reverse pass takes it as true
    in_kernel && _is_boundscheck(ctx, id) && return ctx.known_sizes[id] = 0
    op = in_kernel ? _kernel_operation(ctx, id) : _known_operation(ctx, id)
    op === nothing && return -1
    size = 1
    for x in (_is_array_size(ctx, op) ? Operand[] : op.args)
        # The type given to `bitcast` is not a value to compute
        x === first(op.args) && op.fn.f === Base.bitcast && continue
        n = _known_size!(ctx, x)
        n < 0 && return -1
        size += n
    end
    # Each operation is emitted once: the size, which counts it for each of its uses, does not matter in a kernel
    in_kernel ? (size = min(size, _MAX_KNOWN_SIZE)) : size > _MAX_KNOWN_SIZE && return -1
    ctx.remat_ops[id] = op
    return ctx.known_sizes[id] = size
end

function _is_array_size(ctx::DiffContext, op::_RematOp)::Bool
    return op.fn.f === Core.getfield &&
           _orig_type(op.args[1], ctx.arg_types, ctx.ssa_types).type <: Array
end

# The operation that gives the value `id`, if it is one of those that can be known
function _known_operation(ctx::DiffContext, id::Int)::Union{Nothing,_RematOp}
    inst = IRStructurizer.def(ctx.index.defs, SSAValue(id))
    inst isa Instruction || return nothing
    stmt = _statement(inst)
    stmt isa Expr && (stmt.head === :call || stmt.head === :invoke) || return nothing
    (; fn, args) = _extract_call(stmt)
    T = TypeRef(widen_type(_result_type(inst).type))
    if fn.f === Core.getfield && length(args) >= 2
        return _known_field(ctx, args[1], args[2], T)
    end
    _is_known_type(T) || return nothing
    _among(fn.f, _KNOWN_OPS) || fn.f === Base.bitcast || return nothing
    return _RematOp(fn, copy(args), T)
end
function _is_size_field(fld::Operand)::Bool
    return _raw(fld) isa QuoteNode && (_raw(fld)::QuoteNode).value === :size
end
function _known_field(
        ctx::DiffContext, obj::Operand, fld::Operand, T::TypeRef)::Union{Nothing,_RematOp}
    O = TypeRef(widen_type(_orig_type(obj, ctx.arg_types, ctx.ssa_types).type))
    if O.type <: Array
        _is_size_field(fld) || return nothing
        _raw(obj) isa Argument && _id(obj) in ctx.remat_safe_args ||
            _raw(obj) isa SSAValue && haskey(ctx.remat_getfield, _id(obj)) || return nothing
        return _RematOp(FuncRef(Core.getfield), Operand[obj, fld], T)
    end
    _raw(obj) isa SSAValue && _raw(fld) isa Int && _is_known_type(T) || return nothing
    source = IRStructurizer.def(ctx.index.defs, SSAValue(_id(obj)))
    source isa Instruction || return nothing
    op = _statement(source)
    op isa IfOp && return _known_choice(ctx, _id(obj), op, _int(fld), T)
    op isa ControlFlowOp && return nothing
    O.type <: Tuple{Vararg{Int}} && 1 <= _int(fld) <= fieldcount(O.type) || return nothing
    return _RematOp(FuncRef(Core.getfield), Operand[obj, fld], T)
end
# A result of an `if`. A branch that leaves it undefined is one after which it is not used: any value will do.
function _known_choice(
        ctx::DiffContext, id::Int, op::IfOp, k::Int, T::TypeRef)::Union{Nothing,_RematOp}
    _is_inactive_if(ctx, id, op) || return nothing
    values = Operand[]
    for region in _child_blocks(op)
        t = terminator(region)
        t isa YieldOp && 1 <= k <= length(t.values) || return nothing
        push!(values, Operand(t.values[k]))
    end
    a, b = values
    _is_undef(a) && _is_undef(b) && return nothing
    _is_undef(a) && (a = b)
    _is_undef(b) && (b = a)
    _is_kernel(ctx) && !(_is_total!(ctx, a) && _is_total!(ctx, b)) && return nothing
    return _RematOp(FuncRef(Core.ifelse), Operand[Operand(op.condition), a, b], T)
end

function _index_select!(ctx::DiffContext, idx::Int, obj::Operand, fld::Int)
    inst = IRStructurizer.def(ctx.index.defs, SSAValue(_id(obj)))::Instruction
    op = _statement(inst)
    op isa IfOp && op.condition isa SSAValue || return false
    _is_inactive_if(ctx, _id(obj), op) || return false
    cond = Operand(op.condition)
    haskey(ctx.remat_ops, _id(cond)) || return false
    args = Operand[cond]
    for b in (op.then_region, op.else_region)
        t = terminator(b)
        t isa YieldOp && 1 <= fld <= length(t.values) || return false
        v = Operand(t.values[fld])
        if !_index_leaf(ctx, v)
            _raw(v) isa SSAValue && haskey(b.body, _id(v)) || return false
            call = _extract_call(_loop_stmt(b, v))
            _among(call.fn.f, _REMAT_INT_OPS) && length(call.args) == 2 &&
                all(a -> _index_leaf(ctx, a), call.args) || return false
            ctx.remat_ops[_id(v)] = _RematOp(call.fn, call.args, TypeRef(Int))
        end
        push!(args, v)
    end
    ctx.remat_ops[idx] = _RematOp(FuncRef(Core.ifelse), args, TypeRef(Int))
    return true
end

function _record_remat_op!(
        ctx::DiffContext, idx::Int, fn::FuncRef, args::Vector{Operand}, typ::TypeRef, depth::Int)::Bool
    T = TypeRef(widen_type(typ.type))
    if fn.f === Base.sitofp && length(args) == 2 &&
       (T.type === Float64 || T.type === Float32) && _raw(args[1]) === T.type &&
       _is_remat_index(ctx, args[2]) &&
       _orig_type(args[2], ctx.arg_types, ctx.ssa_types).type === Int
        ctx.remat_ops[idx] = _RematOp(fn, copy(args), T)
        return true
    end
    if T.type === Bool && fn.f === (===) && all(a -> _index_leaf(ctx, a), args)
        ctx.remat_ops[idx] = _RematOp(fn, copy(args), T)
        return true
    end
    (T.type === Int && _among(fn.f, _REMAT_INT_OPS)) ||
        (_among(T.type, (Float64, Float32, Float16)) && _among(fn.f, _REMAT_FLOAT_OPS)) ||
        return false
    users = get(ctx.index.users, _ssa_key(idx), nothing)
    uses = users === nothing ? 0 : length(users)
    empty!(ctx.remat_seen)
    _remat_cost(ctx, args, _remat_weight(fn)) <= _remat_budget(depth, uses) || return false
    ctx.remat_ops[idx] = _RematOp(fn, copy(args), T)
    return true
end
# Different SSA instructions can load the same element. Only share the
# emitted value within this reverse block, never between sibling arms.
struct _RematLoadKey
    array::IRKey
    index::Union{IRKey,Int}
end
const _RematLoads = Dict{_RematLoadKey,Operand}
function _remat_val!(
        ctx::DiffContext, b::SCIBuilder, block::Block, am::AdjointMap, a::Operand,
        loads::_RematLoads)
    _raw(a) isa SSAValue || return resolve_val(am, a)
    haskey(am.val_map, a) && return resolve_val(am, a)
    id = _id(a)
    if haskey(ctx.remat_getfield, id)
        return _remat_getfield!(ctx, b, block, am, id)
    elseif haskey(ctx.remat_getindex, id)
        (; array, indices, type) = ctx.remat_getindex[id]
        key = if length(indices) == 1 && _raw(only(indices)) isa Union{Int,IRRef}
            i = only(indices)
            _RematLoadKey(
                _ir_key(array)::IRKey, _raw(i) isa Int ? _int(i) : _ir_key(i)::IRKey)
        else
            nothing
        end
        if key !== nothing && haskey(loads, key)
            am.val_map[a] = loads[key]
            return loads[key]
        end
        arr_val = _raw(array) isa SSAValue && haskey(ctx.remat_getfield, _id(array)) ?
                  _remat_getfield!(ctx, b, block, am, _id(array)) :
                  resolve_val(am, array)
        vals = Operand[arr_val]
        append!(
            vals, Operand[_remat_val!(ctx, b, block, am, x, loads) for x in indices])
        # The forward pass has checked the bounds
        res = emit!(
            b, block, Expr(:call, _getindex_inbounds, _raws(vals)...), type)
        am.val_map[a] = Operand(res)
        key === nothing || (loads[key] = Operand(res))
        return Operand(res)
    elseif haskey(ctx.remat_ops, id)
        (; fn, args, type) = ctx.remat_ops[id]
        vals = Operand[_remat_val!(ctx, b, block, am, x, loads) for x in args]
        # The forward pass has checked the bounds
        call = fn.f === Base.getindex ? Expr(:call, _getindex_inbounds, _raws(vals)...) :
               Expr(:call, fn.f, _raws(vals)...)
        res = emit!(b, block, call, type)
        am.val_map[a] = Operand(res)
        return Operand(res)
    end
    return resolve_val(am, a)
end

# Whether the call may write in differentiated memory: its result does not say it (`push!` and the functions that modify
# a dictionary give `nothing` once rewritten), and its reverse must run all the same
function _modifies_memory(ctx::DiffContext, idx::Int, fn::FuncRef)::Bool
    return _is_mutating_builtin(fn) || _has_known_targets(fn) || fn.f === kernel_barrier ||
           idx in ctx.analysis.mutating_calls || idx in ctx.analysis.overwritten_stmts
end

# `x[i] = v`, `x[i, j] = v`
function _writes_entry(ctx::DiffContext, call::CallParts)::Bool
    call.fn.f === Base.setindex! || return false
    types = _map_types(
        a -> widen_type(_orig_type(a, ctx.arg_types, ctx.ssa_types).type), call.args)
    return _array_entry(call, types) !== nothing
end

# Constant memory that the reverse of an earlier statement reads: its content is recorded before it is overwritten
function _save_constants!(ctx::DiffContext, fwd_b::SCIBuilder, am::AdjointMap, idx::Int,
        @nospecialize(stmt::Statement), block::Block)
    call = _extract_call(stmt)
    memory = ctx.analysis.constant_overwrites[idx]
    of_entry = length(memory) == 1 && _writes_entry(ctx, call)
    of_entry && (memory = Operand[memory; call.args[3:end]])
    targets = Operand[resolve_val(am, t) for t in memory]
    save = of_entry ? _save_entry :
           call.fn.f === Core.memoryrefset! ? _save_element :
           call.fn.f === _push! ? _save_length : _save_memory
    types = _map_types(
        t -> widen_type(_orig_type(t, ctx.arg_types, ctx.ssa_types).type),
        memory)
    T = TypeRef(widen_type(infer_return_type(
        FuncRef(save), Tuple{_raw_types(types)...}, ctx.world)))
    fwd_b.has_overwrites = true
    saved = emit!(fwd_b, block, Expr(:call, save, _raws(targets)...), T)
    slot = add_slot!(fwd_b.tape_layout, T, :overwrite)
    ctx.constant_slots[idx] = TypedIndex(slot, T.type)
    emit_push!(fwd_b, block, slot, T, Operand(saved))
    return nothing
end
function _restore_constants!(ctx::DiffContext, rev_b::SCIBuilder, block::Block, idx::Int)
    haskey(ctx.constant_slots, idx) || return nothing
    saved = emit_pop!(rev_b, block, ctx.constant_slots[idx]...)
    emit!(rev_b, block, Expr(:call, _restore_memory!, saved), TypeRef(Nothing))
    return nothing
end

function _block_is_inactive(ctx::DiffContext, block::Block)::Bool
    term = terminator(block)
    term isa YieldOp || return false
    for v in _operands(term.values)
        if !(_raw(v) isa Undef) && _orig_activity(v, ctx.analysis) != ACT_CONST
            return false
        end
    end
    for inst in instructions(block)
        idx = inst.ssa_idx
        idx in ctx.analysis.dead_throw_ssas && continue
        stmt = _statement(inst)
        if stmt isa IfOp
            _block_is_inactive(ctx, stmt.then_region) &&
                _block_is_inactive(ctx, stmt.else_region) || return false
        elseif stmt isa ControlFlowOp
            return false
        else
            if _orig_activity(Operand(SSAValue(idx)), ctx.analysis) != ACT_CONST
                return false
            end
            (haskey(ctx.analysis.constant_overwrites, idx) ||
             _modifies_memory(ctx, idx, _extract_call(stmt).fn)) && return false
        end
    end
    return true
end

@inline function _is_inactive_if(ctx::DiffContext, idx::Int, op::IfOp)::Bool
    _orig_activity(Operand(SSAValue(idx)), ctx.analysis) == ACT_CONST || return false
    return _block_is_inactive(ctx, op.then_region) &&
           _block_is_inactive(ctx, op.else_region)
end

function _is_new_broadcasted(
        plain::Set{Int}, idx::Int, @nospecialize(stmt::Statement), typ::TypeRef)
    # That of value arrays (`SVector`) is a value: `materialize` is differentiated as any call
    stmt isa Expr && stmt.head === :new &&
        typ.type <: Base.Broadcast.Broadcasted &&
        length(stmt.args) >= 4 && !(idx in plain) && !_has_value_array(typ)
end

function _collect_bc_arg_tuples!(out::Set{Int}, plain::Set{Int}, block::Block)
    for inst in instructions(block)
        op = _statement(inst)
        if op isa ControlFlowOp
            _walk_child_blocks(b -> _collect_bc_arg_tuples!(out, plain, b), op)
        elseif _is_new_broadcasted(
            plain, inst.ssa_idx, op, _result_type(inst)) &&
               (v = Operand(op.args[4]); _raw(v) isa SSAValue)
            push!(out, _id(v))
        end
    end
    return out
end

# The derivative with respect to an argument of a broadcast that is a number or a tuple of numbers is
# accumulated in a `Ref`
@inline _scalar_accumulator(x) = Ref(zero_rgrad(typeof(x)))
@inline function _take_accumulated!(r::Base.RefValue{T}) where {T}
    v = r[]
    r[] = zero_rgrad(T)
    return v
end
function _is_active_scalar(ctx, a::Operand)::Bool
    T = _orig_type(a, ctx.arg_types, ctx.ssa_types)
    return _orig_activity(a, ctx.analysis) == ACT_ACTIVE &&
           (T.type <: Number ||
            (T.type <: Tuple{Vararg{Number}} && Base.isconcretetype(T.type)))
end

# `Revolve` runs the body of a loop again during the reverse pass: everything that the body takes from outside
# must be recorded, not only what the derivatives need.
function _record_replay_needs!(analysis::AnalysisResult, block::Block)
    for inst in instructions(block)
        op = _statement(inst)
        if op isa ForOp
            used = Set{IRRef}()
            foreach(v -> _collect_used_values!(used, v), _operands(op.init_values))
            _collect_block_used_values!(used, op.body)
            for u in setdiff!(used, _collect_block_defs!(Set{IRRef}([op.iv_arg]), op.body))
                u isa SSAValue && push!(analysis.tbr_ssas, u.id)
                u isa BlockArgument && push!(analysis.tbr_blockargs, u.id)
            end
        end
        op isa ControlFlowOp &&
            _walk_child_blocks(b -> _record_replay_needs!(analysis, b), op)
    end
    return nothing
end

function _holds_memory(T::TypeRef)
    T.type isa Union ? any(_holds_memory, _union_members(T)) :
    isbitstype(T.type) ? _has_kernel_array(T) :
    !(T.type <: Union{Type,Symbol,String,Module,Number})
end
# The array of a kernel is made of bits, but refers to memory
function _has_kernel_array(T::TypeRef)::Bool
    T.type isa DataType && !(T.type <: Union{Number,Core.OpaqueClosure}) || return false
    return T.type <: KernelArray || any(_has_kernel_array, _field_types(T.type))
end

@inline function _has_nonscalar_index(ctx, idxs::Vector{Operand})::Bool
    for ix in idxs
        it = TypeRef(widen_type(_orig_type(ix, ctx.arg_types, ctx.ssa_types).type))
        (it.type isa Type && it.type <: Union{Integer,CartesianIndex}) || return true
    end
    return false
end

# Type of the value that `args = (array, value, indices...)` overwrites: element type for scalar
# writes, or the inferred `getindex(A, idxs...)` slice type for non-scalar slice writes
function _overwritten_type(ctx, args::Vector{Operand})
    A = TypeRef(widen_type(_orig_type(args[1], ctx.arg_types, ctx.ssa_types).type))
    T = TypeRef(widen_type(_orig_type(args[2], ctx.arg_types, ctx.ssa_types).type))
    if length(args) >= 3 && _has_nonscalar_index(ctx, args[3:length(args)]) &&
       A.type isa Type && A.type <: AbstractArray
        idx_ts = _map_types(
            (a) -> widen_type(_orig_type(
                a, ctx.arg_types, ctx.ssa_types).type),
            args[3:end])
        gt = TypeRef(widen_type(infer_return_type(
            FuncRef(Base.getindex), Tuple{A.type,_raw_types(idx_ts)...}, ctx.world)))
        if gt.type !== Any && gt.type !== Union{}
            return gt
        end
        return T
    end
    if A.type isa DataType && T.type <: Number
        E = TypeRef(_eltype(A.type))
        return E.type <: Number && Base.isconcretetype(E.type) ? E : T
    end
    return T
end

# Build a `Ref{T}` holding a concrete `T` shadow for EnzymeRules `MixedDuplicated{T}`
# from primal `x::T` and its field-shadow `sh` (which may be a NamedTuple with `nothing` for number fields)
@generated function _build_mixed_shadow(x::T, sh::S) where {T,S}
    (S === T || !(S <: Union{NamedTuple,Tuple})) && return :sh
    args = Any[]
    for i in 1:fieldcount(T)
        ft = fieldtype(T, i)
        if S <: Union{NamedTuple,Tuple} && fieldtype(S, i) !== Nothing
            # A field that holds both numbers and memory has such a shadow too
            push!(args, :(_build_mixed_shadow(getfield(x, $i), getfield(sh, $i))))
        elseif is_inactive_type(ft)
            push!(args, :(getfield(x, $i)))
        else
            push!(args, :(zero_rgrad($ft)))
        end
    end
    return T <: Tuple ? Expr(:tuple, args...) : Expr(:new, T, args...)
end
@inline _to_mixed_ref(x::T, sh) where {T} = Base.RefValue{T}(_build_mixed_shadow(x, sh))

# Extract immutable/number cotangent fields from an EnzymeRules `MixedDuplicated` Ref (and optional return value)
@inline function _mixed_enzyme_cotangent(
        ::Type{T}, ref::Base.RefValue{T}, ret_val) where {T}
    c = _extract_mixed_cotangent(T, ref[])
    return ret_val === nothing ? c : accumulate_tangent(c, ret_val)
end
@inline function _extract_mixed_cotangent(::Type{T}, sh::T) where {T}
    C = cotangent_type(T)
    return _extract_mixed_fields(C, sh)
end
@generated function _extract_mixed_fields(::Type{C}, sh::T) where {C,T}
    C === Nothing && return :nothing
    if C === T
        return :sh
    elseif C <: NamedTuple
        names = fieldnames(C)
        ft_c = fieldtypes(C)
        vals = Any[:(_extract_mixed_fields(
                       $(ft_c[i]), getfield(sh, $(QuoteNode(names[i])))))
                   for i in 1:length(names)]
        return :(NamedTuple{$names}($(Expr(:tuple, vals...))))
    elseif C <: Tuple && T <: Tuple
        return Expr(:tuple,
            (:(_extract_mixed_fields($(fieldtype(C, i)), getfield(sh, $i)))
            for i in 1:fieldcount(C))...)
    else
        return :sh
    end
end

# `BigFloat` and the like: arrays store references to them, which may be undefined
_is_boxed_number(T::TypeRef) = T.type <: Number && !isbitstype(T.type)
# The same, or an immutable struct that holds numbers and, for example, a `Symbol`
function _is_boxed_element(T::TypeRef)::Bool
    return _is_boxed_number(T) ||
           !isbitstype(T.type) && Base.isconcretetype(T.type) &&
           !ismutabletype(T.type) && _activity(T.type) == ACT_ACTIVE
end

function _writes_memory(ctx, block::Block)::Bool
    for inst in instructions(block)
        op = _statement(inst)
        if op isa ControlFlowOp
            any(b -> _writes_memory(ctx, b), _child_blocks(op)) && return true
        else
            fn = _extract_call(op).fn
            _modifies_memory(ctx, inst.ssa_idx, fn) && return true
        end
    end
    return false
end

"""
    _can_replay(ctx, op::ForOp)

Whether `Revolve` applies to this loop. A replay must compute the same values as the original run, so the body
may not write to memory, nor read memory that the function modifies. Other loops store all their iterations.
"""
function _can_replay(ctx, op::ForOp)::Bool
    ctx.config.checkpointing isa Revolve || return false
    _writes_memory(ctx, op.body) && return false
    # The shadows of the loop variables are those of the original run
    any(ba -> _orig_activity(Operand(ba), ctx.analysis) in (ACT_DUPLICATED, ACT_MIXED),
        op.body.args) && return false
    isempty(ctx.analysis.mutated_roots) && return true
    used = Set{IRRef}()
    _collect_block_used_values!(used, op.body)
    return !any(
        u -> _holds_memory(_orig_type(Operand(u), ctx.arg_types, ctx.ssa_types)), used)
end

function DiffContext(
        sci::StructuredIRCode,
        analysis::AnalysisResult,
        arg_types::TypeList,
        shadow_types::TypeList,
        config::IRDiffConfig,
        world::UInt, index::_AnalysisIndex
)
    ssa_types = index.types
    plain = _collect_plain_broadcasts(sci.entry)
    remat_safe_args = _collect_remat_safe_args(sci, analysis, index, config.aliased)
    config.checkpointing isa Revolve && _record_replay_needs!(analysis, sci.entry)
    _record_memory_refs!(analysis, sci.entry, ssa_types)
    return DiffContext(
        sci,
        analysis,
        arg_types,
        shadow_types,
        ssa_types,
        config,
        world,
        Dict{Int,TypedIndex}(),
        Dict{Int,TypedIndex}(),
        Dict{Int,TypedIndex}(),
        Dict{Int,TypedIndex}(),
        Dict{Int,TypedIndex}(),
        Dict{Int,Int}(),
        Dict{Int,Tuple{Int,Int,Int}}(),
        Dict{Int,TypedIndex}(),
        Dict{Int,Int}(),
        Dict{Int,Tuple{Int,Int}}(),
        Dict{Int,TypedIndex}(),
        Dict{Int,CompiledADPlan}(),
        Dict{Int,Int}(),
        index,
        remat_safe_args,
        Dict{Int,_RematGetfield}(),
        Dict{Int,_RematGetindex}(),
        Dict{Int,_RematOp}(),
        Dict{Int,TypeRef}(),
        Dict{Int,Int}(),
        Set{Int}(),
        Int[],
        _collect_bc_arg_tuples!(Set{Int}(), plain, sci.entry),
        plain,
        Set{Int}(),
        Dict{Int,TypedIndex}(),
        Dict{Int,TypedIndex}(),
        Dict{Int,Int}()
    )
end

# Whether the bounds are checked is not recorded: the forward pass has checked them when it must
function _map_boundschecks!(am::AdjointMap, block::Block)
    for inst in instructions(block)
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            _walk_child_blocks(b -> _map_boundschecks!(am, b), stmt)
        elseif stmt isa Expr && stmt.head === :boundscheck
            am.val_map[SSAValue(inst.ssa_idx)] = Operand(true)
        end
    end
    return nothing
end

# Locations in memory are recorded only where they are read again: by the reverse of an overwriting store, which
# writes the old value back, and by that of a call which received them
function _record_memory_refs!(analysis, block::Block, ssa_types)
    for inst in instructions(block)
        idx = inst.ssa_idx
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            _walk_child_blocks(b -> _record_memory_refs!(analysis, b, ssa_types), stmt)
            continue
        end
        (; fn, args) = _extract_call(stmt)
        if fn.f === Core.memoryrefset!
            ref = args[1]
            idx in analysis.overwritten_stmts && _raw(ref) isa SSAValue &&
                push!(analysis.tbr_ssas, _id(ref))
        elseif fn.f !== nothing && !(fn.f isa Core.Builtin) && !is_inactive_call(stmt)
            for a in args
                _raw(a) isa SSAValue &&
                    get(analysis.ssa_activities, _id(a), ACT_CONST) != ACT_CONST &&
                    widen_type(get(ssa_types, _id(a), Any)) <:
                    Union{Core.GenericMemory,Core.GenericMemoryRef} &&
                    push!(analysis.tbr_ssas, _id(a))
            end
        end
    end
    return nothing
end

function _needs_shadow_push(ctx::DiffContext, idx::Int, extra_tbr::Set{Int})
    idx in extra_tbr ||
        idx in ctx.analysis.tbr_ssas ||
        idx in ctx.rev_needed
end

function _collect_rev_needed!(ctx::DiffContext, block::Block)
    union!(ctx.rev_needed, _compute_block_primal_needs(ctx, block, Set{Int}())[2])
    for inst in instructions(block)
        op = _statement(inst)
        op isa ControlFlowOp && _walk_child_blocks(b -> _collect_rev_needed!(ctx, b), op)
    end
    return nothing
end
