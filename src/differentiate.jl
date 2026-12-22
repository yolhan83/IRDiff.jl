# Module 4: Structured AD Differentiation & Checkpointing (Forward + Reverse SCI generation)

#=============================================================================
 Runtime Helpers for Structured AD (zero-alloc, type-stable)
=============================================================================#

@inline _for_n_iter(lo::Int, hi::Int, st::Int)::Int = hi <= lo ? 0 : cld(hi - lo, st)

@inline _rev_iv(lo::Int, n_iter::Int, st::Int, rev_k::Int)::Int = lo +
                                                                  (n_iter - 1 - rev_k) * st

@inline _stack_ptr(s::Stack)::Int = s.ptr
@inline _return_shadow(t::Tape, slot::Val) = peek_tape(get_stack(t, slot))

# Type of the `k`-th element of a tuple whose type `T` may be a union
function _tuple_element_type(T::TypeRef, k::Int)
    T.type isa Union && return Union{_tuple_element_type(TypeRef(T.type.a), k),
        _tuple_element_type(TypeRef(T.type.b), k)}
    ps = _params(T.type)
    T.type isa DataType && T.type <: Tuple && length(ps) >= k || return Any
    return widen_type(ps[k])
end

@inline function _acquire_subtape!(stk::Stack{T}, layout::TapeLayout)::T where {T<:Tape}
    idx = stk.ptr + 1
    stk.ptr = idx
    if idx <= length(stk.data) && isassigned(stk.data, idx)
        t = @inbounds stk.data[idx]
        reset!(t)
        return t
    end
    t = _empty_tape(T)
    # The stack may have been enlarged without being filled
    idx <= length(stk.data) ? (stk.data[idx] = t) : push!(stk.data, t)
    return t
end

# The primal `ref`/`s` is only available (and needed) when the old value must be restored (`OW`)
@inline function _ir_memoryrefset_rev!(
        ref, dref::Core.MemoryRef{T}, saved, ::Val{OW}) where {T,OW}
    dv = Core.memoryrefget(dref, :not_atomic, false)
    Core.memoryrefset!(dref, _zero_bits(T), :not_atomic, false)
    OW && Core.memoryrefset!(ref, saved, :not_atomic, false)
    return dv
end

@inline function _ir_memoryrefset_rev!(ref, ::Nothing, saved, ::Val{OW}) where {OW}
    OW && Core.memoryrefset!(ref, saved, :not_atomic, false)
    return nothing
end

# The field holds an immutable value: `zero_shadow!` returns a new one and leaves `dv` as it is. Fields that hold
# memory go through `_restore_field!`, since zeroing them in place would erase the cotangent that is returned.
@inline function _ir_setfield_rev!(s, ds, field, saved, ::Val{OW}) where {OW}
    dv = Core.getfield(ds, field)
    Core.setfield!(ds, field, zero_shadow!(dv))
    if OW
        Core.setfield!(s, field, saved)
    end
    return dv
end

@inline function _ir_setfield_rev!(s, ::Nothing, field, saved, ::Val{OW}) where {OW}
    if OW
        Core.setfield!(s, field, saved)
    end
    return nothing
end

# A field may be undefined, or hold `nothing`: both differ from a recorded value
@inline _saved_field(s, field, ::Type{F}) where {F} = isdefined(s, field) ?
                                                      Some{F}(Core.getfield(s, field)) :
                                                      nothing
# Julia cannot make a field undefined again: it then keeps the last value
@inline _restore_field!(s, field, ::Nothing) = nothing
@inline _restore_field!(s, field, saved::Some) = (
Core.setfield!(s, field, something(saved)); nothing)

# Type of the values that the field `fld` of a `T` may hold
function _stored_field_type(T::TypeRef, fld::Operand)::TypeRef
    T = TypeRef(widen_type(T.type))
    T.type isa DataType && Base.isconcretetype(T.type) || return TypeRef(Any)
    name = _raw(fld) isa QuoteNode ? Constant(_quote_value(fld)) : Constant(_raw(fld))
    if name.value isa Symbol
        hasfield(T.type, name.value::Symbol) &&
            return TypeRef(fieldtype(T.type, name.value::Symbol))
    elseif name.value isa Int
        1 <= name.value::Int <= fieldcount(T.type) &&
            return TypeRef(fieldtype(T.type, name.value::Int))
    end
    return TypeRef(Any)
end

# Whether `setfield!(::S, fld, ::T)` stores a reference to memory that has a shadow. The shadow of the object must
# then refer to that of the value, as the object refers to the value. An `Array` is not concerned: its fields are
# those of its implementation.
function _is_memory_field(S::TypeRef, T::TypeRef)::Bool
    S, T = TypeRef(widen_type(S.type)), TypeRef(widen_type(T.type))
    S.type isa Type && S.type <: Array && return false
    return !isbitstype(T.type) && _holds_memory(T) && !_inactive(T.type) &&
           _activity(T.type) != ACT_ACTIVE
end

function _is_dynamic_field(fld::Operand)
    _raw(fld) isa SSAValue || _raw(fld) isa BlockArgument || _raw(fld) isa Argument
end

"""
    accum_index_tangent(cur::Tuple, i, dy)

Accumulate `dy` into entry `i` of the cotangent of a tuple indexed at run time.
"""
@inline accum_index_tangent(cur::T, i::Int, dy) where {T<:Tuple} =
    ntuple(Val(fieldcount(T))) do j
        c = getfield(cur, j)
        # An entry without derivative, such as an integer
        fieldtype(T, j) === Nothing && return nothing
        (j == i ? accumulate_tangent(c, dy) : c)::fieldtype(T, j)
    end
@inline accum_index_tangent(cur::NamedTuple{N}, i::Int, dy) where {N} = NamedTuple{N}(
    accum_index_tangent(values(cur), i, dy))

# A loop and not `_map_types`: inference gives up on a recursion that goes through another function
function _each_cotangent_type(ts::TypeList)::TypeList
    out = TypeList()
    for T in ts
        push!(out, cotangent_type(T.type))
    end
    return out
end
# Before the generated functions that call it: while the package precompiles, they only see what is above them
# `:foldable`: also called on known types by the code that runs, which must see the result as a constant
Base.@assume_effects :foldable function cotangent_type(@nospecialize(T))::Type
    T = widen_type(T)
    if _inactive(T)
        return Nothing
    elseif T <: Real || T <: Complex
        N = _union_number(T)
        return N === nothing ? T : N
    elseif T isa Union
        # Each possible value has its own type of cotangent, `nothing` for those without derivative
        return Union{_raw_types(_each_cotangent_type(TypeList((Base.uniontypes(T)...,))))...}
    elseif (T <: AbstractArray && !_is_value_array(T)) || T <: Base.RefValue ||
           T <: Core.GenericMemory ||
           T <: Core.GenericMemoryRef || ismutabletype(T)
        return Nothing
    elseif T <: Tuple
        return Tuple{_raw_types(_each_cotangent_type(_params_from(T, 1)))...}
    elseif T <: NamedTuple
        names = _fieldnames(T)
        return NamedTuple{
            names,Tuple{_raw_types(_each_cotangent_type(_raw_field_types(T)))...}}
    elseif isstructtype(T) && !ismutabletype(T)
        N = fieldcount(T)
        ft_grads = _each_cotangent_type(_raw_field_types(T))
        if all(i -> ft_grads[i].type <: fieldtype(T, i), 1:N)
            return T
        else
            return NamedTuple{_fieldnames(T),Tuple{_raw_types(ft_grads)...}}
        end
    else
        return T
    end
end

"""
    accum_field_tangent(cur, ::Val{F}, dy, ::Type{S})

Type-stable accumulation of cotangent `dy` into field `F` of an immutable struct / tuple / NamedTuple `S`.
"""
@inline accum_field_tangent(cur, ::Val, ::Nothing, ::Type{S}) where {S} = cur

@inline @generated function accum_field_tangent(
        cur::C, ::Val{F}, dy::D, ::Type{S}) where {
        C,F,D,S}
    (isstructtype(S) && !ismutabletype(S)) || return :(cur)
    names = fieldnames(S)
    idx = S <: Tuple ? (F isa Integer ? Int(F) : 1) :
          (F isa Symbol ? Base.fieldindex(S, F) : Int(F))
    args = Any[]
    all_match = true
    for i in 1:fieldcount(S)
        if i == idx
            push!(args, C === Nothing ? :dy : :(accumulate_tangent(getfield(cur, $i), dy)))
            all_match &= D <: fieldtype(S, i)
        elseif C === Nothing
            push!(args, :(zero_rgrad($(fieldtype(S, i)))))
            if !(S <: Union{Tuple,NamedTuple})
                all_match &= cotangent_type(fieldtype(S, i)) <: fieldtype(S, i)
            end
        else
            push!(args, :(getfield(cur, $i)))
        end
    end
    S <: Tuple && return Expr(:tuple, args...)
    if !(S <: NamedTuple) && (C === Nothing || C === S) && all_match
        return Expr(:new, S, args...)
    end
    return :(NamedTuple{$names}($(Expr(:tuple, args...))))
end

#=============================================================================
 Binomial Checkpointing (Griewank & Walther Algorithm 799)
=============================================================================#

"""
    revolve_schedule(n_steps::Int, n_checkpoints::Int)::Vector{Tuple{Symbol, Int, Int}}

Compute a Griewank & Walther binomial checkpointing schedule for `n_steps` loop iterations
using `n_checkpoints` checkpoint slots (0-indexed steps `0 .. n_steps-1`, 1-indexed slots).

Returns a sequence of actions:
- `(:store, slot, step)`: save loop state at `step` into checkpoint `slot`
- `(:advance, from_step, to_step)`: run forward primal without recording from `from_step` to `to_step`
- `(:reverse, step, slot)`: run 1 forward-record + 1 reverse step at `step` (`slot == -1` if no restore)
- `(:restore, slot, step)`: restore loop state from checkpoint `slot` (at `step`)
"""
function revolve_schedule(n_steps::Int, n_checkpoints::Int)::Vector{Tuple{Symbol,Int,Int}}
    sched = Tuple{Symbol,Int,Int}[]
    n_steps <= 0 && return sched
    c = n_checkpoints <= 0 ? max(1, isqrt(n_steps)) : n_checkpoints
    _revolve_rec!(sched, 0, n_steps, 1, c)
    return sched
end

const _REV_ACT_STORE = UInt8(1)
const _REV_ACT_RESTORE = UInt8(2)
const _REV_ACT_ADVANCE = UInt8(3)
const _REV_ACT_REVERSE = UInt8(4)
const _REVOLVE_SCHED_LOCK = ReentrantLock()
const _REVOLVE_SCHED_CACHE = Dict{Tuple{Int,Int},Vector{Tuple{UInt8,Int,Int}}}()
# A schedule takes a memory proportional to the number of steps, which may change at each execution. An execution
# keeps its own reference to the schedule that it follows.
const _REVOLVE_SCHED_CACHE_SIZE = 32

function _cached_revolve_schedule(
        n_steps::Int, n_checkpoints::Int)::Vector{Tuple{
        UInt8,Int,Int}}
    key = (n_steps, n_checkpoints)
    return lock(_REVOLVE_SCHED_LOCK) do
        cached = get(_REVOLVE_SCHED_CACHE, key, nothing)
        cached !== nothing && return cached
        sym_sched = revolve_schedule(n_steps, n_checkpoints)
        u8_sched = Vector{Tuple{UInt8,Int,Int}}(undef, length(sym_sched))
        @inbounds for i in eachindex(sym_sched)
            sym, a, b = sym_sched[i]
            tag = sym === :store ? _REV_ACT_STORE :
                  sym === :restore ? _REV_ACT_RESTORE :
                  sym === :advance ? _REV_ACT_ADVANCE : _REV_ACT_REVERSE
            u8_sched[i] = (tag, a, b)
        end
        length(_REVOLVE_SCHED_CACHE) >= _REVOLVE_SCHED_CACHE_SIZE &&
            empty!(_REVOLVE_SCHED_CACHE)
        _REVOLVE_SCHED_CACHE[key] = u8_sched
        return u8_sched
    end
end

@inline function _revolve_ckpt_buf!(
        s::Stack{S}, n_iter::Int, n_ckpts::Int)::Vector{S} where {S}
    c = n_ckpts <= 0 ? max(1, isqrt(max(1, n_iter))) : n_ckpts
    needed = c + 1
    if length(s.data) < needed
        resize!(s.data, needed)
    end
    return s.data
end

function _revolve_beta(c::Int, t::Int)::Int
    c <= 0 && return 1
    t <= 0 && return 1
    # binomial(c + t, c) clamped against overflow
    res = 1
    for i in 1:c
        res = div(res * (t + i), i)
        res > 10^12 && return 10^12
    end
    return res
end

function _revolve_split(len::Int, c::Int)::Int
    c <= 1 && return 1
    t = 1
    while _revolve_beta(c, t) < len
        t += 1
    end
    # Lower chunk gets binomial(c + t - 1, c) when t > 1
    mid = t <= 1 ? 1 : _revolve_beta(c, t - 1)
    return clamp(mid, 1, len - 1)
end

function _revolve_rec!(
        sched::Vector{Tuple{Symbol,Int,Int}},
        first::Int,
        last::Int,
        slot_base::Int,
        c_avail::Int
)
    len = last - first
    if len <= 0
        return
    elseif len == 1
        push!(sched, (:reverse, first, -1))
        return
    elseif c_avail <= 1
        # Only 1 checkpoint available: store at `first`, re-advance from `first` for each step
        push!(sched, (:store, slot_base, first))
        for s in (last - 1):-1:(first + 1)
            if s > first
                push!(sched, (:advance, first, s))
            end
            push!(sched, (:reverse, s, -1))
            push!(sched, (:restore, slot_base, first))
        end
        push!(sched, (:reverse, first, slot_base))
        return
    else
        split = _revolve_split(len, c_avail)
        mid = first + split
        push!(sched, (:store, slot_base, first))
        push!(sched, (:advance, first, mid))
        _revolve_rec!(sched, mid, last, slot_base + 1, c_avail - 1)
        push!(sched, (:restore, slot_base, first))
        _revolve_rec!(sched, first, mid, slot_base, c_avail)
        return
    end
end

#=============================================================================
 Static Type Helpers for Differentiation
=============================================================================#

# The shadow of an array has elements of the type of the array; a cotangent has no component for what carries no
# derivative, such as the integer of a `Tuple{Float64,Int}`
function _has_inactive_parts(T::TypeRef)
    (C = TypeRef(cotangent_type(T.type));
    C.type !== Nothing && C.type !== T.type &&
        !(T.type <: Real || T.type <: Complex))
end
function _element_type(T::TypeRef)
    _has_inactive_parts(T) ? TypeRef(widen_type(T.type)) : TypeRef(cotangent_type(T.type))
end

# A number of type `T` was converted to the type `E` of the elements of the array
function _emit_stored_cotangent!(
        b, block, dv, shadow::Operand, E::TypeRef, T::TypeRef)
    C = TypeRef(cotangent_type(T.type))
    (_raw(shadow) === nothing || E.type === T.type || C.type === Nothing) && return dv
    return emit!(b, block, Expr(:call, GlobalRef(IRDiff, :_project_number), C.type, dv), C)
end

function _emit_element_cotangent!(b, block, dv, shadow::Operand, T::TypeRef)
    (_raw(shadow) === nothing || !_has_inactive_parts(T)) && return dv
    C = TypeRef(cotangent_type(T.type))
    return emit!(b, block, Expr(:call, GlobalRef(IRDiff, :_to_cotangent), C.type, dv), C)
end

@generated function _to_cotangent(::Type{C}, x::T) where {C,T}
    T <: C && return :x
    C === Nothing && return nothing
    C <: Union{Real,Complex} && return :(_project_number($C, x))
    T === Nothing && return :(zero_rgrad($C))
    if C isa DataType && !isabstracttype(C) && !Base.isvatuple(C) &&
       (C <: Tuple || isstructtype(C)) &&
       T isa DataType && !isabstracttype(T) && !Base.isvatuple(T) &&
       fieldcount(T) == fieldcount(C)
        parts = [:(_to_cotangent($(fieldtype(C, i)), getfield(x, $i)))
                 for i in 1:fieldcount(C)]
        return C <: Tuple ? Expr(:tuple, parts...) : :($C(($(parts...),)))
    end
    return :x
end

# Cotangent given to a function whose result has several possible types: without any derivative, it may come as
# `nothing`, or as a tuple of them
@inline function _union_cotangent(::Type{C}, d) where {C}
    d isa C && return d
    z = zero_rgrad(C)
    return (z isa C ? z : d)::C
end

# Cotangent of a returned value that came as `nothing` (no derivative): zero, any other is kept as it is
@inline _nothing_cotangent(::Type{C}, ::Nothing) where {C} = zero_rgrad(C)
@inline _nothing_cotangent(::Type{C}, d) where {C} = d

@inline function _ifelse_cotangent(take::Bool, ::Type{C}, dy) where {C}
    return take ? _to_cotangent(C, dy) : zero_rgrad(C)
end
@inline _ifelse_cotangent(::Bool, ::Type{Nothing}, dy) = nothing

function shadow_type_for_arg(T::TypeRef, act::ActivityKind)
    T = TypeRef(widen_type(T.type))
    if act == ACT_CONST || act == ACT_ACTIVE
        return Nothing
    elseif act == ACT_DUPLICATED
        return _duplicated_shadow_type(T)
    else # ACT_MIXED
        return _mixed_fshadow_type(T)
    end
end

# A loop and not `_map_types`: inference gives up on a recursion that goes through another function
function _each_duplicated_shadow_type(ts::TypeList)::TypeList
    out = TypeList()
    for T in ts
        push!(out, _duplicated_shadow_type(T))
    end
    return out
end
Base.@assume_effects :foldable function _duplicated_shadow_type(T::TypeRef)::Type
    T = TypeRef(widen_type(T.type))
    if _inactive(T.type)
        return Nothing
    elseif T.type isa Union
        return Union{_raw_types(_each_duplicated_shadow_type(TypeList((Base.uniontypes(T.type)...,))))...}
    elseif T.type <: Tuple
        return Tuple{_raw_types(_each_duplicated_shadow_type(_params_from(T.type, 1)))...}
    elseif T.type <: NamedTuple
        names = _fieldnames(T.type)
        return NamedTuple{
            names,Tuple{_raw_types(_each_duplicated_shadow_type(_raw_field_types(T.type)))...}}
    elseif T.type <: Real || T.type <: Complex || T.type <: AbstractArray ||
           T.type <: Base.RefValue
        return T.type
    else
        return T.type
    end
end

# A loop and not `_map_types`: inference gives up on a recursion that goes through another function
function _each_mixed_fshadow_type(ts::TypeList)::TypeList
    out = TypeList()
    for T in ts
        push!(out, _mixed_fshadow_type(T))
    end
    return out
end
Base.@assume_effects :foldable function _mixed_fshadow_type(T::TypeRef)::Type
    T = TypeRef(widen_type(T.type))
    k = _activity(T.type)
    if k == ACT_CONST || k == ACT_ACTIVE
        return Nothing
    elseif k == ACT_DUPLICATED
        return _duplicated_shadow_type(T)
    elseif T.type <: Tuple
        return Tuple{_raw_types(_each_mixed_fshadow_type(_params_from(T.type, 1)))...}
    elseif T.type <: NamedTuple
        names = _fieldnames(T.type)
        return NamedTuple{
            names,Tuple{_raw_types(_each_mixed_fshadow_type(_raw_field_types(T.type)))...}}
    elseif isstructtype(T.type) && !ismutabletype(T.type)
        names = _fieldnames(T.type)
        return NamedTuple{names,
            Tuple{_raw_types(_each_mixed_fshadow_type(_raw_field_types(T.type)))...}}
    else
        return _duplicated_shadow_type(T)
    end
end

function default_dret_type(ret_type::TypeRef, ret_activity::ActivityKind)
    ret_type = TypeRef(widen_type(ret_type.type))
    if ret_activity == ACT_CONST
        return TypeRef(Nothing)
    elseif ret_activity == ACT_ACTIVE
        return TypeRef(cotangent_type(ret_type.type))
    elseif ret_activity == ACT_DUPLICATED
        return TypeRef(_duplicated_shadow_type(ret_type))
    else
        return TypeRef(MixedCotangent{
            cotangent_type(ret_type.type),_mixed_fshadow_type(ret_type)})
    end
end

#=============================================================================
 SCIBuilder & AdjointMap
=============================================================================#

mutable struct SCIBuilder
    next_ssa::Int
    next_barg::Int
    tape_layout::TapeLayout
    tape_arg::Argument
    stack_cache::Dict{Tuple{Block,Int},SSAValue}
    arg_offset::Int
    n_orig_args::Int
    has_overwrites::Bool
    ssa_types::TypeMap
end

function SCIBuilder(tape_layout::TapeLayout, arg_offset::Int,
        n_orig_args::Int; next_ssa::Int = 0, next_barg::Int = 0)
    return SCIBuilder(
        next_ssa,
        next_barg,
        tape_layout,
        Argument(2),
        Dict{Tuple{Block,Int},SSAValue}(),
        arg_offset,
        n_orig_args,
        false,
        TypeMap()
    )
end

@inline function next_ssa!(b::SCIBuilder)::Int
    b.next_ssa += 1
    return b.next_ssa
end

@inline function next_barg!(b::SCIBuilder, typ::TypeRef)::BlockArgument
    b.next_barg += 1
    return BlockArgument(b.next_barg, typ.type)
end

@inline function emit!(
        b::SCIBuilder, block::Block, @nospecialize(stmt::Statement), typ::TypeRef,
        flag::UInt32 = UInt32(0))::SSAValue
    idx = next_ssa!(b)
    push!(block, idx, _raw_statement(stmt), typ.type, flag)
    b.ssa_types[idx] = typ.type
    return SSAValue(idx)
end

@inline function _builder_val_type(b::SCIBuilder, ctx, v::Operand)
    if _raw(v) === nothing
        return TypeRef(Nothing)
    elseif _raw(v) isa SSAValue
        return TypeRef(widen_type(get(b.ssa_types, _id(v), Any)))
    elseif _raw(v) isa BlockArgument
        return TypeRef(widen_type(_barg_type(v).type))
    elseif _raw(v) isa Argument
        idx_orig = _id(v) - b.arg_offset
        if 1 <= idx_orig <= b.n_orig_args
            return TypeRef(widen_type(ctx.arg_types[idx_orig].type))
        end
        idx_sh = idx_orig - b.n_orig_args
        if 1 <= idx_sh <= b.n_orig_args
            return TypeRef(widen_type(ctx.shadow_types[idx_sh].type))
        end
        return TypeRef(Any)
    elseif _raw(v) isa QuoteNode
        return TypeRef(Core.Typeof(_quote_value(v)))
    elseif _raw(v) isa GlobalRef
        g = _raw(v)::GlobalRef
        return TypeRef(isdefined(g.mod, g.name) && isconst(g) ?
                       Core.Typeof(getglobal(g.mod, g.name)) :
                       Core.get_binding_type(g.mod, g.name))
    else
        return TypeRef(Core.Typeof(_raw(v)))
    end
end

function _builder_tuple_type(b::SCIBuilder, ctx, vs::Vector{Operand})::TypeRef
    ts = TypeList()
    for v in vs
        push!(ts, _builder_val_type(b, ctx, v))
    end
    return TypeRef(_tuple_type(ts))
end

@inline function emit_getfield!(b::SCIBuilder, block::Block, tup_val::Operand,
        field::Int, typ::TypeRef)::SSAValue
    return emit!(b, block, Expr(:call, Core.getfield, _raw(tup_val), field), typ)
end

function emit_get_stack!(
        b::SCIBuilder, block::Block, slot_id::Int, eltype::TypeRef)::SSAValue
    key = (block, slot_id)
    cached = get(b.stack_cache, key, nothing)
    cached !== nothing && return cached
    stk = emit!(
        b,
        block,
        Expr(:call, GlobalRef(IRDiff, :get_stack), b.tape_arg, Val(slot_id)),
        TypeRef(Stack{eltype.type})
    )
    b.stack_cache[key] = stk
    return stk
end

# Mark internal scalar records on both passes. A loop with early exits
# can push dynamically and read by index, so these must agree on layout.
function _mark_record!(call::Expr, t::TypeRef)
    t.type <: Base.IEEEFloat && isconcretetype(t.type) &&
        push!(call.args, Val(:interleaved))
    return call
end

function emit_push!(b::SCIBuilder, block::Block, slot_id::Int,
        eltype::TypeRef, val::Operand)::SSAValue
    stk = emit_get_stack!(b, block, slot_id, eltype)
    call = Expr(:call, GlobalRef(IRDiff, :push_tape!), stk, _raw(val))
    _mark_record!(call, eltype)
    return emit!(b, block, call, TypeRef(Nothing))
end

function emit_pop!(
        b::SCIBuilder, block::Block, slot_id::Int, eltype::TypeRef)::SSAValue
    stk = emit_get_stack!(b, block, slot_id, eltype)
    call = Expr(:call, GlobalRef(IRDiff, :pop_tape!), stk)
    _mark_record!(call, eltype)
    return emit!(b, block, call, eltype)
end

function emit_sizehint!(
        b::SCIBuilder, block::Block, slot_id::Int, eltype::TypeRef, n_iter)::SSAValue
    stk = emit_get_stack!(b, block, slot_id, eltype)
    return emit!(
        b, block, Expr(:call, GlobalRef(IRDiff, :sizehint_tape!), stk, n_iter),
        TypeRef(Nothing))
end

function _is_own_call(call::Expr, name::Symbol)::Bool
    g = call.args[1]
    return g isa GlobalRef && g.mod === IRDiff && g.name === name
end
# Slot of `get_stack(tape, Val(slot))`
_slot_of(call::Expr)::Int = _params(typeof(call.args[3]))[1]::Int

# Slots of the tape used in `block` and the regions nested in it, with the number of `get_stack` for each
function _count_slots!(counts::Dict{Int,Int}, block::Block)
    for inst in instructions(block)
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            _walk_child_blocks(b -> _count_slots!(counts, b), stmt)
        elseif stmt isa Expr && stmt.head === :call &&
               _is_own_call(stmt, :get_stack)
            slot = _slot_of(stmt)
            counts[slot] = get(counts, slot, 0) + 1
        end
    end
    return counts
end

# A reservation made by an inner counted loop can be lifted one level
# when its width is constant. Only inspect counts emitted by this builder.
function _fixed_width(block::Block, val::Operand)::Int
    _raw(val) isa Int && return _int(val)
    st = _loop_stmt(block, val)
    st isa Expr && st.head === :call || return 0
    if _is_own_call(st, :_for_n_iter) &&
       all(x -> _raw(x) isa Int, _operands(st.args[2:end]))
        lo, hi, step = st.args[2]::Int, st.args[3]::Int, st.args[4]::Int
        step > 0 && return _for_n_iter(lo, hi, step)
    end
    return 0
end

@inline _forward_base(base, width, lo, iv, step) = base + width * div(iv - lo, step)
@inline _reverse_base(base, width, n, k) = base + width * (n - 1 - k)

function _lift_tape_block!(b::SCIBuilder, block::Block, body::Block, slot::Int,
        ids::Vector{Int}, op::Symbol, n::SSAValue, extra::Vector{Operand})
    forward = op === :push_tape!
    length(ids) == (forward ? 3 : 2) || return false
    forward &&
        !_is_own_call(_statement(body.body[first(ids)].stmt)::Expr,
            :sizehint_tape!) && return false
    move = forward ? :_advance_tape! : :_retreat_tape!
    cursor = _statement(body.body[ids[end - 1]].stmt)::Expr
    _is_own_call(cursor, move) || return false
    _is_own_call(_statement(body.body[last(ids)].stmt)::Expr, :_tape_data) || return false
    width = _fixed_width(body, Operand(cursor.args[3]))
    width > 0 || return false
    et = TypeRef(b.tape_layout.slots[slot].eltype.type)
    stk = emit_get_stack!(b, block, slot, et)
    count = _fixed_width(block, Operand(n))
    total = count > 0 ? Base.Checked.checked_mul(count, width) :
            emit!(b, block, Expr(:call, Base.checked_mul, n, width), TypeRef(Int))
    reserve = _mark_record!(Expr(:call, GlobalRef(IRDiff, move), stk, total), et)
    base = emit!(b, block, reserve, TypeRef(Int))
    data = emit!(b, block, Expr(:call, GlobalRef(IRDiff, :_tape_data), stk),
        TypeRef(Vector{et.type}))
    offset = forward ? :_forward_base : :_reverse_base
    body.body[ids[end - 1]] = (;
        stmt = Expr(:call, GlobalRef(IRDiff, offset),
            base, width, _raws(extra)...))
    body.body[last(ids)] = (; stmt = data)
    forward && delete!(body.body, first(ids))
    return true
end

"""
    _index_tape!(b, block, body, op, n_iter, access)

Replace the calls of `op` (`push_tape!` or `pop_tape!`) that run exactly once per iteration of the counted loop of body
`body` by `access(data, base, extra..., args...)`, where `args` are the other arguments of the call; `block` holds the loop.
"""
function _index_tape!(
        b::SCIBuilder, block::Block, body::Block, op::Symbol,
        n_iter::SSAValue, access::Symbol, extra::Vector{Operand})
    counts = _count_slots!(Dict{Int,Int}(), body)
    stacks, uses = Dict{Int,Int}(), Dict{Int,Vector{Int}}()
    for inst in instructions(body)
        stmt = _statement(inst)
        stmt isa Expr && stmt.head === :call || continue
        if _is_own_call(stmt, :get_stack)
            slot = _slot_of(stmt)
            counts[slot] == 1 && (stacks[inst.ssa_idx] = slot; uses[inst.ssa_idx] = Int[])
        else
            for a in _operands(stmt.args)
                _raw(a) isa SSAValue && haskey(uses, _id(a)) &&
                    push!(uses[_id(a)], inst.ssa_idx)
            end
        end
    end
    for id in sort!(collect(keys(stacks)))
        if length(uses[id]) != 1
            _lift_tape_block!(b, block, body, stacks[id], uses[id], op, n_iter,
                extra) || continue
            delete!(body.body, id)
            delete!(b.stack_cache, (body, stacks[id]))
            continue
        end
        call = _statement(body.body[uses[id][1]].stmt)::Expr
        _is_own_call(call, op) || continue
        et = TypeRef(b.tape_layout.slots[stacks[id]].eltype.type)
        stk = emit_get_stack!(b, block, stacks[id], et)
        move = op === :push_tape! ? :_advance_tape! : :_retreat_tape!
        cursor = _mark_record!(Expr(:call, GlobalRef(IRDiff, move), stk, n_iter), et)
        base = emit!(b, block, cursor, TypeRef(Int))
        data = emit!(b, block, Expr(:call, GlobalRef(IRDiff, :_tape_data), stk),
            TypeRef(Vector{et.type}))
        body.body[uses[id][1]] = (;
            stmt = Expr(:call, GlobalRef(IRDiff, access),
                data, base, _raws(extra)..., call.args[3:end]...))
        delete!(body.body, id)
        delete!(b.stack_cache, (body, stacks[id]))
    end
    return nothing
end
function _index_pops!(
        b::SCIBuilder, block::Block, body::Block, n_iter::SSAValue, k::BlockArgument)
    _index_tape!(b, block, body, :pop_tape!, n_iter, :_load_entry,
        Operand[Operand(n_iter), Operand(k)])
end

mutable struct AdjointMap
    adj::IRMap{Operand}          # orig value -> current cotangent value in rev IR
    shadows::IRMap{Operand}      # orig value -> shadow value (in fwd or rev IR)
    val_map::IRMap{Operand}      # orig value -> primal value (in fwd or rev IR)
    cf_shadows::Dict{Int,Dict{Int,Operand}} # orig control-flow operation -> shadow of each of its results (fwd)
end

function AdjointMap()
    AdjointMap(IRMap{Operand}(), IRMap{Operand}(), IRMap{Operand}(),
        Dict{Int,Dict{Int,Operand}}())
end
_copy_map(am::AdjointMap, adj::IRMap{Operand} = copy(am.adj))::AdjointMap = AdjointMap(
    adj, copy(am.shadows), copy(am.val_map), copy(am.cf_shadows))

@inline function get_adj(am::AdjointMap, key::Operand)
    return Operand(get(am.adj, key, nothing))
end

@inline function get_shadow(am::AdjointMap, key::Operand)
    return Operand(get(am.shadows, key, nothing))
end

function resolve_val(am::AdjointMap, v::Operand)
    if _raw(v) isa Argument
        return Operand(get(am.val_map, v, _raw(v)))
    elseif _raw(v) isa SSAValue || _raw(v) isa BlockArgument
        # `nothing` when the value is not available here (e.g. not recorded on the tape because no rule needs
        # it). Never return `v` itself: in the generated code its number designates an unrelated value.
        return Operand(get(am.val_map, v, nothing))
    elseif _raw(v) isa PiNode
        return Operand(PiNode(_raw(resolve_val(am, _pi_val(v))), _pi_typ(v)))
    else
        return v
    end
end

function accum_adj!(
        rev_b::SCIBuilder,
        rev_block::Block,
        am::AdjointMap,
        target::Operand,
        contrib::Operand,
        typ::TypeRef
)
    _raw(contrib) === nothing && return nothing
    # Values differentiated through their shadow have no cotangent
    ct = TypeRef(cotangent_type(widen_type(typ.type)))
    ct.type === Nothing && return nothing
    if _raw(target) isa SSAValue || _raw(target) isa BlockArgument ||
       _raw(target) isa Argument
        # The result of a branch has a more precise type than the value that the branches give
        C = _raw(contrib) isa SSAValue ? TypeRef(get(rev_b.ssa_types, _id(contrib), Any)) :
            _raw(contrib) isa BlockArgument ? TypeRef(_barg_type(contrib).type) :
            TypeRef(Nothing)
        if C.type isa Union && Nothing <: C.type && !(C.type <: ct.type)
            contrib = Operand(emit!(rev_b, rev_block,
                Expr(:call, GlobalRef(IRDiff, :_union_cotangent), ct.type, _raw(contrib)), ct))
        end
        cur = get_adj(am, target)
        if _raw(cur) === nothing
            am.adj[target] = contrib
            return _raw(contrib)
        end
        wt = TypeRef(widen_type(typ.type))
        if wt.type === Float64 || wt.type === Float32 || wt.type === Float16
            res = emit!(
                rev_b, rev_block, Expr(:call, Base.add_float, _raw(cur), _raw(contrib)), wt)
        else
            res = emit!(
                rev_b,
                rev_block,
                Expr(:call, GlobalRef(IRDiff, :accumulate_tangent),
                    _raw(cur), _raw(contrib)),
                TypeRef(cotangent_type(wt.type))
            )
        end
        am.adj[target] = Operand(res)
        return res
    end
    return nothing
end

#=============================================================================
 Statement & Call Inspection Helpers
=============================================================================#

function _resolve_fn_obj(@nospecialize(fn_expr))
    if fn_expr isa GlobalRef
        return isdefined(fn_expr.mod, fn_expr.name) ?
               FuncRef(getfield(fn_expr.mod, fn_expr.name)) :
               FuncRef(nothing)
    elseif fn_expr isa QuoteNode
        return FuncRef(fn_expr.value)
    elseif !(fn_expr isa SSAValue || fn_expr isa Argument || fn_expr isa BlockArgument ||
             fn_expr isa Expr)
        return FuncRef(fn_expr)
    end
    return FuncRef(nothing)
end

function _extract_call(@nospecialize(stmt::Statement))::CallParts
    if stmt isa Expr
        if stmt.head === :call && !isempty(stmt.args)
            # These explicit invocations only guide inference in the generated
            # forward code. Differentiate the selected function on the next pass.
            if stmt.args[1] === invoke && length(stmt.args) >= 3 &&
               ((stmt.args[2] === to_tangent_batch &&
                 stmt.args[3] === Tuple{Val,Tuple,Tuple}) ||
                (stmt.args[2] === forward_split && stmt.args[3] === _SPLIT_ARGS))
                return CallParts(FuncRef(stmt.args[2]), Operand(stmt.args[2]),
                    _operands(stmt.args[4:end]), false, nothing)
            end
            return CallParts(_resolve_fn_obj(stmt.args[1]), Operand(stmt.args[1]),
                _operands(stmt.args[2:end]), false, nothing)
        elseif stmt.head === :invoke && length(stmt.args) >= 2
            return CallParts(_resolve_fn_obj(stmt.args[2]), Operand(stmt.args[2]),
                _operands(stmt.args[3:end]), true, stmt.args[1])
        end
    end
    return CallParts(FuncRef(nothing), Operand(nothing), Operand[], false, nothing)
end

function _orig_type(
        v::Operand,
        orig_argtypes::TypeList,
        ssa_types::TypeMap
)::TypeRef
    if _raw(v) isa Argument
        return 1 <= _id(v) <= length(orig_argtypes) ?
               TypeRef(widen_type(orig_argtypes[_id(v)].type)) : TypeRef(Any)
    elseif _raw(v) isa SSAValue
        return TypeRef(widen_type(get(ssa_types, _id(v), Any)))
    elseif _raw(v) isa BlockArgument
        return TypeRef(widen_type(_barg_type(v).type))
    elseif _raw(v) isa QuoteNode
        return TypeRef(Core.Typeof(_quote_value(v)))
    elseif _raw(v) isa GlobalRef
        return isdefined(_global_mod(v), _global_name(v)) ?
               TypeRef(Core.Typeof(getfield(_global_mod(v), _global_name(v)))) :
               TypeRef(Any)
    else
        return TypeRef(Core.Typeof(_raw(v)))
    end
end

function _orig_activity(
        v::Operand,
        analysis::AnalysisResult
)::ActivityKind
    if _raw(v) isa Argument
        return 1 <= _id(v) <= length(analysis.arg_activities) ?
               analysis.arg_activities[_id(v)] :
               ACT_CONST
    elseif _raw(v) isa SSAValue
        return get(analysis.ssa_activities, _id(v), ACT_CONST)
    elseif _raw(v) isa BlockArgument
        return get(analysis.blockarg_activities, _id(v), ACT_CONST)
    else
        return ACT_CONST
    end
end

function _is_zero_copy_view_fn(fn::FuncRef)::Bool
    return fn.f === Base.view || fn.f === Base.reshape || fn.f === Base.vec ||
           fn.f === LinearAlgebra.transpose || fn.f === LinearAlgebra.adjoint ||
           fn.f === Core.memoryrefnew || fn.f === Base.memoryref
end
# A view that shares the shadow of its array. That of a value array (`SVector`) is a new value, without shadow: it is
# differentiated as any call
function _is_shadow_view(ctx, fn::FuncRef, args::Vector{Operand})::Bool
    _is_zero_copy_view_fn(fn) && !isempty(args) || return false
    return !_is_value_array(widen_type(_orig_type(
        args[1], ctx.arg_types, ctx.ssa_types).type))
end

# The shadow of a tuple has `nothing` for what carries no derivative. Memory and rules want the type of the value.
function _full_shadow!(b::SCIBuilder, block::Block, x::Operand, sh::Operand, T::TypeRef)
    T = TypeRef(widen_type(T.type))
    # Mixed shadows omit scalar fields, which start at zero in storage.
    _activity(T.type) != ACT_MIXED && _duplicated_shadow_type(T) === T.type && return sh
    return Operand(emit!(b, block,
        Expr(:call, GlobalRef(IRDiff, :_shadow_like), _raw(x), _raw(sh)), T))
end
# The other way
function _partial_shadow!(b::SCIBuilder, block::Block, sh::Operand, T::TypeRef)
    T = TypeRef(widen_type(T.type))
    S = TypeRef(_duplicated_shadow_type(T))
    S.type === T.type && return sh
    return Operand(emit!(b, block,
        Expr(:call, GlobalRef(IRDiff, :_as_shadow), _raw(sh), Val(ACT_DUPLICATED)), S))
end

# Whether a value of type `T` is stored as a reference in an array of type `A`
function _is_memory_element(A::TypeRef, T::TypeRef)::Bool
    A, T = TypeRef(widen_type(A.type)), TypeRef(widen_type(T.type))
    A.type isa DataType && A.type <: Union{AbstractArray,Core.MemoryRef} &&
        !is_gpu_array_type(A) ||
        return false
    return !isbitstype(T.type) && _holds_memory(T) && T.type <: _eltype(A.type) &&
           !_inactive(T.type) && _activity(T.type) != ACT_ACTIVE
end
# An array whose elements are in memory, with a shadow. A value array (`SVector`, `Diagonal` of an `SVector`) has none:
# its `getindex` is differentiated as any call
_is_memory_array_type(T::TypeRef)::Bool = _is_array_type(T) && !_is_value_array(T.type)
function _check_rrule_type(ctx, fn::FuncRef, call_argtypes::TypeRef, typ::TypeRef)::Nothing
    cr_tt = TypeRef(Tuple{
        IRDiffRuleConfig,Core.Typeof(fn.f),_params(call_argtypes.type)...})
    inferred = TypeRef(infer_return_type(FuncRef(chainrule_fwd), cr_tt.type, ctx.world))
    inferred.type isa DataType && inferred.type <: Tuple &&
        length(_params(inferred.type)) == 2 ||
        return nothing
    R = TypeRef(_tuple_element_type(inferred, 1))
    # A wider inferred type, as a `Union` of `getproperty`, may still hold the result of the call
    typeintersect(R.type, widen_type(typ.type)) === Union{} || return nothing
    _rrule_type_error(fn, call_argtypes, R, typ)
    return nothing
end
function _is_memory_element_access(
        ctx, fn::FuncRef, args::Vector{Operand}, typ::TypeRef, act::ActivityKind)::Bool
    (fn.f === Base.getindex || fn.f === Core.memoryrefget) && !isempty(args) &&
        act != ACT_CONST || return false
    _is_memory_element(_orig_type(args[1], ctx.arg_types, ctx.ssa_types), typ) ||
        return false
    return act in (ACT_DUPLICATED, ACT_MIXED)
end

function _is_alloc_fn(fn::FuncRef)::Bool
    return fn.f === Base.zeros || fn.f === Base.ones || fn.f === Base.fill ||
           fn.f === Base.similar || fn.f === Core.tuple || fn.f === Core.memorynew
end

function _is_mutating_builtin(fn::FuncRef)::Bool
    return fn.f === Core.setfield! || fn.f === Base.setindex! ||
           fn.f === Core.memoryrefset! || fn.f === Base.fill! || fn.f === Base.copyto!
end

function _collect_ssa_types!(ssa_types::TypeMap, block::Block)
    IRStructurizer.walk(block) do inst, _
        ssa_types[inst.ssa_idx] = TypeRef(inst[:type]).type
    end
    return nothing
end

function _collect_used_values!(out::Set{IRRef}, o::Operand)
    v = unwrap(o)
    if v isa Constant
        x = _statement(v.value)
        x isa Operand || _collect_used_values!(out, x)
    else
        push!(out, v)
    end
    return nothing
end
function _collect_used_values!(out::Set{IRRef}, @nospecialize(x::Statement))
    if x isa Operand
        _collect_used_values!(out, x)
    elseif x isa PiNode
        _collect_used_values!(out, Operand(x.val))
    elseif x isa Expr
        for a in _operands(x.args)
            _collect_used_values!(out, a)
        end
    elseif x isa ControlFlowOp
        if x isa IfOp
            _collect_used_values!(out, Operand(x.condition))
        elseif x isa ForOp
            _collect_used_values!(out, Operand(x.lower))
            _collect_used_values!(out, Operand(x.upper))
            _collect_used_values!(out, Operand(x.step))
            for v in _operands(x.init_values)
                _collect_used_values!(out, v)
            end
        elseif x isa Union{WhileOp,LoopOp}
            for v in _operands(x.init_values)
                _collect_used_values!(out, v)
            end
        end
        _walk_child_blocks(b -> _collect_block_used_values!(out, b), x)
    end
end

function _collect_block_used_values!(out::Set{IRRef}, block::Block)
    for inst in instructions(block)
        _collect_used_values!(out, _statement(inst))
    end
    term = terminator(block)
    if term isa YieldOp || term isa ContinueOp || term isa BreakOp
        for v in _operands(term.values)
            _collect_used_values!(out, v)
        end
    elseif term isa ConditionOp
        _collect_used_values!(out, Operand(term.condition))
        for v in _operands(term.args)
            _collect_used_values!(out, v)
        end
    elseif term isa ReturnNode && isdefined(term, :val)
        _collect_used_values!(out, Operand(term.val))
    end
end

# Values defined anywhere inside `block`, nested regions included
function _collect_block_defs!(out::Set{IRRef}, block::Block)
    union!(out, block.args)
    for inst in instructions(block)
        push!(out, SSAValue(inst.ssa_idx))
        x = _statement(inst)
        x isa ForOp && push!(out, x.iv_arg)
        x isa ControlFlowOp && _walk_child_blocks(b -> _collect_block_defs!(out, b), x)
    end
    return out
end

# Active values used inside `blocks` but defined outside of them: the reverse of a control-flow operation
# takes their adjoints as inputs and returns the updated ones
function _outer_active_values(analysis::AnalysisResult, blocks::Block...)
    used, defs = Set{IRRef}(), Set{IRRef}()
    for block in blocks
        _collect_block_used_values!(used, block)
        _collect_block_defs!(defs, block)
    end
    return IRRef[u
                 for u in used
                 if !(u in defs) &&
                    _orig_activity(Operand(u), analysis) in (ACT_ACTIVE, ACT_MIXED)]
end

#=============================================================================
 Rule / Primitive Dispatch Helpers
=============================================================================#

function _safe_resolve_call_rule(
        fn::FuncRef, argtypes::TypeRef, config::IRDiffConfig)::Symbol
    if fn.f === nothing
        return :recurse
    end
    return resolve_call_rule(fn, argtypes, config)
end

function _emit_prim_unary_rev!(
        rev_b::SCIBuilder,
        rev_block::Block,
        fn::FuncRef,
        rx::Operand,
        ry::Operand,
        dy::Operand,
        x_typ::TypeRef
)
    # A conversion does not need the number itself, which may not be recorded
    C = TypeRef(cotangent_type(x_typ.type))
    fn.f isa Type && C.type !== Nothing &&
        return emit!(rev_b, rev_block, Expr(:call, convert, C.type, _raw(dy)), C)
    pur = getfield(@__MODULE__, :prim_unary_rev)
    sample = Operand(_zero_or_sample(TypeRef(widen_type(x_typ.type))))
    if applicable(pur, fn.f, _raw(_is_ref(rx) ? sample : rx),
        _raw(_is_ref(dy) ? sample : dy))
        return emit!(
            rev_b, rev_block,
            Expr(:call, GlobalRef(IRDiff, :prim_unary_rev), fn.f, _raw(rx), _raw(dy)),
            TypeRef(cotangent_type(x_typ.type)))
    end
    return emit!(
        rev_b, rev_block,
        Expr(:call, GlobalRef(IRDiff, :prim_unary_rev), fn.f, _raw(rx), _raw(ry), _raw(dy)),
        TypeRef(cotangent_type(x_typ.type)))
end

function _emit_prim_binary_rev!(
        rev_b::SCIBuilder,
        rev_block::Block,
        fn::FuncRef,
        rx1::Operand,
        rx2::Operand,
        ry::Operand,
        dy::Operand,
        t1::TypeRef,
        t2::TypeRef
)
    out_t = TypeRef(Tuple{cotangent_type(t1.type),cotangent_type(t2.type)})
    pbr = getfield(@__MODULE__, :prim_binary_rev)
    if _is_boxed_number(t1) || _is_boxed_number(t2)
        # The operands may have different types (`BigFloat` and `Float64`)
        return emit!(rev_b, rev_block,
            Expr(:call, GlobalRef(IRDiff, :_mixed_binary_rev),
                out_t.type, fn.f, _raw(rx1), _raw(rx2), _raw(dy)), out_t)
    end
    # Prefer 4-arg (fn, x1, x2, dy) if method matches
    if hasmethod(pbr, Tuple{Core.Typeof(fn.f),widen_type(t1.type),widen_type(t2.type),Any})
        return emit!(rev_b, rev_block,
            Expr(:call, GlobalRef(IRDiff, :prim_binary_rev),
                fn.f, _raw(rx1), _raw(rx2), _raw(dy)), out_t)
    end
    return emit!(rev_b, rev_block,
        Expr(:call, GlobalRef(IRDiff, :prim_binary_rev),
            fn.f, _raw(rx1), _raw(rx2), _raw(ry), _raw(dy)), out_t)
end

function _zero_or_sample(T::TypeRef)
    return T.type <: Number ? _zero_of(T.type) : nothing
end

#=============================================================================
 Forward + Reverse Block Differentiation Context
=============================================================================#

# A continue feeds the next iteration. A break feeds the enclosing expression,
# whose results can differ from the carries in both number and type.
struct _LoopAdjoints
    backedge::Vector{Operand}
    exits::Vector{Operand}
end

# How to compute a value again in the reverse pass instead of recording it
struct _RematGetfield
    obj::Operand                           # an `Argument`
    field::Operand                         # an `Int` or a `QuoteNode`
    type::TypeRef
    shadow_type::Union{Nothing,TypeRef}    # `nothing` without a shadow
end
struct _RematGetindex
    array::Operand                         # an `Argument` or an `SSAValue`
    indices::Vector{Operand}
    type::TypeRef
end
struct _RematOp                         # like `i + 1`
    fn::FuncRef
    args::Vector{Operand}
    type::TypeRef
end

struct DiffContext
    orig_sci::StructuredIRCode
    analysis::AnalysisResult
    arg_types::TypeList
    shadow_types::TypeList
    ssa_types::TypeMap
    config::IRDiffConfig
    world::UInt
    # Slots allocated per original SSA / BlockArg / ControlFlowOp
    tbr_slots::Dict{Int,TypedIndex}          # orig ssa_idx => (slot_id, eltype)
    barg_tbr_slots::Dict{Int,TypedIndex}     # orig barg_id => (slot_id, eltype)
    shadow_tbr_slots::Dict{Int,TypedIndex}   # orig ssa_idx => (slot_id, shadow_type)
    ow_shadow_slots::Dict{Int,TypedIndex}    # same, for the shadow of the overwritten element
    ow_slots::Dict{Int,TypedIndex}           # orig ssa_idx => (slot_id, eltype)
    cond_slots::Dict{Int,Int}                     # orig IfOp ssa_idx => slot_id
    for_slots::Dict{Int,Tuple{Int,Int,Int}}     # orig ForOp ssa_idx => (lo_slot, n_slot, st_slot), 0: literal
    revolve_ckpt_slots::Dict{Int,TypedIndex} # orig ForOp ssa_idx => (ckpt_slot, state_t)
    while_slots::Dict{Int,Int}                    # orig WhileOp ssa_idx => k_slot
    loop_slots::Dict{Int,Tuple{Int,Int}}         # orig LoopOp ssa_idx => (cnt_slot, tag_slot)
    rule_tape_slots::Dict{Int,TypedIndex}    # orig ssa_idx => (slot_id, tape_type)
    sub_plan_cache::Dict{Int,CompiledADPlan}      # orig ssa_idx => CompiledADPlan
    # Read-only getindex rematerialization metadata
    index::_AnalysisIndex
    remat_safe_args::Set{Int}
    remat_getfield::Dict{Int,_RematGetfield}           # by orig ssa_idx
    remat_getindex::Dict{Int,_RematGetindex}
    remat_ops::Dict{Int,_RematOp}
    remat_seen::Vector{Int}  # scratch for a bounded walk of the expression DAG
    bc_arg_tuples::Set{Int}                            # tuples holding the arguments of a `Broadcasted`
    plain_broadcasts::Set{Int}                         # `Broadcasted` differentiated as ordinary structs
    rev_needed::Set{Int}                               # values needed by the reverse of their own block
    barg_shadow_slots::Dict{Int,TypedIndex}        # orig barg_id => (slot_id, shadow_type)
    constant_slots::Dict{Int,TypedIndex}               # orig ssa_idx => constant memory that it overwrites
    copy_slots::Dict{Int,Int}                          # orig `copyto!` ssa_idx => slot of the number of elements
end

function _collect_remat_safe_args(sci::StructuredIRCode, analysis::AnalysisResult,
        index::_AnalysisIndex, aliased::Bool)::Set{Int}
    n_args = length(sci.argtypes)
    escaped = index.memory.escaped
    # A write through another argument can invalidate an otherwise read-only load.
    aliased && any(_is_arg_key, analysis.written_roots) && return Set{Int}()
    safe = Set{Int}()
    for k in 1:n_args
        if !(_arg_key(k) in analysis.mutated_roots) &&
           !(_arg_key(k) in analysis.written_roots) && !(k in escaped)
            push!(safe, k)
        end
    end
    return safe
end

@inline function _is_remat_index(ctx::DiffContext, a::Operand)::Bool
    if _raw(a) isa BlockArgument
        return _id(a) in ctx.index.ivs
    elseif _raw(a) isa Argument
        return _id(a) in ctx.remat_safe_args
    elseif _raw(a) isa SSAValue
        return haskey(ctx.remat_ops, _id(a)) && ctx.remat_ops[_id(a)].type.type === Int
    elseif _raw(a) isa Expr || _raw(a) isa PiNode
        return false
    else
        # Literal constant (Int, CartesianIndex, etc.)
        return isbitstype(typeof(_raw(a)))
    end
end

@inline function _is_remat_getfield(
        ctx::DiffContext,
        obj::Operand,
        fld::Operand,
        obj_typ::TypeRef,
        typ::TypeRef,
        reshape_sh::Bool
)::Bool
    reshape_sh && return false
    _raw(obj) isa Argument || return false
    (_id(obj) in ctx.remat_safe_args) || return false
    (_raw(fld) isa Int || _raw(fld) isa QuoteNode) || return false
    ot = TypeRef(widen_type(obj_typ.type))
    (ot.type isa DataType && !ismutabletype(ot.type)) || return false
    return true
end

function _remat_getfield!(
        ctx::DiffContext, b::SCIBuilder, block::Block, am::AdjointMap, id::Int)
    orig = SSAValue(id)
    (; obj, field, type, shadow_type) = ctx.remat_getfield[id]
    if !haskey(am.val_map, orig)
        am.val_map[orig] = Operand(emit!(
            b, block, Expr(
                :call, Core.getfield, _raw(resolve_val(am, obj)), _raw(field)),
            type))
    end
    if shadow_type !== nothing && !haskey(am.shadows, orig)
        obj_sh = get_shadow(am, obj)
        if _raw(obj_sh) !== nothing
            am.shadows[orig] = Operand(emit!(
                b, block, Expr(:call, Core.getfield, _raw(obj_sh), _raw(field)),
                shadow_type))
        end
    end
    return am.val_map[orig]
end

@inline function _is_remat_getindex(
        ctx::DiffContext,
        fn::FuncRef,
        args::Vector{Operand},
        typ::TypeRef,
        act::ActivityKind
)::Bool
    fn.f === Base.getindex || return false
    length(args) >= 2 || return false
    act == ACT_ACTIVE || return false
    isbitstype(typ.type) || return false
    arr = args[1]
    ok_arr = (_raw(arr) isa Argument && (_id(arr) in ctx.remat_safe_args)) ||
             (_raw(arr) isa SSAValue && haskey(ctx.remat_getfield, _id(arr)))
    ok_arr || return false
    # Custom indexing can have effects even when no array is written.
    _orig_type(arr, ctx.arg_types, ctx.ssa_types).type <: Array || return false
    for k in 2:length(args)
        _orig_type(args[k], ctx.arg_types, ctx.ssa_types).type === Int || return false
        _is_remat_index(ctx, args[k]) || return false
    end
    return true
end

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
    return _raw(a) isa BlockArgument && _id(a) in ctx.index.ivs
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
        res = emit!(b, block, Expr(:call, fn.f, _raws(vals)...), type)
        am.val_map[a] = Operand(res)
        return Operand(res)
    end
    return resolve_val(am, a)
end

# Whether the call may write in differentiated memory: its result does not say it (`push!` and the functions that modify
# a dictionary give `nothing` once rewritten), and its reverse must run all the same
function _modifies_memory(ctx::DiffContext, idx::Int, fn::FuncRef)::Bool
    return _is_mutating_builtin(fn) || _has_known_targets(fn) ||
           idx in ctx.analysis.mutating_calls || idx in ctx.analysis.overwritten_stmts
end

# Constant memory that the reverse of an earlier statement reads: its content is recorded before it is overwritten
function _save_constants!(ctx::DiffContext, fwd_b::SCIBuilder, am::AdjointMap, idx::Int,
        @nospecialize(stmt::Statement), block::Block)
    call = _extract_call(stmt)
    targets = Operand[]
    for t in ctx.analysis.constant_overwrites[idx]
        push!(targets, resolve_val(am, t))
    end
    save = call.fn.f === Core.memoryrefset! ? _save_element :
           call.fn.f === _push! ? _save_length : _save_memory
    types = _map_types(
        t -> widen_type(_orig_type(t, ctx.arg_types, ctx.ssa_types).type),
        ctx.analysis.constant_overwrites[idx])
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
    !(isbitstype(T.type) || T.type <: Union{Type,Symbol,String,Module,Number})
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
    S === T && return :sh
    args = Any[]
    for i in 1:fieldcount(T)
        ft = fieldtype(T, i)
        if S <: NamedTuple && fieldtype(S, i) !== Nothing
            push!(args, :(getfield(sh, $i)))
        elseif is_inactive_type(ft)
            push!(args, :(getfield(x, $i)))
        else
            push!(args, :(zero_rgrad($ft)))
        end
    end
    return Expr(:new, T, args...)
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
        vals = Any[ft_c[i] === Nothing ? :nothing : :(getfield(sh, $(QuoteNode(names[i]))))
                   for i in 1:length(names)]
        return :(NamedTuple{$names}($(Expr(:tuple, vals...))))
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
        index,
        remat_safe_args,
        Dict{Int,_RematGetfield}(),
        Dict{Int,_RematGetindex}(),
        Dict{Int,_RematOp}(),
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

#=============================================================================
 Shadows through control flow

 Arrays (and structs that contain some) are differentiated through their shadow. A region that passes such a
 value on must pass its shadow too: each control-flow operation gets additional outputs and loop variables,
 placed after the original ones.
=============================================================================#

# (position, shadow type) of the outputs of a region that have a shadow
const ShadowOuts = Vector{TypedIndex}

# What the terminators of the blocks being emitted must append. A `break` may carry more values than the loop
# has results (`n_brk`): the shadows directly follow the results.
struct RegionOuts
    yield::ShadowOuts
    cont::ShadowOuts
    brk::ShadowOuts
    n_brk::Int
end
RegionOuts() = RegionOuts(ShadowOuts(), ShadowOuts(), ShadowOuts(), typemax(Int))

function _shadow_outs(
        ctx::DiffContext, types::TypeList, lists::Vector{Vector{Operand}})::ShadowOuts
    outs = ShadowOuts()
    for k in eachindex(types)
        act = ACT_CONST
        for vals in lists
            k <= length(vals) && !_is_undef(vals[k]) || continue
            act = join_activity(act, _orig_activity(vals[k], ctx.analysis))
        end
        (act == ACT_DUPLICATED || act == ACT_MIXED) || continue
        T = TypeRef(shadow_type_for_arg(types[k], act))
        T.type === Nothing || push!(outs, TypedIndex(k, T.type))
    end
    return outs
end

# Shadow of `v`; values that do not depend on the differentiated arguments get a fresh one
function _shadow_value!(
        fwd_b::SCIBuilder, block::Block, am::AdjointMap, v::Operand, T::TypeRef)
    _raw(v) isa Undef && return Operand(_undef_output!(fwd_b, block, T))
    sh = get_shadow(am, v)
    _raw(sh) === nothing || return sh
    fn = _activity(T.type) == ACT_MIXED ? :extract_fshadow : :make_shadow
    return Operand(emit!(
        fwd_b, block, Expr(:call, GlobalRef(IRDiff, fn), _raw(resolve_val(am, v))), T))
end

# A variable that is not assigned yet. The tape records loop variables, and reading an undefined value is
# undefined behavior: use an arbitrary one instead (an empty array for arrays).
function _undef_output!(fwd_b::SCIBuilder, block::Block, T::TypeRef)
    _has_placeholder(T.type) ?
    emit!(fwd_b, block,
        Expr(:call, GlobalRef(IRDiff, :_arbitrary_value), T.type), T) : Undef(T.type)
end

_operand_lists(lists...)::Vector{Vector{Operand}} = Vector{Operand}[_operands(l)
                                                                    for l in lists]

# Whether the loop variable `k` may be undefined, in which case it cannot be recorded
function _maybe_undef(T::TypeRef, k::Int, lists::Vector{Vector{Operand}})
    T = TypeRef(widen_type(T.type))
    _has_placeholder(T.type) && return false
    return any(vals -> k <= length(vals) && _is_undef(vals[k]), lists)
end

function _with_shadows!(
        fwd_b::SCIBuilder, block::Block, am::AdjointMap, vals::Vector{Operand}, outs::ShadowOuts)
    out = Operand[]
    for v in vals
        push!(out,
            _raw(v) isa Undef ?
            Operand(_undef_output!(fwd_b, block, TypeRef(widen_type(_barg_type(v).type)))) :
            resolve_val(am, v))
    end
    for (k, T) in outs
        push!(out, _shadow_value!(fwd_b, block, am, vals[k], T))
    end
    return out
end

function _with_shadow_types(typ::TypeRef, outs::ShadowOuts)
    isempty(outs) ? typ.type :
    Tuple{_params(typ.type)...,
        (T.type for (_, T) in outs)...}
end

function _bind_shadow_results!(fwd_b::SCIBuilder, block::Block, am::AdjointMap, idx::Int,
        res::Operand, n::Int, outs::ShadowOuts)
    isempty(outs) && return nothing
    d = Dict{Int,Operand}()
    for (j, (k, T)) in enumerate(outs)
        d[k] = Operand(emit_getfield!(fwd_b, block, res, n + j, T))
    end
    am.cf_shadows[idx] = d
    return nothing
end

# Loop variables holding the shadows of `args`, recorded at the start of each iteration
function _bind_shadow_args!(
        ctx::DiffContext, fwd_b::SCIBuilder, block::Block, am::AdjointMap,
        args::Vector{BlockArgument}, outs::ShadowOuts, record::Bool,
        lists::Vector{Vector{Operand}})
    new = BlockArgument[]
    for (k, T) in outs
        ba = next_barg!(fwd_b, T)
        push!(new, ba)
        am.shadows[args[k]] = Operand(ba)
        (record && !_maybe_undef(T, k, lists)) || continue
        id = args[k].id
        haskey(ctx.barg_shadow_slots, id) || (ctx.barg_shadow_slots[id] = TypedIndex(
            add_slot!(fwd_b.tape_layout, T, :shadow_alias), T.type))
        slot = ctx.barg_shadow_slots[id].index
        emit_push!(fwd_b, block, slot, T, Operand(ba))
    end
    return new
end

# Read back the loop variables of one iteration and their shadows
function _pop_block_args!(
        ctx::DiffContext, rev_b::SCIBuilder, block::Block, am::AdjointMap, args)
    for ba in reverse(args)
        if haskey(ctx.barg_tbr_slots, ba.id)
            slot, et = ctx.barg_tbr_slots[ba.id]
            am.val_map[ba] = Operand(emit_pop!(rev_b, block, slot, et))
        end
        if haskey(ctx.barg_shadow_slots, ba.id)
            slot, et = ctx.barg_shadow_slots[ba.id]
            am.shadows[ba] = Operand(emit_pop!(rev_b, block, slot, et))
        end
    end
    return nothing
end

function _ensure_tbr_slot!(
        ctx::DiffContext, fwd_b::SCIBuilder, ssa_idx::Int, eltype::TypeRef)
    eltype = TypeRef(widen_type(eltype.type))
    if haskey(ctx.tbr_slots, ssa_idx)
        return ctx.tbr_slots[ssa_idx]
    end
    slot = add_slot!(fwd_b.tape_layout, eltype, :value)
    entry = TypedIndex(slot, eltype.type)
    ctx.tbr_slots[ssa_idx] = entry
    return entry
end

function _ensure_shadow_tbr_slot!(ctx::DiffContext, fwd_b::SCIBuilder, ssa_idx::Int,
        sh_type::TypeRef; kind::Symbol = :shadow_alloc)
    sh_type = TypeRef(widen_type(sh_type.type))
    if haskey(ctx.shadow_tbr_slots, ssa_idx)
        return ctx.shadow_tbr_slots[ssa_idx]
    end
    slot = add_slot!(fwd_b.tape_layout, sh_type, kind)
    entry = TypedIndex(slot, sh_type.type)
    ctx.shadow_tbr_slots[ssa_idx] = entry
    return entry
end

# Only an unaliased scratch array can be reused across prepared executions.
# Count every use, including region terminators. A used setindex! result would
# introduce an alias that we do not track here.
function _local_result_buffer(block::Block, idx::Int)::Bool
    key = _ssa_key(idx)
    uses = 0
    reduced = false
    for region in IRStructurizer.eachblock(block)
        body = region.body
        for j in eachindex(body.stmts)
            stmt = _statement(body.stmts[j])
            call = _extract_call(stmt)
            if _array_reduction(call, key)
                uses += 1
                reduced = true
                continue
            end
            isempty(call.args) && continue
            _ir_key(call.args[1]) === key || continue
            if call.fn.f === Core.getfield && length(call.args) == 2 &&
               _raw(call.args[2]) isa QuoteNode && _quote_value(call.args[2]) === :size
                uses += 1
            elseif _is_entry_call(stmt, true)
                _count_uses(block, _ssa_key(body.ssa_idxes[j])) == 0 || return false
                uses += 1
            else
                return false
            end
        end
    end
    return reduced && uses == _count_uses(block, key)
end

# Only reuse a broadcast destination if the array cannot escape to the caller.
function _reduced_broadcast(block::Block, idx::Int, tt::TypeRef, typ::TypeRef)::Bool
    typ.type <: Array{<:Base.IEEEFloat} && Base.isconcretetype(typ.type) || return false
    tt.type <: Tuple{Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle}} ||
        return false
    key = _ssa_key(idx)
    for inst in instructions(block)
        call = _extract_call(_statement(inst))
        call.fn.f === sum && length(call.args) == 1 && _ir_key(call.args[1]) === key ||
            continue
        return _count_uses(block, key) == 1
    end
    return false
end

function _emit_alloc_shadow!(ctx::DiffContext, b::SCIBuilder, block::Block,
        idx::Int, x::SSAValue, typ::TypeRef, sh_t::TypeRef, act::ActivityKind, record::Bool)
    slot = record ? _ensure_shadow_tbr_slot!(ctx, b, idx, sh_t).index : 0
    if record && act == ACT_DUPLICATED && typ.type === sh_t.type &&
       Base.isconcretetype(sh_t.type) && sh_t.type <: _ScratchArray
        stk = emit_get_stack!(b, block, slot, sh_t)
        return emit!(b, block, Expr(:call, _acquire_shadow!, stk, x), sh_t)
    end
    f = act == ACT_DUPLICATED ? make_shadow : extract_fshadow
    sh = emit!(b, block, Expr(:call, f, x), sh_t)
    record && emit_push!(b, block, slot, sh_t, Operand(sh))
    return sh
end

function _ensure_barg_tbr_slot!(
        ctx::DiffContext, fwd_b::SCIBuilder, barg_id::Int, eltype::TypeRef)
    eltype = TypeRef(widen_type(eltype.type))
    if haskey(ctx.barg_tbr_slots, barg_id)
        return ctx.barg_tbr_slots[barg_id]
    end
    slot = add_slot!(fwd_b.tape_layout, eltype, :value)
    entry = TypedIndex(slot, eltype.type)
    ctx.barg_tbr_slots[barg_id] = entry
    return entry
end

#=============================================================================
 Forward Pass Emitter
=============================================================================#

function _needs_tbr_push(
        ctx::DiffContext,
        ssa_idx::Int,
        typ::TypeRef,
        extra_tbr::Set{Int}
)::Bool
    wt = TypeRef(widen_type(typ.type))
    (wt.type === Nothing || isbitstype(wt.type) && sizeof(wt.type) == 0) && return false
    (ssa_idx in ctx.analysis.tbr_ssas || ssa_idx in extra_tbr) && return true
    # The analysis is exact for numbers; rules may need any array or struct that they were called with
    return ssa_idx in ctx.rev_needed && (_holds_memory(wt) || _is_boxed_number(wt)) &&
           !(wt.type <: Union{Core.GenericMemory,Core.GenericMemoryRef})
end

"""
Determine which SSA values defined inside `block` are needed as primal values during
the reverse pass of `block` (or its child ControlFlowOps).
"""
function _compute_block_primal_needs(
        ctx::DiffContext,
        block::Block,
        outer_needed::Set{Int}
)::Tuple{Dict{Int,Vector{Int}},Set{Int}}
    # Returns:
    # 1. pop_before_stmt: stmt_idx (or typemax(Int) for terminator) => list of ssa_idx to pop BEFORE reversing that stmt
    # 2. local_tbr: set of ssa_idx defined in this block that must be pushed on tape in fwd
    insts = collect(instructions(block))
    def_pos = Dict{Int,Int}()
    for (pos, inst) in enumerate(insts)
        def_pos[inst.ssa_idx] = pos
    end

    # Track last forward position (in 1..length(insts)+1) where each local SSA is needed in reverse
    last_use = Dict{Int,Int}()
    needed_all = Set{Int}()
    for id in outer_needed
        push!(needed_all, id)
    end

    term_pos = length(insts) + 1
    term = terminator(block)
    if term isa YieldOp || term isa ContinueOp || term isa BreakOp
        for v in _operands(term.values)
            _raw(v) isa SSAValue && push!(needed_all, _id(v))
        end
    elseif term isa ConditionOp
        for v in _operands(term.args)
            _raw(v) isa SSAValue && push!(needed_all, _id(v))
        end
    elseif term isa ReturnNode && isdefined(term, :val)
        val = Operand(term.val)
        _raw(val) isa SSAValue && push!(needed_all, _id(val))
    end

    # Walk forward positions and record reverse operand requirements per statement
    for (pos, inst) in enumerate(insts)
        idx = inst.ssa_idx
        idx in ctx.analysis.dead_throw_ssas && continue
        stmt = _statement(inst)
        act = _orig_activity(Operand(SSAValue(idx)), ctx.analysis)

        if stmt isa ControlFlowOp
            stmt isa IfOp && _is_inactive_if(ctx, idx, stmt) && continue
            sub_used = Set{IRRef}()
            _collect_used_values!(sub_used, stmt)
            for u in sub_used
                if u isa SSAValue
                    push!(needed_all, u.id)
                    if haskey(def_pos, u.id)
                        last_use[u.id] = max(get(last_use, u.id, 0), pos)
                    end
                end
            end
        elseif stmt isa PiNode
            a = Operand(stmt.val)
            if _raw(a) isa SSAValue
                aa = _orig_activity(a, ctx.analysis)
                if aa == ACT_DUPLICATED || aa == ACT_MIXED
                    push!(needed_all, _id(a))
                    if haskey(def_pos, _id(a))
                        last_use[_id(a)] = max(get(last_use, _id(a), 0), pos)
                    end
                end
            end
        else
            (; fn, args) = _extract_call(stmt)
            if idx in ctx.bc_arg_tuples && any(a -> _is_active_scalar(ctx, a), args)
                last_use[idx] = max(get(last_use, idx, 0), pos)
            end
            need_args = act != ACT_CONST || _modifies_memory(ctx, idx, fn)
            if need_args
                @inline function _record_need!(a::Operand)
                    # A mutating call may need an inactive loop carry, e.g.
                    # the destination offset of copyto! inside stack. Only
                    # counted induction variables are reconstructed in reverse.
                    if _raw(a) isa BlockArgument && !(_id(a) in ctx.index.ivs)
                        push!(ctx.analysis.tbr_blockargs, _id(a))
                    elseif _raw(a) isa SSAValue
                        push!(needed_all, _id(a))
                        if haskey(def_pos, _id(a))
                            last_use[_id(a)] = max(get(last_use, _id(a), 0), pos)
                        end
                    end
                end

                if fn.f === Base.add_float || fn.f === Base.sub_float ||
                   fn.f === Base.neg_float ||
                   fn.f === Base.fpext || fn.f === Base.fptrunc ||
                   fn.f === Base.real || fn.f === Base.imag || fn.f === Base.conj ||
                   fn.f === Base.complex ||
                   fn.f === Float64 || fn.f === Float32 || fn.f === Float16 ||
                   fn.f === BigFloat ||
                   fn.f === Base.:+ || fn.f === Base.:-
                    # Purely linear in scalar arguments: only duplicated/mixed shadows needed
                    for a in args
                        aa = _orig_activity(a, ctx.analysis)
                        if aa == ACT_DUPLICATED || aa == ACT_MIXED
                            _record_need!(a)
                        end
                    end
                elseif (fn.f === Base.mul_float || fn.f === Base.:*) && length(args) == 2 &&
                       _orig_activity(args[1], ctx.analysis) != ACT_DUPLICATED &&
                       _orig_activity(args[1], ctx.analysis) != ACT_MIXED &&
                       _orig_activity(args[2], ctx.analysis) != ACT_DUPLICATED &&
                       _orig_activity(args[2], ctx.analysis) != ACT_MIXED
                    # Scalar bilinear product: need arg1 iff arg2 active, and arg2 iff arg1 active
                    _orig_activity(args[2], ctx.analysis) != ACT_CONST &&
                        _record_need!(args[1])
                    _orig_activity(args[1], ctx.analysis) != ACT_CONST &&
                        _record_need!(args[2])
                elseif (fn.f === Base.fma_float || fn.f === Base.muladd_float ||
                        fn.f === Base.fma || fn.f === Base.muladd) && length(args) == 3
                    _orig_activity(args[2], ctx.analysis) != ACT_CONST &&
                        _record_need!(args[1])
                    _orig_activity(args[1], ctx.analysis) != ACT_CONST &&
                        _record_need!(args[2])
                elseif fn.f === Core.tuple || fn.f === Core.getfield
                    fn.f === Core.getfield && _record_need!(args[2])
                    for a in args
                        # The outer broadcast already carries its nested trees and their shadows.
                        idx in ctx.bc_arg_tuples &&
                            _orig_type(a, ctx.arg_types, ctx.ssa_types).type <:
                            Base.Broadcast.Broadcasted &&
                            continue
                        aa = _orig_activity(a, ctx.analysis)
                        if aa == ACT_DUPLICATED || aa == ACT_MIXED
                            _record_need!(a)
                        end
                    end
                elseif fn.f === Base.setindex! && length(args) >= 3 &&
                       _is_array_type(TypeRef(widen_type(_orig_type(
                           args[1], ctx.arg_types, ctx.ssa_types).type)))
                    _record_need!(args[1])
                    va = _orig_activity(args[2], ctx.analysis)
                    if va == ACT_DUPLICATED || va == ACT_MIXED
                        _record_need!(args[2])
                    end
                    for k in 3:length(args)
                        _record_need!(args[k])
                    end
                elseif fn.f === Core.setfield! && length(args) >= 3
                    _record_need!(args[1])
                    _record_need!(args[2])
                    va = _orig_activity(args[3], ctx.analysis)
                    if va == ACT_DUPLICATED || va == ACT_MIXED
                        _record_need!(args[3])
                    end
                elseif _is_new_broadcasted(
                    ctx.plain_broadcasts, idx, stmt, _result_type(inst))
                    # Broadcasted is a pure wrapper; materialize consumes the outer tree + _BCShadow
                    nothing
                else
                    for a in args
                        _record_need!(a)
                    end
                    if (fn.f === Base.maximum || fn.f === Base.minimum ||
                        fn.f === LinearAlgebra.det) &&
                       length(args) == 1 && act == ACT_ACTIVE
                        _record_need!(Operand(SSAValue(idx)))
                    end
                end
            end
        end
    end

    # Ensure any outer_needed local SSA is also popped at terminator
    for id in outer_needed
        if haskey(def_pos, id)
            last_use[id] = max(get(last_use, id, 0), term_pos)
        end
    end

    local_tbr = Set{Int}()
    pop_before_pos = Dict{Int,Vector{Int}}()
    for (id, dpos) in def_pos
        typ = TypeRef(widen_type(get(ctx.ssa_types, id, Any)))
        (typ.type === Nothing || (isbitstype(typ.type) && sizeof(typ.type) == 0)) &&
            continue
        if (id in ctx.analysis.tbr_ssas) || haskey(last_use, id)
            # Note: skip Core.getfield on ControlFlowOp results if outer-level? No, if CF op yields it, keep it if needed!
            push!(local_tbr, id)
            use_p = get(last_use, id, dpos)
            vec = get!(pop_before_pos, use_p, Int[])
            push!(vec, id)
        elseif _orig_activity(Operand(SSAValue(id)), ctx.analysis) in (
            ACT_DUPLICATED, ACT_MIXED)
            # The reverse of the statement that defines an array reads its shadow
            push!(get!(pop_before_pos, dpos, Int[]), id)
        end
    end

    return (pop_before_pos, local_tbr)
end

# Whether a value of the abstract type `T` may carry a derivative
function _may_be_active(T::TypeRef)::Bool
    T.type isa Union &&
        return _may_be_active(TypeRef(T.type.a)) || _may_be_active(TypeRef(T.type.b))
    Base.isconcretetype(T.type) && return _activity(T.type) != ACT_CONST
    # A type of the user, too: its subtypes may hold numbers, and `_activity` does not look at them
    return !_inactive(T.type)
end

# A rule writes the derivative with respect to an array in its shadow: without it, it would be lost silently
function _check_shadows(ctx::DiffContext, am::AdjointMap, idx::Int,
        fn::FuncRef, args::Vector{Operand}, act::ActivityKind,
        dy::Operand)
    (act == ACT_CONST || fn.f === nothing || fn.f === Core.tuple ||
     _is_shadow_view(ctx, fn, args)) && return nothing
    _raw(dy) === nothing && _raw(get_shadow(am, Operand(SSAValue(idx)))) === nothing &&
        return nothing
    for a in args
        a_act = _orig_activity(a, ctx.analysis)
        (a_act == ACT_DUPLICATED || a_act == ACT_MIXED) &&
            _raw(get_shadow(am, a)) === nothing ||
            continue
        T = _orig_type(a, ctx.arg_types, ctx.ssa_types)
        shadow_type_for_arg(T, a_act) === Nothing && continue
        throw(ArgumentError("IRDiff reverse mode lost track of the derivative of an argument of type $(T.type) in \
            the call of `$(fn.f)`. Please report it as a bug."))
    end
    return nothing
end

# The activity of a value is deduced from its type: an abstract one would lose the derivative silently
function _check_nested_reverse(argtypes::TypeRef)
    any(T -> T.type isa Type && T.type <: Union{AutoIRDiff,ADPrep,CompiledADPlan},
        _params_from(argtypes.type, 1)) && throw(ArgumentError(
        "IRDiff does not support reverse mode over its own reverse mode. Use `AutoIRDiff()` alone or \
        `SecondOrder(AutoIRDiffForward(), AutoIRDiff())` for second derivatives, and `AutoIRDiffForward()` for a \
        derivative inside a function differentiated with `AutoIRDiff()`."))
    return nothing
end

function _check_result_type(
        ctx::DiffContext, fn::FuncRef, args::Vector{Operand}, typ::TypeRef, act::ActivityKind)
    (act != ACT_CONST || typ.type === Union{} || Base.isconcretetype(typ.type) ||
     fn.f isa Core.Builtin) && return nothing
    (fn.f === nothing || !any(a -> _orig_activity(a, ctx.analysis) != ACT_CONST, args)) &&
        return nothing
    argtypes = TypeRef(Tuple{_raw_types(_map_types(
        (a) -> _orig_type(a, ctx.arg_types, ctx.ssa_types).type, args))...})
    (!_may_be_active(typ) || is_enzyme_inactive(fn, argtypes)) && return nothing
    throw(ArgumentError("IRDiff reverse mode needs type-stable code: the call of `$(fn.f)` with arguments \
        $(argtypes.type) returns a value of type `$(typ.type)`. `@code_warntype` shows where the types are lost."))
end

# The reverse call can itself be differentiated. Keep the concrete annotations
# available to that pass, without assuming that Const{AbstractType} is the
# annotation constructed from a value of an abstract type.
function _annotation_type(@nospecialize(A), t::TypeRef)::TypeRef
    return Base.isdispatchelem(t.type) ? TypeRef(A{t.type}) : TypeRef(Any)
end

# A call that only modifies its arguments is active, but the `nothing` that it returns is not
function _return_annotation(
        ctx::DiffContext, act::ActivityKind, fn::FuncRef, args::Vector{Operand}, typ::TypeRef)
    # The compiler of Julia forgets the type of a result that is not used
    typ.type === Any && (typ = TypeRef(infer_return_type(fn,
        Tuple{_raw_types(_map_types(
            (a) -> _orig_type(a, ctx.arg_types, ctx.ssa_types).type,
            args))...}, ctx.world)))
    _inactive(typ.type) && return EnzymeCore.Const{typ.type}
    return act == ACT_ACTIVE ? EnzymeCore.Active{typ.type} :
           act == ACT_DUPLICATED ? EnzymeCore.Duplicated{typ.type} :
           EnzymeCore.Const{typ.type}
end

# Use the callee selected by inference for an invoke. For a call, look up the
# matching method in the plan's world only when a dual argument needs the check.
function _calls_number_method(call::CallParts, args::TypeRef, numbers::TypeRef, world::UInt)
    numbers.type === Union{} && return false
    owner = nothing
    for arg in _params_from(args.type, 1)
        arg.type isa DataType && arg.type <: numbers.type || continue
        if owner === nothing
            mi = call.mi
            if mi isa Core.CodeInstance
                mi = mi.def::Core.MethodInstance
            end
            if mi === nothing
                mi = resolve_method_instance(
                    Tuple{Core.Typeof(call.fn.f),_params(args.type)...}, world)
            end
            owner = (mi.def::Method).module
        end
        parentmodule(arg.type::DataType) === owner && return true
    end
    return false
end

function _differentiate_block_fwd!(
        ctx::DiffContext,
        fwd_b::SCIBuilder,
        am_fwd::AdjointMap,
        orig_block::Block,
        fwd_block::Block,
        extra_tbr::Set{Int};
        record_tbr::Bool = true,
        push_loop_tags_slot::Int = 0,
        outs::RegionOuts = RegionOuts()
)
    insts = collect(instructions(orig_block))
    cf_getfields = ctx.index.regions[orig_block].projections

    for inst in insts
        idx = inst.ssa_idx
        stmt = _statement(inst)
        typ = _result_type(inst)
        orig_ssa = SSAValue(idx)
        act = _orig_activity(Operand(orig_ssa), ctx.analysis)

        if idx in ctx.analysis.dead_throw_ssas
            fwd_stmt = _throw_stmt!(fwd_b, fwd_block, am_fwd, stmt)
            fwd_res = emit!(fwd_b, fwd_block, fwd_stmt, typ)
            am_fwd.val_map[orig_ssa] = Operand(fwd_res)
            continue
        end

        if stmt isa IfOp
            _diff_if_fwd!(ctx, fwd_b, am_fwd, idx, stmt, typ, fwd_block,
                cf_getfields, extra_tbr; record_tbr, push_loop_tags_slot, outs)
            continue
        elseif stmt isa ForOp
            _diff_for_fwd!(ctx, fwd_b, am_fwd, idx, stmt, typ, fwd_block,
                cf_getfields, extra_tbr; record_tbr)
            continue
        elseif stmt isa WhileOp
            _diff_while_fwd!(ctx, fwd_b, am_fwd, idx, stmt, typ, fwd_block,
                cf_getfields, extra_tbr; record_tbr)
            continue
        elseif stmt isa LoopOp
            _diff_loop_fwd!(ctx, fwd_b, am_fwd, idx, stmt, typ, fwd_block,
                cf_getfields, extra_tbr; record_tbr)
            continue
        elseif stmt isa PiNode
            fwd_val = emit!(
                fwd_b, fwd_block,
                PiNode(_raw(resolve_val(am_fwd, Operand(stmt.val))), stmt.typ), typ)
            am_fwd.val_map[orig_ssa] = Operand(fwd_val)
            if act == ACT_DUPLICATED || act == ACT_MIXED
                sh = get_shadow(am_fwd, Operand(stmt.val))
                if _raw(sh) !== nothing
                    sh_t = TypeRef(shadow_type_for_arg(typ, act))
                    if !(_builder_val_type(fwd_b, ctx, sh).type <: sh_t.type)
                        sh = Operand(emit!(
                            fwd_b, fwd_block,
                            Expr(:call, Core.typeassert, _raw(sh), sh_t.type), sh_t))
                    end
                    am_fwd.shadows[orig_ssa] = sh
                    if record_tbr && _needs_shadow_push(ctx, idx, extra_tbr)
                        sh_slot, _ = _ensure_shadow_tbr_slot!(
                            ctx, fwd_b, idx, sh_t; kind = :shadow_alias)
                        emit_push!(fwd_b, fwd_block, sh_slot, sh_t, sh)
                    end
                end
            end
            if record_tbr && _needs_tbr_push(ctx, idx, typ, extra_tbr)
                slot, et = _ensure_tbr_slot!(ctx, fwd_b, idx, typ)
                emit_push!(fwd_b, fwd_block, slot, et, Operand(fwd_val))
            end
            continue
        end

        haskey(ctx.analysis.constant_overwrites, idx) &&
            _save_constants!(ctx, fwd_b, am_fwd, idx, stmt, fwd_block)

        # Regular call / Expr / constant
        call = _extract_call(stmt)
        fn, fn_raw, args, is_invoke, mi = call.fn, call.callee, call.args, call.is_invoke,
        call.mi
        if fn.f === nothing && !(stmt isa Expr &&
             (stmt.head === :call || stmt.head === :invoke || stmt.head === :new))
            # Literal / QuoteNode / GlobalRef / SSA copy
            fwd_val = _remap_stmt_fwd(am_fwd, stmt)
            if fwd_val isa SSAValue || fwd_val isa Argument || fwd_val isa BlockArgument
                am_fwd.val_map[orig_ssa] = Operand(fwd_val)
                sh = get_shadow(am_fwd, Operand(stmt))
                _raw(sh) !== nothing && (am_fwd.shadows[orig_ssa] = sh)
                _raw(stmt) isa SSAValue && haskey(am_fwd.cf_shadows, _id(stmt)) &&
                    (am_fwd.cf_shadows[idx] = am_fwd.cf_shadows[_id(stmt)])
            else
                res = emit!(fwd_b, fwd_block, fwd_val, typ)
                am_fwd.val_map[orig_ssa] = Operand(res)
            end
            continue
        end

        # Check special operations
        if fn.f === Core.getfield && length(args) >= 2
            obj = args[1]
            fld = resolve_val(am_fwd, args[2])
            rest = Operand[resolve_val(am_fwd, a) for a in args[3:end]]
            if _raw(obj) isa SSAValue && haskey(cf_getfields, _id(obj)) && _raw(fld) isa Int
                # ControlFlowOp output already mapped or extract from cf_res
                cf_res = resolve_val(am_fwd, obj)
                fwd_res = emit_getfield!(fwd_b, fwd_block, cf_res, _int(fld), typ)
                am_fwd.val_map[orig_ssa] = Operand(fwd_res)
                cf_sh = _raw(obj) isa SSAValue ?
                        get(am_fwd.cf_shadows, _id(obj), nothing) : nothing
                if cf_sh !== nothing && haskey(cf_sh, _int(fld))
                    sh = cf_sh[_int(fld)]
                    am_fwd.shadows[orig_ssa] = sh
                    if record_tbr
                        sh_t = _builder_val_type(fwd_b, ctx, sh)
                        sh_slot, _ = _ensure_shadow_tbr_slot!(
                            ctx, fwd_b, idx, sh_t; kind = :shadow_alias)
                        emit_push!(fwd_b, fwd_block, sh_slot, sh_t, sh)
                    end
                end
            else
                fobj = FuncRef(_raw(resolve_val(am_fwd, obj)))
                fwd_res = emit!(
                    fwd_b, fwd_block,
                    Expr(:call, Core.getfield, fobj.f, _raw(fld), _raws(rest)...), typ)
                am_fwd.val_map[orig_ssa] = Operand(fwd_res)
                obj_sh = get_shadow(am_fwd, obj)
                obj_typ = _orig_type(obj, ctx.arg_types, ctx.ssa_types)
                reshape_sh = _raw(obj_sh) !== nothing &&
                             (act == ACT_DUPLICATED || act == ACT_MIXED) &&
                             typ.type <: Union{Tuple,NamedTuple} &&
                             _orig_activity(obj, ctx.analysis) == ACT_DUPLICATED
                remat_gf = record_tbr &&
                           _is_remat_getfield(ctx, obj, args[2], obj_typ, typ, reshape_sh)
                if _raw(obj_sh) !== nothing && (act == ACT_DUPLICATED || act == ACT_MIXED)
                    sh_t = TypeRef(shadow_type_for_arg(typ, act))
                    sh_res = emit!(
                        fwd_b, fwd_block,
                        Expr(:call, Core.getfield, _raw(obj_sh), _raw(fld), _raws(rest)...),
                        reshape_sh ? TypeRef(Any) : sh_t)
                    if reshape_sh
                        sh_res = emit!(fwd_b, fwd_block,
                            Expr(:call, GlobalRef(IRDiff, :_as_shadow), sh_res, Val(act)), sh_t)
                    end
                    am_fwd.shadows[orig_ssa] = Operand(sh_res)
                    if remat_gf
                        ctx.remat_getfield[idx] = _RematGetfield(
                            obj, args[2], typ, sh_t)
                    elseif record_tbr
                        sh_slot, _ = _ensure_shadow_tbr_slot!(
                            ctx, fwd_b, idx, sh_t; kind = :shadow_alias)
                        emit_push!(fwd_b, fwd_block, sh_slot, sh_t, Operand(sh_res))
                    end
                elseif remat_gf
                    ctx.remat_getfield[idx] = _RematGetfield(
                        obj, args[2], typ, nothing)
                end
            end
            if record_tbr && !haskey(ctx.remat_getfield, idx) &&
               _needs_tbr_push(ctx, idx, typ, extra_tbr) &&
               !(typ.type === Int && _raw(obj) isa SSAValue && _raw(fld) isa Int &&
                 haskey(cf_getfields, _id(obj)) && _index_select!(ctx, idx, obj, _int(fld)))
                slot, et = _ensure_tbr_slot!(ctx, fwd_b, idx, typ)
                emit_push!(fwd_b, fwd_block, slot, et, am_fwd.val_map[orig_ssa])
            end
            continue
        elseif fn.f === Core.setfield! && length(args) == 3
            s, fld, v = args[1], args[2], args[3]
            _is_dynamic_field(fld) && (fld = resolve_val(am_fwd, fld))
            fs = resolve_val(am_fwd, s)
            fv = resolve_val(am_fwd, v)
            is_ow = idx in ctx.analysis.overwritten_stmts
            if is_ow
                fwd_b.has_overwrites = true
            end
            st = _orig_type(s, ctx.arg_types, ctx.ssa_types)
            vt = _orig_type(v, ctx.arg_types, ctx.ssa_types)
            ds = get_shadow(am_fwd, s)
            if _is_memory_field(st, vt)
                dv = get_shadow(am_fwd, v)
                if _raw(ds) !== nothing
                    fwd_b.has_overwrites = true
                    _raw(dv) === nothing && (dv = Operand(emit!(
                        fwd_b, fwd_block, Expr(:call, make_shadow, _raw(fv)),
                        TypeRef(shadow_type_for_arg(vt, ACT_DUPLICATED)))))
                    act == ACT_CONST || (am_fwd.shadows[orig_ssa] = dv)
                    dv = _full_shadow!(fwd_b, fwd_block, fv, dv, vt)
                end
                FT = _stored_field_type(st, fld)
                old_t = TypeRef(Union{Nothing,Some{FT.type}})
                for (slots, o) in zip(
                    (ctx.ow_slots, ctx.ow_shadow_slots), Operand[fs, ds])
                    # The shadow is always restored: its cleanup must only reach the memory that it was created with
                    (slots === ctx.ow_slots ? is_ow : _raw(o) !== nothing) || continue
                    old = emit!(fwd_b, fwd_block,
                        Expr(:call, GlobalRef(IRDiff, :_saved_field),
                            _raw(o), _raw(fld), FT.type), old_t)
                    slot = add_slot!(fwd_b.tape_layout, old_t, :overwrite)
                    slots[idx] = TypedIndex(slot, old_t.type)
                    emit_push!(fwd_b, fwd_block, slot, old_t, Operand(old))
                end
                _raw(ds) === nothing || emit!(fwd_b, fwd_block,
                    Expr(:call, Core.setfield!, _raw(ds), _raw(fld), _raw(dv)), vt)
            elseif is_ow
                FT = _stored_field_type(st, fld)
                ft = FT.type === Any ? vt : FT
                old_v = emit!(
                    fwd_b, fwd_block, Expr(:call, Core.getfield, _raw(fs), _raw(fld)), ft)
                slot = add_slot!(fwd_b.tape_layout, ft, :overwrite)
                ctx.ow_slots[idx] = TypedIndex(slot, ft.type)
                emit_push!(fwd_b, fwd_block, slot, ft, Operand(old_v))
            end
            fwd_res = emit!(fwd_b, fwd_block,
                Expr(:call, Core.setfield!, _raw(fs), _raw(fld), _raw(fv)), typ)
            am_fwd.val_map[orig_ssa] = Operand(fwd_res)
            continue
        elseif _is_memory_element_access(ctx, fn, args, typ, act)
            fargs = Operand[resolve_val(am_fwd, a) for a in args]
            fwd_res = emit!(fwd_b, fwd_block, Expr(:call, fn.f, _raws(fargs)...), typ)
            am_fwd.val_map[orig_ssa] = Operand(fwd_res)
            parent_sh = get_shadow(am_fwd, args[1])
            sh_t = TypeRef(shadow_type_for_arg(typ, act))
            if _raw(parent_sh) !== nothing
                sh_res = emit!(
                    fwd_b, fwd_block,
                    Expr(:call, fn.f, _raw(parent_sh), _raws(fargs[2:end])...),
                    typ)
                sh_elem = if act == ACT_DUPLICATED
                    _partial_shadow!(fwd_b, fwd_block, Operand(sh_res), typ)
                else
                    # Reuse the stored array shadows without allocating fresh ones.
                    Operand(emit!(fwd_b, fwd_block,
                        Expr(:call, GlobalRef(IRDiff, :_fshadow_part), sh_res, sh_res), sh_t))
                end
                am_fwd.shadows[orig_ssa] = sh_elem
                if record_tbr && _needs_shadow_push(ctx, idx, extra_tbr)
                    sh_slot, _ = _ensure_shadow_tbr_slot!(
                        ctx, fwd_b, idx, sh_t; kind = :shadow_alias)
                    emit_push!(fwd_b, fwd_block, sh_slot, sh_t, sh_elem)
                end
            end
            if record_tbr && _needs_tbr_push(ctx, idx, typ, extra_tbr)
                slot, et = _ensure_tbr_slot!(ctx, fwd_b, idx, typ)
                emit_push!(fwd_b, fwd_block, slot, et, Operand(fwd_res))
            end
            continue
        elseif (fn.f === Base.setindex! && length(args) >= 3 ||
                fn.f === Core.memoryrefset! && length(args) >= 2) &&
               _is_memory_element(_orig_type(args[1], ctx.arg_types, ctx.ssa_types),
            _orig_type(args[2], ctx.arg_types, ctx.ssa_types))
            fA, fv = resolve_val(am_fwd, args[1]), resolve_val(am_fwd, args[2])
            fidxs = Operand[resolve_val(am_fwd, a) for a in args[3:end]]
            dA = get_shadow(am_fwd, args[1])
            vt = _orig_type(args[2], ctx.arg_types, ctx.ssa_types)
            dv = get_shadow(am_fwd, args[2])
            if _raw(dA) !== nothing && _raw(dv) === nothing
                dv = Operand(emit!(
                    fwd_b, fwd_block, Expr(:call, make_shadow, _raw(fv)),
                    TypeRef(shadow_type_for_arg(vt, ACT_DUPLICATED))))
            end
            _raw(dA) === nothing ||
                (dv = _full_shadow!(fwd_b, fwd_block, fv, dv, vt))
            # Always restored: the cleanup of a shadow must only reach the elements that it was created with
            for (slots, A) in zip(
                (ctx.ow_slots, ctx.ow_shadow_slots), Operand[fA, dA])
                _raw(A) === nothing && continue
                fwd_b.has_overwrites = true
                old_t = TypeRef(Union{Nothing,vt.type})
                old = emit!(fwd_b, fwd_block,
                    Expr(:call, GlobalRef(IRDiff, :_saved_element),
                        _raw(A), _raws(fidxs)...), old_t)
                slot = add_slot!(fwd_b.tape_layout, old_t, :overwrite)
                slots[idx] = TypedIndex(slot, old_t.type)
                emit_push!(fwd_b, fwd_block, slot, old_t, Operand(old))
            end
            am_fwd.val_map[orig_ssa] = Operand(emit!(
                fwd_b, fwd_block, Expr(:call, fn.f, _raw(fA), _raw(fv), _raws(fidxs)...), typ))
            if _raw(dA) !== nothing
                sh_res = emit!(fwd_b, fwd_block,
                    Expr(:call, fn.f, _raw(dA), _raw(dv), _raws(fidxs)...), typ)
                act == ACT_CONST || (am_fwd.shadows[orig_ssa] = Operand(sh_res))
            end
            continue
        elseif fn.f === Base.getindex && length(args) >= 2 &&
               _is_memory_array_type(TypeRef(widen_type(_orig_type(
                   args[1], ctx.arg_types, ctx.ssa_types).type)))
            fargs = Operand[resolve_val(am_fwd, a) for a in args]
            call_expr = is_invoke ?
                        Expr(
                :invoke, mi, _raw(resolve_val(am_fwd, fn_raw)), _raws(fargs)...) :
                        Expr(:call, Base.getindex, _raws(fargs)...)
            fwd_res = emit!(fwd_b, fwd_block, call_expr, typ, _inbounds_flag(inst))
            am_fwd.val_map[orig_ssa] = Operand(fwd_res)
            if act == ACT_DUPLICATED || act == ACT_MIXED
                sh_t = TypeRef(shadow_type_for_arg(typ, act))
                sh_fn = act == ACT_DUPLICATED ? make_shadow : extract_fshadow
                sh_res = emit!(fwd_b, fwd_block, Expr(:call, sh_fn, fwd_res), sh_t)
                am_fwd.shadows[orig_ssa] = Operand(sh_res)
                if record_tbr
                    sh_slot, _ = _ensure_shadow_tbr_slot!(
                        ctx, fwd_b, idx, sh_t; kind = :shadow_alloc)
                    emit_push!(fwd_b, fwd_block, sh_slot, sh_t, Operand(sh_res))
                end
            end
            if record_tbr && _is_remat_getindex(ctx, fn, args, typ, act)
                ctx.remat_getindex[idx] = _RematGetindex(
                    args[1], args[2:end], typ)
            elseif record_tbr && _needs_tbr_push(ctx, idx, typ, extra_tbr)
                slot, et = _ensure_tbr_slot!(ctx, fwd_b, idx, typ)
                emit_push!(fwd_b, fwd_block, slot, et, Operand(fwd_res))
            end
            continue
        elseif fn.f === Base.setindex! && length(args) >= 3 &&
               _is_array_type(TypeRef(widen_type(_orig_type(
                   args[1], ctx.arg_types, ctx.ssa_types).type)))
            A, v = args[1], args[2]
            idxs = args[3:end]
            fA = resolve_val(am_fwd, A)
            fv = resolve_val(am_fwd, v)
            fidxs = Operand[resolve_val(am_fwd, ix) for ix in idxs]
            is_ow = idx in ctx.analysis.overwritten_stmts
            if is_ow
                fwd_b.has_overwrites = true
                vt = _overwritten_type(ctx, args)
                read = _is_boxed_element(vt) ? GlobalRef(IRDiff, :_saved_number) :
                       GlobalRef(Base, :getindex)
                old_v = emit!(
                    fwd_b, fwd_block, Expr(:call, read, _raw(fA), _raws(fidxs)...),
                    vt, _inbounds_flag(inst))
                slot = add_slot!(fwd_b.tape_layout, vt, :overwrite)
                ctx.ow_slots[idx] = TypedIndex(slot, vt.type)
                emit_push!(fwd_b, fwd_block, slot, vt, Operand(old_v))
            end
            fwd_res = emit!(
                fwd_b, fwd_block,
                Expr(
                    :call, GlobalRef(Base, :setindex!), _raw(fA), _raw(fv), _raws(fidxs)...),
                typ, _inbounds_flag(inst))
            am_fwd.val_map[orig_ssa] = Operand(fwd_res)
            dest_sh = get_shadow(am_fwd, A)
            if _raw(dest_sh) !== nothing
                am_fwd.shadows[orig_ssa] = dest_sh
                if record_tbr && _needs_shadow_push(ctx, idx, extra_tbr)
                    sh_t = _builder_val_type(fwd_b, ctx, dest_sh)
                    sh_slot, _ = _ensure_shadow_tbr_slot!(
                        ctx, fwd_b, idx, sh_t; kind = :shadow_alias)
                    emit_push!(fwd_b, fwd_block, sh_slot, sh_t, dest_sh)
                end
            end
            continue
        elseif fn.f === Core.memoryrefset! && length(args) >= 2
            ref, v = args[1], args[2]
            rest = args[3:end]
            fref = resolve_val(am_fwd, ref)
            fv = resolve_val(am_fwd, v)
            frest = Operand[resolve_val(am_fwd, r) for r in rest]
            is_ow = idx in ctx.analysis.overwritten_stmts
            if is_ow
                fwd_b.has_overwrites = true
                vt = _overwritten_type(ctx, args)
                read = _is_boxed_element(vt) ? GlobalRef(IRDiff, :_saved_number) :
                       Core.memoryrefget
                old_v = emit!(
                    fwd_b, fwd_block, Expr(:call, read, _raw(fref), _raws(frest)...), vt)
                slot = add_slot!(fwd_b.tape_layout, vt, :overwrite)
                ctx.ow_slots[idx] = TypedIndex(slot, vt.type)
                emit_push!(fwd_b, fwd_block, slot, vt, Operand(old_v))
            end
            fwd_res = emit!(
                fwd_b, fwd_block,
                Expr(
                    :call, Core.memoryrefset!, _raw(fref), _raw(fv), _raws(frest)...), typ)
            am_fwd.val_map[orig_ssa] = Operand(fwd_res)
            continue
        elseif _is_shadow_view(ctx, fn, args)
            fargs = Operand[resolve_val(am_fwd, a) for a in args]
            fwd_res = emit!(
                fwd_b, fwd_block, Expr(:call, _raw(fn_raw), _raws(fargs)...), typ)
            am_fwd.val_map[orig_ssa] = Operand(fwd_res)
            parent_sh = get_shadow(am_fwd, args[1])
            if _raw(parent_sh) !== nothing
                sh_t = TypeRef(_duplicated_shadow_type(typ))
                if fn.f === Core.memoryrefnew || fn.f === Base.memoryref
                    sh_res = emit!(fwd_b, fwd_block,
                        Expr(:call, _raw(fn_raw), _raw(parent_sh), _raws(fargs[2:end])...), sh_t)
                elseif fn.f === Base.view
                    sh_res = emit!(fwd_b, fwd_block,
                        Expr(:call, _view_shadow, _raw(parent_sh), fwd_res,
                            _raws(fargs[2:end])...), sh_t)
                else
                    sh_res = emit!(fwd_b, fwd_block,
                        Expr(:call, make_shadow_for_view, _raw(parent_sh), fwd_res), sh_t)
                end
                am_fwd.shadows[orig_ssa] = Operand(sh_res)
                if record_tbr
                    sh_slot, _ = _ensure_shadow_tbr_slot!(
                        ctx, fwd_b, idx, sh_t; kind = :shadow_alias)
                    emit_push!(fwd_b, fwd_block, sh_slot, sh_t, Operand(sh_res))
                end
            end
            if record_tbr && _needs_tbr_push(ctx, idx, typ, extra_tbr)
                slot, et = _ensure_tbr_slot!(ctx, fwd_b, idx, typ)
                emit_push!(fwd_b, fwd_block, slot, et, Operand(fwd_res))
            end
            continue
        elseif fn.f === Core.tuple
            fargs = Operand[resolve_val(am_fwd, a) for a in args]
            fwd_res = emit!(fwd_b, fwd_block, Expr(:call, Core.tuple, _raws(fargs)...), typ)
            am_fwd.val_map[orig_ssa] = Operand(fwd_res)
            # Build parallel shadow tuple if any element has a shadow (for Broadcasted / array tuples)
            scalar_shadows = idx in ctx.bc_arg_tuples &&
                             any(a -> _is_active_scalar(ctx, a), args)
            has_any_sh = scalar_shadows ||
                         any(a -> _raw(get_shadow(am_fwd, a)) !== nothing, args) ||
                         (!(idx in ctx.bc_arg_tuples) &&
                          (act == ACT_DUPLICATED || act == ACT_MIXED))
            if has_any_sh
                sh_elems = Operand[]
                sh_elem_ts = TypeList()
                for a in args
                    sa = get_shadow(am_fwd, a)
                    if _raw(sa) !== nothing
                        push!(sh_elems, sa)
                        push!(sh_elem_ts, _builder_val_type(fwd_b, ctx, sa).type)
                    elseif scalar_shadows && _is_active_scalar(ctx, a)
                        T = TypeRef(Base.RefValue{cotangent_type(_orig_type(
                            a, ctx.arg_types, ctx.ssa_types).type)})
                        push!(sh_elems,
                            Operand(emit!(fwd_b, fwd_block,
                                Expr(:call, GlobalRef(IRDiff, :_scalar_accumulator),
                                    _raw(resolve_val(am_fwd, a))),
                                T)))
                        push!(sh_elem_ts, T.type)
                    else
                        T = _orig_type(a, ctx.arg_types, ctx.ssa_types)
                        T_act = idx in ctx.bc_arg_tuples ? ACT_CONST : _activity(T.type)
                        S = TypeRef(shadow_type_for_arg(T, T_act))
                        # An array without derivative next to one that has some: the type of the tuple asks for a shadow
                        push!(sh_elems,
                            S.type === Nothing ? Operand(nothing) :
                            Operand(emit!(fwd_b, fwd_block,
                                Expr(:call,
                                    T_act == ACT_MIXED ? extract_fshadow : make_shadow,
                                    _raw(resolve_val(am_fwd, a))), S)))
                        push!(sh_elem_ts, S.type)
                    end
                end
                sh_tup_t = TypeRef(Tuple{_raw_types(sh_elem_ts)...})
                sh_tup = emit!(
                    fwd_b, fwd_block, Expr(:call, Core.tuple, _raws(sh_elems)...), sh_tup_t)
                am_fwd.shadows[orig_ssa] = Operand(sh_tup)
                if record_tbr &&
                   (scalar_shadows || _needs_shadow_push(ctx, idx, extra_tbr))
                    sh_slot, _ = _ensure_shadow_tbr_slot!(
                        ctx, fwd_b, idx, sh_tup_t; kind = :shadow_alias)
                    emit_push!(fwd_b, fwd_block, sh_slot, sh_tup_t, Operand(sh_tup))
                end
            end
            if record_tbr && _needs_tbr_push(ctx, idx, typ, extra_tbr)
                slot, et = _ensure_tbr_slot!(ctx, fwd_b, idx, typ)
                emit_push!(fwd_b, fwd_block, slot, et, Operand(fwd_res))
            end
            continue
        elseif stmt isa Expr && stmt.head === :new
            fargs = Operand[resolve_val(am_fwd, a) for a in _operands(stmt.args)]
            fwd_res = emit!(fwd_b, fwd_block, Expr(:new, _raws(fargs)...), typ)
            am_fwd.val_map[orig_ssa] = Operand(fwd_res)
            if _is_new_broadcasted(ctx.plain_broadcasts, idx, stmt, typ)
                # Mirror Broadcasted args tuple into concretely typed _BCShadow for fused GPU/CPU broadcast AD
                sh_bc_args = get_shadow(am_fwd, Operand(stmt.args[4]))
                if _raw(sh_bc_args) !== nothing
                    bc_args_t = _builder_val_type(fwd_b, ctx, sh_bc_args)
                    sh_res_t = TypeRef(bc_args_t.type <: Tuple ? _BCShadow{bc_args_t.type} :
                                       Any)
                    sh_res = emit!(
                        fwd_b, fwd_block, Expr(:call, _BCShadow, _raw(sh_bc_args)), sh_res_t)
                    am_fwd.shadows[orig_ssa] = Operand(sh_res)
                    if record_tbr && _needs_shadow_push(ctx, idx, extra_tbr)
                        sh_slot, _ = _ensure_shadow_tbr_slot!(
                            ctx, fwd_b, idx, sh_res_t; kind = :shadow_alias)
                        emit_push!(
                            fwd_b, fwd_block, sh_slot, sh_res_t, Operand(sh_res))
                    end
                end
            elseif act == ACT_DUPLICATED || act == ACT_MIXED
                sh_t = TypeRef(shadow_type_for_arg(typ, act))
                # The shadow holds those of the fields: they must stay the same objects
                sh_fields = Operand[get_shadow(am_fwd, a)
                                    for a in _operands(stmt.args[2:end])]
                sh_ftup = emit!(
                    fwd_b, fwd_block, Expr(:call, Core.tuple, _raws(sh_fields)...),
                    TypeRef(Tuple{_raw_types(_map_types(
                        (f) -> _builder_val_type(fwd_b, ctx, f).type,
                        sh_fields))...}))
                sh_res = emit!(fwd_b, fwd_block,
                    Expr(:call, GlobalRef(IRDiff, :shadow_of_new),
                        fwd_res, sh_ftup, Val(act)),
                    sh_t)
                am_fwd.shadows[orig_ssa] = Operand(sh_res)
                if record_tbr && _needs_shadow_push(ctx, idx, extra_tbr)
                    kind = all(_is_nothing, sh_fields) ? :shadow_alloc :
                           ismutabletype(typ.type) ? :shadow_struct : :shadow_alias
                    sh_slot, _ = _ensure_shadow_tbr_slot!(ctx, fwd_b, idx, sh_t; kind)
                    emit_push!(fwd_b, fwd_block, sh_slot, sh_t, Operand(sh_res))
                end
            end
            if record_tbr && _needs_tbr_push(ctx, idx, typ, extra_tbr)
                slot, et = _ensure_tbr_slot!(ctx, fwd_b, idx, typ)
                emit_push!(fwd_b, fwd_block, slot, et, Operand(fwd_res))
            end
            continue
        end

        # General call (including math intrinsics, primitives, rules, allocations)
        fargs = Operand[resolve_val(am_fwd, a) for a in args]
        call_argtypes = TypeRef(Tuple{_raw_types(_map_types(
            (a) -> _orig_type(a, ctx.arg_types, ctx.ssa_types).type, args))...})
        mutates = idx in ctx.analysis.mutating_calls
        any(a -> _orig_activity(a, ctx.analysis) != ACT_CONST, args) &&
            _check_nested_reverse(call_argtypes)
        _check_result_type(ctx, fn, args, typ, act)
        rule_kind = act == ACT_CONST && !mutates && !_is_mutating_builtin(fn) &&
                    fn.f !== _push! && fn.f !== _pop! && !_is_dict_write(fn) &&
                    !has_gpu_rule(fn, call_argtypes) ? :const :
                    _safe_resolve_call_rule(fn, call_argtypes, ctx.config)
        # An `rrule` whose result has another type than that of the call, as that of NNlib for `broadcasted(relu, x)`
        # which gives an array and not a `Broadcasted`: it cannot replace the call
        rule_kind === :chainrule && _check_rrule_type(ctx, fn, call_argtypes, typ)

        buffered = false
        if rule_kind === :enzyme
            idx in ctx.analysis.overwritten_stmts &&
                _save_rule_arrays!(ctx, fwd_b, fwd_block, am_fwd, idx, args)
            aug_args = Operand[]
            aug_arg_ts = TypeList()
            for a in args
                fa = resolve_val(am_fwd, a)
                a_act = _orig_activity(a, ctx.analysis)
                at = TypeRef(widen_type(_orig_type(a, ctx.arg_types, ctx.ssa_types).type))
                sh_a = get_shadow(am_fwd, a)
                if a_act == ACT_DUPLICATED && _raw(sh_a) !== nothing
                    sh_a = _full_shadow!(fwd_b, fwd_block, fa, sh_a, at)
                    dt = TypeRef(EnzymeCore.Duplicated{at.type})
                    push!(aug_args,
                        Operand(emit!(fwd_b, fwd_block,
                            Expr(:call, EnzymeCore.Duplicated, _raw(fa), _raw(sh_a)), dt)))
                    push!(aug_arg_ts, dt.type)
                elseif a_act == ACT_MIXED && _raw(sh_a) !== nothing
                    mt = TypeRef(EnzymeCore.MixedDuplicated{at.type})
                    ref_sh = emit!(fwd_b, fwd_block,
                        Expr(
                            :call, GlobalRef(IRDiff, :_to_mixed_ref), _raw(fa), _raw(sh_a)),
                        TypeRef(Base.RefValue{at.type}))
                    push!(aug_args,
                        Operand(emit!(fwd_b, fwd_block,
                            Expr(:call, EnzymeCore.MixedDuplicated, _raw(fa), ref_sh), mt)))
                    push!(aug_arg_ts, mt.type)
                elseif a_act == ACT_ACTIVE
                    act_t = TypeRef(EnzymeCore.Active{at.type})
                    push!(aug_args,
                        Operand(emit!(fwd_b, fwd_block,
                            Expr(:call, EnzymeCore.Active, _raw(fa)), act_t)))
                    push!(aug_arg_ts, act_t.type)
                else
                    ct = TypeRef(EnzymeCore.Const{at.type})
                    push!(aug_args,
                        Operand(emit!(
                            fwd_b, fwd_block, Expr(:call, EnzymeCore.Const, _raw(fa)), ct)))
                    push!(aug_arg_ts, ct.type)
                end
            end
            ret_ann = TypeRef(_return_annotation(ctx, act, fn, args, typ))
            f_ann_t = TypeRef(EnzymeCore.Const{Core.Typeof(fn.f)})
            f_ann = emit!(fwd_b, fwd_block,
                Expr(:call, EnzymeCore.Const, _raw(resolve_val(am_fwd, fn_raw))), f_ann_t)
            er_cfg = _rule_config(length(args))
            er_tt = TypeRef(Tuple{
                typeof(er_cfg),Type{ret_ann.type},f_ann_t.type,_raw_types(aug_arg_ts)...})
            inferred_er = TypeRef(infer_return_type(
                FuncRef(enzyme_augmented_primal), er_tt.type, ctx.world))
            er_tape_t = TypeRef(_tuple_element_type(inferred_er, 3))
            aug_tup = emit!(
                fwd_b,
                fwd_block,
                Expr(:call, enzyme_augmented_primal,
                    er_cfg, ret_ann.type, f_ann, _raws(aug_args)...),
                inferred_er.type isa DataType && isconcretetype(inferred_er.type) ?
                inferred_er : TypeRef(Any)
            )
            fwd_res = emit_getfield!(fwd_b, fwd_block, Operand(aug_tup), 1, typ)
            if er_tape_t.type === Nothing
                ctx.rule_tape_slots[idx] = TypedIndex(0, Nothing)
            else
                tape_val = emit_getfield!(fwd_b, fwd_block, Operand(aug_tup), 3, er_tape_t)
                slot = add_slot!(fwd_b.tape_layout, er_tape_t, :enzyme_tape)
                ctx.rule_tape_slots[idx] = TypedIndex(slot, er_tape_t.type)
                emit_push!(fwd_b, fwd_block, slot, er_tape_t, Operand(tape_val))
            end
            am_fwd.val_map[orig_ssa] = Operand(fwd_res)
            if act == ACT_DUPLICATED
                sh_t = TypeRef(shadow_type_for_arg(typ, act))
                sh_res = emit_getfield!(fwd_b, fwd_block, Operand(aug_tup), 2,
                    sh_t.type === typ.type ? sh_t : TypeRef(Any))
                rule_sh = _partial_shadow!(fwd_b, fwd_block, Operand(sh_res), typ)
                am_fwd.shadows[orig_ssa] = rule_sh
                if record_tbr
                    sh_slot, _ = _ensure_shadow_tbr_slot!(
                        ctx, fwd_b, idx, sh_t; kind = :shadow_alias)
                    emit_push!(fwd_b, fwd_block, sh_slot, sh_t, rule_sh)
                end
            end
        elseif rule_kind === :chainrule
            _warn_chainrule(ctx.config, fn, call_argtypes)
            cr_tt = TypeRef(Tuple{
                IRDiffRuleConfig,Core.Typeof(fn.f),_params(call_argtypes.type)...})
            inferred_cr = TypeRef(infer_return_type(
                FuncRef(chainrule_fwd), cr_tt.type, ctx.world))
            pb_t = TypeRef(_tuple_element_type(inferred_cr, 2))
            pb_tup_t = TypeRef(Tuple{typ.type,pb_t.type})
            cr_tup = emit!(
                fwd_b,
                fwd_block,
                Expr(:call, chainrule_fwd, IRDiffRuleConfig(ctx.config),
                    _raw(resolve_val(am_fwd, fn_raw)), _raws(fargs)...),
                pb_tup_t
            )
            fwd_res = emit_getfield!(fwd_b, fwd_block, Operand(cr_tup), 1, typ)
            pb = emit_getfield!(fwd_b, fwd_block, Operand(cr_tup), 2, pb_t)
            slot = add_slot!(fwd_b.tape_layout, pb_t, :rule_tape)
            ctx.rule_tape_slots[idx] = TypedIndex(slot, pb_t.type)
            emit_push!(fwd_b, fwd_block, slot, pb_t, Operand(pb))
            am_fwd.val_map[orig_ssa] = Operand(fwd_res)
            if act == ACT_DUPLICATED
                sh_t = TypeRef(shadow_type_for_arg(typ, act))
                sh_res = emit!(fwd_b, fwd_block, Expr(:call, make_shadow, fwd_res), sh_t)
                am_fwd.shadows[orig_ssa] = Operand(sh_res)
                if record_tbr
                    sh_slot, _ = _ensure_shadow_tbr_slot!(
                        ctx, fwd_b, idx, sh_t; kind = :shadow_alloc)
                    emit_push!(fwd_b, fwd_block, sh_slot, sh_t, Operand(sh_res))
                end
            end
        elseif rule_kind === :gpu
            if record_tbr && fn.f === Base.Broadcast.materialize &&
               _needs_tbr_push(ctx, idx, typ, extra_tbr) &&
               _reduced_broadcast(orig_block, idx, call_argtypes, typ)
                slot, et = _ensure_tbr_slot!(ctx, fwd_b, idx, typ)
                stk = emit_get_stack!(fwd_b, fwd_block, slot, et)
                gtape_t = TypeRef(Nothing)
                gpu_res = emit!(fwd_b, fwd_block,
                    Expr(:call, _buffered_broadcast, stk, _raw(fargs[1])),
                    TypeRef(Tuple{typ.type,Nothing}))
            elseif fn.f === Base.Broadcast.materialize! && length(args) == 2
                force_save = idx in ctx.analysis.overwritten_stmts
                gpu_tt = TypeRef(Tuple{Val{force_save},_params(call_argtypes.type)...})
                inferred_res = TypeRef(infer_return_type(
                    FuncRef(_gpu_materialize_inplace_fwd_checked!), gpu_tt.type, ctx.world))
                gtape_t = TypeRef(_tuple_element_type(inferred_res, 2))
                gpu_res = emit!(fwd_b, fwd_block,
                    Expr(:call, _gpu_materialize_inplace_fwd_checked!,
                        Val(force_save), _raw(fargs[1]), _raw(fargs[2])),
                    TypeRef(Tuple{typ.type,gtape_t.type}))
            else
                gpu_tt = TypeRef(Tuple{Core.Typeof(fn.f),_params(call_argtypes.type)...})
                inferred_res = TypeRef(infer_return_type(
                    FuncRef(gpu_fwd), gpu_tt.type, ctx.world))
                gtape_t = TypeRef(_tuple_element_type(inferred_res, 2))
                gpu_res = emit!(fwd_b, fwd_block,
                    Expr(
                        :call, gpu_fwd, _raw(resolve_val(am_fwd, fn_raw)), _raws(fargs)...),
                    TypeRef(Tuple{typ.type,gtape_t.type}))
            end
            fwd_res = emit_getfield!(fwd_b, fwd_block, Operand(gpu_res), 1, typ)
            if gtape_t.type === Nothing
                ctx.rule_tape_slots[idx] = TypedIndex(0, Nothing)
            else
                gtape = emit_getfield!(fwd_b, fwd_block, Operand(gpu_res), 2, gtape_t)
                slot = add_slot!(fwd_b.tape_layout, gtape_t, :rule_tape)
                ctx.rule_tape_slots[idx] = TypedIndex(slot, gtape_t.type)
                emit_push!(fwd_b, fwd_block, slot, gtape_t, Operand(gtape))
            end
            am_fwd.val_map[orig_ssa] = Operand(fwd_res)
            if fn.f === Base.Broadcast.materialize! || fn.f === LinearAlgebra.mul! ||
               fn.f === Base.copyto! || fn.f === Base.fill! || fn.f === Base.setindex!
                fwd_b.has_overwrites = true
            end
            if act == ACT_DUPLICATED &&
               !(fn.f === Base.Broadcast.materialize! || fn.f === LinearAlgebra.mul! ||
                 fn.f === Base.copyto! || fn.f === Base.fill! || fn.f === Base.setindex!)
                sh_t = TypeRef(shadow_type_for_arg(typ, act))
                sh_res = _emit_alloc_shadow!(
                    ctx, fwd_b, fwd_block, idx, fwd_res, typ, sh_t, act, record_tbr)
                am_fwd.shadows[orig_ssa] = Operand(sh_res)
            elseif (fn.f === Base.Broadcast.materialize! || fn.f === LinearAlgebra.mul! ||
                    fn.f === Base.copyto! || fn.f === Base.fill! ||
                    fn.f === Base.setindex!) &&
                   !isempty(args)
                # Mutating op returns its first arg; share its shadow!
                dest_sh = get_shadow(am_fwd, args[1])
                if _raw(dest_sh) !== nothing
                    am_fwd.shadows[orig_ssa] = dest_sh
                    if record_tbr
                        sh_t = TypeRef(shadow_type_for_arg(typ, ACT_DUPLICATED))
                        sh_slot, _ = _ensure_shadow_tbr_slot!(
                            ctx, fwd_b, idx, sh_t; kind = :shadow_alias)
                        emit_push!(fwd_b, fwd_block, sh_slot, sh_t, dest_sh)
                    end
                end
            end
        elseif rule_kind === :recurse && fn.f !== nothing &&
               !(fn.f isa Core.Builtin || fn.f isa Core.IntrinsicFunction) &&
               (act != ACT_CONST || mutates) && !_is_alloc_fn(fn)
            # Recursive differentiation via child CompiledADPlan
            callees = _called_values(fn, fn_raw, args)
            numbers = TypeRef(ctx.config.numbers.type)
            if _calls_number_method(call, call_argtypes, numbers, ctx.world)
                throw(ArgumentError("IRDiff reverse mode has no rule for `$(fn.f)` with arguments \
                    $(call_argtypes.type). Define a `ChainRulesCore.rrule` for it."))
            end
            callee_types = TypeRef(Tuple{_raw_types(_map_types(
                (a) -> _orig_type(a, ctx.arg_types, ctx.ssa_types).type,
                callees))...})
            # The plan is that of the method found by dispatch
            if is_invoke && _invokes_other_method(mi, callee_types, ctx.world)
                throw(ArgumentError("IRDiff reverse mode cannot differentiate `invoke` of `$(mi)`: another method of \
                    `$(fn.f)` is more specific. Define a `ChainRulesCore.rrule` for the function that contains it."))
            end
            child_plan = get_or_compile_plan_by_type(
                callee_types.type,
                Tuple(_orig_activity(a, ctx.analysis) for a in callees),
                _child_config(ctx.config, idx in ctx.analysis.aliased_calls,
                    idx in ctx.analysis.restore_calls); world = ctx.world)
            _put!(ctx.sub_plan_cache, idx, child_plan)
            sub_t = child_plan.tape_type
            slot = add_slot!(fwd_b.tape_layout, sub_t, :sub_tape)
            ctx.rule_tape_slots[idx] = TypedIndex(slot, sub_t.type)
            stk = emit_get_stack!(fwd_b, fwd_block, slot, sub_t)
            child_tape = emit!(
                fwd_b,
                fwd_block,
                Expr(:call, _acquire_subtape!, stk, child_plan.tape_layout),
                sub_t
            )
            sh_args = Operand[get_shadow(am_fwd, a) for a in callees]
            fwd_res = emit!(
                fwd_b,
                fwd_block,
                _child_call(fn.f, fn.f === _with_precision ? _raw(fargs[1]) : 0,
                    _closure(child_plan.fwds_mc), child_tape,
                    Any[_raw(resolve_val(am_fwd, a)) for a in callees]..., _raws(sh_args)...),
                typ
            )
            am_fwd.val_map[orig_ssa] = Operand(fwd_res)
            if act == ACT_DUPLICATED || act == ACT_MIXED
                sh_t = TypeRef(shadow_type_for_arg(typ, act))
                slot = _return_shadow_slot(child_plan.tape_layout)
                sh_res = if slot === nothing
                    sh_fn = act == ACT_DUPLICATED ? make_shadow : extract_fshadow
                    emit!(fwd_b, fwd_block, Expr(:call, sh_fn, fwd_res), sh_t)
                else
                    emit!(fwd_b, fwd_block,
                        Expr(:call, GlobalRef(IRDiff, :_return_shadow),
                            child_tape, Val(slot)), sh_t)
                end
                am_fwd.shadows[orig_ssa] = Operand(sh_res)
                if record_tbr
                    sh_slot, _ = _ensure_shadow_tbr_slot!(ctx, fwd_b, idx, sh_t;
                        kind = slot === nothing ? :shadow_alloc : :shadow_alias)
                    emit_push!(fwd_b, fwd_block, sh_slot, sh_t, Operand(sh_res))
                end
            end
            if child_plan.has_overwrites
                fwd_b.has_overwrites = true
            end
        else
            # Direct primal execution (intrinsics, primitives, allocations, inactive calls)
            is_mut_prim = (fn.f === LinearAlgebra.mul! || fn.f === Base.copyto! ||
                           fn.f === Base.fill! || fn.f === LinearAlgebra.axpy! ||
                           fn.f === LinearAlgebra.axpby! || fn.f === LinearAlgebra.lmul! ||
                           fn.f === LinearAlgebra.rmul!)
            mut_target_i = if fn.f === LinearAlgebra.axpy! && length(args) == 3
                3
            elseif fn.f === LinearAlgebra.axpby! && length(args) == 4
                4
            elseif fn.f === LinearAlgebra.lmul! && length(args) == 2
                2
            else
                1
            end
            need_mut_save = is_mut_prim && mut_target_i <= length(args) &&
                            (
                                (idx in ctx.analysis.overwritten_stmts) ||
                                (fn.f === LinearAlgebra.mul! && length(args) == 5 &&
                                 _orig_activity(args[5], ctx.analysis) == ACT_ACTIVE) ||
                                (fn.f === LinearAlgebra.axpby! && length(args) == 4 &&
                                 _orig_activity(args[3], ctx.analysis) == ACT_ACTIVE) ||
                                (fn.f === LinearAlgebra.lmul! && length(args) == 2 &&
                                 _orig_activity(args[1], ctx.analysis) == ACT_ACTIVE) ||
                                (fn.f === LinearAlgebra.rmul! && length(args) == 2 &&
                                 _orig_activity(args[2], ctx.analysis) == ACT_ACTIVE))
            if need_mut_save
                fwd_b.has_overwrites = true
                t_tgt = TypeRef(widen_type(_orig_type(
                    args[mut_target_i], ctx.arg_types, ctx.ssa_types).type))
                if fn.f === Base.copyto! && length(args) == 5
                    copy_t = TypeRef(widen_type(infer_return_type(
                        FuncRef(_save_copyto5), Tuple{t_tgt.type,Int,Int}, ctx.world)))
                    (copy_t.type === Any || copy_t.type === Union{}) && (copy_t = t_tgt)
                    old_arr = emit!(fwd_b, fwd_block,
                        Expr(:call, _save_copyto5, _raw(fargs[1]),
                            _raw(fargs[2]), _raw(fargs[5])), copy_t)
                else
                    copy_t = TypeRef(widen_type(infer_return_type(
                        FuncRef(Base.copy), Tuple{t_tgt.type}, ctx.world)))
                    (copy_t.type === Any || copy_t.type === Union{}) && (copy_t = t_tgt)
                    old_arr = emit!(
                        fwd_b, fwd_block,
                        Expr(:call, Base.copy, _raw(fargs[mut_target_i])), copy_t)
                end
                slot = add_slot!(fwd_b.tape_layout, copy_t, :overwrite)
                ctx.ow_slots[idx] = TypedIndex(slot, copy_t.type)
                emit_push!(fwd_b, fwd_block, slot, copy_t, Operand(old_arr))
            end
            if fn.f === Base.copyto! && length(args) == 2
                # The source may be shorter than the destination
                n_copied = emit!(fwd_b, fwd_block,
                    Expr(:call, GlobalRef(Base, :length), _raw(fargs[2])), TypeRef(Int))
                slot = add_slot!(fwd_b.tape_layout, TypeRef(Int), :counter)
                ctx.copy_slots[idx] = slot
                emit_push!(fwd_b, fwd_block, slot, TypeRef(Int), Operand(n_copied))
            end
            call_expr = is_invoke ?
                        Expr(
                :invoke, mi, _raw(resolve_val(am_fwd, fn_raw)), _raws(fargs)...) :
                        Expr(:call, _raw(resolve_val(am_fwd, fn_raw)), _raws(fargs)...)
            # The tape owns the array until reverse consumes it. Acquisition already
            # pushes the entry, including each tangent when differentiated in batch.
            if record_tbr && fn.f === similar &&
               call_argtypes.type === Tuple{typ.type} && typ.type <: _NormArray &&
               _needs_tbr_push(ctx, idx, typ, extra_tbr) &&
               _local_result_buffer(orig_block, idx)
                slot, et = _ensure_tbr_slot!(ctx, fwd_b, idx, typ)
                stk = emit_get_stack!(fwd_b, fwd_block, slot, et)
                call_expr = Expr(:call, _acquire_shadow!, stk, _raw(fargs[1]))
                buffered = true
            end
            fwd_res = emit!(fwd_b, fwd_block, call_expr, typ)
            am_fwd.val_map[orig_ssa] = Operand(fwd_res)
            if is_mut_prim && mut_target_i <= length(args)
                dest_sh = get_shadow(am_fwd, args[mut_target_i])
                if _raw(dest_sh) !== nothing
                    am_fwd.shadows[orig_ssa] = dest_sh
                    if record_tbr && _needs_shadow_push(ctx, idx, extra_tbr)
                        sh_t = _builder_val_type(fwd_b, ctx, dest_sh)
                        sh_slot, _ = _ensure_shadow_tbr_slot!(
                            ctx, fwd_b, idx, sh_t; kind = :shadow_alias)
                        emit_push!(fwd_b, fwd_block, sh_slot, sh_t, dest_sh)
                    end
                end
            elseif (_is_alloc_fn(fn) || rule_kind === :primitive ||
                    rule_kind === :inactive) &&
                   (act == ACT_DUPLICATED || act == ACT_MIXED)
                sh_t = TypeRef(shadow_type_for_arg(typ, act))
                sh_res = _emit_alloc_shadow!(
                    ctx, fwd_b, fwd_block, idx, fwd_res, typ, sh_t, act, record_tbr)
                am_fwd.shadows[orig_ssa] = Operand(sh_res)
            end
        end

        if !buffered && record_tbr &&
           _record_remat_op!(ctx, idx, fn, args, typ, ctx.index.regions[orig_block].depth)
            nothing
        elseif !buffered && record_tbr && _needs_tbr_push(ctx, idx, typ, extra_tbr)
            slot, et = _ensure_tbr_slot!(ctx, fwd_b, idx, typ)
            emit_push!(fwd_b, fwd_block, slot, et, am_fwd.val_map[orig_ssa])
        end
        # The code writes in the result of an `rrule`: the rule would not see it if this result is a view of an
        # argument, nor would IRDiff, which takes it for new memory
        if typ.type <: AbstractArray && _ssa_key(idx) in ctx.analysis.written_roots &&
           (rule_kind === :chainrule || rule_kind === :const) &&
           _safe_resolve_call_rule(fn, call_argtypes, ctx.config) === :chainrule
            emit!(fwd_b, fwd_block,
                Expr(:call, _check_rule_alias, _raw(am_fwd.val_map[orig_ssa]),
                    _raw(resolve_val(am_fwd, fn_raw)), _raws(fargs)...),
                TypeRef(Nothing))
        end
    end

    # Terminator
    term = terminator(orig_block)
    if term isa ReturnNode
        if isdefined(term, :val)
            _push_return_shadow!(ctx, fwd_b, fwd_block, am_fwd, Operand(term.val))
            fwd_block.terminator = ReturnNode(_raw(resolve_val(am_fwd, Operand(term.val))))
        else
            fwd_block.terminator = ReturnNode()
        end
    elseif term isa YieldOp
        fwd_block.terminator = YieldOp(_raws(_with_shadows!(
            fwd_b, fwd_block, am_fwd, _operands(term.values), outs.yield)))
    elseif term isa ContinueOp
        if push_loop_tags_slot > 0
            emit_push!(
                fwd_b, fwd_block, push_loop_tags_slot, TypeRef(UInt8), Operand(UInt8(1)))
        end
        fwd_block.terminator = ContinueOp(_raws(_with_shadows!(
            fwd_b, fwd_block, am_fwd, _operands(term.values), outs.cont)))
    elseif term isa BreakOp
        if push_loop_tags_slot > 0
            emit_push!(
                fwd_b, fwd_block, push_loop_tags_slot, TypeRef(UInt8), Operand(UInt8(2)))
        end
        vals = _operands(term.values[1:min(end, outs.n_brk)])
        fwd_block.terminator = BreakOp(_raws(_with_shadows!(
            fwd_b, fwd_block, am_fwd, vals, outs.brk)))
    elseif term isa ConditionOp
        fwd_block.terminator = ConditionOp(
            _raw(resolve_val(am_fwd, Operand(term.condition))),
            _raws(_with_shadows!(
                fwd_b, fwd_block, am_fwd, _operands(term.args), outs.yield))
        )
    end
end

# The caller of a function that returns an array goes on with its shadow, which may be that of an argument. It
# is left on the tape, in the slot of kind `:ret_shadow`.
function _return_shadow_slot(layout::TapeLayout)
    findfirst(s -> s.kind === :ret_shadow, layout.slots)
end

function _push_return_shadow!(
        ctx::DiffContext, fwd_b::SCIBuilder, block::Block, am::AdjointMap,
        v::Operand)
    act = ctx.analysis.ret_activity
    (act == ACT_DUPLICATED || act == ACT_MIXED) || return nothing
    T = TypeRef(shadow_type_for_arg(_orig_type(v, ctx.arg_types, ctx.ssa_types), act))
    T.type === Nothing && return nothing
    slot = _return_shadow_slot(fwd_b.tape_layout)
    slot === nothing && (slot = add_slot!(fwd_b.tape_layout, T, :ret_shadow))
    emit_push!(fwd_b, block, slot, T, _shadow_value!(fwd_b, block, am, v, T))
    return nothing
end

function _remap_stmt_fwd(am::AdjointMap, @nospecialize(stmt::Statement))::Statement
    if stmt isa Expr
        return Expr(
            stmt.head, Any[_raw(resolve_val(am, a)) for a in _operands(stmt.args)]...)
    elseif stmt isa PiNode
        return PiNode(_raw(resolve_val(am, Operand(stmt.val))), stmt.typ)
    elseif stmt isa Operand
        return resolve_val(am, stmt)
    else
        return stmt
    end
end

# Throw paths still execute primal code. Rebuild nested regions with fresh ids,
# without introducing shadows, counters or tape writes.
function _throw_region!(b::SCIBuilder, parent::Block, outer::AdjointMap, src::Block)
    am = _copy_map(outer)
    dst = Block(BlockArgument[], IRStructurizer.SSAMap(), nothing, parent)
    for arg in src.args
        fresh = next_barg!(b, TypeRef(arg.type))
        push!(dst.args, fresh)
        am.val_map[arg] = Operand(fresh)
    end
    for inst in instructions(src)
        stmt = _throw_stmt!(b, dst, am, _statement(inst))
        am.val_map[SSAValue(inst.ssa_idx)] = Operand(emit!(
            b, dst, stmt, _result_type(inst)))
    end
    t = terminator(src)
    if t isa Union{YieldOp,BreakOp,ContinueOp}
        dst.terminator = typeof(t)(_raws([resolve_val(am, v) for v in _operands(t.values)]))
    elseif t isa ConditionOp
        dst.terminator = ConditionOp(_raw(resolve_val(am, Operand(t.condition))),
            _raws([resolve_val(am, v) for v in _operands(t.args)]))
    elseif t isa ReturnNode && isdefined(t, :val)
        dst.terminator = ReturnNode(_raw(resolve_val(am, Operand(t.val))))
    else
        dst.terminator = t
    end
    return dst
end

function _throw_stmt!(b::SCIBuilder, parent::Block, am::AdjointMap,
        @nospecialize(op::Statement))::Statement
    if op isa IfOp
        return IfOp(_raw(resolve_val(am, Operand(op.condition))),
            _throw_region!(b, parent, am, op.then_region),
            _throw_region!(b, parent, am, op.else_region))
    elseif op isa Union{ForOp,WhileOp,LoopOp}
        init = [resolve_val(am, v) for v in _operands(op.init_values)]
        if op isa ForOp
            iv = next_barg!(b, TypeRef(op.iv_arg.type))
            inner = _copy_map(am)
            inner.val_map[op.iv_arg] = Operand(iv)
            return ForOp(_raw(resolve_val(am, Operand(op.lower))),
                _raw(resolve_val(am, Operand(op.upper))), _raw(resolve_val(
                    am, Operand(op.step))),
                iv, _throw_region!(b, parent, inner, op.body), _raws(init))
        elseif op isa WhileOp
            return WhileOp(_throw_region!(b, parent, am, op.before),
                _throw_region!(b, parent, am, op.after), _raws(init))
        end
        return LoopOp(_throw_region!(b, parent, am, op.body), _raws(init))
    end
    return _remap_stmt_fwd(am, op)
end

function _diff_if_fwd!(
        ctx::DiffContext,
        fwd_b::SCIBuilder,
        am_fwd::AdjointMap,
        idx::Int,
        op::IfOp,
        typ::TypeRef,
        fwd_block::Block,
        cf_getfields::Dict{Int,Vector{Tuple{Int,Int}}},
        extra_tbr::Set{Int};
        record_tbr::Bool = true,
        push_loop_tags_slot::Int = 0,
        outs::RegionOuts = RegionOuts()
)
    fcond = resolve_val(am_fwd, Operand(op.condition))
    inactive_if = _is_inactive_if(ctx, idx, op)
    if record_tbr && !inactive_if && !(_raw(fcond) isa Bool) &&
       !(op.condition isa SSAValue && haskey(ctx.remat_ops, _id(Operand(op.condition))))
        slot = add_slot!(fwd_b.tape_layout, TypeRef(Bool), :cond)
        ctx.cond_slots[idx] = slot
        emit_push!(fwd_b, fwd_block, slot, TypeRef(Bool), fcond)
    end

    fwd_then = Block(BlockArgument[], IRStructurizer.SSAMap(), nothing, fwd_block)
    fwd_else = Block(BlockArgument[], IRStructurizer.SSAMap(), nothing, fwd_block)
    am_then = _copy_map(am_fwd)
    am_else = _copy_map(am_fwd)

    branch_record = record_tbr && !inactive_if
    yields = Vector{Operand}[]
    for region in _child_blocks(op)
        t = terminator(region)
        t isa YieldOp && push!(yields, _operands(t.values))
    end
    types = typ.type <: Tuple ? _params_from(typ.type, 1) : TypeList()
    sh_outs = _shadow_outs(ctx, types, yields)
    outs = RegionOuts(sh_outs, outs.cont, outs.brk, outs.n_brk)
    _differentiate_block_fwd!(ctx, fwd_b, am_then, op.then_region, fwd_then,
        extra_tbr; record_tbr = branch_record, push_loop_tags_slot, outs)
    _differentiate_block_fwd!(ctx, fwd_b, am_else, op.else_region, fwd_else,
        extra_tbr; record_tbr = branch_record, push_loop_tags_slot, outs)

    fwd_if = emit!(fwd_b, fwd_block, IfOp(_raw(fcond), fwd_then, fwd_else),
        TypeRef(_with_shadow_types(typ, sh_outs)))
    _bind_shadow_results!(
        fwd_b, fwd_block, am_fwd, idx, Operand(fwd_if), length(types), sh_outs)
    am_fwd.val_map[SSAValue(idx)] = Operand(fwd_if)
end

function _diff_for_fwd!(
        ctx::DiffContext,
        fwd_b::SCIBuilder,
        am_fwd::AdjointMap,
        idx::Int,
        op::ForOp,
        typ::TypeRef,
        fwd_block::Block,
        cf_getfields::Dict{Int,Vector{Tuple{Int,Int}}},
        extra_tbr::Set{Int};
        record_tbr::Bool = true
)
    flo = resolve_val(am_fwd, Operand(op.lower))
    fhi = resolve_val(am_fwd, Operand(op.upper))
    fst = resolve_val(am_fwd, Operand(op.step))
    fn_iter = emit!(
        fwd_b, fwd_block,
        Expr(
            :call, GlobalRef(IRDiff, :_for_n_iter), _raw(flo), _raw(fhi), _raw(fst)),
        TypeRef(Int))

    # A literal bound or step is not recorded. The compiler then knows the step of the reverse loop: without it, the
    # entries that two iterations share go through memory.
    lo_slot = op.lower isa Int ? 0 : add_slot!(fwd_b.tape_layout, TypeRef(Int), :counter)
    n_slot = op.lower isa Int && op.upper isa Int && op.step isa Int ?
             0 : add_slot!(fwd_b.tape_layout, TypeRef(Int), :counter)
    st_slot = op.step isa Int ? 0 : add_slot!(fwd_b.tape_layout, TypeRef(Int), :counter)
    ctx.for_slots[idx] = (lo_slot, n_slot, st_slot)
    if record_tbr
        lo_slot == 0 || emit_push!(fwd_b, fwd_block, lo_slot, TypeRef(Int), flo)
        n_slot == 0 || emit_push!(fwd_b, fwd_block, n_slot, TypeRef(Int), Operand(fn_iter))
        st_slot == 0 || emit_push!(fwd_b, fwd_block, st_slot, TypeRef(Int), fst)
    end

    use_revolve = _can_replay(ctx, op)
    body_record_tbr = record_tbr && !use_revolve
    if use_revolve
        primal_types = _map_types(ba -> widen_type(ba.type), op.body.args)
        state_t = TypeRef(Tuple{_raw_types(primal_types)...})
        ckpt_slot = add_slot!(fwd_b.tape_layout, state_t, :checkpoint)
        ctx.revolve_ckpt_slots[idx] = TypedIndex(ckpt_slot, state_t.type)
    end

    cs = ctx.index.loops[idx]
    inits = _carry_inits(cs)
    passed = _operand_lists(inits, (terminator(op.body)::ContinueOp).values)
    new_iv = next_barg!(fwd_b, TypeRef(op.iv_arg.type))
    new_bargs = BlockArgument[next_barg!(fwd_b, TypeRef(ba.type)) for ba in op.body.args]
    fwd_body = Block(new_bargs, IRStructurizer.SSAMap(), nothing, fwd_block)
    am_body = _copy_map(am_fwd)
    am_body.val_map[op.iv_arg] = Operand(new_iv)
    for (k, (orig_ba, new_ba)) in enumerate(zip(op.body.args, new_bargs))
        am_body.val_map[orig_ba] = Operand(new_ba)
        ba_act = _orig_activity(Operand(orig_ba), ctx.analysis)
        undef = _maybe_undef(
            TypeRef(orig_ba.type), k,
            passed)
        if body_record_tbr && !undef &&
           (orig_ba.id in ctx.analysis.tbr_blockargs ||
            ba_act == ACT_DUPLICATED || ba_act == ACT_MIXED)
            bt = TypeRef(widen_type(orig_ba.type))
            if bt.type !== Nothing && !(isbitstype(bt.type) && sizeof(bt.type) == 0)
                slot, et = _ensure_barg_tbr_slot!(ctx, fwd_b, orig_ba.id, bt)
                emit_push!(fwd_b, fwd_body, slot, et, Operand(new_ba))
            end
        end
    end

    types = _map_types(ba -> widen_type(ba.type), op.body.args)
    sh_outs = _shadow_outs(
        ctx, types,
        vcat(_operand_lists(op.body.args), passed))
    append!(new_bargs,
        _bind_shadow_args!(
            ctx, fwd_b, fwd_body, am_body, op.body.args, sh_outs, body_record_tbr,
            passed))

    slots_before = length(fwd_b.tape_layout.slots)
    _differentiate_block_fwd!(
        ctx, fwd_b, am_body, op.body, fwd_body, extra_tbr; record_tbr = body_record_tbr,
        outs = RegionOuts(ShadowOuts(), sh_outs, ShadowOuts(), typemax(Int)))
    if body_record_tbr
        for s_idx in (slots_before + 1):length(fwd_b.tape_layout.slots)
            ts = fwd_b.tape_layout.slots[s_idx]
            emit_sizehint!(fwd_b, fwd_block, ts.id, TypeRef(ts.eltype.type), fn_iter)
        end
    end

    if body_record_tbr && _raw(fst) isa Int
        _index_tape!(fwd_b, fwd_block, fwd_body, :push_tape!, fn_iter,
            :_store_entry!, Operand[flo, Operand(new_iv), fst])
    end

    finit = _with_shadows!(fwd_b, fwd_block, am_fwd, inits, sh_outs)
    fwd_for = emit!(fwd_b, fwd_block,
        ForOp(_raw(flo), _raw(fhi), _raw(fst), new_iv, fwd_body, _raws(finit)),
        TypeRef(_with_shadow_types(typ, sh_outs)))
    _bind_shadow_results!(
        fwd_b, fwd_block, am_fwd, idx, Operand(fwd_for), length(types), sh_outs)
    am_fwd.val_map[SSAValue(idx)] = Operand(fwd_for)
end

function _diff_while_fwd!(
        ctx::DiffContext,
        fwd_b::SCIBuilder,
        am_fwd::AdjointMap,
        idx::Int,
        op::WhileOp,
        typ::TypeRef,
        fwd_block::Block,
        cf_getfields::Dict{Int,Vector{Tuple{Int,Int}}},
        extra_tbr::Set{Int};
        record_tbr::Bool = true
)
    k_slot = add_slot!(fwd_b.tape_layout, TypeRef(Int), :counter)
    ctx.while_slots[idx] = k_slot

    # Carry extra iteration counter k::Int in WhileOp
    before_args = BlockArgument[next_barg!(fwd_b, TypeRef(ba.type))
                                for ba in op.before.args]
    k_before_arg = next_barg!(fwd_b, TypeRef(Int))

    cond_op = terminator(op.before)::ConditionOp
    after_args = BlockArgument[next_barg!(fwd_b, TypeRef(ba.type)) for ba in op.after.args]
    k_after_arg = next_barg!(fwd_b, TypeRef(Int))
    cont_op = terminator(op.after)
    cs = ctx.index.loops[idx]
    inits = _carry_inits(cs)
    passed = _operand_lists(inits, cont_op.values)
    before_outs = _shadow_outs(ctx, _map_types(ba -> widen_type(ba.type), op.before.args),
        vcat(_operand_lists(op.before.args), passed))
    after_outs = _shadow_outs(ctx, _map_types(ba -> widen_type(ba.type), op.after.args),
        _operand_lists(op.after.args, cond_op.args))

    fwd_before = Block(before_args, IRStructurizer.SSAMap(), nothing, fwd_block)
    fwd_after = Block(after_args, IRStructurizer.SSAMap(), nothing, fwd_block)

    am_before = _copy_map(am_fwd)
    for (k, c) in enumerate(cs)
        oba, nba = body_arg(c), before_args[k]
        am_before.val_map[oba] = Operand(nba)
        if record_tbr &&
           !_maybe_undef(
            TypeRef(oba.type), k, passed)
            bt = TypeRef(widen_type(oba.type))
            if bt.type !== Nothing && !(isbitstype(bt.type) && sizeof(bt.type) == 0)
                slot, et = _ensure_barg_tbr_slot!(ctx, fwd_b, oba.id, bt)
                emit_push!(fwd_b, fwd_before, slot, et, Operand(nba))
            end
        end
    end
    append!(before_args,
        _bind_shadow_args!(
            ctx, fwd_b, fwd_before, am_before, op.before.args, before_outs, record_tbr,
            passed))
    push!(before_args, k_before_arg)
    _differentiate_block_fwd!(
        ctx, fwd_b, am_before, op.before, fwd_before, extra_tbr; record_tbr,
        outs = RegionOuts(after_outs, ShadowOuts(), ShadowOuts(), typemax(Int)))
    # Patch ConditionOp to forward k_before_arg
    orig_cond_term = fwd_before.terminator::ConditionOp
    push!(orig_cond_term.args, k_before_arg)

    am_after = _copy_map(am_fwd)
    for (k, c) in enumerate(cs)
        oba, nba = after_arg(c), after_args[k]
        am_after.val_map[oba] = Operand(nba)
        if record_tbr && !_maybe_undef(TypeRef(oba.type), k, _operand_lists(cond_op.args))
            bt = TypeRef(widen_type(oba.type))
            if bt.type !== Nothing && !(isbitstype(bt.type) && sizeof(bt.type) == 0)
                slot, et = _ensure_barg_tbr_slot!(ctx, fwd_b, oba.id, bt)
                emit_push!(fwd_b, fwd_after, slot, et, Operand(nba))
            end
        end
    end
    append!(after_args,
        _bind_shadow_args!(
            ctx, fwd_b, fwd_after, am_after, op.after.args,
            after_outs, record_tbr, _operand_lists(cond_op.args)))
    push!(after_args, k_after_arg)
    _differentiate_block_fwd!(
        ctx, fwd_b, am_after, op.after, fwd_after, extra_tbr; record_tbr,
        outs = RegionOuts(before_outs, before_outs, ShadowOuts(), typemax(Int)))
    k_next = emit!(
        fwd_b, fwd_after, Expr(:call, Base.add_int, k_after_arg, 1), TypeRef(Int))
    orig_cont_term = fwd_after.terminator
    if orig_cont_term isa YieldOp
        push!(orig_cont_term.values, k_next)
    elseif orig_cont_term isa ContinueOp
        push!(orig_cont_term.values, k_next)
    else
        error("Unexpected WhileOp.after terminator: $(typeof(orig_cont_term))")
    end

    finit = _with_shadows!(fwd_b, fwd_block, am_fwd, inits, before_outs)
    push!(finit, Operand(0))
    out_types = _params_from(typ.type, 1)
    n_out = length(out_types)
    wt = TypeRef(Tuple{_raw_types(out_types)...,(T.type for (_, T) in after_outs)...,Int})
    fwd_while = emit!(fwd_b, fwd_block, WhileOp(fwd_before, fwd_after, _raws(finit)), wt)

    # Extract final k and push to counter stack
    k_final = emit_getfield!(
        fwd_b, fwd_block, Operand(fwd_while), n_out + length(after_outs) + 1, TypeRef(Int))
    record_tbr && emit_push!(fwd_b, fwd_block, k_slot, TypeRef(Int), Operand(k_final))

    if typ.type === Nothing
        am_fwd.val_map[SSAValue(idx)] = Operand(nothing)
    else
        # Re-pack original tuple outputs
        out_fields = Operand[Operand(emit_getfield!(
                                 fwd_b, fwd_block, Operand(fwd_while), i,
                                 TypeRef(widen_type(out_types[i].type))))
                             for i in 1:n_out]
        am_fwd.val_map[SSAValue(idx)] = Operand(emit!(
            fwd_b, fwd_block, Expr(:call, Core.tuple, _raws(out_fields)...), typ))
        _bind_shadow_results!(
            fwd_b, fwd_block, am_fwd, idx, Operand(fwd_while), n_out, after_outs)
    end
end

function _diff_loop_fwd!(
        ctx::DiffContext,
        fwd_b::SCIBuilder,
        am_fwd::AdjointMap,
        idx::Int,
        op::LoopOp,
        typ::TypeRef,
        fwd_block::Block,
        cf_getfields::Dict{Int,Vector{Tuple{Int,Int}}},
        extra_tbr::Set{Int};
        record_tbr::Bool = true
)
    cnt_slot = add_slot!(fwd_b.tape_layout, TypeRef(Int), :counter)
    tag_slot = add_slot!(fwd_b.tape_layout, TypeRef(UInt8), :tag)
    ctx.loop_slots[idx] = (cnt_slot, tag_slot)

    tag_stk = emit_get_stack!(fwd_b, fwd_block, tag_slot, TypeRef(UInt8))
    p0 = emit!(fwd_b, fwd_block,
        Expr(:call, GlobalRef(IRDiff, :_stack_ptr), tag_stk), TypeRef(Int))

    cs = ctx.index.loops[idx]
    inits = _carry_inits(cs)
    passed = _operand_lists(inits)
    exits = Vector{Operand}[]
    for t in cs.terminators
        t isa ContinueOp && push!(passed, _operands(t.values))
        t isa BreakOp && push!(exits, _operands(t.values))
    end
    new_bargs = BlockArgument[next_barg!(fwd_b, TypeRef(ba.type)) for ba in op.body.args]
    fwd_body = Block(new_bargs, IRStructurizer.SSAMap(), nothing, fwd_block)
    am_body = _copy_map(am_fwd)
    for (k, (oba, nba)) in enumerate(zip(op.body.args, new_bargs))
        am_body.val_map[oba] = Operand(nba)
        has_undef = _maybe_undef(
            TypeRef(oba.type), k, passed)
        # As for counted loops, scalar carries only need a tape slot
        # when the reverse computation actually needs their primal.
        bt = TypeRef(widen_type(oba.type))
        if record_tbr && !has_undef &&
           (oba.id in ctx.analysis.tbr_blockargs || !(bt.type <: Union{Int,Base.IEEEFloat}))
            if bt.type !== Nothing && !(isbitstype(bt.type) && sizeof(bt.type) == 0)
                slot, et = _ensure_barg_tbr_slot!(ctx, fwd_b, oba.id, bt)
                emit_push!(fwd_b, fwd_body, slot, et, Operand(nba))
            end
        end
    end
    arg_outs = _shadow_outs(ctx, _map_types(ba -> widen_type(ba.type), op.body.args),
        vcat(_operand_lists(op.body.args), passed))
    res_types = typ.type <: Tuple ? _params_from(typ.type, 1) : TypeList()
    res_outs = _shadow_outs(
        ctx, res_types, exits)
    append!(new_bargs,
        _bind_shadow_args!(
            ctx, fwd_b, fwd_body, am_body, op.body.args, arg_outs, record_tbr,
            passed))
    _differentiate_block_fwd!(ctx, fwd_b, am_body, op.body, fwd_body, extra_tbr;
        record_tbr, push_loop_tags_slot = tag_slot,
        outs = RegionOuts(ShadowOuts(), arg_outs, res_outs, length(res_types)))

    finit = _with_shadows!(fwd_b, fwd_block, am_fwd, inits, arg_outs)
    fwd_loop = emit!(
        fwd_b, fwd_block, LoopOp(fwd_body, _raws(finit)),
        TypeRef(_with_shadow_types(
            typ, res_outs)))
    _bind_shadow_results!(
        fwd_b, fwd_block, am_fwd, idx, Operand(fwd_loop), length(res_types), res_outs)
    am_fwd.val_map[SSAValue(idx)] = Operand(fwd_loop)

    p1 = emit!(fwd_b, fwd_block,
        Expr(:call, GlobalRef(IRDiff, :_stack_ptr), tag_stk), TypeRef(Int))
    n_iters = emit!(fwd_b, fwd_block, Expr(:call, Base.sub_int, p1, p0), TypeRef(Int))
    record_tbr && emit_push!(fwd_b, fwd_block, cnt_slot, TypeRef(Int), Operand(n_iters))
end

#=============================================================================
 Reverse Pass Emitter
=============================================================================#

# Recover the strides of a dense reshape from its dimensions. The primal
# getindex has already checked the Cartesian index against this shape.
function _linear_reshape_index!(ctx::DiffContext, b::SCIBuilder, block::Block,
        am::AdjointMap, array::Operand, indices::Vector{Operand}, resolved::Vector{Operand})
    _raw(array) isa SSAValue && length(indices) > 1 || return resolved
    A = _orig_type(array, ctx.arg_types, ctx.ssa_types)
    A.type isa DataType && isconcretetype(A.type) && A.type <: Array &&
        _params(A.type)[2] === length(indices) || return resolved
    inst = IRStructurizer.def(ctx.index.defs, SSAValue(_id(array)))::Instruction
    call = _extract_call(_statement(inst))
    call.fn.f === Base.reshape && length(call.args) == length(indices) + 1 ||
        return resolved
    _orig_type(call.args[1], ctx.arg_types, ctx.ssa_types).type <: Array || return resolved
    all(i -> _orig_type(i, ctx.arg_types, ctx.ssa_types).type === Int, indices) ||
        return resolved
    dims = call.args[2:end]
    all(
        d -> _raw(d) isa Int || (_raw(d) isa Argument &&
                                 ctx.arg_types[_id(d)].type === Int),
        dims) || return resolved
    offset = last(resolved)
    for k in (length(indices) - 1):-1:1
        z = emit!(b, block, Expr(:call, Base.sub_int, _raw(offset), 1), TypeRef(Int))
        stride = resolve_val(am, dims[k])
        p = emit!(b, block, Expr(:call, Base.mul_int, z, _raw(stride)), TypeRef(Int))
        offset = Operand(emit!(b, block, Expr(:call, Base.add_int, p, _raw(resolved[k])),
            TypeRef(Int)))
    end
    return Operand[offset]
end

function _differentiate_block_rev!(
        ctx::DiffContext,
        rev_b::SCIBuilder,
        am_rev::AdjointMap,
        orig_block::Block,
        rev_block::Block,
        outer_needed::Set{Int};
        consume_tbr::Bool = true,
        loop_carry_adjs::Union{Nothing,_LoopAdjoints} = nothing
)
    insts = collect(instructions(orig_block))
    cf_getfields = ctx.index.regions[orig_block].projections
    pop_before_pos, _ = _compute_block_primal_needs(ctx, orig_block, outer_needed)

    loads = _RematLoads()
    # Helper to pop any TBR SSAs due right before reversing position `p`
    function _pop_due_at!(p::Int)
        consume_tbr || return
        ids = get(pop_before_pos, p, nothing)
        ids === nothing && return
        for id in reverse(ids)
            if haskey(ctx.remat_getfield, id)
                _remat_getfield!(ctx, rev_b, rev_block, am_rev, id)
            elseif haskey(ctx.remat_getindex, id) || haskey(ctx.remat_ops, id)
                _raw(_remat_val!(
                    ctx, rev_b, rev_block, am_rev, Operand(SSAValue(id)), loads))
            elseif haskey(ctx.tbr_slots, id) && !haskey(am_rev.val_map, SSAValue(id))
                slot, et = ctx.tbr_slots[id]
                am_rev.val_map[SSAValue(id)] = Operand(emit_pop!(
                    rev_b, rev_block, slot, et))
            end
            if haskey(ctx.shadow_tbr_slots, id) && !haskey(am_rev.shadows, SSAValue(id))
                sh_slot, sh_et = ctx.shadow_tbr_slots[id]
                sh_val = emit_pop!(rev_b, rev_block, sh_slot, sh_et)
                am_rev.shadows[SSAValue(id)] = Operand(sh_val)
            end
        end
    end

    # Zero any freshly-allocated intermediate shadow AFTER reversing its defining instruction,
    # so downstream aliases (e.g., _BCShadow, views) accumulate into it first, while keeping
    # the shadow clean for multi-tangent reverse passes sharing the same forward tape.
    function _cleanup_alloc_shadow!(idx::Int)
        if haskey(ctx.shadow_tbr_slots, idx)
            sh_slot, sh_et = ctx.shadow_tbr_slots[idx]
            kind = rev_b.tape_layout.slots[sh_slot].kind
            # `:shadow_struct`: the memory referenced by the fields belongs to other values
            clean! = kind === :shadow_alloc ? zero_shadow! :
                     kind === :shadow_struct ? zero_shadow_numbers! : nothing
            sh_val = get_shadow(am_rev, Operand(SSAValue(idx)))
            if clean! !== nothing && _raw(sh_val) !== nothing
                emit!(rev_b, rev_block, Expr(:call, clean!, _raw(sh_val)), sh_et)
            end
        end
    end

    # Pop values needed by terminator
    _pop_due_at!(length(insts) + 1)

    # Reverse walk over instructions
    for pos in length(insts):-1:1
        # Now that the statement after this one is reversed
        pos == length(insts) ||
            _restore_constants!(ctx, rev_b, rev_block, insts[pos + 1].ssa_idx)
        _pop_due_at!(pos)
        inst = insts[pos]
        idx = inst.ssa_idx
        idx in ctx.analysis.dead_throw_ssas && continue
        try
            stmt = _statement(inst)
            typ = _result_type(inst)
            orig_ssa = SSAValue(idx)
            act = _orig_activity(Operand(orig_ssa), ctx.analysis)
            dy = get_adj(am_rev, Operand(orig_ssa))

            if stmt isa IfOp
                _diff_if_rev!(ctx, rev_b, am_rev, idx, stmt, typ, rev_block, cf_getfields,
                    outer_needed; loop_carry_adjs)
                continue
            elseif stmt isa ForOp
                _diff_for_rev!(ctx, rev_b, am_rev, idx, stmt, typ, rev_block,
                    cf_getfields, outer_needed)
                continue
            elseif stmt isa WhileOp
                _diff_while_rev!(ctx, rev_b, am_rev, idx, stmt, typ, rev_block,
                    cf_getfields, outer_needed)
                continue
            elseif stmt isa LoopOp
                _diff_loop_rev!(ctx, rev_b, am_rev, idx, stmt, typ, rev_block,
                    cf_getfields, outer_needed)
                continue
            elseif stmt isa PiNode
                if _raw(dy) !== nothing &&
                   _orig_activity(Operand(stmt.val), ctx.analysis) != ACT_CONST
                    vt = _orig_type(Operand(stmt.val), ctx.arg_types, ctx.ssa_types)
                    accum_adj!(rev_b, rev_block, am_rev, Operand(stmt.val), dy, vt)
                end
                continue
            end

            call = _extract_call(stmt)
            fn, fn_raw, args, is_invoke = call.fn, call.callee, call.args, call.is_invoke
            if fn.f === nothing && !(stmt isa Expr && stmt.head === :new)
                continue
            end

            # 1. getfield
            if fn.f === Core.getfield && length(args) >= 2
                obj, fld = args[1], args[2]
                if _raw(obj) isa SSAValue && haskey(cf_getfields, _id(obj)) &&
                   _raw(fld) isa Int
                    # Handled by CF op reverse via cf_getfields!
                    continue
                end
                obj_act = _orig_activity(obj, ctx.analysis)
                obj_typ = _orig_type(obj, ctx.arg_types, ctx.ssa_types)
                if _raw(dy) !== nothing && (obj_act == ACT_ACTIVE || obj_act == ACT_MIXED)
                    accum = if _is_dynamic_field(fld)
                        cur_adj, _ = _materialize_zero_adj!(
                            rev_b, rev_block, am_rev, ctx, obj)
                        Expr(:call, GlobalRef(IRDiff, :accum_index_tangent), _raw(cur_adj),
                            _raw(resolve_val(am_rev, fld)), _raw(dy))
                    else
                        Expr(:call, GlobalRef(IRDiff, :accum_field_tangent),
                            _raw(get_adj(am_rev, obj)),
                            Val(_raw(fld) isa QuoteNode ? _quote_value(fld) : _raw(fld)), _raw(dy), obj_typ.type)
                    end
                    new_adj = emit!(
                        rev_b, rev_block, accum, TypeRef(cotangent_type(obj_typ.type)))
                    am_rev.adj[obj] = Operand(new_adj)
                elseif _raw(dy) !== nothing && obj_act == ACT_DUPLICATED && act == ACT_MIXED
                    throw(ArgumentError("IRDiff reverse mode does not support the field `$(_raw(fld))` of a \
                        `$(obj_typ.type)`: it holds both numbers and arrays, in a mutable struct"))
                elseif _raw(dy) !== nothing && obj_act == ACT_DUPLICATED &&
                       act == ACT_ACTIVE
                    fld = resolve_val(am_rev, fld)
                    obj_sh = get_shadow(am_rev, obj)
                    if _raw(obj_sh) !== nothing
                        cur_f = emit!(
                            rev_b, rev_block,
                            Expr(:call, Core.getfield, _raw(obj_sh), _raw(fld)), typ)
                        new_f = emit!(rev_b, rev_block,
                            Expr(:call, GlobalRef(IRDiff, :accumulate_tangent),
                                cur_f, _raw(dy)),
                            typ)
                        emit!(
                            rev_b, rev_block,
                            Expr(
                                :call, Core.setfield!, _raw(obj_sh), _raw(fld), new_f), TypeRef(Nothing))
                    end
                end
                continue
            end

            # 2. setfield!
            if fn.f === Core.setfield! && length(args) == 3
                s, fld, v = args[1], args[2], args[3]
                rs = resolve_val(am_rev, s)
                ds = get_shadow(am_rev, s)
                vt = _orig_type(v, ctx.arg_types, ctx.ssa_types)
                fld_val = _is_dynamic_field(fld) ? resolve_val(am_rev, fld) :
                          _raw(fld) isa QuoteNode ? fld : Operand(QuoteNode(_raw(fld)))
                if _is_memory_field(_orig_type(s, ctx.arg_types, ctx.ssa_types), vt)
                    # What was read from the field has accumulated in the shadow of `v` itself. Only the numbers next
                    # to the memory have a cotangent of their own.
                    if _raw(ds) !== nothing && _orig_activity(v, ctx.analysis) == ACT_MIXED
                        elem = emit!(rev_b, rev_block,
                            Expr(:call, Core.getfield, _raw(ds), _raw(fld_val)), vt)
                        dv = _emit_element_cotangent!(rev_b, rev_block, elem, ds, vt)
                        accum_adj!(rev_b, rev_block, am_rev, v, Operand(dv), vt)
                    end
                    for (slots, o) in zip((ctx.ow_shadow_slots, ctx.ow_slots),
                        _operands(Any[_raw(ds), _raw(rs)]))
                        haskey(slots, idx) || continue
                        saved = emit_pop!(rev_b, rev_block, slots[idx]...)
                        emit!(rev_b, rev_block,
                            Expr(:call, GlobalRef(IRDiff, :_restore_field!),
                                _raw(o), _raw(fld_val), saved), TypeRef(Nothing))
                    end
                    continue
                end
                is_ow = haskey(ctx.ow_slots, idx)
                saved = if is_ow
                    slot, et = ctx.ow_slots[idx]
                    emit_pop!(rev_b, rev_block, slot, et)
                else
                    nothing
                end
                dv = emit!(
                    rev_b,
                    rev_block,
                    Expr(:call, GlobalRef(IRDiff, :_ir_setfield_rev!),
                        _raw(rs), _raw(ds), _raw(fld_val), saved, Val(is_ow)),
                    _raw(ds) === nothing ? TypeRef(Nothing) : vt
                )
                if _raw(ds) !== nothing && _orig_activity(v, ctx.analysis) == ACT_ACTIVE
                    accum_adj!(rev_b, rev_block, am_rev, v, Operand(dv), vt)
                elseif _raw(ds) !== nothing &&
                       _orig_activity(v, ctx.analysis) == ACT_DUPLICATED
                    v_sh = get_shadow(am_rev, v)
                    _raw(v_sh) !== nothing && emit!(rev_b, rev_block,
                        Expr(:call, GlobalRef(IRDiff, :accumulate_tangent!),
                            _raw(v_sh), dv),
                        TypeRef(Nothing))
                end
                continue
            end

            _check_shadows(ctx, am_rev, idx, fn, args, act, dy)

            # Mixed reads also scatter scalar cotangents via the ordinary indexing primitives.
            act == ACT_DUPLICATED && _is_memory_element_access(ctx, fn, args, typ, act) &&
                continue
            if (fn.f === Base.setindex! && length(args) >= 3 ||
                fn.f === Core.memoryrefset! && length(args) >= 2) &&
               _is_memory_element(_orig_type(args[1], ctx.arg_types, ctx.ssa_types),
                _orig_type(args[2], ctx.arg_types, ctx.ssa_types))
                ridxs = Operand[resolve_val(am_rev, a) for a in args[3:end]]
                dA = get_shadow(am_rev, args[1])
                v = args[2]
                if _raw(dA) !== nothing && _orig_activity(v, ctx.analysis) == ACT_MIXED
                    vt = _orig_type(v, ctx.arg_types, ctx.ssa_types)
                    read = fn.f === Base.setindex! ? Base.getindex : Core.memoryrefget
                    elem = emit!(rev_b, rev_block,
                        Expr(:call, read, _raw(dA), _raws(ridxs)...), vt)
                    dv = _emit_element_cotangent!(rev_b, rev_block, elem, dA, vt)
                    accum_adj!(rev_b, rev_block, am_rev, v, Operand(dv), vt)
                end
                for (slots, A) in zip((ctx.ow_shadow_slots, ctx.ow_slots),
                    _operands(Any[_raw(dA), _raw(resolve_val(am_rev, args[1]))]))
                    haskey(slots, idx) || continue
                    saved = emit_pop!(rev_b, rev_block, slots[idx]...)
                    emit!(rev_b, rev_block,
                        Expr(:call, GlobalRef(IRDiff, :_restore_element!),
                            _raw(A), saved, _raws(ridxs)...), TypeRef(Nothing))
                end
                continue
            end

            # 3. getindex & memoryrefget
            if fn.f === Base.getindex && !isempty(args) &&
               _is_memory_array_type(TypeRef(widen_type(_orig_type(
                   args[1], ctx.arg_types, ctx.ssa_types).type)))
                A = args[1]
                idxs = args[2:end]
                dA = get_shadow(am_rev, A)
                d_eff = _raw(dy) !== nothing ? dy : get_shadow(am_rev, Operand(orig_ssa))
                if _raw(dA) !== nothing && _raw(d_eff) !== nothing
                    ridxs = Operand[resolve_val(am_rev, ix) for ix in idxs]
                    A_typ = _orig_type(A, ctx.arg_types, ctx.ssa_types)
                    if is_gpu_array_type(A_typ)
                        emit!(
                            rev_b, rev_block,
                            Expr(
                                :call, gpu_getindex_gather_rev!, _raw(dA),
                                _raw(d_eff), _raws(ridxs)...),
                            TypeRef(Any))
                    else
                        ridxs = _linear_reshape_index!(
                            ctx, rev_b, rev_block, am_rev, A, idxs, ridxs)
                        emit!(
                            rev_b, rev_block,
                            Expr(
                                :call, prim_getindex_rev!, _raw(dA),
                                _raw(d_eff), _raws(ridxs)...), TypeRef(Nothing))
                    end
                end
                continue
            elseif fn.f === Core.memoryrefget && !isempty(args)
                ref = args[1]
                dref = get_shadow(am_rev, ref)
                if _raw(dref) !== nothing && _raw(dy) !== nothing
                    emit!(rev_b, rev_block,
                        Expr(:call, GlobalRef(IRDiff, :prim_memoryrefget_rev!),
                            _raw(dref), _raw(dy)),
                        TypeRef(Nothing))
                end
                continue
            end

            # 4. setindex! & memoryrefset!
            if fn.f === Base.setindex! && length(args) >= 3 &&
               _is_array_type(TypeRef(widen_type(_orig_type(
                   args[1], ctx.arg_types, ctx.ssa_types).type)))
                A, v = args[1], args[2]
                idxs = args[3:end]
                rA = resolve_val(am_rev, A)
                dA = get_shadow(am_rev, A)
                ridxs = Operand[resolve_val(am_rev, ix) for ix in idxs]
                is_ow = haskey(ctx.ow_slots, idx)
                saved = if is_ow
                    emit_pop!(rev_b, rev_block, ctx.ow_slots[idx]...)
                else
                    nothing
                end
                vt = _orig_type(v, ctx.arg_types, ctx.ssa_types)
                et = _overwritten_type(ctx, args)
                v_act = _orig_activity(v, ctx.analysis)
                is_slice_arr = _has_nonscalar_index(ctx, idxs)
                dv_typ = _raw(dA) === nothing ? TypeRef(Nothing) :
                         (is_slice_arr ? et : _element_type(et))
                dv = emit!(
                    rev_b,
                    rev_block,
                    Expr(:call, GlobalRef(IRDiff, :prim_setindex_rev!),
                        _raw(rA), _raw(dA), saved, Val(is_ow), _raws(ridxs)...),
                    dv_typ
                )
                if !is_slice_arr
                    dv = _emit_element_cotangent!(rev_b, rev_block, dv, dA, vt)
                    dv = _emit_stored_cotangent!(rev_b, rev_block, dv, dA, et, vt)
                end
                if _raw(dA) !== nothing && v_act == ACT_ACTIVE
                    accum_adj!(rev_b, rev_block, am_rev, v, Operand(dv), vt)
                elseif _raw(dA) !== nothing &&
                       (v_act == ACT_DUPLICATED || v_act == ACT_MIXED)
                    v_sh = get_shadow(am_rev, v)
                    _raw(v_sh) !== nothing && emit!(rev_b, rev_block,
                        Expr(:call, GlobalRef(IRDiff, :accumulate_tangent!),
                            _raw(v_sh), dv),
                        TypeRef(Nothing))
                end
                continue
            elseif fn.f === Core.memoryrefset! && length(args) >= 2
                ref, v = args[1], args[2]
                rref = resolve_val(am_rev, ref)
                dref = get_shadow(am_rev, ref)
                is_ow = haskey(ctx.ow_slots, idx)
                saved = if is_ow
                    emit_pop!(rev_b, rev_block, ctx.ow_slots[idx]...)
                else
                    nothing
                end
                vt = _orig_type(v, ctx.arg_types, ctx.ssa_types)
                et = _overwritten_type(ctx, args)
                dv = emit!(
                    rev_b,
                    rev_block,
                    Expr(:call, GlobalRef(IRDiff, :_ir_memoryrefset_rev!),
                        _raw(rref), _raw(dref), saved, Val(is_ow)),
                    _raw(dref) === nothing ? TypeRef(Nothing) : _element_type(et)
                )
                dv = _emit_element_cotangent!(rev_b, rev_block, dv, dref, vt)
                dv = _emit_stored_cotangent!(rev_b, rev_block, dv, dref, et, vt)
                if _raw(dref) !== nothing && _orig_activity(v, ctx.analysis) == ACT_ACTIVE
                    accum_adj!(rev_b, rev_block, am_rev, v, Operand(dv), vt)
                end
                continue
            end

            # 5. Zero-copy views (shadow reconstructed lazily in reverse if needed)
            if _is_shadow_view(ctx, fn, args)
                continue
            end

            # 6. Core.tuple & Expr(:new, ...)
            if fn.f === Core.tuple || (stmt isa Expr && stmt.head === :new)
                val_args = stmt isa Expr && stmt.head === :new ?
                           _operands(stmt.args[2:end]) : args
                if idx in ctx.bc_arg_tuples
                    ds = get_shadow(am_rev, Operand(orig_ssa))
                    for (k, a) in enumerate(val_args)
                        _is_active_scalar(ctx, a) || continue
                        at = _orig_type(a, ctx.arg_types, ctx.ssa_types)
                        rk = emit_getfield!(
                            rev_b, rev_block, ds, k,
                            TypeRef(Base.RefValue{cotangent_type(at.type)}))
                        dk = emit!(rev_b, rev_block,
                            Expr(:call, GlobalRef(IRDiff, :_take_accumulated!), rk),
                            TypeRef(cotangent_type(at.type)))
                        accum_adj!(rev_b, rev_block, am_rev, a, Operand(dk), at)
                    end
                end
                if _raw(dy) !== nothing && (act == ACT_ACTIVE || act == ACT_MIXED)
                    for (k, a) in enumerate(val_args)
                        a_act = _orig_activity(a, ctx.analysis)
                        if a_act == ACT_ACTIVE || a_act == ACT_MIXED
                            at = _orig_type(a, ctx.arg_types, ctx.ssa_types)
                            dk = emit_getfield!(
                                rev_b, rev_block, dy, k, TypeRef(cotangent_type(at.type)))
                            accum_adj!(rev_b, rev_block, am_rev, a, Operand(dk), at)
                        end
                    end
                elseif act == ACT_DUPLICATED
                    ds = get_shadow(am_rev, Operand(orig_ssa))
                    if _raw(ds) !== nothing
                        for (k, a) in enumerate(val_args)
                            if _orig_activity(a, ctx.analysis) == ACT_ACTIVE
                                at = _orig_type(a, ctx.arg_types, ctx.ssa_types)
                                dk = emit_getfield!(
                                    rev_b, rev_block, ds, k, TypeRef(cotangent_type(at.type)))
                                accum_adj!(rev_b, rev_block, am_rev, a, Operand(dk), at)
                            end
                        end
                    end
                end
                continue
            end

            # 7b. Core.typeassert is the identity on its value argument. The
            # type argument is inactive; only immutable active values use this
            # direct path, while mutable shadows keep the existing dispatch.
            if fn.f === Core.typeassert && length(args) == 2 &&
               _orig_activity(args[1], ctx.analysis) == ACT_ACTIVE
                d_eff = _raw(dy) !== nothing ? dy : get_shadow(am_rev, Operand(orig_ssa))
                if _raw(d_eff) !== nothing
                    at = _orig_type(args[1], ctx.arg_types, ctx.ssa_types)
                    accum_adj!(rev_b, rev_block, am_rev, args[1], d_eff, at)
                end
                continue
            end

            # 7. Core float intrinsics (fast direct path)
            if _raw(dy) !== nothing && _emit_core_float_rev!(
                rev_b, rev_block, am_rev, ctx, fn, args, typ, dy)
                continue
            end

            # 8. Rules dispatch reverse
            if haskey(ctx.rule_tape_slots, idx)
                d_eff = _raw(dy) !== nothing ? dy : get_shadow(am_rev, Operand(orig_ssa))
                if haskey(ctx.sub_plan_cache, idx)
                    child_plan = ctx.sub_plan_cache[idx]
                    slot, sub_t = ctx.rule_tape_slots[idx]
                    child_tape = emit_pop!(rev_b, rev_block, slot, sub_t)
                    callees = _called_values(fn, fn_raw, args)
                    sh_args = Operand[get_shadow(am_rev, a) for a in callees]
                    rargs = Operand[resolve_val(am_rev, a) for a in callees]
                    ret_act = child_plan.ret_activity
                    ret_t = TypeRef(widen_type(child_plan.ret_type.type))
                    dret_arg = if ret_act == ACT_CONST
                        Operand(nothing)
                    elseif ret_act == ACT_MIXED
                        ct = TypeRef(cotangent_type(ret_t.type))
                        fsh_t = TypeRef(_mixed_fshadow_type(ret_t))
                        fsh = get_shadow(am_rev, Operand(orig_ssa))
                        if _raw(fsh) === nothing
                            rslot = _return_shadow_slot(child_plan.tape_layout)
                            if rslot !== nothing
                                fsh = Operand(emit!(rev_b, rev_block,
                                    Expr(:call, GlobalRef(IRDiff, :_return_shadow),
                                        child_tape, Val(rslot)),
                                    fsh_t))
                            end
                        end
                        Operand(emit!(rev_b, rev_block,
                            Expr(:call, MixedCotangent,
                                _raw(dy) === nothing ?
                                _materialize_zero_val!(rev_b, rev_block, ret_t, ct) :
                                _raw(dy),
                                _raw(fsh)),
                            TypeRef(MixedCotangent{ct.type,fsh_t.type})))
                    elseif _raw(d_eff) === nothing && ret_act == ACT_DUPLICATED
                        # The result is not used here: its own shadow holds its cotangent
                        Operand(emit!(rev_b, rev_block,
                            Expr(:call, GlobalRef(IRDiff, :_return_shadow), child_tape,
                                Val(_return_shadow_slot(child_plan.tape_layout))),
                            TypeRef(shadow_type_for_arg(ret_t, ret_act))))
                    elseif _raw(d_eff) === nothing
                        Operand(_materialize_zero_val!(
                            rev_b, rev_block, ret_t, TypeRef(cotangent_type(ret_t.type))))
                    elseif ret_act == ACT_ACTIVE && !Base.isconcretetype(ret_t.type)
                        ct = TypeRef(cotangent_type(ret_t.type))
                        Operand(emit!(rev_b, rev_block,
                            Expr(:call, GlobalRef(IRDiff, :_union_cotangent),
                                ct.type, _raw(d_eff)), ct))
                    else
                        d_eff
                    end
                    grad_ts = TypeList()
                    for k in eachindex(callees)
                        k_act = child_plan.activities[k]::ActivityKind
                        push!(grad_ts,
                            k_act == ACT_ACTIVE || k_act == ACT_MIXED ?
                            cotangent_type(_orig_type(
                                callees[k], ctx.arg_types, ctx.ssa_types).type) : Nothing)
                    end
                    grads = emit!(rev_b, rev_block,
                        _child_call(fn.f,
                            fn.f === _with_precision ? _raw(resolve_val(am_rev, args[1])) :
                            0,
                            _closure(child_plan.rev_mc), child_tape, _raw(dret_arg),
                            _raws(rargs)..., _raws(sh_args)...),
                        TypeRef(Tuple{_raw_types(grad_ts)...}))
                    for (k, a) in enumerate(callees)
                        grad_ts[k].type === Nothing && continue
                        gk = emit_getfield!(rev_b, rev_block, Operand(grads), k, grad_ts[k])
                        accum_adj!(rev_b, rev_block, am_rev, a, Operand(gk),
                            _orig_type(a, ctx.arg_types, ctx.ssa_types))
                    end
                else
                    call_argtypes = TypeRef(Tuple{_raw_types(_map_types(
                        (a) -> _orig_type(
                            a, ctx.arg_types, ctx.ssa_types).type,
                        args))...})
                    rule_kind = _safe_resolve_call_rule(fn, call_argtypes, ctx.config)
                    slot, et = ctx.rule_tape_slots[idx]
                    rtape = slot == 0 ? nothing : emit_pop!(rev_b, rev_block, slot, et)
                    if rule_kind === :chainrule && _raw(d_eff) !== nothing
                        rargs = Operand[resolve_val(am_rev, a) for a in args]
                        sh_args = Operand[get_shadow(am_rev, a) for a in args]
                        arg_acts = Tuple(_orig_activity(a, ctx.analysis) for a in args)
                        rargs_tup = emit!(
                            rev_b, rev_block, Expr(:call, Core.tuple, _raws(rargs)...),
                            _builder_tuple_type(rev_b, ctx, rargs))
                        sh_tup = emit!(
                            rev_b, rev_block, Expr(:call, Core.tuple, _raws(sh_args)...),
                            _builder_tuple_type(rev_b, ctx, sh_args))
                        pb_res = emit!(rev_b,
                            rev_block,
                            Expr(:call, chainrule_rev, rtape, _raw(d_eff),
                                Val(arg_acts), rargs_tup, sh_tup),
                            TypeRef(Tuple))
                        for (k, a) in enumerate(args)
                            a_act = _orig_activity(a, ctx.analysis)
                            if a_act == ACT_ACTIVE || a_act == ACT_MIXED
                                at = _orig_type(a, ctx.arg_types, ctx.ssa_types)
                                gk = emit_getfield!(
                                    rev_b, rev_block, Operand(pb_res), k,
                                    TypeRef(cotangent_type(at.type)))
                                accum_adj!(rev_b, rev_block, am_rev, a, Operand(gk), at)
                            end
                        end
                    elseif rule_kind === :enzyme
                        # A function that modifies its arguments has a reverse even if its result has no derivative
                        if _raw(d_eff) === nothing && act == ACT_ACTIVE
                            d_eff = Operand(_materialize_zero_val!(
                                rev_b, rev_block, typ, TypeRef(cotangent_type(typ.type))))
                        end
                        rev_args = Operand[]
                        mixed_refs = Dict{Int,Operand}()
                        for (k, a) in enumerate(args)
                            ra = resolve_val(am_rev, a)
                            a_act = _orig_activity(a, ctx.analysis)
                            at = TypeRef(widen_type(_orig_type(
                                a, ctx.arg_types, ctx.ssa_types).type))
                            sh_a = get_shadow(am_rev, a)
                            if a_act == ACT_DUPLICATED && _raw(sh_a) !== nothing
                                sh_a = _full_shadow!(rev_b, rev_block, ra, sh_a, at)
                                push!(rev_args,
                                    Operand(emit!(rev_b, rev_block,
                                        Expr(:call, EnzymeCore.Duplicated,
                                            _raw(ra), _raw(sh_a)), _annotation_type(
                                            EnzymeCore.Duplicated, at))))
                            elseif a_act == ACT_MIXED && _raw(sh_a) !== nothing
                                ref_sh = emit!(rev_b, rev_block,
                                    Expr(
                                        :call, GlobalRef(IRDiff, :_to_mixed_ref),
                                        _raw(ra), _raw(sh_a)),
                                    TypeRef(Base.RefValue{at.type}))
                                mixed_refs[k] = Operand(ref_sh)
                                push!(rev_args,
                                    Operand(emit!(rev_b, rev_block,
                                        Expr(:call, EnzymeCore.MixedDuplicated,
                                            _raw(ra), ref_sh), _annotation_type(
                                            EnzymeCore.MixedDuplicated, at))))
                            elseif a_act == ACT_ACTIVE
                                push!(rev_args,
                                    Operand(emit!(rev_b, rev_block,
                                        Expr(:call, EnzymeCore.Active, _raw(ra)), _annotation_type(
                                            EnzymeCore.Active, at))))
                            else
                                push!(rev_args,
                                    Operand(emit!(rev_b, rev_block,
                                        Expr(:call, EnzymeCore.Const, _raw(ra)), _annotation_type(
                                            EnzymeCore.Const, at))))
                            end
                        end
                        ret_ann = TypeRef(_return_annotation(ctx, act, fn, args, typ))
                        f_ann = emit!(rev_b, rev_block,
                            Expr(
                                :call, EnzymeCore.Const, _raw(resolve_val(am_rev, fn_raw))),
                            _annotation_type(EnzymeCore.Const, TypeRef(Core.Typeof(fn.f))))
                        er_res = emit!(
                            rev_b,
                            rev_block,
                            Expr(:call, enzyme_reverse, _rule_config(length(args)),
                                ret_ann.type, f_ann, _raw(d_eff), rtape, _raws(rev_args)...),
                            TypeRef(Tuple)
                        )
                        for (k, a) in enumerate(args)
                            a_act = _orig_activity(a, ctx.analysis)
                            if a_act == ACT_ACTIVE
                                at = _orig_type(a, ctx.arg_types, ctx.ssa_types)
                                C = TypeRef(cotangent_type(at.type))
                                parts = _has_inactive_parts(at)
                                gk = emit_getfield!(rev_b, rev_block, Operand(er_res), k,
                                    parts ? TypeRef(Any) : C)
                                # The rule gives a value of the type of the argument
                                parts && (gk = emit!(rev_b, rev_block,
                                    Expr(:call, GlobalRef(IRDiff, :_to_cotangent),
                                        C.type, gk), C))
                                accum_adj!(rev_b, rev_block, am_rev, a, Operand(gk), at)
                            elseif a_act == ACT_MIXED && haskey(mixed_refs, k)
                                at = TypeRef(widen_type(_orig_type(
                                    a, ctx.arg_types, ctx.ssa_types).type))
                                ret_k = emit_getfield!(
                                    rev_b, rev_block, Operand(er_res), k, TypeRef(Any))
                                gk = emit!(rev_b, rev_block,
                                    Expr(
                                        :call, GlobalRef(IRDiff, :_mixed_enzyme_cotangent),
                                        at.type, _raw(mixed_refs[k]), ret_k),
                                    TypeRef(cotangent_type(at.type)))
                                accum_adj!(rev_b, rev_block, am_rev, a, Operand(gk), at)
                            end
                        end
                        haskey(ctx.ow_slots, idx) &&
                            _restore_rule_arrays!(ctx, rev_b, rev_block, am_rev, idx, args)
                    elseif rule_kind === :gpu
                        rargs = Operand[resolve_val(am_rev, a) for a in args]
                        sh_args = Operand[get_shadow(am_rev, a) for a in args]
                        rargs_tup = emit!(
                            rev_b, rev_block, Expr(:call, Core.tuple, _raws(rargs)...),
                            _builder_tuple_type(rev_b, ctx, rargs))
                        sh_tup = emit!(
                            rev_b, rev_block, Expr(:call, Core.tuple, _raws(sh_args)...),
                            _builder_tuple_type(rev_b, ctx, sh_args))
                        gres = emit!(rev_b,
                            rev_block,
                            Expr(:call, gpu_rev, _raw(resolve_val(am_rev, fn_raw)),
                                _raw(d_eff), rtape, rargs_tup, sh_tup),
                            TypeRef(Tuple))
                        for (k, a) in enumerate(args)
                            if _orig_activity(a, ctx.analysis) == ACT_ACTIVE
                                at = _orig_type(a, ctx.arg_types, ctx.ssa_types)
                                # The gradients of a broadcast are accumulated in its `_BCShadow`
                                at.type <: Base.Broadcast.Broadcasted && continue
                                gk = emit_getfield!(
                                    rev_b, rev_block, Operand(gres), k, TypeRef(Any))
                                accum_adj!(rev_b, rev_block, am_rev, a, Operand(gk), at)
                            end
                        end
                    end
                end
                continue
            end

            # 9. Registered math & array primitives (unary / binary / ternary / array BLAS)
            d_eff = _raw(dy) !== nothing ? dy : get_shadow(am_rev, Operand(orig_ssa))
            if fn.f !== nothing &&
               (_raw(d_eff) !== nothing || fn.f === LinearAlgebra.mul! ||
                fn.f === Base.copyto! ||
                fn.f === Base.fill! || fn.f === LinearAlgebra.axpy! ||
                fn.f === LinearAlgebra.axpby! || fn.f === LinearAlgebra.lmul! ||
                fn.f === LinearAlgebra.rmul!)
                call_argtypes = TypeRef(Tuple{_raw_types(_map_types(
                    (a) -> _orig_type(a, ctx.arg_types, ctx.ssa_types).type,
                    args))...})
                rule_kind = _safe_resolve_call_rule(fn, call_argtypes, ctx.config)
                if rule_kind === :primitive
                    ry = resolve_val(am_rev, Operand(orig_ssa))
                    if fn.f === Base.sum && length(args) == 1 && _raw(d_eff) !== nothing
                        dx = get_shadow(am_rev, args[1])
                        rx = resolve_val(am_rev, args[1])
                        emit!(rev_b, rev_block,
                            Expr(:call, prim_sum_rev!, _raw(dx), _raw(rx), _raw(d_eff)), TypeRef(Nothing))
                    elseif fn.f === Base.sum &&
                           call_argtypes.type <: Tuple{typeof(abs2),_NormArray} &&
                           _raw(d_eff) !== nothing
                        dx = get_shadow(am_rev, args[2])
                        rx = resolve_val(am_rev, args[2])
                        if _raw(dx) !== nothing
                            emit!(rev_b, rev_block,
                                Expr(
                                    :call, _sum_abs2_rev!, _raw(dx), _raw(rx), _raw(d_eff)),
                                TypeRef(Nothing))
                        end
                    elseif (fn.f === Base.maximum || fn.f === Base.minimum) &&
                           length(args) == 1 && _raw(d_eff) !== nothing
                        dx = get_shadow(am_rev, args[1])
                        rx = resolve_val(am_rev, args[1])
                        emit!(rev_b, rev_block,
                            Expr(:call, prim_extrema_rev!, _raw(dx),
                                _raw(rx), _raw(ry), _raw(d_eff)), TypeRef(Nothing))
                    elseif fn.f === LinearAlgebra.det && length(args) == 1 &&
                           _raw(d_eff) !== nothing
                        dA = get_shadow(am_rev, args[1])
                        rA = resolve_val(am_rev, args[1])
                        emit!(rev_b, rev_block,
                            Expr(:call, prim_det_rev!, _raw(dA),
                                _raw(rA), _raw(ry), _raw(d_eff)), TypeRef(Nothing))
                    elseif fn.f === Base.copy && length(args) == 1 &&
                           _raw(d_eff) !== nothing
                        dx = get_shadow(am_rev, args[1])
                        if _raw(dx) !== nothing
                            emit!(rev_b, rev_block,
                                Expr(:call, accumulate_tangent!, _raw(dx), _raw(d_eff)), TypeRef(Nothing))
                        end
                    elseif fn.f === LinearAlgebra.dot && length(args) == 2 &&
                           _raw(d_eff) !== nothing
                        rx1, rx2 = resolve_val(am_rev, args[1]),
                        resolve_val(am_rev, args[2])
                        dx1 = get_shadow(am_rev, args[1])
                        dx2 = get_shadow(am_rev, args[2])
                        emit!(
                            rev_b, rev_block,
                            Expr(
                                :call, prim_dot_rev!, _raw(dx1), _raw(dx2),
                                _raw(rx1), _raw(rx2), _raw(d_eff)), TypeRef(Nothing))
                    elseif fn.f === Base.:* && length(args) == 2 &&
                           (_orig_type(args[1], ctx.arg_types, ctx.ssa_types).type <:
                            AbstractArray ||
                            _orig_type(args[2], ctx.arg_types, ctx.ssa_types).type <:
                            AbstractArray) && _raw(d_eff) !== nothing
                        rx1, rx2 = resolve_val(am_rev, args[1]),
                        resolve_val(am_rev, args[2])
                        dx1 = get_shadow(am_rev, args[1])
                        dx2 = get_shadow(am_rev, args[2])
                        emit!(rev_b, rev_block,
                            Expr(:call, prim_matmul_rev!, _raw(dx1), _raw(dx2),
                                _raw(rx1), _raw(rx2), _raw(d_eff)),
                            TypeRef(Nothing))
                    elseif fn.f === LinearAlgebra.mul! && length(args) == 3
                        rC, rA, rB = resolve_val(am_rev, args[1]),
                        resolve_val(am_rev, args[2]), resolve_val(am_rev, args[3])
                        dC = get_shadow(am_rev, args[1])
                        dA = get_shadow(am_rev, args[2])
                        dB = get_shadow(am_rev, args[3])
                        is_ow = haskey(ctx.ow_slots, idx)
                        saved = is_ow ?
                                emit_pop!(
                            rev_b, rev_block, ctx.ow_slots[idx]...) :
                                nothing
                        emit!(rev_b,
                            rev_block,
                            Expr(:call, prim_mul!_rev!, _raw(dC), _raw(dA), _raw(dB),
                                _raw(rC), _raw(rA), _raw(rB), saved, Val(is_ow)),
                            TypeRef(Nothing))
                    elseif fn.f === LinearAlgebra.mul! && length(args) == 5
                        rC = resolve_val(am_rev, args[1])
                        rA = resolve_val(am_rev, args[2])
                        rB = resolve_val(am_rev, args[3])
                        rα = resolve_val(am_rev, args[4])
                        rβ = resolve_val(am_rev, args[5])
                        dC = get_shadow(am_rev, args[1])
                        dA = get_shadow(am_rev, args[2])
                        dB = get_shadow(am_rev, args[3])
                        is_ow = haskey(ctx.ow_slots, idx)
                        saved = is_ow ?
                                emit_pop!(
                            rev_b, rev_block, ctx.ow_slots[idx]...) :
                                nothing
                        dαβ = emit!(rev_b,
                            rev_block,
                            Expr(:call, prim_mul!_rev!, _raw(dC),
                                _raw(dA), _raw(dB), _raw(rC),
                                _raw(rA), _raw(rB), _raw(rα), _raw(rβ), saved, Val(is_ow)),
                            TypeRef(Tuple{Any,Any}))
                        if _orig_activity(args[4], ctx.analysis) == ACT_ACTIVE
                            t4 = _orig_type(args[4], ctx.arg_types, ctx.ssa_types)
                            g4 = emit_getfield!(
                                rev_b, rev_block, Operand(dαβ), 1,
                                TypeRef(cotangent_type(t4.type)))
                            accum_adj!(rev_b, rev_block, am_rev, args[4], Operand(g4), t4)
                        end
                        if _orig_activity(args[5], ctx.analysis) == ACT_ACTIVE
                            t5 = _orig_type(args[5], ctx.arg_types, ctx.ssa_types)
                            g5 = emit_getfield!(
                                rev_b, rev_block, Operand(dαβ), 2,
                                TypeRef(cotangent_type(t5.type)))
                            accum_adj!(rev_b, rev_block, am_rev, args[5], Operand(g5), t5)
                        end
                    elseif fn.f === Base.copyto! && length(args) == 2
                        rdst = resolve_val(am_rev, args[1])
                        ddst = get_shadow(am_rev, args[1])
                        dsrc = get_shadow(am_rev, args[2])
                        is_ow = haskey(ctx.ow_slots, idx)
                        saved = is_ow ?
                                emit_pop!(
                            rev_b, rev_block, ctx.ow_slots[idx]...) :
                                nothing
                        n_copied = emit_pop!(
                            rev_b, rev_block, ctx.copy_slots[idx], TypeRef(Int))
                        emit!(rev_b,
                            rev_block,
                            Expr(:call, prim_copyto!_rev!, _raw(ddst),
                                _raw(dsrc), _raw(rdst), saved, Val(is_ow), n_copied),
                            TypeRef(Nothing))
                    elseif fn.f === Base.copyto! && length(args) == 5
                        rdst = resolve_val(am_rev, args[1])
                        ddst = get_shadow(am_rev, args[1])
                        rdoffs = resolve_val(am_rev, args[2])
                        dsrc = get_shadow(am_rev, args[3])
                        rsoffs = resolve_val(am_rev, args[4])
                        rn = resolve_val(am_rev, args[5])
                        is_ow = haskey(ctx.ow_slots, idx)
                        saved = is_ow ?
                                emit_pop!(
                            rev_b, rev_block, ctx.ow_slots[idx]...) :
                                nothing
                        emit!(rev_b,
                            rev_block,
                            Expr(:call, prim_copyto5!_rev!,
                                _raw(ddst), _raw(dsrc), _raw(rdst),
                                _raw(rdoffs), _raw(rsoffs), _raw(rn), saved, Val(is_ow)),
                            TypeRef(Nothing))
                    elseif fn.f === LinearAlgebra.axpy! && length(args) == 3
                        rα = resolve_val(am_rev, args[1])
                        rx = resolve_val(am_rev, args[2])
                        ry_arg = resolve_val(am_rev, args[3])
                        dx = get_shadow(am_rev, args[2])
                        dy_arg = get_shadow(am_rev, args[3])
                        is_ow = haskey(ctx.ow_slots, idx)
                        saved = is_ow ?
                                emit_pop!(
                            rev_b, rev_block, ctx.ow_slots[idx]...) :
                                nothing
                        t1 = _orig_type(args[1], ctx.arg_types, ctx.ssa_types)
                        dα = emit!(rev_b, rev_block,
                            Expr(:call, prim_axpy!_rev!, _raw(dy_arg),
                                _raw(dx), _raw(ry_arg), _raw(rα), _raw(rx),
                                saved, Val(is_ow)),
                            TypeRef(widen_type(t1.type)))
                        if _orig_activity(args[1], ctx.analysis) == ACT_ACTIVE
                            accum_adj!(rev_b, rev_block, am_rev, args[1], Operand(dα), t1)
                        end
                    elseif fn.f === LinearAlgebra.axpby! && length(args) == 4
                        rα = resolve_val(am_rev, args[1])
                        rx = resolve_val(am_rev, args[2])
                        rβ = resolve_val(am_rev, args[3])
                        ry_arg = resolve_val(am_rev, args[4])
                        dx = get_shadow(am_rev, args[2])
                        dy_arg = get_shadow(am_rev, args[4])
                        is_ow = haskey(ctx.ow_slots, idx)
                        saved = is_ow ?
                                emit_pop!(
                            rev_b, rev_block, ctx.ow_slots[idx]...) :
                                nothing
                        dαβ = emit!(rev_b, rev_block,
                            Expr(:call, prim_axpby!_rev!, _raw(dy_arg), _raw(dx),
                                _raw(ry_arg), _raw(rα), _raw(rx), _raw(rβ),
                                saved, Val(is_ow)),
                            TypeRef(Tuple{Any,Any}))
                        if _orig_activity(args[1], ctx.analysis) == ACT_ACTIVE
                            t1 = _orig_type(args[1], ctx.arg_types, ctx.ssa_types)
                            g1 = emit_getfield!(
                                rev_b, rev_block, Operand(dαβ), 1,
                                TypeRef(cotangent_type(t1.type)))
                            accum_adj!(rev_b, rev_block, am_rev, args[1], Operand(g1), t1)
                        end
                        if _orig_activity(args[3], ctx.analysis) == ACT_ACTIVE
                            t3 = _orig_type(args[3], ctx.arg_types, ctx.ssa_types)
                            g3 = emit_getfield!(
                                rev_b, rev_block, Operand(dαβ), 2,
                                TypeRef(cotangent_type(t3.type)))
                            accum_adj!(rev_b, rev_block, am_rev, args[3], Operand(g3), t3)
                        end
                    elseif fn.f === LinearAlgebra.lmul! && length(args) == 2
                        rα = resolve_val(am_rev, args[1])
                        rB = resolve_val(am_rev, args[2])
                        dB = get_shadow(am_rev, args[2])
                        is_ow = haskey(ctx.ow_slots, idx)
                        saved = is_ow ?
                                emit_pop!(
                            rev_b, rev_block, ctx.ow_slots[idx]...) :
                                nothing
                        t1 = _orig_type(args[1], ctx.arg_types, ctx.ssa_types)
                        dα = emit!(rev_b, rev_block,
                            Expr(:call, prim_lmul!_rev!, _raw(dB),
                                _raw(rB), _raw(rα), saved, Val(is_ow)),
                            TypeRef(widen_type(t1.type)))
                        if _orig_activity(args[1], ctx.analysis) == ACT_ACTIVE
                            accum_adj!(rev_b, rev_block, am_rev, args[1], Operand(dα), t1)
                        end
                    elseif fn.f === LinearAlgebra.rmul! && length(args) == 2
                        rA = resolve_val(am_rev, args[1])
                        rβ = resolve_val(am_rev, args[2])
                        dA = get_shadow(am_rev, args[1])
                        is_ow = haskey(ctx.ow_slots, idx)
                        saved = is_ow ?
                                emit_pop!(
                            rev_b, rev_block, ctx.ow_slots[idx]...) :
                                nothing
                        t2 = _orig_type(args[2], ctx.arg_types, ctx.ssa_types)
                        dβ = emit!(rev_b, rev_block,
                            Expr(:call, prim_rmul!_rev!, _raw(dA),
                                _raw(rA), _raw(rβ), saved, Val(is_ow)),
                            TypeRef(widen_type(t2.type)))
                        if _orig_activity(args[2], ctx.analysis) == ACT_ACTIVE
                            accum_adj!(rev_b, rev_block, am_rev, args[2], Operand(dβ), t2)
                        end
                    elseif fn.f === Base.fill! && length(args) == 2
                        rA = resolve_val(am_rev, args[1])
                        dA = get_shadow(am_rev, args[1])
                        is_ow = haskey(ctx.ow_slots, idx)
                        saved = is_ow ?
                                emit_pop!(
                            rev_b, rev_block, ctx.ow_slots[idx]...) :
                                nothing
                        vt = _orig_type(args[2], ctx.arg_types, ctx.ssa_types)
                        dv = emit!(rev_b, rev_block,
                            Expr(:call, prim_fill!_rev!, _raw(dA),
                                _raw(rA), saved, Val(is_ow)), TypeRef(Any))
                        if _orig_activity(args[2], ctx.analysis) == ACT_ACTIVE
                            accum_adj!(rev_b, rev_block, am_rev, args[2], Operand(dv), vt)
                        end
                    elseif _raw(d_eff) !== nothing && length(args) == 1 &&
                           _orig_activity(args[1], ctx.analysis) == ACT_ACTIVE
                        rx = resolve_val(am_rev, args[1])
                        xt = _orig_type(args[1], ctx.arg_types, ctx.ssa_types)
                        dx = Operand(_emit_prim_unary_rev!(
                            rev_b, rev_block, fn, rx, ry, d_eff, xt))
                        accum_adj!(rev_b, rev_block, am_rev, args[1], dx, xt)
                    elseif _raw(d_eff) !== nothing && length(args) == 2
                        rx1 = resolve_val(am_rev, args[1])
                        rx2 = resolve_val(am_rev, args[2])
                        t1 = _orig_type(args[1], ctx.arg_types, ctx.ssa_types)
                        t2 = _orig_type(args[2], ctx.arg_types, ctx.ssa_types)
                        d12 = _emit_prim_binary_rev!(
                            rev_b, rev_block, fn, rx1, rx2, ry, d_eff, t1, t2)
                        if _orig_activity(args[1], ctx.analysis) == ACT_ACTIVE
                            dx1 = Operand(emit_getfield!(
                                rev_b, rev_block, Operand(d12), 1,
                                TypeRef(cotangent_type(t1.type))))
                            accum_adj!(rev_b, rev_block, am_rev, args[1], dx1, t1)
                        end
                        if _orig_activity(args[2], ctx.analysis) == ACT_ACTIVE
                            dx2 = Operand(emit_getfield!(
                                rev_b, rev_block, Operand(d12), 2,
                                TypeRef(cotangent_type(t2.type))))
                            accum_adj!(rev_b, rev_block, am_rev, args[2], dx2, t2)
                        end
                    elseif _raw(d_eff) !== nothing && length(args) == 3
                        if fn.f === ifelse || fn.f === Core.ifelse
                            if _raw(dy) !== nothing
                                rx1 = resolve_val(am_rev, args[1])
                                if _orig_activity(args[2], ctx.analysis) in (
                                    ACT_ACTIVE, ACT_MIXED)
                                    t2 = _orig_type(args[2], ctx.arg_types, ctx.ssa_types)
                                    c2 = TypeRef(cotangent_type(t2.type))
                                    if c2.type !== Nothing
                                        dx2 = Operand(emit!(rev_b, rev_block,
                                            Expr(:call,
                                                GlobalRef(IRDiff, :_ifelse_cotangent),
                                                _raw(rx1), c2.type, _raw(dy)),
                                            c2))
                                        accum_adj!(
                                            rev_b, rev_block, am_rev, args[2], dx2, t2)
                                    end
                                end
                                if _orig_activity(args[3], ctx.analysis) in (
                                    ACT_ACTIVE, ACT_MIXED)
                                    t3 = _orig_type(args[3], ctx.arg_types, ctx.ssa_types)
                                    c3 = TypeRef(cotangent_type(t3.type))
                                    if c3.type !== Nothing
                                        not_rx1 = emit!(rev_b, rev_block,
                                            Expr(:call, Base.:!, _raw(rx1)), TypeRef(Bool))
                                        dx3 = emit!(rev_b, rev_block,
                                            Expr(:call,
                                                GlobalRef(IRDiff, :_ifelse_cotangent),
                                                not_rx1, c3.type, _raw(dy)),
                                            c3)
                                        accum_adj!(
                                            rev_b, rev_block, am_rev, args[3], Operand(dx3), t3)
                                    end
                                end
                            end
                        else
                            rx1, rx2, rx3 = resolve_val(am_rev, args[1]),
                            resolve_val(am_rev, args[2]), resolve_val(am_rev, args[3])
                            t1, t2, t3 = _orig_type(args[1], ctx.arg_types, ctx.ssa_types),
                            _orig_type(args[2], ctx.arg_types, ctx.ssa_types),
                            _orig_type(args[3], ctx.arg_types, ctx.ssa_types)
                            d123 = emit!(rev_b, rev_block,
                                Expr(:call, prim_ternary_rev, fn.f, _raw(rx1),
                                    _raw(rx2), _raw(rx3), _raw(d_eff)),
                                TypeRef(Tuple{Any,Any,Any}))
                            if _is_boxed_number(t1) || _is_boxed_number(t2) ||
                               _is_boxed_number(t3)
                                out_t = TypeRef(Tuple{map(
                                    cotangent_type, (t1.type, t2.type, t3.type))...})
                                d123 = emit!(rev_b, rev_block,
                                    Expr(:call, GlobalRef(IRDiff, :_project_numbers),
                                        out_t.type, d123), out_t)
                            end
                            for k in 1:3
                                a, tk = args[k], Operand(Any[t1.type, t2.type, t3.type][k])
                                if _orig_activity(a, ctx.analysis) == ACT_ACTIVE
                                    dk = emit_getfield!(
                                        rev_b, rev_block, Operand(d123), k,
                                        TypeRef(cotangent_type(_raw(tk))))
                                    accum_adj!(rev_b, rev_block, am_rev, a,
                                        Operand(dk), TypeRef(_raw(tk)))
                                end
                            end
                        end
                    end
                elseif fn.f === Base.fill && length(args) >= 2 &&
                       _orig_activity(args[1], ctx.analysis) == ACT_ACTIVE
                    ds = get_shadow(am_rev, Operand(orig_ssa))
                    if _raw(ds) !== nothing
                        vt = _orig_type(args[1], ctx.arg_types, ctx.ssa_types)
                        s = Operand(emit!(
                            rev_b, rev_block, Expr(:call, Base.sum, _raw(ds)),
                            TypeRef(cotangent_type(vt.type))))
                        accum_adj!(rev_b, rev_block, am_rev, args[1], s, vt)
                    end
                elseif rule_kind !== :inactive && _raw(dy) !== nothing &&
                       act != ACT_CONST &&
                       any(a -> _orig_activity(a, ctx.analysis) != ACT_CONST, args)
                    # Never lose a derivative silently
                    throw(ArgumentError("IRDiff reverse mode cannot differentiate the call \
                        `$(fn.f)` with arguments $(call_argtypes.type). Define an `EnzymeRules.reverse` or \
                        `ChainRulesCore.rrule` rule for it."))
                end
            end
        finally
            _cleanup_alloc_shadow!(idx)
        end
    end
    isempty(insts) || _restore_constants!(ctx, rev_b, rev_block, first(insts).ssa_idx)
end

function _emit_core_float_rev!(
        rev_b::SCIBuilder,
        rev_block::Block,
        am_rev::AdjointMap,
        ctx::DiffContext,
        fn::FuncRef,
        args::Vector{Operand},
        typ::TypeRef,
        dy::Operand
)::Bool
    if fn.f === Base.add_float && length(args) == 2
        for a in args
            if _orig_activity(a, ctx.analysis) != ACT_CONST
                at = _orig_type(a, ctx.arg_types, ctx.ssa_types)
                accum_adj!(rev_b, rev_block, am_rev, a, dy, at)
            end
        end
        return true
    elseif fn.f === Base.sub_float && length(args) == 2
        if _orig_activity(args[1], ctx.analysis) != ACT_CONST
            at = _orig_type(args[1], ctx.arg_types, ctx.ssa_types)
            accum_adj!(rev_b, rev_block, am_rev, args[1], dy, at)
        end
        if _orig_activity(args[2], ctx.analysis) != ACT_CONST
            at = _orig_type(args[2], ctx.arg_types, ctx.ssa_types)
            neg_dy = emit!(
                rev_b, rev_block, Expr(:call, Base.neg_float, _raw(dy)),
                TypeRef(widen_type(at.type)))
            accum_adj!(rev_b, rev_block, am_rev, args[2], Operand(neg_dy), at)
        end
        return true
    elseif fn.f === Base.neg_float && length(args) == 1
        if _orig_activity(args[1], ctx.analysis) != ACT_CONST
            at = _orig_type(args[1], ctx.arg_types, ctx.ssa_types)
            neg_dy = emit!(
                rev_b, rev_block, Expr(:call, Base.neg_float, _raw(dy)),
                TypeRef(widen_type(at.type)))
            accum_adj!(rev_b, rev_block, am_rev, args[1], Operand(neg_dy), at)
        end
        return true
    elseif fn.f === Base.mul_float && length(args) == 2
        a, b = args[1], args[2]
        if _orig_activity(a, ctx.analysis) != ACT_CONST
            at = TypeRef(widen_type(_orig_type(a, ctx.arg_types, ctx.ssa_types).type))
            rb = resolve_val(am_rev, b)
            da = emit!(
                rev_b, rev_block, Expr(:call, Base.mul_float, _raw(dy), _raw(rb)), at)
            accum_adj!(rev_b, rev_block, am_rev, a, Operand(da), at)
        end
        if _orig_activity(b, ctx.analysis) != ACT_CONST
            bt = TypeRef(widen_type(_orig_type(b, ctx.arg_types, ctx.ssa_types).type))
            ra = resolve_val(am_rev, a)
            db = emit!(
                rev_b, rev_block, Expr(:call, Base.mul_float, _raw(dy), _raw(ra)), bt)
            accum_adj!(rev_b, rev_block, am_rev, b, Operand(db), bt)
        end
        return true
    elseif fn.f === Base.div_float && length(args) == 2
        a, b = args[1], args[2]
        rb = resolve_val(am_rev, b)
        if _orig_activity(a, ctx.analysis) != ACT_CONST
            at = TypeRef(widen_type(_orig_type(a, ctx.arg_types, ctx.ssa_types).type))
            da = emit!(
                rev_b, rev_block, Expr(:call, Base.div_float, _raw(dy), _raw(rb)), at)
            accum_adj!(rev_b, rev_block, am_rev, a, Operand(da), at)
        end
        if _orig_activity(b, ctx.analysis) != ACT_CONST
            bt = TypeRef(widen_type(_orig_type(b, ctx.arg_types, ctx.ssa_types).type))
            ra = resolve_val(am_rev, a)
            ab = emit!(
                rev_b, rev_block, Expr(:call, Base.div_float, _raw(ra), _raw(rb)), bt)
            ab_b = emit!(rev_b, rev_block, Expr(:call, Base.div_float, ab, _raw(rb)), bt)
            q = emit!(rev_b, rev_block, Expr(:call, Base.mul_float, ab_b, _raw(dy)), bt)
            db = emit!(rev_b, rev_block, Expr(:call, Base.neg_float, q), bt)
            accum_adj!(rev_b, rev_block, am_rev, b, Operand(db), bt)
        end
        return true
    elseif (fn.f === Base.fma_float || fn.f === Base.muladd_float) && length(args) == 3
        a, b, c = args[1], args[2], args[3]
        if _orig_activity(a, ctx.analysis) != ACT_CONST
            at = TypeRef(widen_type(_orig_type(a, ctx.arg_types, ctx.ssa_types).type))
            da = emit!(rev_b, rev_block,
                Expr(:call, Base.mul_float, _raw(dy), _raw(resolve_val(am_rev, b))), at)
            accum_adj!(rev_b, rev_block, am_rev, a, Operand(da), at)
        end
        if _orig_activity(b, ctx.analysis) != ACT_CONST
            bt = TypeRef(widen_type(_orig_type(b, ctx.arg_types, ctx.ssa_types).type))
            db = emit!(rev_b, rev_block,
                Expr(:call, Base.mul_float, _raw(dy), _raw(resolve_val(am_rev, a))), bt)
            accum_adj!(rev_b, rev_block, am_rev, b, Operand(db), bt)
        end
        if _orig_activity(c, ctx.analysis) != ACT_CONST
            ct = TypeRef(widen_type(_orig_type(c, ctx.arg_types, ctx.ssa_types).type))
            accum_adj!(rev_b, rev_block, am_rev, c, dy, ct)
        end
        return true
    elseif (fn.f === Base.fptrunc || fn.f === Base.fpext) && length(args) == 2
        if _orig_activity(args[2], ctx.analysis) != ACT_CONST
            at = TypeRef(widen_type(_orig_type(args[2], ctx.arg_types, ctx.ssa_types).type))
            inv_fn = fn.f === Base.fptrunc ? Base.fpext : Base.fptrunc
            da = emit!(rev_b, rev_block, Expr(:call, inv_fn, at.type, _raw(dy)), at)
            accum_adj!(rev_b, rev_block, am_rev, args[2], Operand(da), at)
        end
        return true
    end
    return false
end

function _cf_output_adjs(
        am_rev::AdjointMap,
        idx::Int,
        n_out::Int,
        cf_getfields::Dict{Int,Vector{Tuple{Int,Int}}}
)::Vector{Operand}
    out_adjs = _absent(n_out)
    gfs = get(cf_getfields, idx, nothing)
    if gfs !== nothing
        for (gf_ssa_id, fld_k) in gfs
            if 1 <= fld_k <= n_out
                adj = get_adj(am_rev, Operand(SSAValue(gf_ssa_id)))
                if _raw(adj) !== nothing
                    out_adjs[fld_k] = adj
                end
            end
        end
    end
    return out_adjs
end

function _materialize_zero_adj!(
        rev_b::SCIBuilder,
        rev_block::Block,
        am_rev::AdjointMap,
        ctx::DiffContext,
        v::Operand
)
    cur = get_adj(am_rev, v)
    vt = _orig_type(v, ctx.arg_types, ctx.ssa_types)
    ct = TypeRef(cotangent_type(vt.type))
    if _raw(cur) === nothing
        if ct.type === Float64
            cur = Operand(0.0)
        elseif ct.type === Float32
            cur = Operand(0.0f0)
        elseif ct.type === Float16
            cur = Operand(Float16(0.0))
        else
            cur = Operand(emit!(
                rev_b, rev_block, Expr(:call, GlobalRef(IRDiff, :zero_rgrad), vt.type), ct))
        end
        am_rev.adj[v] = cur
    end
    return (cur, ct)
end

# A call with a rule of `EnzymeRules` may modify the arrays that it receives, whose old values the reverse of the code
# before it reads: they are copied before the call, and put back after the reverse of the rule
function _rule_arrays(ctx::DiffContext, args::Vector{Operand})::Vector{Int}
    return findall(args) do a
        T = TypeRef(widen_type(_orig_type(a, ctx.arg_types, ctx.ssa_types).type))
        T.type <: AbstractArray && _is_memory_arg(T)
    end
end
function _save_rule_arrays!(ctx::DiffContext, b::SCIBuilder, block::Block, am::AdjointMap,
        idx::Int, args::Vector{Operand})
    ks = _rule_arrays(ctx, args)
    isempty(ks) && return nothing
    vals = Operand[resolve_val(am, args[k]) for k in ks]
    ts = Any[widen_type(_orig_type(args[k], ctx.arg_types, ctx.ssa_types).type) for k in ks]
    T = TypeRef(widen_type(infer_return_type(
        FuncRef(_save_arrays), Tuple{ts...}, ctx.world)))
    (T.type === Any || T.type === Union{}) && (T = TypeRef(Tuple))
    saved = emit!(
        b, block, Expr(:call, GlobalRef(IRDiff, :_save_arrays), _raws(vals)...), T)
    b.has_overwrites = true
    slot = add_slot!(b.tape_layout, T, :overwrite)
    ctx.ow_slots[idx] = TypedIndex(slot, T.type)
    emit_push!(b, block, slot, T, Operand(saved))
    return nothing
end
function _restore_rule_arrays!(
        ctx::DiffContext, b::SCIBuilder, block::Block, am::AdjointMap,
        idx::Int, args::Vector{Operand})
    saved = emit_pop!(b, block, ctx.ow_slots[idx]...)
    vals = Operand[resolve_val(am, args[k]) for k in _rule_arrays(ctx, args)]
    emit!(b, block,
        Expr(:call, GlobalRef(IRDiff, :_restore_arrays!), saved, _raws(vals)...),
        TypeRef(Nothing))
    return nothing
end
_save_arrays(xs::AbstractArray...) = map(copy, xs)
function _restore_arrays!(saved::Tuple, xs::AbstractArray...)
    foreach(copyto!, xs, saved)
    return nothing
end

# Start the reverse pass from the cotangent of the returned value (third argument of the reverse closure)
function _seed_return!(
        ctx::DiffContext, rev_b::SCIBuilder, block::Block, am::AdjointMap, ret_v::Operand)
    act = ctx.analysis.ret_activity
    act == ACT_CONST && return nothing
    T = _orig_type(ret_v, ctx.arg_types, ctx.ssa_types)
    dret, dsh = Argument(3), Argument(3)
    if act == ACT_MIXED
        dret = emit_getfield!(
            rev_b, block, Operand(Argument(3)), 1, TypeRef(cotangent_type(T.type)))
        dsh = emit_getfield!(
            rev_b, block, Operand(Argument(3)), 2, TypeRef(_mixed_fshadow_type(T)))
    end
    if act != ACT_DUPLICATED
        # The function may return values of several types: the cotangent of this one may come as `nothing`
        C = TypeRef(cotangent_type(T.type))
        dret = emit!(
            rev_b, block, Expr(:call, GlobalRef(IRDiff, :_nothing_cotangent), C.type, dret), C)
        accum_adj!(rev_b, block, am, ret_v, Operand(dret), T)
    end
    act == ACT_ACTIVE && return nothing
    if _raw(ret_v) isa SSAValue && haskey(ctx.shadow_tbr_slots, _id(ret_v)) &&
       !haskey(am.shadows, ret_v)
        slot, et = ctx.shadow_tbr_slots[_id(ret_v)]
        am.shadows[ret_v] = Operand(emit_pop!(rev_b, block, slot, et))
    end
    sh = get_shadow(am, ret_v)
    _raw(sh) === nothing ||
        emit!(
            rev_b, block, Expr(:call, GlobalRef(IRDiff, :_seed_shadow!), _raw(sh), dsh),
            TypeRef(Nothing))
    return nothing
end

# The caller may pass the shadow itself: it already holds the cotangent
@inline _seed_shadow!(sh, dsh) = (sh === dsh || accumulate_tangent!(sh, dsh); nothing)

function _seed_loop_edge!(ctx::DiffContext, b::SCIBuilder, block::Block,
        am::AdjointMap, term::Union{ContinueOp,BreakOp}, seeds::_LoopAdjoints)
    adjs = term isa BreakOp ? seeds.exits : seeds.backedge
    for (v, adj) in zip(_operands(term.values), adjs)
        _raw(adj) === nothing && continue
        _is_undef(v) && continue
        _orig_activity(v, ctx.analysis) == ACT_CONST && continue
        accum_adj!(b, block, am, v, adj, _orig_type(v, ctx.arg_types, ctx.ssa_types))
    end
    return nothing
end

# The cotangent a reverse branch yields for an outer active value: the branch's accumulated
# adjoint, or the placeholder zero materialized before the IfOp when the branch never
# touched the value (the placeholder stands for "no contribution yet").
@inline function _if_yield_adj(am::AdjointMap, v, placeholders::Dict{IRKey,Operand})
    a = get_adj(am, Operand(v))
    _raw(a) !== nothing && return a
    return get(placeholders, _ir_key(v), a)
end

function _diff_if_rev!(
        ctx::DiffContext,
        rev_b::SCIBuilder,
        am_rev::AdjointMap,
        idx::Int,
        op::IfOp,
        typ::TypeRef,
        rev_block::Block,
        cf_getfields::Dict{Int,Vector{Tuple{Int,Int}}},
        outer_needed::Set{Int};
        loop_carry_adjs::Union{Nothing,_LoopAdjoints} = nothing
)
    _is_inactive_if(ctx, idx, op) && return
    rcond = if haskey(ctx.cond_slots, idx)
        Operand(emit_pop!(rev_b, rev_block, ctx.cond_slots[idx], TypeRef(Bool)))
    else
        _remat_val!(ctx, rev_b, rev_block, am_rev, Operand(op.condition), _RematLoads())
    end

    then_term = terminator(op.then_region)
    else_term = terminator(op.else_region)
    n_out = max(
        then_term isa YieldOp ? length(then_term.values) : 0,
        else_term isa YieldOp ? length(else_term.values) : 0
    )
    out_adjs = _cf_output_adjs(am_rev, idx, n_out, cf_getfields)

    outer_active = _outer_active_values(ctx.analysis, op.then_region, op.else_region)

    # Materialize zero cotangents before IfOp so both branches have identical YieldOp types.
    # A zero materialized here is only a PLACEHOLDER for the yield types — it
    # records "no contribution yet", not a real +0.0 contribution. Accumulating into it
    # would compute `(+0.0) + (-0.0) == +0.0` (RNE) and lose the sign of a -0.0
    # contribution. The branch maps therefore start WITHOUT the placeholder (the first
    # accumulation inside a branch replaces it, exactly as outside any branch), and a
    # branch that never touches the value yields the placeholder zero.
    yield_types = TypeList()
    placeholders = Dict{IRKey,Operand}()
    for v in outer_active
        pre = get_adj(am_rev, Operand(v))
        cur, ct = _materialize_zero_adj!(rev_b, rev_block, am_rev, ctx, Operand(v))
        push!(yield_types, ct.type)
        _raw(pre) === nothing && (placeholders[_ir_key(v)] = cur)
    end

    rev_then = Block(BlockArgument[], IRStructurizer.SSAMap(), nothing, rev_block)
    rev_else = Block(BlockArgument[], IRStructurizer.SSAMap(), nothing, rev_block)
    am_then = _copy_map(am_rev)
    am_else = _copy_map(am_rev)
    for v in outer_active
        if haskey(placeholders, _ir_key(v))
            delete!(am_then.adj, Operand(v))
            delete!(am_else.adj, Operand(v))
        end
    end

    # Seed incoming cotangents for each branch according to its terminator
    for (bterm, rbranch, am_branch, orig_branch) in (
        (then_term, rev_then, am_then, op.then_region),
        (else_term, rev_else, am_else, op.else_region)
    )
        if bterm isa YieldOp
            for k in 1:min(n_out, length(bterm.values))
                if _raw(out_adjs[k]) !== nothing
                    bv = Operand(bterm.values[k])
                    if !(_raw(bv) isa Undef) &&
                       _orig_activity(bv, ctx.analysis) != ACT_CONST
                        accum_adj!(rev_b, rbranch, am_branch, bv, out_adjs[k],
                            _orig_type(bv, ctx.arg_types, ctx.ssa_types))
                    end
                end
            end
            _differentiate_block_rev!(
                ctx, rev_b, am_branch, orig_branch, rbranch, outer_needed)
        elseif bterm isa ReturnNode
            if isdefined(bterm, :val)
                _seed_return!(ctx, rev_b, rbranch, am_branch, Operand(bterm.val))
                _differentiate_block_rev!(
                    ctx, rev_b, am_branch, orig_branch, rbranch, outer_needed)
            end
            # Unreachable ReturnNode() (dead throw branch): skip reverse body completely!
        elseif (bterm isa ContinueOp || bterm isa BreakOp) && loop_carry_adjs !== nothing
            _seed_loop_edge!(ctx, rev_b, rbranch, am_branch, bterm, loop_carry_adjs)
            _differentiate_block_rev!(
                ctx, rev_b, am_branch, orig_branch, rbranch, outer_needed; loop_carry_adjs)
        else
            _differentiate_block_rev!(
                ctx, rev_b, am_branch, orig_branch, rbranch, outer_needed; loop_carry_adjs)
        end
    end

    if isempty(outer_active)
        rev_then.terminator = YieldOp()
        rev_else.terminator = YieldOp()
        emit!(rev_b, rev_block, IfOp(_raw(rcond), rev_then, rev_else), TypeRef(Nothing))
    else
        rev_then.terminator = YieldOp(Any[_raw(_if_yield_adj(am_then, v, placeholders))
                                          for v in outer_active])
        rev_else.terminator = YieldOp(Any[_raw(_if_yield_adj(am_else, v, placeholders))
                                          for v in outer_active])
        res_t = TypeRef(Tuple{_raw_types(yield_types)...})
        rev_if = emit!(rev_b, rev_block, IfOp(_raw(rcond), rev_then, rev_else), res_t)
        for (m, v) in enumerate(outer_active)
            am_rev.adj[v] = Operand(emit_getfield!(
                rev_b, rev_block, Operand(rev_if), m, yield_types[m]))
        end
    end
end

function _diff_for_rev!(
        ctx::DiffContext,
        rev_b::SCIBuilder,
        am_rev::AdjointMap,
        idx::Int,
        op::ForOp,
        typ::TypeRef,
        rev_block::Block,
        cf_getfields::Dict{Int,Vector{Tuple{Int,Int}}},
        outer_needed::Set{Int}
)
    lo_slot, n_slot, st_slot = ctx.for_slots[idx]
    rst = st_slot == 0 ? op.step::Int : emit_pop!(rev_b, rev_block, st_slot, TypeRef(Int))
    rn_iter = if n_slot == 0
        emit!(rev_b, rev_block,
            Expr(:call, GlobalRef(IRDiff, :_for_n_iter),
                op.lower, op.upper, op.step),
            TypeRef(Int))
    else
        emit_pop!(rev_b, rev_block, n_slot, TypeRef(Int))
    end
    rlo = lo_slot == 0 ? op.lower::Int : emit_pop!(rev_b, rev_block, lo_slot, TypeRef(Int))

    cont_term = terminator(op.body)::ContinueOp
    cs = ctx.index.loops[idx]
    n_carried = length(cs)
    out_adjs = _cf_output_adjs(am_rev, idx, n_carried, cf_getfields)

    # Active carried indices
    active_c = Int[c
                   for c in 1:n_carried
                   if _orig_activity(Operand(body_arg(cs[c])), ctx.analysis) ==
                      ACT_ACTIVE ||
                      _orig_activity(Operand(body_arg(cs[c])), ctx.analysis) == ACT_MIXED]

    # Outer active variables used inside op.body
    outer_active = _outer_active_values(ctx.analysis, op.body)

    rev_init = Operand[]
    rev_bargs = BlockArgument[]
    carried_types = TypeList()
    for c in active_c
        ct = TypeRef(cotangent_type(widen_type(body_arg(cs[c]).type)))
        push!(carried_types, ct.type)
        init_c = out_adjs[c]
        if _raw(init_c) === nothing
            init_c = Operand(_materialize_zero_val!(
                rev_b, rev_block, TypeRef(widen_type(body_arg(cs[c]).type)), ct))
        end
        push!(rev_init, init_c)
        push!(rev_bargs, next_barg!(rev_b, ct))
    end
    outer_types = TypeList()
    for v in outer_active
        init_v, ct = _materialize_zero_adj!(rev_b, rev_block, am_rev, ctx, Operand(v))
        push!(outer_types, ct.type)
        push!(rev_init, init_v)
        push!(rev_bargs, next_barg!(rev_b, ct))
    end

    use_revolve = _can_replay(ctx, op)
    rev_k = next_barg!(rev_b, TypeRef(Int))

    if use_revolve
        # Revolve checkpointed ForOp reverse:
        # Step-local checkpointed replay using cached schedule & preallocated tape checkpoint buffer!
        _emit_revolve_for_rev!(
            ctx, rev_b, am_rev, idx, op, rlo, rn_iter, rst,
            active_c, outer_active, rev_init, carried_types, outer_types,
            rev_block, outer_needed
        )
        return
    end

    rev_body = Block(rev_bargs, IRStructurizer.SSAMap(), nothing, rev_block)
    am_body = _copy_map(am_rev, IRMap{Operand}())

    # Reconstruct original IV in O(1)
    orig_iv = emit!(
        rev_b, rev_body, Expr(
            :call, GlobalRef(IRDiff, :_rev_iv), rlo, rn_iter, rst, rev_k),
        TypeRef(Int))
    am_body.val_map[op.iv_arg] = Operand(orig_iv)

    # Pop carried BlockArguments pushed in forward
    _pop_block_args!(ctx, rev_b, rev_body, am_body, op.body.args)

    # Seed carried adjoints and outer adjoints into am_body
    # (outer ones first: the body may continue with an outer value)
    n_ac = length(active_c)
    for (m, v) in enumerate(outer_active)
        am_body.adj[v] = Operand(rev_bargs[n_ac + m])
    end
    for (pos_c, c) in enumerate(active_c)
        cv = Operand(term_value(cs[c], cont_term))
        accum_adj!(rev_b, rev_body, am_body, cv, Operand(rev_bargs[pos_c]),
            TypeRef(widen_type(body_arg(cs[c]).type)))
    end

    _differentiate_block_rev!(ctx, rev_b, am_body, op.body, rev_body, outer_needed)

    _index_pops!(rev_b, rev_block, rev_body, rn_iter, rev_k)
    if isempty(rev_bargs)
        rev_body.terminator = ContinueOp()
        emit!(rev_b, rev_block, ForOp(0, rn_iter, 1, rev_k, rev_body, Any[]),
            TypeRef(Nothing))
    else
        cont_vals = Operand[]
        for (pos_c, c) in enumerate(active_c)
            ba = body_arg(cs[c])
            v_adj = get_adj(am_body, Operand(ba))
            if _raw(v_adj) === nothing
                v_adj = Operand(_materialize_zero_val!(
                    rev_b, rev_body, TypeRef(widen_type(ba.type)), carried_types[pos_c]))
            end
            push!(cont_vals, v_adj)
        end
        for v in outer_active
            push!(cont_vals, get_adj(am_body, Operand(v)))
        end
        rev_body.terminator = ContinueOp(_raws(cont_vals))
        all_types = vcat(carried_types, outer_types)
        res_t = TypeRef(Tuple{_raw_types(all_types)...})
        rev_for = emit!(
            rev_b, rev_block, ForOp(0, rn_iter, 1, rev_k, rev_body, _raws(rev_init)), res_t)

        # The initial value of a carry may also be an outer value: accumulate after the update
        for (m, v) in enumerate(outer_active)
            am_rev.adj[v] = Operand(emit_getfield!(
                rev_b, rev_block, Operand(rev_for), n_ac + m, outer_types[m]))
        end
        for (pos_c, c) in enumerate(active_c)
            iv_init = Operand(init_value(cs[c]))
            if _orig_activity(iv_init, ctx.analysis) != ACT_CONST
                gc = emit_getfield!(
                    rev_b, rev_block, Operand(rev_for), pos_c, carried_types[pos_c])
                accum_adj!(rev_b, rev_block, am_rev, iv_init, Operand(gc),
                    _orig_type(iv_init, ctx.arg_types, ctx.ssa_types))
            end
        end
    end
end

function _emit_revolve_for_rev!(
        ctx::DiffContext,
        rev_b::SCIBuilder,
        am_rev::AdjointMap,
        idx::Int,
        op::ForOp,
        rlo,
        rn_iter,
        rst,
        active_c::Vector{Int},
        outer_active::Vector{IRRef},
        rev_init::Vector{Operand},
        carried_types::TypeList,
        outer_types::TypeList,
        rev_block::Block,
        outer_needed::Set{Int}
)
    # Zero-allocation binomial checkpointing execution via cached UInt8 schedule
    # and preallocated Tape checkpoint buffer (O(sqrt(N)) checkpoints).
    n_ckpts = (ctx.config.checkpointing::Revolve).n_checkpoints
    sched = emit!(
        rev_b,
        rev_block,
        Expr(:call, GlobalRef(IRDiff, :_cached_revolve_schedule), rn_iter, n_ckpts),
        TypeRef(Vector{Tuple{UInt8,Int,Int}})
    )
    sched_len = emit!(
        rev_b, rev_block, Expr(:call, GlobalRef(Base, :length), sched), TypeRef(Int))

    cs = ctx.index.loops[idx]
    n_carried = length(cs)
    primal_types = _map_types(ba -> widen_type(ba.type), op.body.args)
    state_t = TypeRef(Tuple{_raw_types(primal_types)...})
    init_state_vals = Operand[_raw(v) isa Undef ?
                              Operand(emit!(rev_b, rev_block,
                                  Expr(:call, GlobalRef(IRDiff, :_arbitrary_value), T.type), T)) :
                              resolve_val(am_rev, v)
                              for (v, T) in zip(_carry_inits(cs), primal_types)]
    init_state = emit!(
        rev_b, rev_block, Expr(:call, Core.tuple, _raws(init_state_vals)...), state_t)

    # Reuse preallocated checkpoint Stack{state_t} from Tape (0 B allocated after warmup!)
    ckpt_slot, _ = ctx.revolve_ckpt_slots[idx]
    ckpt_stk = emit_get_stack!(rev_b, rev_block, ckpt_slot, state_t)
    ckpts = emit!(
        rev_b,
        rev_block,
        Expr(:call, GlobalRef(IRDiff, :_revolve_ckpt_buf!), ckpt_stk, rn_iter, n_ckpts),
        TypeRef(Vector{state_t.type})
    )

    # Thread (cur_state, rev_carried_adjs..., outer_adjs...) across schedule loop
    all_types = vcat(TypeList[state_t.type], carried_types, outer_types)
    sched_bargs = BlockArgument[next_barg!(rev_b, t) for t in all_types]
    sched_iv = next_barg!(rev_b, TypeRef(Int))
    sched_body = Block(sched_bargs, IRStructurizer.SSAMap(), nothing, rev_block)

    # Extract action tuple sched[sched_iv + 1]
    idx1 = emit!(rev_b, sched_body, Expr(:call, Base.add_int, sched_iv, 1), TypeRef(Int))
    act_tup = emit!(
        rev_b, sched_body, Expr(:call, GlobalRef(Base, :getindex), sched, idx1),
        TypeRef(Tuple{UInt8,Int,Int}))
    act_tag = emit_getfield!(rev_b, sched_body, Operand(act_tup), 1, TypeRef(UInt8))
    act_a = emit_getfield!(rev_b, sched_body, Operand(act_tup), 2, TypeRef(Int))
    act_b = emit_getfield!(rev_b, sched_body, Operand(act_tup), 3, TypeRef(Int))

    cur_state = sched_bargs[1]
    res_t = TypeRef(Tuple{_raw_types(all_types)...})

    # Branch 1: _REV_ACT_STORE
    is_store = emit!(
        rev_b, sched_body, Expr(:call, Base.:(===), act_tag, _REV_ACT_STORE), TypeRef(Bool))
    b_store_then = Block(BlockArgument[], IRStructurizer.SSAMap(), nothing, sched_body)
    emit!(rev_b, b_store_then,
        Expr(:call, GlobalRef(Base, :setindex!), ckpts, cur_state, act_a), TypeRef(Vector{state_t.type}))
    b_store_then.terminator = YieldOp(Any[sched_bargs...])

    b_store_else = Block(BlockArgument[], IRStructurizer.SSAMap(), nothing, sched_body)

    # Branch 2: _REV_ACT_RESTORE
    is_restore = emit!(rev_b, b_store_else,
        Expr(:call, Base.:(===), act_tag, _REV_ACT_RESTORE), TypeRef(Bool))
    b_rest_then = Block(BlockArgument[], IRStructurizer.SSAMap(), nothing, b_store_else)
    restored = emit!(
        rev_b, b_rest_then, Expr(:call, GlobalRef(Base, :getindex), ckpts, act_a), state_t)
    b_rest_then.terminator = YieldOp(Any[restored, sched_bargs[2:end]...])

    b_rest_else = Block(BlockArgument[], IRStructurizer.SSAMap(), nothing, b_store_else)

    # Branch 3: _REV_ACT_ADVANCE (forward-only ForOp from act_a to act_b)
    is_adv = emit!(
        rev_b, b_rest_else, Expr(:call, Base.:(===), act_tag, _REV_ACT_ADVANCE), TypeRef(Bool))
    b_adv_then = Block(BlockArgument[], IRStructurizer.SSAMap(), nothing, b_rest_else)
    adv_init = Operand[Operand(emit_getfield!(
                           rev_b, b_adv_then, Operand(cur_state), c, primal_types[c]))
                       for c in 1:n_carried]
    adv_iv = next_barg!(rev_b, TypeRef(Int))
    adv_bargs = BlockArgument[next_barg!(rev_b, primal_types[c]) for c in 1:n_carried]
    adv_body = Block(adv_bargs, IRStructurizer.SSAMap(), nothing, b_adv_then)
    am_adv = _copy_map(am_rev, IRMap{Operand}())
    adv_orig_iv = emit!(rev_b,
        adv_body,
        Expr(:call, Base.add_int, rlo,
            emit!(rev_b, adv_body, Expr(:call, Base.mul_int, adv_iv, rst), TypeRef(Int))),
        TypeRef(Int))
    am_adv.val_map[op.iv_arg] = Operand(adv_orig_iv)
    for c in 1:n_carried
        am_adv.val_map[body_arg(cs[c])] = Operand(adv_bargs[c])
    end
    _differentiate_block_fwd!(
        ctx, rev_b, am_adv, op.body, adv_body, Set{Int}(); record_tbr = false)
    adv_for = emit!(
        rev_b, b_adv_then, ForOp(act_a, act_b, 1, adv_iv, adv_body, _raws(adv_init)), state_t)
    adv_fields = Operand[Operand(emit_getfield!(
                             rev_b, b_adv_then, Operand(adv_for), c, primal_types[c]))
                         for c in 1:n_carried]
    adv_state = emit!(
        rev_b, b_adv_then, Expr(:call, Core.tuple, _raws(adv_fields)...), state_t)
    b_adv_then.terminator = YieldOp(Any[adv_state, sched_bargs[2:end]...])

    # Branch 4: :reverse (1 forward-with-record step + 1 reverse step with tape checkpoint!)
    b_rev_else = Block(BlockArgument[], IRStructurizer.SSAMap(), nothing, b_rest_else)
    tape_ptrs = emit!(rev_b, b_rev_else,
        Expr(:call, GlobalRef(IRDiff, :checkpoint_ptrs), rev_b.tape_arg), TypeRef(Any))
    step_iv = emit!(rev_b,
        b_rev_else,
        Expr(:call, Base.add_int, rlo,
            emit!(rev_b, b_rev_else, Expr(:call, Base.mul_int, act_a, rst), TypeRef(Int))),
        TypeRef(Int))

    # 1 step forward-record (keep all computed SSAs right in am_step_fwd.val_map!)
    _, body_extra_tbr = _compute_block_primal_needs(ctx, op.body, outer_needed)
    am_step_fwd = _copy_map(am_rev, IRMap{Operand}())
    am_step_fwd.val_map[op.iv_arg] = Operand(step_iv)
    for c in 1:n_carried
        c_val = emit_getfield!(rev_b, b_rev_else, Operand(cur_state), c, primal_types[c])
        am_step_fwd.val_map[body_arg(cs[c])] = Operand(c_val)
    end
    _differentiate_block_fwd!(
        ctx, rev_b, am_step_fwd, op.body, b_rev_else, body_extra_tbr; record_tbr = true)
    # Remove Continue terminator set by _differentiate_block_fwd! on b_rev_else
    b_rev_else.terminator = nothing

    # 1 step reverse: reuse am_step_fwd.val_map & shadows directly (already in registers!)
    am_step_rev = _copy_map(am_step_fwd, IRMap{Operand}())
    cont_term = terminator(op.body)::ContinueOp
    n_ac = length(active_c)
    for (m, v) in enumerate(_operands(outer_active))
        am_step_rev.adj[v] = Operand(sched_bargs[1 + n_ac + m])
    end
    for (pos_c, c) in enumerate(active_c)
        accum_adj!(rev_b, b_rev_else, am_step_rev, Operand(term_value(cs[c], cont_term)),
            Operand(sched_bargs[1 + pos_c]), primal_types[c])
    end
    _differentiate_block_rev!(
        ctx, rev_b, am_step_rev, op.body, b_rev_else, outer_needed; consume_tbr = true)
    emit!(rev_b, b_rev_else,
        Expr(:call, restore_ptrs!, rev_b.tape_arg, tape_ptrs), TypeRef(Nothing))

    rev_out_vals = Operand[Operand(cur_state)]
    for (pos_c, c) in enumerate(active_c)
        ba = body_arg(cs[c])
        va = get_adj(am_step_rev, Operand(ba))
        push!(rev_out_vals,
            _raw(va) === nothing ?
            Operand(_materialize_zero_val!(
                rev_b, b_rev_else, primal_types[c], carried_types[pos_c])) :
            va)
    end
    for v in _operands(outer_active)
        push!(rev_out_vals, get_adj(am_step_rev, v))
    end
    b_rev_else.terminator = YieldOp(_raws(rev_out_vals))

    adv_if = emit!(rev_b, b_rest_else, IfOp(is_adv, b_adv_then, b_rev_else), res_t)
    b_rest_else.terminator = YieldOp(Any[emit_getfield!(
                                             rev_b, b_rest_else, Operand(adv_if),
                                             i, all_types[i])
                                         for i in 1:length(all_types)])

    rest_if = emit!(rev_b, b_store_else, IfOp(is_restore, b_rest_then, b_rest_else), res_t)
    b_store_else.terminator = YieldOp(Any[emit_getfield!(rev_b, b_store_else,
                                              Operand(rest_if), i, all_types[i])
                                          for i in 1:length(all_types)])

    top_if = emit!(rev_b, sched_body, IfOp(is_store, b_store_then, b_store_else), res_t)
    sched_body.terminator = ContinueOp(Any[emit_getfield!(
                                               rev_b, sched_body, Operand(top_if),
                                               i, all_types[i])
                                           for i in 1:length(all_types)])

    sched_init = Operand[Operand(init_state), rev_init...]
    sched_for = emit!(
        rev_b, rev_block, ForOp(
            0, sched_len, 1, sched_iv, sched_body, _raws(sched_init)), res_t)

    # The initial value of a carry may also be an outer value: accumulate after the update
    for (m, v) in enumerate(_operands(outer_active))
        am_rev.adj[v] = Operand(emit_getfield!(
            rev_b, rev_block, Operand(sched_for), 1 + n_ac + m, outer_types[m]))
    end
    for (pos_c, c) in enumerate(active_c)
        iv_init = Operand(init_value(cs[c]))
        if _orig_activity(iv_init, ctx.analysis) != ACT_CONST
            gc = emit_getfield!(
                rev_b, rev_block, Operand(sched_for), 1 + pos_c, carried_types[pos_c])
            accum_adj!(rev_b, rev_block, am_rev, iv_init, Operand(gc),
                _orig_type(iv_init, ctx.arg_types, ctx.ssa_types))
        end
    end
end

function _materialize_zero_val!(
        rev_b::SCIBuilder, block::Block, vt::TypeRef, ct::TypeRef)
    ct.type === Float64 && return 0.0
    ct.type === Float32 && return 0.0f0
    ct.type === Float16 && return Float16(0.0)
    return emit!(rev_b, block, Expr(:call, GlobalRef(IRDiff, :zero_rgrad), vt.type), ct)
end

function _diff_while_rev!(
        ctx::DiffContext,
        rev_b::SCIBuilder,
        am_rev::AdjointMap,
        idx::Int,
        op::WhileOp,
        typ::TypeRef,
        rev_block::Block,
        cf_getfields::Dict{Int,Vector{Tuple{Int,Int}}},
        outer_needed::Set{Int}
)
    k_slot = ctx.while_slots[idx]
    k_iters = emit_pop!(rev_b, rev_block, k_slot, TypeRef(Int))

    cond_op = terminator(op.before)::ConditionOp
    cont_op = terminator(op.after)
    cont_vals_orig = cont_op isa YieldOp ? _operands(cont_op.values) :
                     _operands((cont_op::ContinueOp).values)
    cs = ctx.index.loops[idx]
    n_out = length(cond_op.args)
    out_adjs = _cf_output_adjs(am_rev, idx, n_out, cf_getfields)

    # First reverse the final `before` exit evaluation (where cond == false)
    am_exit = _copy_map(am_rev)
    _pop_block_args!(ctx, rev_b, rev_block, am_exit, op.before.args)
    for k in 1:n_out
        if _raw(out_adjs[k]) !== nothing
            ca = Operand(cond_op.args[k])
            if _orig_activity(ca, ctx.analysis) != ACT_CONST
                accum_adj!(rev_b, rev_block, am_exit, ca, out_adjs[k],
                    _orig_type(ca, ctx.arg_types, ctx.ssa_types))
            end
        end
    end
    _differentiate_block_rev!(
        ctx, rev_b, am_exit, op.before, rev_block, outer_needed)
    am_rev.adj = am_exit.adj

    # Then reverse `k_iters` iterations of `(rev_after, rev_before)`
    active_b = Int[i
                   for i in 1:length(cs)
                   if _orig_activity(Operand(body_arg(cs[i])), ctx.analysis) != ACT_CONST]
    outer_active = _outer_active_values(ctx.analysis, op.before, op.after)

    rev_init = Operand[]
    rev_bargs = BlockArgument[]
    b_types = TypeList()
    for i in active_b
        ba = body_arg(cs[i])
        ct = TypeRef(cotangent_type(widen_type(ba.type)))
        push!(b_types, ct.type)
        cur = get_adj(am_rev, Operand(ba))
        push!(rev_init,
            _raw(cur) === nothing ?
            Operand(_materialize_zero_val!(
                rev_b, rev_block, TypeRef(widen_type(ba.type)), ct)) :
            cur)
        push!(rev_bargs, next_barg!(rev_b, ct))
    end
    outer_types = TypeList()
    for v in outer_active
        init_v, ct = _materialize_zero_adj!(rev_b, rev_block, am_rev, ctx, Operand(v))
        push!(outer_types, ct.type)
        push!(rev_init, init_v)
        push!(rev_bargs, next_barg!(rev_b, ct))
    end

    rev_k = next_barg!(rev_b, TypeRef(Int))
    rev_body = Block(rev_bargs, IRStructurizer.SSAMap(), nothing, rev_block)
    am_loop = _copy_map(am_rev, IRMap{Operand}())
    n_ab = length(active_b)
    for (m, v) in enumerate(outer_active)
        am_loop.adj[v] = Operand(rev_bargs[n_ab + m])
    end

    # Pop after.args and seed ContinueOp.values from rev_bargs
    _pop_block_args!(ctx, rev_b, rev_body, am_loop, op.after.args)
    for (pos_b, i) in enumerate(active_b)
        accum_adj!(rev_b, rev_body, am_loop, cont_vals_orig[i],
            Operand(rev_bargs[pos_b]), TypeRef(widen_type(body_arg(cs[i]).type)))
    end
    _differentiate_block_rev!(ctx, rev_b, am_loop, op.after, rev_body, outer_needed)

    # Pop before.args and seed ConditionOp.args from after.args adjoints
    _pop_block_args!(ctx, rev_b, rev_body, am_loop, op.before.args)
    for (j, aa) in enumerate(op.after.args)
        a_adj = get_adj(am_loop, Operand(aa))
        if _raw(a_adj) !== nothing &&
           _orig_activity(Operand(cond_op.args[j]), ctx.analysis) != ACT_CONST
            accum_adj!(
                rev_b, rev_body, am_loop, Operand(cond_op.args[j]),
                a_adj, TypeRef(widen_type(aa.type)))
        end
    end
    _differentiate_block_rev!(ctx, rev_b, am_loop, op.before, rev_body, outer_needed)

    _index_pops!(rev_b, rev_block, rev_body, k_iters, rev_k)
    if isempty(rev_bargs)
        rev_body.terminator = ContinueOp()
        emit!(rev_b, rev_block, ForOp(0, k_iters, 1, rev_k, rev_body, Any[]),
            TypeRef(Nothing))
    else
        cont_vals = Operand[]
        for (pos_b, i) in enumerate(active_b)
            ba = body_arg(cs[i])
            va = get_adj(am_loop, Operand(ba))
            push!(cont_vals,
                _raw(va) === nothing ?
                Operand(_materialize_zero_val!(
                    rev_b, rev_body, TypeRef(widen_type(ba.type)), b_types[pos_b])) :
                va)
        end
        for v in outer_active
            push!(cont_vals, get_adj(am_loop, Operand(v)))
        end
        rev_body.terminator = ContinueOp(_raws(cont_vals))
        all_types = vcat(b_types, outer_types)
        res_t = TypeRef(Tuple{_raw_types(all_types)...})
        rev_for = emit!(
            rev_b, rev_block, ForOp(0, k_iters, 1, rev_k, rev_body, _raws(rev_init)), res_t)

        # The initial value of a carry may also be an outer value: accumulate after the update
        for (m, v) in enumerate(outer_active)
            am_rev.adj[v] = Operand(emit_getfield!(
                rev_b, rev_block, Operand(rev_for), n_ab + m, outer_types[m]))
        end
        for (pos_b, i) in enumerate(active_b)
            iv_init = Operand(init_value(cs[i]))
            if _orig_activity(iv_init, ctx.analysis) != ACT_CONST
                gb = emit_getfield!(
                    rev_b, rev_block, Operand(rev_for), pos_b, b_types[pos_b])
                accum_adj!(rev_b, rev_block, am_rev, iv_init, Operand(gb),
                    _orig_type(iv_init, ctx.arg_types, ctx.ssa_types))
            end
        end
    end
end

function _diff_loop_rev!(
        ctx::DiffContext,
        rev_b::SCIBuilder,
        am_rev::AdjointMap,
        idx::Int,
        op::LoopOp,
        typ::TypeRef,
        rev_block::Block,
        cf_getfields::Dict{Int,Vector{Tuple{Int,Int}}},
        outer_needed::Set{Int}
)
    cnt_slot, tag_slot = ctx.loop_slots[idx]
    n_iters = emit_pop!(rev_b, rev_block, cnt_slot, TypeRef(Int))

    cs = ctx.index.loops[idx]
    n_carried = length(cs)
    out_adjs = _cf_output_adjs(am_rev, idx, length(_output_types(typ)), cf_getfields)
    active_c = Int[c
                   for c in 1:n_carried
                   if _orig_activity(Operand(body_arg(cs[c])), ctx.analysis) != ACT_CONST]

    outer_active = _outer_active_values(ctx.analysis, op.body)

    rev_init = Operand[]
    rev_bargs = BlockArgument[]
    c_types = TypeList()
    for c in active_c
        ba = body_arg(cs[c])
        ct = TypeRef(cotangent_type(widen_type(ba.type)))
        push!(c_types, ct.type)
        push!(rev_init,
            Operand(_materialize_zero_val!(
                rev_b, rev_block, TypeRef(widen_type(ba.type)), ct)))
        push!(rev_bargs, next_barg!(rev_b, ct))
    end
    outer_types = TypeList()
    for v in outer_active
        init_v, ct = _materialize_zero_adj!(rev_b, rev_block, am_rev, ctx, Operand(v))
        push!(outer_types, ct.type)
        push!(rev_init, init_v)
        push!(rev_bargs, next_barg!(rev_b, ct))
    end

    rev_k = next_barg!(rev_b, TypeRef(Int))
    rev_body = Block(rev_bargs, IRStructurizer.SSAMap(), nothing, rev_block)
    am_body = _copy_map(am_rev, IRMap{Operand}())

    # Pop tag (1=continue, 2=break)
    _tag = emit_pop!(rev_b, rev_body, tag_slot, TypeRef(UInt8))
    _pop_block_args!(ctx, rev_b, rev_body, am_body, op.body.args)

    backedge = _absent(n_carried)
    for (pos, c) in enumerate(active_c)
        backedge[c] = Operand(rev_bargs[pos])
    end
    carry_adjs = _LoopAdjoints(backedge, out_adjs)
    n_ac = length(active_c)
    for (m, v) in enumerate(outer_active)
        am_body.adj[v] = Operand(rev_bargs[n_ac + m])
    end
    term = terminator(op.body)
    if term isa ContinueOp || term isa BreakOp
        _seed_loop_edge!(ctx, rev_b, rev_body, am_body, term, carry_adjs)
    end

    _differentiate_block_rev!(
        ctx, rev_b, am_body, op.body, rev_body, outer_needed; loop_carry_adjs = carry_adjs)

    _index_pops!(rev_b, rev_block, rev_body, n_iters, rev_k)
    if isempty(rev_bargs)
        rev_body.terminator = ContinueOp()
        emit!(rev_b, rev_block, ForOp(0, n_iters, 1, rev_k, rev_body, Any[]),
            TypeRef(Nothing))
    else
        cont_vals = Operand[]
        for (pos_c, c) in enumerate(active_c)
            ba = body_arg(cs[c])
            va = get_adj(am_body, Operand(ba))
            push!(cont_vals,
                _raw(va) === nothing ?
                Operand(_materialize_zero_val!(
                    rev_b, rev_body, TypeRef(widen_type(ba.type)), c_types[pos_c])) :
                va)
        end
        for v in outer_active
            push!(cont_vals, get_adj(am_body, Operand(v)))
        end
        rev_body.terminator = ContinueOp(_raws(cont_vals))
        all_types = vcat(c_types, outer_types)
        res_t = TypeRef(Tuple{_raw_types(all_types)...})
        rev_for = emit!(
            rev_b, rev_block, ForOp(0, n_iters, 1, rev_k, rev_body, _raws(rev_init)), res_t)

        # The initial value of a carry may also be an outer value: accumulate after the update
        for (m, v) in enumerate(outer_active)
            am_rev.adj[v] = Operand(emit_getfield!(
                rev_b, rev_block, Operand(rev_for), n_ac + m, outer_types[m]))
        end
        for (pos_c, c) in enumerate(active_c)
            iv_init = Operand(init_value(cs[c]))
            if _orig_activity(iv_init, ctx.analysis) != ACT_CONST
                gc = emit_getfield!(
                    rev_b, rev_block, Operand(rev_for), pos_c, c_types[pos_c])
                accum_adj!(rev_b, rev_block, am_rev, iv_init, Operand(gc),
                    _orig_type(iv_init, ctx.arg_types, ctx.ssa_types))
            end
        end
    end
end

#=============================================================================
 Top-Level Structured IR Differentiation Entry Point
=============================================================================#

"""
    differentiate_structured_ir(
        sci::StructuredIRCode,
        analysis::AnalysisResult,
        arg_activities::Vector{ActivityKind},
        arg_types::TypeList,
        shadow_types::TypeList,
        ret_type::Type,
        config::IRDiffConfig,
    ) -> (sci_fwd, sci_rev, tape_layout, has_overwrites)

Generate strictly type-stable forward (`sci_fwd`) and reverse (`sci_rev`) `StructuredIRCode`
along with the static `TapeLayout` and `has_overwrites` flag.
"""
function differentiate_structured_ir(
        sci::StructuredIRCode,
        analysis::AnalysisResult,
        arg_activities::Vector{ActivityKind},
        arg_types::TypeList,
        shadow_types::TypeList,
        ret_type::Type,
        config::IRDiffConfig;
        world::UInt = get_world_counter(), index::_AnalysisIndex = _analysis_index(sci)
)
    _check_index(index, sci)
    N = length(arg_types)
    tape_layout = TapeLayout()
    ctx = DiffContext(sci, analysis, arg_types, shadow_types, config, world, index)
    _check_lost_derivatives(sci, analysis, arg_activities, arg_types, ctx.ssa_types)
    _check_constant_writes(sci, arg_activities, arg_types, config, world, index)

    # Pre-scan primal needs on entry block so TBR slots are complete
    _, extra_tbr = _compute_block_primal_needs(ctx, sci.entry, Set{Int}())
    _collect_rev_needed!(ctx, sci.entry)

    # 1. Build Forward StructuredIRCode
    # Calling convention: fwds_mc(tape, a1..aN, s1..sN)
    fwd_b = SCIBuilder(tape_layout, 2, N)
    am_fwd = AdjointMap()
    for k in 1:N
        orig_arg = Argument(k)
        am_fwd.val_map[orig_arg] = Operand(Argument(k + 2))
        if arg_activities[k] == ACT_DUPLICATED || arg_activities[k] == ACT_MIXED
            am_fwd.shadows[orig_arg] = Operand(Argument(k + 2 + N))
        end
    end

    fwd_entry = Block()
    _differentiate_block_fwd!(
        ctx, fwd_b, am_fwd, sci.entry, fwd_entry, extra_tbr; record_tbr = true)

    # 2. Build Reverse StructuredIRCode
    # Calling convention: rev_mc(tape, dret, a1..aN, s1..sN) -> Tuple{g1..gN}
    rev_b = SCIBuilder(tape_layout, 3, N)
    am_rev = AdjointMap()
    for k in 1:N
        orig_arg = Argument(k)
        am_rev.val_map[orig_arg] = Operand(Argument(k + 3))
        if arg_activities[k] == ACT_DUPLICATED || arg_activities[k] == ACT_MIXED
            am_rev.shadows[orig_arg] = Operand(Argument(k + 3 + N))
        end
    end

    _map_boundschecks!(am_rev, sci.entry)

    rev_entry = Block()
    orig_term = terminator(sci.entry)
    if orig_term isa ReturnNode && isdefined(orig_term, :val)
        _seed_return!(ctx, rev_b, rev_entry, am_rev, Operand(orig_term.val))
    end

    _differentiate_block_rev!(
        ctx, rev_b, am_rev, sci.entry, rev_entry, Set{Int}(); consume_tbr = true)

    # Assemble return tuple (g1, ..., gN)
    grad_vals = _absent(N)
    grad_types = _map_types(_ -> Nothing, 1:N)
    for k in 1:N
        act_k = arg_activities[k]
        if act_k == ACT_ACTIVE || act_k == ACT_MIXED
            ct_k = TypeRef(cotangent_type(arg_types[k].type))
            g_k = get_adj(am_rev, Operand(Argument(k)))
            if _raw(g_k) === nothing
                g_k = Operand(_materialize_zero_val!(rev_b, rev_entry, arg_types[k], ct_k))
            end
            grad_vals[k] = g_k
            grad_types[k] = ct_k
        else
            grad_vals[k] = Operand(nothing)
            grad_types[k] = TypeRef(Nothing)
        end
    end
    ret_tup_t = TypeRef(Tuple{_raw_types(grad_types)...})
    ret_tup_ssa = emit!(
        rev_b, rev_entry, Expr(:call, Core.tuple, _raws(grad_vals)...), ret_tup_t)
    rev_entry.terminator = ReturnNode(ret_tup_ssa)

    # Finalize concrete Tape type after all slots are allocated
    T_tape = TypeRef(tape_type(tape_layout))
    fwd_argtypes = Any[
        Tuple{}, T_tape.type, _raw_types(arg_types)..., _raw_types(shadow_types)...]
    dret_t = default_dret_type(TypeRef(ret_type), analysis.ret_activity)
    rev_argtypes = Any[Tuple{}, T_tape.type, dret_t.type,
        _raw_types(arg_types)..., _raw_types(shadow_types)...]

    sci_fwd = StructuredIRCode(fwd_argtypes, Any[], fwd_entry, fwd_b.next_ssa)
    sci_rev = StructuredIRCode(rev_argtypes, Any[], rev_entry, rev_b.next_ssa)
    _prune_ad!(sci_fwd)
    _prune_ad!(sci_rev)

    return (sci_fwd, sci_rev, tape_layout, fwd_b.has_overwrites)
end
