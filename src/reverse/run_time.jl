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
    Core.memoryrefset!(dref, _zero_element(T, dv), :not_atomic, false)
    OW && Core.memoryrefset!(ref, saved, :not_atomic, false)
    return dv
end

@inline function _ir_memoryrefset_rev!(ref, ::Nothing, saved, ::Val{OW}) where {OW}
    OW && Core.memoryrefset!(ref, saved, :not_atomic, false)
    return nothing
end

# `Threads.Atomic` and the `@atomic` fields refuse the plain accesses
@inline _read_field(x::T, field) where {T} = Base.isfieldatomic(T, field) ?
                                             Core.getfield(
    x, field, :sequentially_consistent) :
                                             Core.getfield(x, field)
@inline _write_field!(x::T, field, v) where {T} = Base.isfieldatomic(T, field) ?
                                                  Core.setfield!(
    x, field, v, :sequentially_consistent) :
                                                  Core.setfield!(x, field, v)

# The field holds an immutable value: `zero_shadow!` returns a new one and leaves `dv` as it is. Fields that hold
# memory go through `_restore_field!`, since zeroing them in place would erase the cotangent that is returned.
@inline function _ir_setfield_rev!(s, ds, field, saved, ::Val{OW}) where {OW}
    dv = _read_field(ds, field)
    _write_field!(ds, field, zero_shadow!(dv))
    if OW
        _write_field!(s, field, saved)
    end
    return dv
end

@inline function _ir_setfield_rev!(s, ::Nothing, field, saved, ::Val{OW}) where {OW}
    if OW
        _write_field!(s, field, saved)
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

@inline _define_field!(ds, field, val) = (Core.setfield!(ds, field, _zero_component(val)); nothing)
# The cotangent of the number that was stored in the field
@inline function _take_field!(ds, field)
    dv = Core.getfield(ds, field)
    Core.setfield!(ds, field, _zero_component(dv))
    return dv
end
# Route through `_zero_immutable_shadow` so outer forward/batch AD stops at its rule instead of
# differentiating through `IdDict` (`jl_eqtable_get`), and non-sharing types skip `IdDict` allocation.
@inline _zero_component(v) = _zero_immutable_shadow(v)
@inline _zero_component(v::Number) = is_inactive_type(typeof(v)) ? v : zero(v)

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

# Whether the field may be undefined, or hold values of several types: `Core.Box`, which Julia makes for a variable that a
# closure assigns, is such an object
function _is_open_field(S::TypeRef, fld::Operand)::Bool
    S = TypeRef(widen_type(S.type))
    S.type isa DataType && ismutabletype(S.type) && !(S.type <: Array) || return false
    return !isbitstype(_stored_field_type(S, fld).type)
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
