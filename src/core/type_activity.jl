# Classification of the types: whether their values carry a derivative, and how
# Strictly type-stable via multiple dispatch (zero Union-splitting / zero scalar GPU indexing).

"""
    _is_value_array(T)

Immutable arrays stored in line (`StaticArrays.SVector`, `ForwardDiff.Partials`, ...). Reverse mode treats them
as structs holding numbers: they have a cotangent of the same type rather than a shadow that is mutated. The arrays of a kernel
are immutable too, but refer to memory: they are `DenseArray`s.
"""
Base.@assume_effects :foldable _is_value_array(@nospecialize(T))=T isa DataType &&
                                                                 T <: AbstractArray &&
                                                                 !(T <: AbstractRange) &&
                                                                 !(T <: DenseArray) &&
                                                                 isbitstype(T) &&
                                                                 fieldcount(T) > 0
# A view of the array of a kernel, or a reshaped one. Its shadow is that of this array, which it shares, but its elements are still read
# as any call: only the accesses to the array itself add with atomic operations.
Base.@assume_effects :foldable function _wraps_memory(@nospecialize(T))
    return any(
        F -> F <: DenseArray || F <: AbstractArray && _wraps_memory(F), fieldtypes(T))
end

"""
    _is_recursive_type(T)

Whether a value of type `T` may hold others of the same type (lists, trees): looking at the types of the fields would
never end.
"""
Base.@assume_effects :foldable function _is_recursive_type(@nospecialize(T))
    seen = Base.IdSet{Type}()
    todo = _field_types(T)
    while !isempty(todo)
        S = pop!(todo).type
        S === T && return true
        S in seen && continue
        push!(seen, S)
        if S isa Union
            push!(todo, _extract_type(S.a), _extract_type(S.b))
        elseif S isa DataType &&
               S <: Union{AbstractArray,Core.GenericMemory,Core.GenericMemoryRef}
            push!(todo, _extract_type(_eltype(S)))
        elseif S isa DataType && Base.isconcretetype(S) && isstructtype(S)
            append!(todo, _field_types(S))
        end
    end
    return false
end

@inline @generated function _all_fields_inactive(::Type{T})::Bool where {T}
    fc = fieldcount(T)
    fc == 0 && return true
    ex = :(is_inactive_type($(fieldtype(T, 1))))
    for i in 2:fc
        ex = :($ex && is_inactive_type($(fieldtype(T, i))))
    end
    return ex
end

@inline function is_inactive_type(::Type{T})::Bool where {T}
    if T === Int || T <: Integer || T === Bool || T === Symbol || T === DataType ||
       T <: Type || T === UnionAll || T === Nothing || T === Missing || T === Module ||
       T <: IO || T <: AbstractString || T === Char || T <: CartesianIndex ||
       T <: AbstractUnitRange || T <: AbstractRange{<:Integer} || T === Colon ||
       T === Core.TypeName || T === Method || T === Core.MethodInstance ||
       T <: AbstractADPlan || T <: _AbstractForwardClosure ||
       T <: MistyClosure || T <: Core.OpaqueClosure ||
       T <: IRDiffConfig || T <: Val
        return true
    end
    EnzymeCore.EnzymeRules.inactive_type(T) && return true
    # Stateless functions / singleton types are inactive; closures with active fields are NOT!
    if T <: Function
        return Base.isconcretetype(T) && _all_fields_inactive(T)
    end
    if T <: Real || T <: Complex
        return T <: Union{Rational,AbstractIrrational,Complex{<:Union{Integer,Rational}}}
    end
    if T <: AbstractArray
        return is_inactive_type(eltype(T))
    end
    if T <: Core.GenericMemory || T <: Core.GenericMemoryRef
        return is_inactive_type(eltype(T))
    end
    if T <: Tuple || T <: NamedTuple
        # `Tuple`, `Tuple{Vararg{T}}`, `NamedTuple`...: the fields are only known at run time
        Base.isconcretetype(T) || return false
        return _all_fields_inactive(T)
    end
    if Base.isconcretetype(T) && isstructtype(T)
        fc = fieldcount(T)
        fc == 0 && return true
        # A task cannot be differentiated: `_lost_derivatives` finds the ones that depend on the arguments
        T === Task && return true
        _is_recursive_type(T) && return false
        return _all_fields_inactive(T)
    end
    return false
end

@inline @generated function _has_active_field(::Type{T})::Bool where {T}
    fc = fieldcount(T)
    fc == 0 && return false
    ex = :(classify_type($(fieldtype(T, 1))) != ACT_CONST)
    for i in 2:fc
        ex = :($ex || (classify_type($(fieldtype(T, i))) != ACT_CONST))
    end
    return ex
end

@inline @generated function _classify_struct_fields(::Type{T})::ActivityKind where {T}
    fc = fieldcount(T)
    fc == 0 && return :(ACT_CONST)
    stmts = Expr[:(has_active = false), :(has_dup = false)]
    for i in 1:fc
        ft = fieldtype(T, i)
        push!(stmts, quote
            k = classify_type($ft)
            if k == ACT_MIXED
                return ACT_MIXED
            elseif k == ACT_ACTIVE
                has_active = true
            elseif k == ACT_DUPLICATED
                has_dup = true
            end
        end)
    end
    push!(stmts, quote
        has_active && has_dup && return ACT_MIXED
        has_dup && return ACT_DUPLICATED
        has_active && return ACT_ACTIVE
        return ACT_CONST
    end)
    return Expr(:block, stmts...)
end

# A tuple whose elements have a known type, or one of a few: `Tuple{Matrix{Float64},Union{Nothing,Matrix{Float64}}}` for `return y, m` where
# `m` may be `nothing`. Julia does not call it concrete, but a value has one of a few concrete types: its elements tell how to
# differentiate it.
Base.@assume_effects :foldable function _is_choice_of_tuples(@nospecialize(T))
    T isa DataType && T <: Tuple && !Base.isvatuple(T) || return false
    return all(F -> all(Base.isconcretetype, Base.uniontypes(F)), fieldtypes(T))
end

@inline function classify_type(::Type{T})::ActivityKind where {T}
    T === Union{} && return ACT_CONST
    T === Any && return ACT_ACTIVE
    if T isa Union
        k1 = classify_type(T.a)
        k2 = classify_type(T.b)
        return join_activity(k1, k2)
    end
    is_inactive_type(T) && return ACT_CONST
    if T <: Real || T <: Complex
        return ACT_ACTIVE
    end
    if T <: AbstractArray || T <: Core.GenericMemory || T <: Core.GenericMemoryRef
        is_inactive_type(eltype(T)) && return ACT_CONST
        return _is_value_array(T) && !_wraps_memory(T) ? ACT_ACTIVE : ACT_DUPLICATED
    end
    if T <: Base.RefValue
        return is_inactive_type(eltype(T)) ? ACT_CONST : ACT_DUPLICATED
    end
    if T <: Tuple || T <: NamedTuple
        if !Base.isconcretetype(T) && !_is_choice_of_tuples(T)
            return ACT_ACTIVE
        end
        fc = fieldcount(T)
        fc == 0 && return ACT_CONST
        return _classify_struct_fields(T)
    end
    # Its field `tol` is a setting: only the array of the factors has a derivative
    T <: LinearAlgebra.CholeskyPivoted && Base.isconcretetype(T) &&
        return classify_type(fieldtype(T, :factors))
    if Base.isconcretetype(T) && isstructtype(T)
        fc = fieldcount(T)
        fc == 0 && return ACT_CONST
        _is_recursive_type(T) && return ACT_DUPLICATED
        if ismutabletype(T)
            return _has_active_field(T) ? ACT_DUPLICATED : ACT_CONST
        else
            return _classify_struct_fields(T)
        end
    end
    return ACT_CONST
end

@inline function join_activity(a::ActivityKind, b::ActivityKind)::ActivityKind
    a == b && return a
    a == ACT_CONST && return b
    b == ACT_CONST && return a
    return ACT_MIXED
end

@inline activity_of(::Const) = ACT_CONST
@inline activity_of(::Active) = ACT_ACTIVE
@inline activity_of(::Duplicated) = ACT_DUPLICATED
@inline activity_of(::DuplicatedNoNeed) = ACT_DUPLICATED
@inline activity_of(::MixedDuplicated) = ACT_MIXED
@inline activity_of(::Mixed) = ACT_MIXED

@inline default_activity(x) = classify_type(typeof(x))
