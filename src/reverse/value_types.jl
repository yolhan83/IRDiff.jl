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

@inline function _open_mixed_cotangent(::Type{MixedCotangent{C,F}}, d, sh) where {C,F}
    return MixedCotangent{C,F}(_union_cotangent(C, d), sh)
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
    elseif T.type <: _FloatRange && Base.isconcretetype(T.type)
        return Vector{_eltype(T.type)}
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
    elseif T.type isa Union
        # As `extract_fshadow`: nothing for a number, a shadow for an array
        return Union{_raw_types(_each_mixed_fshadow_type(TypeList((Base.uniontypes(T.type)...,))))...}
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
