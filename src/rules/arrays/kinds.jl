# Reverse rules of operations on whole arrays, on a GPU and on the CPU
# Generic over AbstractGPUArray with strictly zero scalar indexing and 100% type stability.

#=============================================================================
 Detection & Boundary Predicates
=============================================================================#

"""
    is_gpu_array(x)::Bool

Return `true` if `x` is an `AbstractGPUArray` or a structural wrapper
(`SubArray`, `ReshapedArray`, `Transpose`, `Adjoint`, `PermutedDimsArray`)
whose parent is an `AbstractGPUArray`.
"""
@inline is_gpu_array(::AbstractGPUArray)::Bool = true
@inline is_gpu_array(x::Union{SubArray,Base.ReshapedArray,LinearAlgebra.Transpose,
LinearAlgebra.Adjoint,PermutedDimsArray})::Bool = is_gpu_array(parent(x))
@inline is_gpu_array(@nospecialize(x))::Bool = false

"""
    is_gpu_array_type(T)::Bool

Return `true` if `T` is `<: AbstractGPUArray`, a wrapper type whose parent type
is a GPU array type, or a `Base.Broadcast.Broadcasted` containing any GPU array type.
"""
function is_gpu_array_type(T::TypeRef)::Bool
    T.type isa Type || return false
    T.type === Union{} && return false
    if T.type isa Union
        return is_gpu_array_type(TypeRef(T.type.a)) || is_gpu_array_type(TypeRef(T.type.b))
    end
    T.type <: AbstractGPUArray && return true
    DT = TypeRef(Base.unwrap_unionall(T.type))
    DT.type isa DataType || return false
    if DT.type <: SubArray || DT.type <: Base.ReshapedArray
        length(_params(DT.type)) >= 3 &&
            return is_gpu_array_type(TypeRef(_params(DT.type)[3]))
        return false
    elseif DT.type <: LinearAlgebra.Transpose || DT.type <: LinearAlgebra.Adjoint
        length(_params(DT.type)) >= 2 &&
            return is_gpu_array_type(TypeRef(_params(DT.type)[2]))
        return false
    elseif DT.type <: PermutedDimsArray
        length(_params(DT.type)) >= 5 &&
            return is_gpu_array_type(TypeRef(_params(DT.type)[5]))
        return false
    elseif DT.type <: Base.Broadcast.Broadcasted
        if length(_params(DT.type)) >= 4
            ArgsT = TypeRef(Base.unwrap_unionall(_params(DT.type)[4]))
            if ArgsT.type isa DataType && ArgsT.type <: Tuple
                for p in _params(ArgsT.type)
                    is_gpu_array_type(TypeRef(p)) && return true
                end
            end
        end
        return false
    end
    return false
end

# `A(undef, dims...)`, apart from the constructors that copy an array
function _new_gpu_array(
        ::Type{A}, ::UndefInitializer, dims::Vararg{Any,N}) where {A<:AbstractGPUArray,N}
    A(
        undef, dims...)
end
function _is_new_gpu_array(f::FuncRef, args::TypeList)::Bool
    # The interpreter gives the type of the function
    f.f isa Type || return false
    A = TypeRef(Base.isType(f.f) ? _params(f.f)[1] : f.f)
    return A.type isa Type && A.type <: AbstractGPUArray && !isempty(args) &&
           args[1].type === UndefInitializer
end

@inline function _is_supported_gpu_op(f::FuncRef)::Bool
    return f.f === Base.Broadcast.materialize ||
           f.f === Base.Broadcast.materialize! ||
           f.f === Base.sum ||
           f.f === Base.prod ||
           f.f === Base.maximum ||
           f.f === Base.minimum ||
           f.f === Base.mapreduce ||
           f.f === Base.:* ||
           f.f === LinearAlgebra.mul! ||
           f.f === LinearAlgebra.dot ||
           f.f === LinearAlgebra.norm ||
           f.f === LinearAlgebra.tr ||
           f.f === Base.:\ ||
           f.f === LinearAlgebra.det ||
           f.f === LinearAlgebra.logdet ||
           f.f === Base.view ||
           f.f === Base.reshape ||
           f.f === Base.vec ||
           f.f === Base.permutedims ||
           f.f === LinearAlgebra.transpose ||
           f.f === LinearAlgebra.adjoint ||
           f.f === Base.copy ||
           f.f === Base.copyto! ||
           f.f === Base.cat ||
           f.f === Base.vcat ||
           f.f === Base.hcat ||
           f.f === Base.fill! ||
           f.f === Base.getindex ||
           f.f === Base.setindex!
end

"""
    has_gpu_rule(f, argtypes)::Bool

Return `true` when `f` is a supported high-level GPU operation and at least one
argument type satisfies `is_gpu_array_type`.
"""
function has_gpu_rule(f::FuncRef, argtypes::TypeRef)::Bool
    if f.f === Base.Broadcast.materialize || f.f === Base.Broadcast.materialize! ||
       f.f === _broadcast_once
        return true
    end
    _is_supported_gpu_op(f) || return false
    for T in _type_list(argtypes.type)
        is_gpu_array_type(T) && return true
    end
    return false
end
