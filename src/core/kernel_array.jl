#=============================================================================
 The arrays of a kernel

 A kernel receives an array of its back end, whose accesses only have code for the device: the inference of the host stops
 there. The derivative of a kernel is taken with its arrays in a `KernelArray`, whose accesses are known. The rules of
 `getindex` and `setindex!` for any array apply to it, and nothing else depends on the back end.
=============================================================================#

struct KernelArray{T,N,A<:AbstractArray{T,N}} <: DenseArray{T,N}
    data::A
end
Base.size(a::KernelArray) = size(a.data)
Base.length(a::KernelArray) = length(a.data)
Base.IndexStyle(::Type{<:KernelArray}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(a::KernelArray, i::Integer...) = _load(a, i...)
Base.@propagate_inbounds function Base.setindex!(
        a::KernelArray{T}, v, i::Integer...) where {T}
    _store!(a, convert(T, v), i...)
    return a
end
# The device runs these methods. The host sees those of the method table of the kernels (see `compiler/kernels.jl`).
Base.@propagate_inbounds _load(a::KernelArray, i::Integer...) = a.data[i...]
Base.@propagate_inbounds _store!(a::KernelArray, v, i::Integer...) = (a.data[i...] = v; nothing)

struct _ToKernelArrays end
Adapt.adapt_storage(::_ToKernelArrays, a::DenseArray) = KernelArray(a)
Adapt.adapt_storage(::_ToKernelArrays, a::KernelArray) = a
# `map` loses the types of a tuple of more than 31 elements, which a device cannot run
@inline @generated function _map_tuple(f::F, xs::Tuple) where {F}
    return Expr(:tuple, (:(f(getfield(xs, $k))) for k in 1:fieldcount(xs))...)
end
"""
    kernel_arrays(x)

`x`, an argument of a kernel on the device, with its arrays in `KernelArray`s.
"""
@inline kernel_arrays(x) = Adapt.adapt(_ToKernelArrays(), x)
@inline kernel_arrays(xs::Tuple) = _map_tuple(kernel_arrays, xs)
function Adapt.adapt_structure(to, t::TangentBatch)
    TangentBatch(map(
        x -> Adapt.adapt(to, x), t.vals))
end
