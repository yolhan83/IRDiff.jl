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
# As it was made: `reshape` checks the sizes again, with an error message that a device cannot make
@inline function Adapt.adapt_structure(to::_ToKernelArrays, a::Base.ReshapedArray)
    return Base.ReshapedArray(Adapt.adapt(to, a.parent), a.dims, a.mi)
end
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

# The part of an array that belongs to a group or to an item
struct KernelSlice{T,N,S,D<:AbstractVector{T}} <: DenseArray{T,N}
    data::D
    offset::Int
end
@inline Base.size(::KernelSlice{T,N,S}) where {T,N,S} = S
@inline Base.length(::KernelSlice{T,N,S}) where {T,N,S} = prod(S)
@inline _position(s::KernelSlice, i::Integer) = s.offset + i % Int
@inline _position(s::KernelSlice, idx::Integer...) = s.offset + Base._sub2ind(
    size(s), map(
        i -> i % Int, idx)...)
Base.@propagate_inbounds function Base.getindex(s::KernelSlice, idx::Integer...)
    @boundscheck checkbounds(s, idx...)
    return @inbounds s.data[_position(s, idx...)]
end
Base.@propagate_inbounds function Base.setindex!(s::KernelSlice, x, idx::Integer...)
    @boundscheck checkbounds(s, idx...)
    @inbounds s.data[_position(s, idx...)] = x
    return s
end
const _SliceArray{T,N,S,D} = KernelArray{T,N,KernelSlice{T,N,S,D}}

"""
    memory_slice(a::KernelArray, ::Val{size}, place)

The slice of `a` for the group or the item `place`. It shares the memory of `a`, as a view.
"""
@inline function memory_slice(
        a::KernelArray{T,1,D}, ::Val{S}, place::Int) where {T,S,D}
    return KernelArray(KernelSlice{T,length(S),S,D}(a.data, (place - 1) * prod(S)))
end
_slice_type(::Type{T}, S::Tuple, ::Type{D}) where {T,D} = _SliceArray{T,length(S),S,D}

"""
    kernel_barrier(barrier, args...)

A barrier of a kernel. The items that wait there also wait at the same place of the reverse pass.
"""
@inline kernel_barrier(barrier::F, args::Vararg{Any,N}) where {F,N} = (barrier(args...); nothing)

"""
    depends_on_groups(f) -> Bool

Whether the result of `f`, in a kernel, depends on the items that run with this one. A kernel that calls such a function must have the same
groups in each of its passes.
"""
depends_on_groups(f) = false
"""
    is_of_the_item(f) -> Bool

Whether `f`, in a kernel, gives the position of the item, or a size of the launch: always the same for this item.
"""
is_of_the_item(f) = false
depends_on_groups(::typeof(kernel_barrier)) = true
