#=============================================================================
 The reverse of `x[idx]` on a GPU array

 Apart from the extension of the kernels, which needs KernelInterface: this one is loaded with any version of KernelAbstractions,
 and so with the older versions of GPUArrays.
=============================================================================#
module IRDiffScatterExt

import IRDiff
import KernelAbstractions as KA
import Adapt, Atomix
using KernelAbstractions: @kernel, @index, @Const
using GPUArraysCore: AbstractGPUArray

const _Real = Union{Float32,Float64}

# The numbers that every back end adds atomically. A complex number is added as two real numbers.
function IRDiff.has_scatter(::AbstractGPUArray{<:_Real}, dy)
    IRDiff.is_gpu_array(dy) &&
        eltype(dy) <: Real
end
IRDiff.has_scatter(::AbstractGPUArray{<:Complex{<:_Real}}, dy) = IRDiff.is_gpu_array(dy)

@kernel function _scatter!(dx, @Const(dy), dims, idx)
    k = @index(Global, Linear)
    K = @inbounds CartesianIndices(dims)[k]
    I = map((i, n) -> @inbounds(i[n]), idx, Tuple(K))
    _add!(dx, @inbounds(dy[k]), I)
end

# The indices are those of a read that was checked
@inline function _add!(dx::AbstractArray{T}, v, I) where {T}
    @inbounds Atomix.@atomic dx[I...] += T(v)
    return nothing
end
# The real and the imaginary part are the first dimension
struct _Parts{A}
    parts::A
end
Adapt.@adapt_structure _Parts
@inline function _add!(dx::_Parts, v, I)
    _add!(dx.parts, real(v), (1, I...))
    _add!(dx.parts, imag(v), (2, I...))
    return nothing
end
_parts(dx::AbstractGPUArray{<:Real}) = dx
_parts(dx::AbstractGPUArray{Complex{T}}) where {T} = _Parts(reinterpret(reshape, T, dx))

_positions(i::Integer, axis) = i:i
_positions(::Colon, axis) = axis
_positions(i::AbstractArray, axis) = vec(i)
_positions(i::AbstractRange, axis) = i

function IRDiff.scatter!(dx::AbstractGPUArray, dy, idx::Tuple)
    # `x[idx]` with one index reads a matrix as a vector
    to = length(idx) == 1 ? vec(dx) : dx
    inds = map(_positions, idx, axes(to))
    _scatter!(KA.get_backend(dx))(
        _parts(to), dy, map(length, inds), inds; ndrange = length(dy))
    return nothing
end

end
