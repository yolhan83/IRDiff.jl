#=============================================================================
 GPU-Native Unbroadcast Helpers (Zero Scalar Indexing)
=============================================================================#

@inline _reduced_dims_rec(::Val{D}, ::Val{N}, sx::NTuple{M,Int},
sy::NTuple{N,Int}) where {D,M,N} = @inbounds begin
    if D > N
        return ()
    end
    rest = _reduced_dims_rec(Val(D + 1), Val(N), sx, sy)
    if D > M || (sx[D] == 1 && sy[D] > 1)
        return (D, rest...)
    else
        return rest
    end
end

@inline unbroadcast_add!(::Nothing, dval) = nothing

@inline function unbroadcast_add!(dx::AbstractArray, dval::Number)
    dx .+= dval
    return dx
end

"""
    unbroadcast_add!(dx, dval)

Accumulate broadcast cotangent `dval` into `dx` on-device without scalar indexing,
summing along any dimensions where `dx` was broadcast to match `dval`.
"""
function unbroadcast_add!(dx::AbstractArray{T,M}, dval::AbstractArray{S,N}) where {T,S,M,N}
    if size(dx) == size(dval)
        dx .+= dval
        return dx
    end
    if M == 0
        dx .+= sum(dval)
        return dx
    end
    dims = _reduced_dims_rec(Val(1), Val(N), size(dx), size(dval))
    if isempty(dims)
        dx .+= reshape(dval, size(dx))
    else
        r = sum(dval; dims = dims)
        dx .+= reshape(r, size(dx))
    end
    return dx
end

# The cotangent of a broadcast, for a matrix that stores a part of its entries. A sparse vector may be broadcast along the
# columns of the result.
function _accumulate_broadcast!(dx::PartialMatrix, dval)
    d = Array(dval)
    size(d) == size(dx) && return accumulate_natural!(dx, d)
    return accumulate_natural!(dx, unbroadcast_add!(zeros(eltype(d), size(dx)), d))
end

@inline unbroadcast_scalar(::Nothing) = nothing
@inline unbroadcast_scalar(dval::Number) = dval
@inline unbroadcast_scalar(dval::Union{Tuple,AbstractArray}) = sum(dval)

# Same for a tuple, which is broadcast along the first dimension. Integers have no cotangent.
for T in (Any, Tuple, AbstractArray)
    @eval @inline unbroadcast_tuple(d::Tuple{Any}, dval::$T) = (_add_cotangent(
        d[1], unbroadcast_scalar(dval)),)
end
@inline unbroadcast_tuple(d::Tuple, dval::Tuple) = map(_add_cotangent, d, dval)
@inline unbroadcast_tuple(d::Tuple, dval::AbstractArray) = ntuple(
    i -> _add_cotangent(d[i], sum(selectdim(dval, 1, i))), Val(length(d)))
@inline _add_cotangent(::Nothing, dval) = nothing
@inline _add_cotangent(d, ::Nothing) = d
@inline _add_cotangent(::Nothing, ::Nothing) = nothing
@inline _add_cotangent(d, dval) = d + dval
