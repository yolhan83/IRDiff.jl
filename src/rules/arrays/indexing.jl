#=============================================================================
 GPU Slicing & Zero-Scalar-Indexing Scatter-Add
=============================================================================#

"""
    gpu_getindex_slice_rev!(dx, dy, idx...)

Reverse pass for slice `getindex(x, idx...)` using ranges/Colons.
"""
@inline function gpu_getindex_slice_rev!(dx, dy, idx...)
    dx === nothing && return nothing
    v = view(dx, idx...)
    if v isa AbstractArray
        unbroadcast_add!(v, dy)
    else
        v .= dy
    end
    return dx
end

"""
    scatter!(dx, dy, idx::Tuple)

`dx[idx...] .+= dy`, where an entry may be repeated in `idx`, with one kernel that adds each number of `dy` atomically. The extension
of KernelAbstractions gives the method, and that of `has_scatter`: any version of this package has what it needs, unlike the
differentiation of a kernel. The derivative is the same sum, so that a second derivative does not go through the launch.
"""
function scatter! end
has_scatter(dx, dy)::Bool = false

function _scatter_tangent!(ddx, ddy, idx)
    ddy === nothing && return nothing
    ddx === nothing && return _check_const_write(ddy)
    return scatter!(ddx, ddy, idx)
end
function forward_rule(::typeof(scatter!), xs::Tuple, dxs::Tuple)
    scatter!(xs...)
    _scatter_tangent!(dxs[1], dxs[2], xs[3])
    return (nothing, nothing)
end
function forward_rule(::Val{B}, ::typeof(scatter!), xs::Tuple, dxs::Tuple) where {B}
    scatter!(xs...)
    ntuple(b -> _scatter_tangent!(_lane(dxs[1], b), _lane(dxs[2], b), xs[3]), Val(B))
    return (nothing, nothing)
end

"""
    gpu_scatter_add!(dx, idx, dy)

Accumulate `dx[idx[k]] += dy[k]` (handling duplicate indices in `idx`) with
zero scalar indexing on `AbstractGPUArray`.
"""
function gpu_scatter_add!(
        dx::AbstractArray{T}, idx::AbstractArray{<:Integer}, dy::AbstractArray) where {T}
    if !(dx isa AbstractGPUArray || idx isa AbstractGPUArray || dy isa AbstractGPUArray)
        @inbounds for (k, i) in pairs(idx)
            dx[i] += dy[k]
        end
        return dx
    end
    N = length(dx)
    M = length(idx)
    (N == 0 || M == 0) && return dx
    if has_scatter(dx, dy)
        scatter!(dx, dy, (idx,))
        return dx
    end

    dx_vec = vec(dx)
    # No entry twice. A range is not an array of the device either, which the products below need.
    if idx isa AbstractRange && _is_unique_index(idx)
        view(dx_vec, idx) .+= vec(dy)
        return dx
    end
    idx_flat = vec(idx)
    dy_flat = vec(dy)
    grid = copyto!(similar(idx, Int, N), collect(1:N))

    # Chunk along M so the equality mask never exceeds ~1M elements in VRAM
    chunk = max(1, fld(1_000_000, N))
    S = T <: Integer ? float(T) : T
    for start in 1:chunk:M
        stop = min(start + chunk - 1, M)
        idx_c = view(idx_flat, start:stop)
        dy_c = view(dy_flat, start:stop)
        mask = S.(grid .== permutedims(idx_c))
        LinearAlgebra.mul!(dx_vec, mask, S.(dy_c), one(S), one(S))
    end
    return dx
end

@inline gpu_scatter_add!(::Nothing, idx, dy) = nothing

"""
    gpu_getindex_gather_rev!(dx, dy, idx...)

Reverse pass for `getindex(x, idx...)` supporting slice indices as well as
indirect GPU integer array indices (`x[idx_gpu]`, `x[:, idx_gpu]`, `x[idx_gpu, :]`).
"""
function gpu_getindex_gather_rev!(dx, dy, idx...)
    dx === nothing && return nothing
    all(i -> i isa _SliceIndex, idx) && return gpu_getindex_slice_rev!(dx, dy, idx...)
    # `Bool <: Integer`, but a mask selects the positions where it is true
    inds = map(i -> _is_mask(i, idx) ? _mask_positions(i) : i, idx)
    if all(_is_position, inds)
        # An index may be an array of the host
        inds = map(i -> _device_index(dx, i), inds)
        length(inds) == 1 && return gpu_scatter_add!(dx, inds[1], dy)
        if length(inds) == ndims(dx) && has_scatter(dx, dy)
            isempty(dy) || scatter!(dx, dy, inds)
            return dx
        end
    end
    return _gather_by_products!(dx, dy, inds...)
end
# Indices for which a view of the shadow receives each cotangent once
const _SliceIndex = Union{Integer,Colon,AbstractUnitRange,StepRange}
# A mask of several dimensions beside other indices is left to the host
_is_mask(i, idx) = i isa AbstractArray{Bool} && (length(idx) == 1 || ndims(i) == 1)
function _is_position(i)
    i isa _SliceIndex ||
        i isa AbstractArray{<:Integer} && !(i isa AbstractArray{Bool})
end

# Without a kernel: products with a mask of the size of `dx` times that of the indices
function _gather_by_products!(dx::AbstractMatrix{T}, dy::AbstractMatrix,
        ::Colon, idx::AbstractArray{<:Integer}) where {T}
    if !(dx isa AbstractGPUArray || idx isa AbstractGPUArray || dy isa AbstractGPUArray)
        @inbounds for (k, j) in pairs(idx)
            view(dx, :, j) .+= view(dy, :, k)
        end
        return dx
    end
    N2 = size(dx, 2)
    M = length(idx)
    (N2 == 0 || M == 0) && return dx
    idx_flat = vec(idx)
    grid = copyto!(similar(idx, Int, N2), collect(1:N2))
    chunk = max(1, fld(1_000_000, N2))
    S = T <: Integer ? float(T) : T
    for start in 1:chunk:M
        stop = min(start + chunk - 1, M)
        idx_c = view(idx_flat, start:stop)
        dy_c = view(dy, :, start:stop)
        mask = S.(grid .== permutedims(idx_c))
        LinearAlgebra.mul!(dx, S.(dy_c), transpose(mask), one(S), one(S))
    end
    return dx
end

function _gather_by_products!(dx::AbstractMatrix{T}, dy::AbstractMatrix,
        idx::AbstractArray{<:Integer}, ::Colon) where {T}
    if !(dx isa AbstractGPUArray || idx isa AbstractGPUArray || dy isa AbstractGPUArray)
        @inbounds for (k, i) in pairs(idx)
            view(dx, i, :) .+= view(dy, k, :)
        end
        return dx
    end
    N1 = size(dx, 1)
    M = length(idx)
    (N1 == 0 || M == 0) && return dx
    idx_flat = vec(idx)
    grid = copyto!(similar(idx, Int, N1), collect(1:N1))
    chunk = max(1, fld(1_000_000, N1))
    S = T <: Integer ? float(T) : T
    for start in 1:chunk:M
        stop = min(start + chunk - 1, M)
        idx_c = view(idx_flat, start:stop)
        dy_c = view(dy, start:stop, :)
        mask = S.(grid .== permutedims(idx_c))
        LinearAlgebra.mul!(dx, mask, S.(dy_c), one(S), one(S))
    end
    return dx
end

# Any other combination may repeat an entry: the positions are computed on the host, from the indices of an array of
# the same size
function _gather_by_products!(dx, dy, idx...)
    positions = LinearIndices(axes(dx))[map(_host_index, idx)...]
    return gpu_scatter_add!(dx, _device_index(dx, vec(collect(positions))), dy)
end

_host_index(i) = i
_host_index(i::AbstractArray) = i isa AbstractRange || !is_gpu_array(i) ? i : Array(i)
_mask_positions(mask::AbstractArray{Bool}) = findall(vec(_host_index(mask)))
_device_index(dx, idx::Union{Integer,Colon,AbstractRange}) = idx
function _device_index(dx, idx::AbstractArray)
    is_gpu_array(dx) && !is_gpu_array(idx) ?
    copyto!(similar(dx, Int, length(idx)), idx) : idx
end

@inline function gpu_setindex_fwd!(A, v, ::Val{NeedSave}, idx...) where {NeedSave}
    saved = NeedSave ? copy(view(A, idx...)) : nothing
    setindex!(A, v, idx...)
    return (A, saved)
end

@inline function gpu_setindex_rev!(
        dA, dv, A, saved, ::Val{NeedSave}, idx...) where {NeedSave}
    if NeedSave && saved !== nothing
        copyto!(view(A, idx...), saved)
    end
    ret_dv = if dA === nothing
        dv
    else
        v_dA = view(dA, idx...)
        aliased = dv isa AbstractArray && _root_parent(dv) === _root_parent(dA)
        d_prop = aliased ? copy(v_dA) : v_dA
        if aliased
            fill!(v_dA, zero(eltype(dA)))
        end
        out = if dv === nothing
            nothing
        elseif dv isa AbstractArray
            unbroadcast_add!(dv, d_prop)
        elseif dv isa Base.RefValue
            dv[] += unbroadcast_scalar(d_prop)
            dv
        elseif dv isa Number
            dv + unbroadcast_scalar(d_prop)
        else
            nothing
        end
        if !aliased
            fill!(v_dA, zero(eltype(dA)))
        end
        out
    end
    return ret_dv
end
