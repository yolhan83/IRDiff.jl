#=============================================================================
 Structural Zero-Copy GPU Operations
=============================================================================#

@inline function gpu_permutedims_rev!(dx, dy, perm)
    dx === nothing && return nothing
    dx .+= permutedims(dy, invperm(perm))
    return dx
end

@inline function gpu_permutedims_rev!(dx, dy)
    dx === nothing && return nothing
    dx .+= permutedims(dy)
    return dx
end

@inline gpu_copy_rev!(dx, dy) = (dx === nothing || dy === nothing ? nothing :
                                 accumulate_tangent!(dx, dy))

@inline function gpu_copyto_fwd!(dst, src, ::Val{NeedSave}) where {NeedSave}
    saved = NeedSave ? copy(dst) : nothing
    copyto!(dst, src)
    return (dst, saved)
end

@inline function gpu_copyto_rev!(ddst, dsrc, dst, saved, v::Val, n::Int = length(dst))
    prim_copyto!_rev!(ddst, dsrc, dst, saved, v, n)
    return dsrc
end

@inline _cat_dim_size(A::AbstractArray, d::Int) = size(A, d)
@inline _cat_dim_size(A::Number, d::Int) = 1

function _cat_rev_loop!(
        ::Val{K}, ::Val{N}, offset::Int, dAs::Tuple, dy, As::Tuple, dims::Int) where {K,N}
    K > N && return nothing
    len_k = _cat_dim_size(As[K], dims)
    dA_k = dAs[K]
    if dA_k !== nothing
        sl = selectdim(dy, dims, offset:(offset + len_k - 1))
        if dA_k isa AbstractArray
            unbroadcast_add!(dA_k, sl)
        end
    end
    return _cat_rev_loop!(Val(K + 1), Val(N), offset + len_k, dAs, dy, As, dims)
end

# Cotangents of the numbers among the concatenated values, which have no shadow: those of the arrays are `nothing`
@inline _cat_number_cotangents(::Tuple{}, dy, ::Int, ::Int) = ()
@inline function _cat_number_cotangents(As::Tuple, dy, offset::Int, dims::Int)
    n = _cat_dim_size(As[1], dims)
    return (_cat_number_cotangent(As[1], dy, offset, dims),
        _cat_number_cotangents(Base.tail(As), dy, offset + n, dims)...)
end
@inline _cat_number_cotangent(A, dy, ::Int, ::Int) = nothing
@inline function _cat_number_cotangent(A::T, dy, offset::Int, dims::Int) where {T<:Number}
    is_inactive_type(T) && return nothing
    # A reduction, since the entry cannot be read from the device alone
    d = sum(selectdim(dy, dims, offset:offset))
    return convert(T, T <: Real ? real(d) : d)
end

@inline function _cat_slice_ranges(offsets::Tuple, A, ::Val{ND}, dims::Tuple) where {ND}
    return ntuple(Val(ND)) do d
        pos = findfirst(==(d), dims)
        if pos === nothing
            return Colon()
        else
            off = offsets[pos]
            len = _cat_dim_size(A, d)
            return off:(off + len - 1)
        end
    end
end

function gpu_cat_rev!(dAs::NTuple{N,Any}, dy, As::NTuple{N,Any}; dims) where {N}
    if dims isa Integer
        _cat_rev_loop!(Val(1), Val(N), 1, dAs, dy, As, Int(dims))
        return dAs
    elseif dims isa Tuple
        # General multi-dim cat along tuple `dims`
        offsets = ntuple(_ -> 1, length(dims))
        nd = ndims(dy)
        for k in 1:N
            A_k = As[k]
            dA_k = dAs[k]
            ranges = _cat_slice_ranges(offsets, A_k, Val(nd), dims)
            if dA_k !== nothing && dA_k isa AbstractArray
                unbroadcast_add!(dA_k, view(dy, ranges...))
            end
            offsets = offsets .+ map(d -> _cat_dim_size(A_k, d), dims)
        end
        return dAs
    else
        throw(ArgumentError("Unsupported cat dims type: $(typeof(dims))"))
    end
end

@inline gpu_vcat_rev!(dAs::Tuple, dy, As::Tuple) = gpu_cat_rev!(dAs, dy, As; dims = 1)
@inline gpu_hcat_rev!(dAs::Tuple, dy, As::Tuple) = gpu_cat_rev!(dAs, dy, As; dims = 2)
