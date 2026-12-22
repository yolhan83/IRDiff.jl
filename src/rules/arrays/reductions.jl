#=============================================================================
 GPU-Native Reductions (Zero Scalar Indexing)
=============================================================================#

"""
    gpu_sum_rev!(dx, x, dy; dims=Colon())

GPU-native reverse rule for `sum(x; dims=dims)`. Delegates to `prim_sum_rev!`.
"""
@inline function gpu_sum_rev!(dx, x, dy; dims = Colon())
    prim_sum_rev!(dx, x, dy)
    return dx
end

"""
    gpu_prod_rev!(dx, x, y, dy; dims=Colon())

GPU-native reverse rule for `y = prod(x; dims=dims)` with safe zero handling
and zero scalar indexing.
"""
function gpu_prod_rev!(dx, x::AbstractArray{T}, y, dy; dims = Colon()) where {T}
    dx === nothing && return nothing
    zero_mask = iszero.(x)
    if dims === Colon()
        nzeros = Int(sum(zero_mask))
        if nzeros == 0
            dx .+= dy .* (y ./ x)
        elseif nzeros == 1
            safe_x = ifelse.(zero_mask, one(T), x)
            prod_nz = prod(safe_x)
            dx .+= ifelse.(zero_mask, dy .* prod_nz, zero(eltype(dx)))
        end
        return dx
    else
        nzeros = sum(zero_mask; dims = dims)
        safe_x = ifelse.(zero_mask, one(T), x)
        prod_nz = prod(safe_x; dims = dims)
        deriv_nz = y ./ safe_x
        dx .+= dy .*
               ifelse.(
            nzeros .== 0,
            deriv_nz,
            ifelse.(nzeros .== 1, ifelse.(zero_mask, prod_nz, zero(T)), zero(T))
        )
        return dx
    end
end

"""
    gpu_maximum_rev!(dx, x, m, dy; dims=Colon())

GPU-native reverse rule for `m = maximum(x; dims=dims)`. Ties share `dy` equally.
Delegates to `prim_extrema_rev!`.
"""
@inline function gpu_maximum_rev!(dx, x, m, dy; dims = Colon())
    prim_extrema_rev!(dx, x, m, dy; dims = dims)
    return dx
end

"""
    gpu_minimum_rev!(dx, x, m, dy; dims=Colon())

GPU-native reverse rule for `m = minimum(x; dims=dims)`. Ties share `dy` equally.
Delegates to `prim_extrema_rev!`.
"""
@inline function gpu_minimum_rev!(dx, x, m, dy; dims = Colon())
    prim_extrema_rev!(dx, x, m, dy; dims = dims)
    return dx
end

"""
    gpu_mapreduce_fwd(f, op, x; dims=Colon())

Forward pass for `mapreduce(f, op, x; dims=dims)`.
"""
@inline gpu_mapreduce_fwd(f, op, x; dims = Colon()) = mapreduce(f, op, x; dims = dims)

"""
    gpu_mapreduce_rev!(dx, f, op, x, y, dy; dims=Colon())

GPU-native reverse pass for `y = mapreduce(f, op, x; dims=dims)`.
Supports `op === +`, `op === max`, `op === min`, and `op === *`.
"""
function gpu_mapreduce_rev!(dx, f::F, op, x, y, dy; dims = Colon()) where {F}
    dx === nothing && return nothing
    if op === Base.:+ || op === Base.add_sum
        dx .+= _BwdSeeded{F,1}(f).(dy, x)
        return dx
    elseif op === max || op === Base.max || op === min || op === Base.min
        fx = f.(x)
        mask = (fx .== y)
        counts = max.(sum(mask; dims = dims), 1)
        dfx = ifelse.(mask, dy ./ counts, zero(eltype(fx)))
        dx .+= _BwdSeeded{F,1}(f).(dfx, x)
        return dx
    elseif op === Base.:* || op === Base.mul_prod
        fx = f.(x)
        dfx = fill!(similar(fx), zero(eltype(fx)))
        gpu_prod_rev!(dfx, fx, y, dy; dims = dims)
        dx .+= _BwdSeeded{F,1}(f).(dfx, x)
        return dx
    else
        throw(ArgumentError("Unsupported GPU mapreduce operator: $op"))
    end
end
