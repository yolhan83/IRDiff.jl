#=============================================================================
 GPU LinearAlgebra Rules (100% GPU-Native, Zero Scalar Indexing)
=============================================================================#

"""
    gpu_matmul_rev!(dA, dB, A, B, dC)

Reverse pass for `C = A * B` covering matrix-matrix, matrix-vector,
adjoint-vector * vector, vector * adjoint-vector, and scalar-array products.
Array-array products delegate to `prim_matmul_rev!`.
"""
@inline function gpu_matmul_rev!(dA, dB, A::AbstractArray, B::AbstractArray, dC)
    prim_matmul_rev!(dA, dB, A, B, dC)
    return (dA, dB)
end

function gpu_matmul_rev!(dA, dB, A::AbstractArray, b::Number, dC::AbstractArray)
    if dA !== nothing
        dA .+= conj(b) .* dC
    end
    db_grad = (dB === nothing) ? nothing : LinearAlgebra.dot(A, dC)
    if dB isa Base.RefValue
        dB[] += db_grad
    end
    return (dA, dB isa Number ? dB + db_grad : (dB isa Base.RefValue ? dB : db_grad))
end

function gpu_matmul_rev!(dA, dB, a::Number, B::AbstractArray, dC::AbstractArray)
    da_grad = (dA === nothing) ? nothing : LinearAlgebra.dot(B, dC)
    if dA isa Base.RefValue
        dA[] += da_grad
    end
    if dB !== nothing
        dB .+= conj(a) .* dC
    end
    return (dA isa Number ? dA + da_grad : (dA isa Base.RefValue ? dA : da_grad), dB)
end

@inline function gpu_mul_fwd!(C, A, B, ::Val{NeedSave}) where {NeedSave}
    saved = NeedSave ? copy(C) : nothing
    LinearAlgebra.mul!(C, A, B)
    return (C, saved)
end

@inline function gpu_mul_rev!(dC, dA, dB, C, saved_C, A, B, v::Val)
    prim_mul!_rev!(dC, dA, dB, C, A, B, saved_C, v)
    return (dA, dB)
end

@inline function gpu_mul5_fwd!(C, A, B, α, β, ::Val{NeedSave}) where {NeedSave}
    saved = NeedSave ? copy(C) : nothing
    LinearAlgebra.mul!(C, A, B, α, β)
    return (C, saved)
end

@inline _accum_scalar_arg(::Nothing, g) = nothing
@inline _accum_scalar_arg(d::Base.RefValue, g) = (d[] += g; d)
@inline _accum_scalar_arg(d, g) = d + g

@inline function gpu_mul5_rev!(
        dC, dA, dB, dα, dβ, C, saved_C, A, B, α, β, v::Val)
    gα, gβ = prim_mul!_rev!(dC, dA, dB, C, A, B, α, β, saved_C, v)
    return (dA, dB, _accum_scalar_arg(dα, gα), _accum_scalar_arg(dβ, gβ))
end

@inline function gpu_dot_rev!(dx, dy, x, y, dz)
    prim_dot_rev!(dx, dy, x, y, dz)
    return (dx, dy)
end

function gpu_norm_rev!(dx, x, y, dy; p::Real = 2)
    dx === nothing && return nothing
    if p == 2
        iszero(y) && return dx
        dx .+= (dy / y) .* x
        return dx
    elseif p == 1
        dx .+= dy .* sign.(x)
        return dx
    elseif p == Inf || p == -Inf
        mask = (abs.(x) .== y)
        counts = max(sum(mask), 1)
        dx .+= (dy / counts) .* mask .* sign.(x)
        return dx
    else
        iszero(y) && return dx
        ax = abs.(x)
        if p < 1
            safe_ax = ifelse.(iszero.(x), one(eltype(ax)), ax)
            dx .+= ifelse.(
                iszero.(x),
                zero(eltype(dx)),
                (dy * (y^(1 - p))) .* (safe_ax .^ (p - 1)) .* sign.(x)
            )
        else
            dx .+= (dy * (y^(1 - p))) .* (ax .^ (p - 1)) .* sign.(x)
        end
        return dx
    end
end

function gpu_tr_rev!(dA::AbstractMatrix{T}, A, dy) where {T}
    dA === nothing && return nothing
    if !(dA isa AbstractGPUArray)
        n = min(size(dA, 1), size(dA, 2))
        @inbounds for i in 1:n
            dA[i, i] += dy
        end
        return dA
    end
    m, n = size(dA)
    rows = copyto!(similar(dA, Int, m), collect(1:m))
    cols = copyto!(similar(dA, Int, n), collect(1:n))
    dA .+= ifelse.(rows .== permutedims(cols), dy, zero(T))
    return dA
end
@inline gpu_tr_rev!(::Nothing, A, dy) = nothing

function _gpu_identity_like(A::AbstractMatrix{T}) where {T}
    n = size(A, 1)
    rows = copyto!(similar(A, Int, n), collect(1:n))
    cols = copyto!(similar(A, Int, n), collect(1:n))
    return ifelse.(rows .== permutedims(cols), one(T), zero(T))
end

@inline _gpu_inv(A::AbstractMatrix) = is_gpu_array(A) ? (A \ _gpu_identity_like(A)) : inv(A)

# With `X = A⁺ B`, the cotangent of `B` is `Y = A⁺ᴴ dX` and that of `A` is `-Y Xᴴ`. When `A` is not square, `A` also
# acts through the residual `B - A X` (more rows than columns) or through the part of `dX` outside of the image of
# `Aᴴ` (more columns), as in `_solve_matrix_rev!` on the CPU. `\` applies `A⁺` and `A⁺ᴴ`.
function gpu_ldiv_rev!(dA, dB, A, B, X, dX)
    (dA === nothing && dB === nothing) && return (dA, dB)
    Y = adjoint(A) \ dX
    m, n = size(A, 1), size(A, 2)
    if m > n
        _check_full_rank(adjoint(A), Y, dX)
        dA === nothing ||
            _add_outer!(dA, B .- A * X, A \ Y)
    elseif m < n
        _check_full_rank(A, X, B)
        dA === nothing ||
            _add_outer!(dA, adjoint(A) \ X, dX .- adjoint(A) * Y)
    end
    if dB !== nothing
        dB .+= Y
    end
    if dA !== nothing
        if X isa AbstractVector
            LinearAlgebra.mul!(
                dA, reshape(Y, :, 1), adjoint(X), -one(eltype(dA)), one(eltype(dA)))
        else
            LinearAlgebra.mul!(dA, Y, adjoint(X), -one(eltype(dA)), one(eltype(dA)))
        end
    end
    return (dA, dB)
end

# dA += U Vᴴ
_as_columns(U::AbstractVector) = reshape(U, :, 1)
_as_columns(U::AbstractMatrix) = U
function _add_outer!(dA, U, V)
    T = eltype(dA)
    LinearAlgebra.mul!(dA, _as_columns(U), adjoint(_as_columns(V)), one(T), one(T))
    return nothing
end
# A wide matrix has full rank only if `W Z = C` has a solution for any `C`. The derivative of `A \ B` does not exist
# otherwise, and the CPU rule throws the same error.
function _check_full_rank(W, Z, C)
    r = LinearAlgebra.norm(W * Z .- C)
    scale = LinearAlgebra.norm(W) * LinearAlgebra.norm(Z) + LinearAlgebra.norm(C)
    r <= sqrt(eps(typeof(r))) * scale || _throw_rank_deficient()
    return nothing
end

@inline function gpu_det_rev!(dA, A, y, dy)
    prim_det_rev!(dA, A, y, dy)
    return dA
end

function gpu_logdet_rev!(dA, A, dy)
    dA === nothing && return nothing
    invA = _gpu_inv(A)
    dA .+= dy .* adjoint(invA)
    return dA
end
@inline gpu_logdet_rev!(dA, A, y, dy) = gpu_logdet_rev!(dA, A, dy)
