#=============================================================================
 Linear algebra
=============================================================================#

@inline _linop(f, ::Nothing, ::Nothing) = nothing
@inline _linop(f, ::Nothing, b) = nothing
@inline _linop(f, a, ::Nothing) = nothing
@inline _linop(f, a, b) = f(a, b)

const _Arr = AbstractArray{<:Number}

# Unlike scalar tangent addition, array arithmetic allocates an independent result.
# A later write through the result must never reach the surviving operand's tangent.
@inline _array_sum_tangent(y, a, b) = to_tangent(y, _tadd(a, b))
@inline _array_sum_tangent(y, a::AbstractArray, ::Nothing) = to_tangent(y, copy(a))
@inline _array_sum_tangent(y, ::Nothing, b::AbstractArray) = to_tangent(y, copy(b))
@inline _array_difference_tangent(y, a, b) = to_tangent(y, _tsub(a, b))
@inline _array_difference_tangent(y, a::AbstractArray, ::Nothing) = to_tangent(y, copy(a))

@inline function forward_rule(::typeof(+), xs::Tuple{_Arr,_Arr}, dxs::Tuple)
    y = xs[1] + xs[2]
    return (y, _array_sum_tangent(y, dxs[1], dxs[2]))
end
@inline function forward_rule(::typeof(-), xs::Tuple{_Arr,_Arr}, dxs::Tuple)
    y = xs[1] - xs[2]
    return (y, _array_difference_tangent(y, dxs[1], dxs[2]))
end

@inline function forward_rule(
        ::typeof(*), xs::Tuple{Union{_Arr,Number},Union{_Arr,Number}}, dxs::Tuple)
    A, B = xs
    dA, dB = dxs
    y = A * B
    return (y, _mul_tangent(y, A, B, dA, dB))
end
@inline _mul_tangent(y, A, B, ::Nothing, ::Nothing) = nothing
@inline _mul_tangent(y, A, B, ::Nothing, dB) = to_tangent(y, A * dB)
@inline _mul_tangent(y, A, B, dA, ::Nothing) = to_tangent(y, dA * B)
@inline _mul_tangent(y, A, B, dA, dB) = to_tangent(y, dA * B + A * dB)
@inline function _mul_tangent(y::StridedVecOrMat, A::AbstractMatrix, B::AbstractVecOrMat,
        dA::AbstractMatrix, dB::AbstractVecOrMat)
    dy = dA * B
    _is_gram(dy, A, B, dA, dB) && return _add_adjoint!(dy)
    return mul!(dy, A, dB, true, true)
end

@inline function forward_rule(::typeof(/), xs::Tuple{_Arr,Number}, dxs::Tuple)
    y = xs[1] / xs[2]
    return (y, to_tangent(y, _tdiv(_tadd(dxs[1], _tneg(_tscale(y, dxs[2]))), xs[2])))
end

@inline function forward_rule(
        ::typeof(LinearAlgebra.mul!), xs::Tuple{_Arr,Any,Any}, dxs::Tuple)
    C, A, B = xs
    dC, dA, dB = dxs
    if dC === nothing
        _check_const_write(dA, dB)
    elseif dA === nothing && dB === nothing
        fill!(dC, zero(eltype(dC)))
    elseif dA === nothing
        mul!(dC, A, dB)
    else
        mul!(dC, dA, B)
        if _is_gram(dC, A, B, dA, dB)
            _add_adjoint!(dC)
        elseif dB !== nothing
            mul!(dC, A, dB, true, true)
        end
    end
    mul!(C, A, B)
    return (C, dC)
end
@inline function forward_rule(
        ::typeof(LinearAlgebra.mul!), xs::Tuple{_Arr,Any,Any,Number,Number}, dxs::Tuple)
    C, A, B, α, β = xs
    dC, dA, dB, dα, dβ = dxs
    if dC === nothing
        _check_const_write(dxs...)
    else
        # dC = β dC + dβ C + α (dA B + A dB) + dα A B, with a strong zero for β == false
        iszero(β) ? fill!(dC, zero(eltype(dC))) : rmul!(dC, β)
        dβ === nothing || (dC .+= dβ .* C)
        dA === nothing || mul!(dC, dA, B, α, true)
        dB === nothing || mul!(dC, A, dB, α, true)
        dα === nothing || mul!(dC, A, B, dα, true)
    end
    mul!(C, A, B, α, β)
    return (C, dC)
end

@inline function forward_rule(::typeof(LinearAlgebra.axpy!),
        xs::Tuple{Number,AbstractArray,AbstractArray}, dxs::Tuple)
    α, X, Y = xs
    dα, dX, dY = dxs
    if dY === nothing
        (dα === nothing && dX === nothing) || _throw_const_write()
        LinearAlgebra.axpy!(α, X, Y)
        return (Y, nothing)
    end
    if dα !== nothing && Base.mightalias(X, Y)
        if Y isa AbstractGPUArray
            X0 = copy(X)
            dX === nothing ||
                LinearAlgebra.axpy!(α, Base.mightalias(dX, dY) ? copy(dX) : dX, dY)
            LinearAlgebra.axpy!(dα, X0, dY)
            LinearAlgebra.axpy!(α, X, Y)
        else
            _axpy_aliased!(α, dα, X, dX, Y, dY)
        end
    else
        dX === nothing || LinearAlgebra.axpy!(α, dX, dY)
        dα === nothing || LinearAlgebra.axpy!(dα, X, dY)
        LinearAlgebra.axpy!(α, X, Y)
    end
    return (Y, dY)
end
@inline function forward_rule(::typeof(LinearAlgebra.axpy!),
        xs::Tuple{Number,AbstractArray,AbstractArray{<:Integer},AbstractArray,
            AbstractArray{<:Integer}}, dxs::Tuple)
    α, X, rx, Y, ry = xs
    dα, dX, _, dY, _ = dxs
    forward_rule(LinearAlgebra.axpy!, (α, view(X, rx), view(Y, ry)),
        (dα, dX === nothing ? nothing : view(dX, rx),
            dY === nothing ? nothing : view(dY, ry)))
    return (Y, dY)
end
function _axpy_aliased!(α, dα, X, dX, Y, dY)
    length(X) == length(Y) ||
        throw(DimensionMismatch("X has length $(length(X)), Y has length $(length(Y))"))
    @inbounds for (ix, iy) in zip(eachindex(X), eachindex(Y))
        xi = X[ix]
        dxi = dX === nothing ? nothing : dX[ix]
        dY[iy] = _tadd(dY[iy], _tadd(_tscale(α, dxi), dα * xi))
        Y[iy] = muladd(α, xi, Y[iy])
    end
    return nothing
end

@inline function forward_rule(::typeof(LinearAlgebra.axpby!),
        xs::Tuple{Number,AbstractArray,Number,AbstractArray}, dxs::Tuple)
    α, X, β, Y = xs
    dα, dX, dβ, dY = dxs
    if dY === nothing
        (dα === nothing && dX === nothing && dβ === nothing) || _throw_const_write()
        LinearAlgebra.axpby!(α, X, β, Y)
        return (Y, nothing)
    end
    if Base.mightalias(X, Y)
        if Y isa AbstractGPUArray
            X0 = dα === nothing ? nothing : copy(X)
            Y0 = dβ === nothing ? nothing : copy(Y)
            dX0 = dX === nothing ? nothing : copy(dX)
            if dX0 !== nothing
                LinearAlgebra.axpby!(α, dX0, β, dY)
            else
                iszero(β) ? fill!(dY, zero(eltype(dY))) : rmul!(dY, β)
            end
            dα === nothing || LinearAlgebra.axpy!(dα, X0, dY)
            dβ === nothing || LinearAlgebra.axpy!(dβ, Y0, dY)
            LinearAlgebra.axpby!(α, X, β, Y)
        else
            _axpby_aliased!(α, dα, X, dX, β, dβ, Y, dY)
        end
    else
        if dX !== nothing
            LinearAlgebra.axpby!(α, dX, β, dY)
        else
            iszero(β) ? fill!(dY, zero(eltype(dY))) : rmul!(dY, β)
        end
        dα === nothing || LinearAlgebra.axpy!(dα, X, dY)
        dβ === nothing || LinearAlgebra.axpy!(dβ, Y, dY)
        LinearAlgebra.axpby!(α, X, β, Y)
    end
    return (Y, dY)
end
function _axpby_aliased!(α, dα, X, dX, β, dβ, Y, dY)
    length(X) == length(Y) ||
        throw(DimensionMismatch("X has length $(length(X)), Y has length $(length(Y))"))
    @inbounds for (ix, iy) in zip(eachindex(X), eachindex(Y))
        xi = X[ix]
        yi = Y[iy]
        dyi = dY[iy]
        dxi = dX === nothing ? nothing : dX[ix]
        d = iszero(β) ? zero(dyi) : β * dyi
        dβ === nothing || (d += dβ * yi)
        dxi === nothing || (d += α * dxi)
        dα === nothing || (d += dα * xi)
        dY[iy] = d
        Y[iy] = iszero(β) ? α * xi : muladd(α, xi, β * yi)
    end
    return nothing
end

@inline forward_rule(::typeof(LinearAlgebra.dot), xs::Tuple{Union{_Arr,Number},Union{_Arr,Number}}, dxs::Tuple) = (
    dot(xs[1], xs[2]), _tadd(_linop(dot, dxs[1], xs[2]), _linop(dot, xs[1], dxs[2])))
@inline forward_rule(::typeof(LinearAlgebra.tr), xs::Tuple{AbstractMatrix}, dxs::Tuple) = (
    tr(xs[1]), tr(dxs[1]))

@inline function forward_rule(
        ::typeof(LinearAlgebra.norm), xs::Tuple{_NumArray}, dxs::Tuple)
    y = norm(xs[1])
    return (y, iszero(y) ? zero(y) : real(dot(xs[1], dxs[1])) / y)
end
@inline function forward_rule(
        ::typeof(LinearAlgebra.norm), xs::Tuple{_NumArray,Real}, dxs::Tuple)
    x, p = xs
    dxs[2] === nothing || _throw_unsupported_forward("`norm(x, p)` with respect to `p`")
    dx = dxs[1]
    p == 2 && return forward_rule(norm, (x,), (dx,))
    y = norm(x, p)
    if isinf(p)
        return (y,
            _reduced_tangent(
                p > 0 ? max : min, abs.(x), _abs_tangent(x, dx), y, (;), nothing))
    end
    # d‖x‖ₚ = ‖x‖ₚ^(1-p) Σ |xᵢ|^(p-2) Re(conj(xᵢ) dxᵢ)
    s = sum(Base.Broadcast.instantiate(Base.Broadcast.broadcasted(_NormTerm(p), x, dx)))
    return (y, iszero(y) ? zero(y) : convert(typeof(y), y^(1 - p) * s))
end
@inline _abs_tangent(x, dx) = real.(conj.(sign.(x)) .* dx)
struct _NormTerm{P}
    p::P
end
@inline function (t::_NormTerm)(x, dx)
    a = abs(x)
    s = real(conj(x) * dx)
    return iszero(a) ? zero(a^(t.p - 2) * s) : a^(t.p - 2) * s
end

@inline forward_rule(::typeof(\), xs::Tuple{AbstractMatrix,AbstractVecOrMat}, dxs::Tuple) = _solve_jvp(
    xs..., dxs...)
# For the matrices that have no rule in `solve_rules.jl`
@inline function _solve_jvp(A, B, dA, dB)
    size(A, 1) == size(A, 2) || _throw_unsupported_forward("a least-squares solve `A \\ b`")
    X = A \ B
    rhs = _tadd(dB, _tneg(_linop(*, dA, X)))
    return (X, to_tangent(X, A \ rhs))
end
@inline function forward_rule(::typeof(inv), xs::Tuple{AbstractMatrix}, dxs::Tuple)
    Y = inv(xs[1])
    return (Y, to_tangent(Y, -(Y * dxs[1] * Y)))
end
@inline function forward_rule(
        ::typeof(LinearAlgebra.det), xs::Tuple{AbstractMatrix}, dxs::Tuple)
    A = xs[1]
    dA = dxs[1]
    y = det(A)
    dy = iszero(y) ? _det_singular_jvp(A, dA) : y * tr(A \ dA)
    return (y, convert(typeof(y), dy))
end
function _det_singular_jvp(A::AbstractMatrix, dA::AbstractMatrix)
    n = size(A, 1)
    T = promote_type(float(eltype(A)), float(eltype(dA)))
    n == 0 && return zero(T)
    n == 1 && return convert(T, sum(dA))
    if T <: LinearAlgebra.BlasFloat
        Am = A isa Matrix{T} ? A : Matrix{T}(A)
        dAm = dA isa Matrix{T} ? dA : Matrix{T}(dA)
        F = svd(Am)
        U, S, V = F.U, F.S, F.V
        p = similar(S)
        acc = one(eltype(S))
        @inbounds for k in 1:n
            p[k] = acc
            acc *= S[k]
        end
        acc = one(eltype(S))
        @inbounds for k in n:-1:1
            p[k] *= acc
            acc *= S[k]
        end
        return det(U * F.Vt) * dot(U, dAm * (V * Diagonal(p)))
    end
    Am = Matrix{T}(A)
    s = zero(T)
    tmp = Vector{T}(undef, n)
    for j in 1:n
        copyto!(tmp, view(Am, :, j))
        copyto!(view(Am, :, j), view(dA, :, j))
        s += det(Am)
        copyto!(view(Am, :, j), tmp)
    end
    return s
end
@inline function forward_rule(
        ::typeof(LinearAlgebra.logdet), xs::Tuple{AbstractMatrix}, dxs::Tuple)
    y = logdet(xs[1])
    return (y, convert(typeof(y), tr(xs[1] \ dxs[1])))
end
function _det_grad_tangent(invA_adj, G, dA, dyv)
    t1 = dyv === nothing ? nothing : conj(dyv) .* invA_adj
    t2 = dA === nothing ? nothing : -(G * adjoint(dA) * invA_adj)
    return _tadd(t1, t2)
end
function forward_rule(
        ::typeof(_det_grad_matrix), xs::Tuple{AbstractMatrix,Number}, dxs::Tuple)
    A, yv = xs
    dA, dyv = dxs
    if is_gpu_array(A) || iszero(yv)
        _throw_unsupported_forward("second derivative of `det` on GPU or at a singular matrix")
    end
    F = LinearAlgebra.lu(A isa Matrix ? A : Matrix(A); check = false)
    LinearAlgebra.issuccess(F) ||
        _throw_unsupported_forward("second derivative of `det` at a singular matrix")
    invA_adj = adjoint(inv(F))
    G = conj(yv) .* invA_adj
    dG = _det_grad_tangent(invA_adj, G, dA, dyv)
    return (G, dG === nothing ? zero_tangent(G) : to_tangent(G, dG))
end

# Factorizations. The tangent of a factorization holds the tangents of its factors.

const _LU = LinearAlgebra.LU{<:Number,<:StridedMatrix}
const _Cholesky = LinearAlgebra.Cholesky{<:Number,<:StridedMatrix}

# P A = L U  =>  L⁻¹ (P dA) U⁻¹ = L⁻¹ dL + dU U⁻¹, whose terms are strictly lower and upper triangular
function _lu_tangent(F::_LU, dA)
    dA === nothing && return zero_tangent(F)
    m, n = size(F)
    if m != n
        k = min(m, n)
        D = dA[F.p, :]
        C = F.factors[1:k, 1:k]
        L, U = UnitLowerTriangular(C), UpperTriangular(C)
        X = (L \ D[1:k, 1:k]) / U
        dL, dU = L * tril(X, -1), triu(X) * U
        if m > n
            rows = (k + 1):m
            D[rows, :] = (D[rows, :] - F.factors[rows, :] * dU) / U
        else
            cols = (k + 1):n
            D[:, cols] = L \ (D[:, cols] - dL * F.factors[:, cols])
        end
        D[1:k, 1:k] = dL + dU
        return typeof(F)(D, copy(F.ipiv), F.info)
    end
    L, U = UnitLowerTriangular(F.factors), UpperTriangular(F.factors)
    X = rdiv!(ldiv!(L, convert(typeof(F.factors), dA[F.p, :])), U)
    dfactors = L * tril(X, -1) + triu(X) * U
    return typeof(F)(dfactors, copy(F.ipiv), F.info)
end
@inline function forward_rule(
        ::typeof(LinearAlgebra.lu), xs::Tuple{StridedMatrix,Vararg}, dxs::Tuple)
    F = lu(xs...)
    return (F, _lu_tangent(F, dxs[1]))
end
@inline function forward_rule(::typeof(Core.kwcall),
        xs::Tuple{NamedTuple,typeof(LinearAlgebra.lu),StridedMatrix,Vararg}, dxs::Tuple)
    F = Core.kwcall(xs...)
    return (F, _lu_tangent(F, dxs[3]))
end

# `lu!` writes the factors in `A`, and `inv!` the inverse in the factors: the tangents are written in the same places
@inline _overwrite!(dA::AbstractArray, d::AbstractArray) = copyto!(dA, d)
function _lu_overwritten!(F::_LU, dA)
    d = _lu_tangent(F, dA)
    dA === nothing && return d
    return typeof(F)(_overwrite!(dA, d.factors), d.ipiv, d.info)
end
@inline function forward_rule(
        ::typeof(LinearAlgebra.lu!), xs::Tuple{StridedMatrix,Vararg}, dxs::Tuple)
    F = lu!(xs...)
    return (F, _lu_overwritten!(F, dxs[1]))
end
@inline function forward_rule(::typeof(Core.kwcall),
        xs::Tuple{NamedTuple,typeof(LinearAlgebra.lu!),StridedMatrix,Vararg}, dxs::Tuple)
    F = Core.kwcall(xs...)
    return (F, _lu_overwritten!(F, dxs[3]))
end
# P A = L U  =>  P dA = dL U + L dU, and d(A⁻¹) = -A⁻¹ dA A⁻¹
_lu_product_tangent(::_LU, ::Nothing) = nothing
_lu_product_tangent(F::_LU, dF) = tril(dF.factors, -1) * F.U + F.L * triu(dF.factors)
_inv_overwritten!(Y, p, ::Nothing, dF) = zero_tangent(Y)
_inv_overwritten!(Y, p, PdA, dF) = _overwrite!(dF.factors, -(Y * PdA[invperm(p), :] * Y))
@inline function forward_rule(::typeof(LinearAlgebra.inv!), xs::Tuple{_LU}, dxs::Tuple)
    F, dF = xs[1], dxs[1]
    PdA = _lu_product_tangent(F, dF)
    p = F.p
    Y = LinearAlgebra.inv!(F)
    return (Y, _inv_overwritten!(Y, p, PdA, dF))
end

# A = L L'  =>  L⁻¹ dA L⁻' = M + M' with M = L⁻¹ dL lower triangular
function _cholesky_tangent(F::_Cholesky, dA)
    dA === nothing && return zero_tangent(F)
    L = F.L
    X = rdiv!(ldiv!(L, Matrix{eltype(F)}(dA)), L')
    M = tril!(X)
    for i in axes(M, 1)
        M[i, i] = real(M[i, i]) / 2
    end
    dL = L * M
    return typeof(F)(
        F.uplo == 'L' ? dL : convert(typeof(F.factors), copy(dL')), F.uplo, F.info)
end
const _CholeskyArg = Union{StridedMatrix{<:Number},
    Symmetric{<:Real,<:StridedMatrix},Hermitian{<:Number,<:StridedMatrix}}
@inline function forward_rule(
        ::typeof(LinearAlgebra.cholesky), xs::Tuple{_CholeskyArg,Vararg}, dxs::Tuple)
    F = cholesky(xs...)
    return (F, _cholesky_tangent(F, dxs[1]))
end
@inline function forward_rule(::typeof(Core.kwcall),
        xs::Tuple{NamedTuple,typeof(LinearAlgebra.cholesky),_CholeskyArg,Vararg}, dxs::Tuple)
    F = Core.kwcall(xs...)
    return (F, _cholesky_tangent(F, dxs[3]))
end

# A = V Λ V': dΛ is the diagonal of V' dA V, and the rest of it gives the rotation of the vectors
const _RealSymmetric = Union{Symmetric{<:LinearAlgebra.BlasReal,<:StridedMatrix},
    Hermitian{<:LinearAlgebra.BlasReal,<:StridedMatrix}}
@inline function forward_rule(
        ::typeof(LinearAlgebra.eigvals), xs::Tuple{_RealSymmetric}, dxs::Tuple)
    F = eigen(xs[1])
    return (F.values, diag(F.vectors' * dxs[1] * F.vectors))
end
@inline function forward_rule(
        ::typeof(LinearAlgebra.eigen), xs::Tuple{_RealSymmetric}, dxs::Tuple)
    F = eigen(xs[1])
    λ, V = F.values, F.vectors
    W = V' * dxs[1] * V
    dλ = diag(W)
    for j in axes(W, 2), i in axes(W, 1)
        W[i, j] = i == j ? zero(eltype(W)) : W[i, j] / (λ[j] - λ[i])
    end
    return (F, typeof(F)(dλ, V * W))
end
@inline function forward_rule(
        ::typeof(LinearAlgebra.svdvals), xs::Tuple{StridedMatrix{<:LinearAlgebra.BlasReal}}, dxs::Tuple)
    F = svd(xs[1])
    return (F.S, diag(F.U' * dxs[1] * F.V))
end

# dA * X, from the tangents of the factors of A
function _factor_tangent_mul(F::_LU, dF::_LU, X)
    L, U = UnitLowerTriangular(F.factors), UpperTriangular(F.factors)
    Y = tril(dF.factors, -1) * (U * X) + L * (triu(dF.factors) * X)
    return Y isa AbstractVector ? Y[invperm(F.p)] : Y[invperm(F.p), :]
end
function _factor_tangent_mul(F::_Cholesky, dF::_Cholesky, X)
    L, dL = F.L, dF.L
    return dL * (L' * X) + L * (dL' * X)
end
@inline _factor_rhs_tangent(F, ::Nothing, dB, X) = dB
@inline _factor_rhs_tangent(F, dF, dB, X) = _tadd(dB, _tneg(_factor_tangent_mul(F, dF, X)))

@inline function forward_rule(
        ::typeof(\), xs::Tuple{Union{_LU,_Cholesky},AbstractVecOrMat}, dxs::Tuple)
    F, B = xs
    X = F \ B
    return (X, to_tangent(X, F \ _factor_rhs_tangent(F, dxs[1], dxs[2], X)))
end
@inline function forward_rule(
        ::typeof(LinearAlgebra.ldiv!), xs::Tuple{Union{_LU,_Cholesky},AbstractVecOrMat}, dxs::Tuple)
    F, B = xs
    dF, dB = dxs
    dB === nothing && _throw_const_write()
    ldiv!(F, B)
    dF === nothing || (dB .-= _factor_tangent_mul(F, dF, B))
    ldiv!(F, dB)
    return (B, dB)
end
