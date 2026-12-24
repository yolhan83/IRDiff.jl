# Real symmetric eigendecomposition and thin SVD, for fixed ordering and signs.
# Store the same representation for tangents and cotangents as for the primal.
const _SpectralMatrix = StridedMatrix{<:LinearAlgebra.BlasReal}
_dense_eigen(A::_RealSymmetric) = eigen(A)
_dense_svd(A::_SpectralMatrix) = svd(A)

# The rotation of each eigenvector is determined by the off-diagonal entries
# of V' * dA * V. The adjoint uses the same gaps, with the same orientation.
function _eigen_cotangent(F, dF)
    V, λ = F.vectors, F.values
    W = V' * dF.vectors
    for j in eachindex(λ), i in eachindex(λ)
        W[i, j] = i == j ? dF.values[i] :
                  iszero(W[i, j]) && λ[i] == λ[j] ? zero(eltype(W)) :
                  W[i, j] / (λ[j] - λ[i])
    end
    return V * W * V'
end

function keep(::ReverseConfig, ::typeof(_dense_eigen), F, ::Tuple{_RealSymmetric})
    return F
end
function reverse_rule(::ReverseConfig, ::typeof(_dense_eigen), dF,
        F, ::Tuple{_RealSymmetric}, (∂A,)::Tuple)
    if ∂A !== nothing
        accumulate_natural!(∂A, _eigen_cotangent(F, dF))
    end
    return (nothing,)
end
@inline forward_rule(::typeof(_dense_eigen), xs::Tuple{_RealSymmetric}, dxs::Tuple) = forward_rule(
    eigen, xs, dxs)
@inline forward_rule(b::Val, ::typeof(_dense_eigen), xs::Tuple{_RealSymmetric}, dxs::Tuple) = forward_rule(
    b, eigen, xs, dxs)

# Thin SVD. In the two singular bases, M = U' * dA * V =
# Ωu * Σ + dΣ - Σ * Ωv. Solve each off-diagonal pair for the two rotations.
function _svd_tangent(F, D)
    U, S, V = F.U, F.S, F.Vt'
    M = U' * D * V
    P, Q = zero(M), zero(M)
    for j in eachindex(S), i in eachindex(S)
        i == j && continue
        gap = (S[j] - S[i]) * (S[j] + S[i])
        P[i, j] = (S[j] * M[i, j] + S[i] * M[j, i]) / gap
        Q[i, j] = (S[i] * M[i, j] + S[j] * M[j, i]) / gap
    end
    dU, dV = U * P, V * Q
    if size(U, 1) > length(S)
        dU .+= (D * V - U * M) / Diagonal(S)
    elseif size(V, 1) > length(S)
        dV .+= (D' * U - V * M') / Diagonal(S)
    end
    return typeof(F)(dU, diag(M), permutedims(dV))
end

function _svd_cotangent(F, dF)
    U, S, V = F.U, F.S, F.Vt'
    P, Q = U' * dF.U, V' * dF.Vt'
    M = zero(P)
    for j in eachindex(S), i in eachindex(S)
        if i == j
            M[i, i] = dF.S[i]
        else
            a, b = P[i, j] - P[j, i], Q[i, j] - Q[j, i]
            gap = (S[j] - S[i]) * (S[j] + S[i])
            if !iszero(gap) || !(iszero(a) && iszero(b))
                M[i, j] = (S[j] * a + S[i] * b) / gap
            end
        end
    end
    G = U * M * V'
    if size(U, 1) > length(S)
        G .+= ((dF.U - U * P) * Diagonal(map(_svd_reciprocal, S))) * V'
    elseif size(V, 1) > length(S)
        G .+= U * (Diagonal(map(_svd_reciprocal, S)) * (dF.Vt - Q' * V'))
    end
    return G
end
_svd_reciprocal(s) = iszero(s) ? zero(s) : inv(s)

function keep(::ReverseConfig, ::typeof(_dense_svd), F, ::Tuple{_SpectralMatrix})
    return F
end
function reverse_rule(::ReverseConfig, ::typeof(_dense_svd), dF,
        F, ::Tuple{_SpectralMatrix}, (∂A,)::Tuple)
    if ∂A !== nothing
        ∂A .+= _svd_cotangent(F, dF)
    end
    return (nothing,)
end
@inline function forward_rule(::typeof(_dense_svd), xs::Tuple{_SpectralMatrix}, dxs::Tuple)
    F = _dense_svd(xs[1])
    return (F, _svd_tangent(F, dxs[1]))
end
@inline function forward_rule(
        ::Val{B}, ::typeof(_dense_svd), xs::Tuple{_SpectralMatrix}, dxs::Tuple) where {B}
    F = _dense_svd(xs[1])
    return (F, TangentBatch(ntuple(i -> _svd_tangent(F, _lane(dxs[1], i)), Val(B))))
end

_dense_eigvals(A::_RealSymmetric) = _dense_eigen(A).values
_dense_eigvals(A::_RealSymmetric, irange::UnitRange) = _dense_eigen(A).values[irange]
_dense_svdvals(A::_SpectralMatrix) = _dense_svd(A).S
# Differentiating values alone never needs the reciprocal singular values
# or gaps used for the vectors. A simple largest singular value may coexist
# with repeated or zero smaller values.
@inline forward_rule(::typeof(_dense_svdvals), xs::Tuple{_SpectralMatrix}, dxs::Tuple) = forward_rule(
    svdvals, xs, dxs)
@inline forward_rule(b::Val, ::typeof(_dense_svdvals), xs::Tuple{_SpectralMatrix}, dxs::Tuple) = forward_rule(
    b, svdvals, xs, dxs)
function _spectral_norm(A::_SpectralMatrix)
    isempty(A) && return zero(eltype(A))
    return first(_dense_svdvals(A))
end
# The off-diagonal block of exp([A E; 0 A]) is the Fréchet derivative
# in direction E. Its adjoint is the same map with A transposed.
_matrix_exp(A::_SpectralMatrix) = exp(A)
# Julia 1.13 exp! calls a variadic eachindex whose error path cannot be
# trimmed. Use scaling and squaring with the [13/13] Padé approximant only
# for static plans (Higham, Functions of Matrices, algorithm 10.20).
function _static_matrix_exp(A::_SpectralMatrix)
    T = eltype(A)
    n = LinearAlgebra.checksquare(A)
    n == 0 && return Matrix(A)
    a = opnorm(A, 1)
    isfinite(a) || throw(DomainError(a, "matrix exponential needs a finite norm"))
    s = a > 5.37 ? ceil(Int, log2(a / 5.37)) : 0
    X = A .* ldexp(one(T), -s)
    X2 = X * X
    X4 = X2 * X2
    X6 = X4 * X2
    b = T[64764752532480000, 32382376266240000, 7771770303897600,
        1187353796428800, 129060195264000, 10559470521600, 670442572800,
        33522128640, 1323241920, 40840800, 960960, 16380, 182, 1]
    U = X * (X6 * (b[14] * X6 + b[12] * X4 + b[10] * X2) +
         b[8] * X6 + b[6] * X4 + b[4] * X2 + b[2] * I)
    V = X6 * (b[13] * X6 + b[11] * X4 + b[9] * X2) +
        b[7] * X6 + b[5] * X4 + b[3] * X2 + b[1] * I
    Y = lu(V - U) \ (V + U)
    for _ in 1:s
        Y = Y * Y
    end
    return Y
end
const _MatrixExp = Union{typeof(_matrix_exp),typeof(_static_matrix_exp)}
function _exp_direction(f, A, E)
    n = size(A, 1)
    B = [A E; zero(A) A]
    return f(B)[1:n, (n + 1):(2n)]
end
function keep(::ReverseConfig, ::_MatrixExp, _, (A,)::Tuple{_SpectralMatrix})
    return copy(A)
end
function reverse_rule(
        ::ReverseConfig, f::_MatrixExp, dY, X, ::Tuple{_SpectralMatrix}, (∂A,)::Tuple)
    if ∂A !== nothing
        ∂A .+= _exp_direction(f, permutedims(X), dY)
    end
    return (nothing,)
end
@inline function forward_rule(f::_MatrixExp, xs::Tuple{_SpectralMatrix}, dxs::Tuple)
    return (f(xs[1]), _exp_direction(f, xs[1], dxs[1]))
end
@inline function forward_rule(
        ::Val{B}, f::_MatrixExp, xs::Tuple{_SpectralMatrix}, dxs::Tuple) where {B}
    return (f(xs[1]),
        TangentBatch(ntuple(i -> _exp_direction(f, xs[1], _lane(dxs[1], i)), Val(B))))
end

# For a real positive definite symmetric matrix the derivative of the
# principal square root solves Y*X + X*Y = E. This map is self-adjoint.
function _matrix_sqrt(A::_RealSymmetric)
    Y = sqrt(A)
    eltype(Y) <: Real ||
        throw(DomainError(A, "IRDiff requires a real symmetric square root"))
    T = eltype(A)
    return A isa Symmetric ? Y::Symmetric{T,Matrix{T}} : Y::Hermitian{T,Matrix{T}}
end
function _sqrt_direction(Y, E)
    # In the eigenbasis of Y the Sylvester equation is diagonal. This
    # avoids a general Schur factorization and works for repeated roots.
    F = eigen(Y)
    V, λ = F.vectors, F.values
    X = V' * E * V
    for j in eachindex(λ), i in eachindex(λ)
        X[i, j] /= λ[i] + λ[j]
    end
    return V * X * V'
end
function _sqrt_direction_tangent(X, Y, dY, dE)
    D = dE === nothing ? zero(X) : Matrix(dE)
    if dY !== nothing
        D .-= dY * X + X * dY
    end
    return _sqrt_direction(Y, D)
end
@inline function forward_rule(::typeof(_sqrt_direction), xs::Tuple, dxs::Tuple)
    X = _sqrt_direction(xs...)
    return (X, _sqrt_direction_tangent(X, xs[1], dxs...))
end
@inline function forward_rule(
        ::Val{B}, ::typeof(_sqrt_direction), xs::Tuple, dxs::Tuple) where {B}
    X = _sqrt_direction(xs...)
    return (X,
        TangentBatch(ntuple(
            i -> _sqrt_direction_tangent(X, xs[1], _lane(dxs[1], i), _lane(dxs[2], i)),
            Val(B))))
end
function keep(::ReverseConfig, ::typeof(_matrix_sqrt), Y, ::Tuple{_RealSymmetric})
    return copy(Y)
end
function reverse_rule(::ReverseConfig, ::typeof(_matrix_sqrt), dY,
        Y, ::Tuple{_RealSymmetric}, (∂A,)::Tuple)
    if ∂A !== nothing
        accumulate_natural!(∂A, _sqrt_direction(Y, _natural(dY)))
    end
    return (nothing,)
end
@inline function forward_rule(::typeof(_matrix_sqrt), xs::Tuple{_RealSymmetric}, dxs::Tuple)
    Y = _matrix_sqrt(xs[1])
    return (Y, to_tangent(Y, _sqrt_direction(Y, dxs[1])))
end
@inline function forward_rule(
        ::Val{B}, ::typeof(_matrix_sqrt), xs::Tuple{_RealSymmetric}, dxs::Tuple) where {B}
    Y = _matrix_sqrt(xs[1])
    return (Y,
        TangentBatch(ntuple(
            i -> to_tangent(Y, _sqrt_direction(Y, _lane(dxs[1], i))), Val(B))))
end
