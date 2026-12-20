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

function _ER.augmented_primal(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dense_eigen)},
        ::Type, A::EnzymeCore.Annotation{<:_RealSymmetric})
    F = _dense_eigen(A.val)
    dF = typeof(F)(zero(F.values), zero(F.vectors))
    return _ER.AugmentedReturn(F, dF, (F, dF))
end
function _ER.reverse(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dense_eigen)},
        ::Type, (F, dF), A::EnzymeCore.Annotation{<:_RealSymmetric})
    if A isa EnzymeCore.Duplicated
        accumulate_natural!(A.dval, _eigen_cotangent(F, dF))
    end
    fill!(dF.values, zero(eltype(dF.values)))
    fill!(dF.vectors, zero(eltype(dF.vectors)))
    return (nothing,)
end
@inline jvp(::typeof(_dense_eigen), xs::Tuple{_RealSymmetric}, dxs::Tuple) = jvp(
    eigen, xs, dxs)
@inline jvp_batch(b::Val, ::typeof(_dense_eigen), xs::Tuple{_RealSymmetric}, dxs::Tuple) = jvp_batch(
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

function _ER.augmented_primal(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dense_svd)},
        ::Type, A::EnzymeCore.Annotation{<:_SpectralMatrix})
    F = _dense_svd(A.val)
    dF = typeof(F)(zero(F.U), zero(F.S), zero(F.Vt))
    return _ER.AugmentedReturn(F, dF, (F, dF))
end
function _ER.reverse(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dense_svd)},
        ::Type, (F, dF), A::EnzymeCore.Annotation{<:_SpectralMatrix})
    if A isa EnzymeCore.Duplicated
        A.dval .+= _svd_cotangent(F, dF)
    end
    fill!(dF.U, zero(eltype(dF.U)))
    fill!(dF.S, zero(eltype(dF.S)))
    fill!(dF.Vt, zero(eltype(dF.Vt)))
    return (nothing,)
end
@inline function jvp(::typeof(_dense_svd), xs::Tuple{_SpectralMatrix}, dxs::Tuple)
    F = _dense_svd(xs[1])
    return (F, _svd_tangent(F, dxs[1]))
end
@inline function jvp_batch(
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
@inline jvp(::typeof(_dense_svdvals), xs::Tuple{_SpectralMatrix}, dxs::Tuple) = jvp(
    svdvals, xs, dxs)
@inline jvp_batch(b::Val, ::typeof(_dense_svdvals), xs::Tuple{_SpectralMatrix}, dxs::Tuple) = jvp_batch(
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
function _ER.augmented_primal(::_ER.RevConfig, f::EnzymeCore.Const{<:_MatrixExp},
        ::Type, A::EnzymeCore.Annotation{<:_SpectralMatrix})
    Y = f.val(A.val)
    dY = zero(Y)
    return _ER.AugmentedReturn(Y, dY, (copy(A.val), dY))
end
function _ER.reverse(::_ER.RevConfig, f::EnzymeCore.Const{<:_MatrixExp},
        ::Type, (X, dY), A::EnzymeCore.Annotation{<:_SpectralMatrix})
    if A isa EnzymeCore.Duplicated
        A.dval .+= _exp_direction(f.val, permutedims(X), dY)
    end
    fill!(dY, zero(eltype(dY)))
    return (nothing,)
end
@inline function jvp(f::_MatrixExp, xs::Tuple{_SpectralMatrix}, dxs::Tuple)
    return (f(xs[1]), _exp_direction(f, xs[1], dxs[1]))
end
@inline function jvp_batch(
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
@inline function jvp(::typeof(_sqrt_direction), xs::Tuple, dxs::Tuple)
    X = _sqrt_direction(xs...)
    return (X, _sqrt_direction_tangent(X, xs[1], dxs...))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(_sqrt_direction), xs::Tuple, dxs::Tuple) where {B}
    X = _sqrt_direction(xs...)
    return (X,
        TangentBatch(ntuple(
            i -> _sqrt_direction_tangent(X, xs[1], _lane(dxs[1], i), _lane(dxs[2], i)),
            Val(B))))
end
function _ER.augmented_primal(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_matrix_sqrt)},
        ::Type, A::EnzymeCore.Annotation{<:_RealSymmetric})
    Y = _matrix_sqrt(A.val)
    dY = make_shadow(Y)
    return _ER.AugmentedReturn(Y, dY, (copy(Y), dY))
end
function _ER.reverse(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_matrix_sqrt)},
        ::Type, (Y, dY), A::EnzymeCore.Annotation{<:_RealSymmetric})
    if A isa EnzymeCore.Duplicated
        accumulate_natural!(A.dval, _sqrt_direction(Y, _natural(dY)))
    end
    zero_shadow!(dY)
    return (nothing,)
end
@inline function jvp(::typeof(_matrix_sqrt), xs::Tuple{_RealSymmetric}, dxs::Tuple)
    Y = _matrix_sqrt(xs[1])
    return (Y, to_tangent(Y, _sqrt_direction(Y, dxs[1])))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(_matrix_sqrt), xs::Tuple{_RealSymmetric}, dxs::Tuple) where {B}
    Y = _matrix_sqrt(xs[1])
    return (Y,
        TangentBatch(ntuple(
            i -> to_tangent(Y, _sqrt_direction(Y, _lane(dxs[1], i))), Val(B))))
end
