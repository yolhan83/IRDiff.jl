#=============================================================================
 Factorizations in reverse mode

 The shadow of a factorization is a factorization of the same type, whose `factors` hold the
 cotangents of the stored factors.
=============================================================================#

const _RealLU = LinearAlgebra.LU{<:AbstractFloat,<:StridedMatrix}
const _RealCholesky = LinearAlgebra.Cholesky{<:AbstractFloat,<:StridedMatrix}
const _RealFactorization = Union{_RealLU,_RealCholesky}
const _RealAdjTransFact = Union{
    LinearAlgebra.AdjointFactorization{<:AbstractFloat,<:_RealFactorization},
    LinearAlgebra.TransposeFactorization{<:AbstractFloat,<:_RealFactorization}
}
const _RealTriMat = Union{
    LinearAlgebra.AbstractTriangular{<:AbstractFloat},
    Adjoint{<:AbstractFloat,<:LinearAlgebra.AbstractTriangular{<:AbstractFloat}},
    Transpose{<:AbstractFloat,<:LinearAlgebra.AbstractTriangular{<:AbstractFloat}}
}
const _RealSolveLHS = Union{_RealFactorization,_RealAdjTransFact,_RealTriMat}
const _RealVecOrMat = StridedVecOrMat{<:AbstractFloat}
const _RealMat = StridedMatrix{<:AbstractFloat}

_copy_factorization(F::_RealCholesky) = typeof(F)(copy(F.factors), F.uplo, F.info)
_copy_factorization(F::_RealLU) = typeof(F)(copy(F.factors), copy(F.ipiv), F.info)
function _copy_factorization(F::LinearAlgebra.AdjointFactorization)
    adjoint(
        _copy_factorization(parent(F)))
end
function _copy_factorization(F::LinearAlgebra.TransposeFactorization)
    transpose(
        _copy_factorization(parent(F)))
end

_copy_tri(L::LinearAlgebra.AbstractTriangular) = copy(L)
_copy_tri(L::Adjoint{<:Any,<:LinearAlgebra.AbstractTriangular}) = adjoint(copy(parent(L)))
function _copy_tri(L::Transpose{<:Any,<:LinearAlgebra.AbstractTriangular})
    transpose(
        copy(parent(L)))
end

_lu(A::_RealMat) = lu(A)
@ignore_rules getproperty(::_RealLU, ::Symbol)

# Adjoint of _lu_tangent for fixed pivots. For tall matrices the extra rows
# satisfy P*A₂ = L₂*U, for wide matrices the extra columns satisfy P*A₂ = L*U₂.
# Propagate those contributions before solving for the leading square block.
function _lu_cotangent(F::_RealLU, D::AbstractMatrix)
    m, n = size(F)
    k = min(m, n)
    C = m == n ? F.factors : F.factors[1:k, 1:k]
    L, U = UnitLowerTriangular(C), UpperTriangular(C)
    G = copy(D)
    if m > n
        rows = (k + 1):m
        H = D[rows, :] / U'
        G[rows, :] = H
        G[1:k, :] .-= triu(F.factors[rows, :]' * H)
    elseif n > m
        cols = (k + 1):n
        H = L' \ D[:, cols]
        G[:, cols] = H
        G[:, 1:k] .-= tril(H * F.factors[:, cols]', -1)
    end
    B = m == n ? G : G[1:k, 1:k]
    X = tril(L' * B, -1) + triu(B * U')
    G[1:k, 1:k] = (L' \ X) / U'
    return G[invperm(F.p), :]
end

function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_lu)}, ::Type,
        A::EnzymeCore.Annotation{<:_RealMat})
    F = _lu(A.val)
    dF = typeof(F)(zero(F.factors), copy(F.ipiv), F.info)
    return _ER.AugmentedReturn(F, dF, (F, dF))
end
function _ER.reverse(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_lu)}, ::Type, (F, dF),
        A::EnzymeCore.Annotation{<:_RealMat})
    if A isa EnzymeCore.Duplicated
        A.dval .+= _lu_cotangent(F, dF.factors)
    end
    fill!(dF.factors, zero(eltype(dF.factors)))
    return (nothing,)
end
@inline jvp(::typeof(_lu), xs::Tuple{_RealMat}, dxs::Tuple) = jvp(lu, xs, dxs)
@inline jvp_batch(b::Val, ::typeof(_lu), xs::Tuple{_RealMat}, dxs::Tuple) = jvp_batch(
    b, lu, xs, dxs)

# `cholesky` of a real dense matrix, which only reads its upper triangle (`uplo = 'U'`): the calls are replaced by this
# function, see `_rewritten_qr_call`. The shadow of the factorization holds the cotangent of the stored factor. LAPACK
# leaves the other triangle of `factors` as it was in `A`: its derivative is that of `A`, which a direct read of
# `F.factors` sees
_cholesky(A::StridedMatrix) = cholesky(A)
# `F.U`, `F.L`: a read of `factors` in a triangular wrapper, which IRDiff differentiates. The rule of ChainRules gives a
# `Tangent` of an abstract type, which makes the generated code dynamic
@ignore_rules getproperty(::_RealCholesky, ::Symbol)

# The triangle of `factors` that the factor does not use
_unused_triangle(F::_RealCholesky, X) = F.uplo == 'U' ? tril(X, -1) : triu(X, 1)
function _cholesky_tangent_with_copy(F::_RealCholesky, dA)
    dF = _cholesky_tangent(F, dA)
    dA === nothing || (dF.factors .+= _unused_triangle(F, dA))
    return dF
end

# A = U' U  =>  with Ū the cotangent of U, S = U⁻¹ Φ(U Ū') U⁻', where Φ keeps the lower triangle and halves the
# diagonal, and the cotangent of the symmetric matrix A is (S + S') / 2
function _cholesky_cotangent(F::_RealCholesky, dfactors::AbstractMatrix)
    U = UpperTriangular(F.uplo == 'U' ? F.factors : permutedims(F.factors))
    dU = F.uplo == 'U' ? triu(dfactors) : permutedims(tril(dfactors))
    P = tril!(Matrix(U) * dU')
    for i in axes(P, 1)
        P[i, i] /= 2
    end
    S = U \ (P / U')
    return (S .+ S') ./ 2
end

function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_cholesky)}, ::Type,
        A::EnzymeCore.Annotation{<:_RealMat})
    F = _cholesky(A.val)
    dF = typeof(F)(zero(F.factors), F.uplo, F.info)
    return _ER.AugmentedReturn(F, dF, (F, dF))
end
function _ER.reverse(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_cholesky)}, ::Type, (F, dF),
        A::EnzymeCore.Annotation{<:_RealMat})
    if A isa EnzymeCore.Duplicated
        A.dval .+= _cholesky_cotangent(F, dF.factors)
        A.dval .+= _unused_triangle(F, dF.factors)
    end
    fill!(dF.factors, zero(eltype(dF.factors)))
    return (nothing,)
end
@inline function jvp(::typeof(_cholesky), xs::Tuple{StridedMatrix}, dxs::Tuple)
    F = _cholesky(xs[1])
    return (F, _cholesky_tangent_with_copy(F, dxs[1]))
end
@inline function jvp_batch(::Val{B}, ::typeof(_cholesky), xs::Tuple{StridedMatrix},
        dxs::Tuple) where {B}
    F = _cholesky(xs[1])
    dA = dxs[1]
    return (
        F, TangentBatch(ntuple(b -> _cholesky_tangent_with_copy(F, _lane(dA, b)), Val(B))))
end

# `F \ B` with a right-hand side that is not a dense array of floats (`1:n`, integers)
_solve_copy(F, B::AbstractVecOrMat) = _solve(F, Array{float(eltype(B))}(B))

# X = F \ B: the cotangent of A = L L' (or P' L U) is -(F' \ dX) X', brought back to the factors
function _solve_factors_rev!(dF::_RealCholesky, F::_RealCholesky, dB, X)
    G = -(dB * X')
    dL = tril!((G .+ G') * F.L)
    dF.factors .+= F.uplo == 'L' ? dL : permutedims(dL)
    return nothing
end
function _solve_factors_rev!(dF::_RealLU, F::_RealLU, dB, X)
    L, U = UnitLowerTriangular(F.factors), UpperTriangular(F.factors)
    G = -(reshape(dB, size(dB, 1), :)[F.p, :] * reshape(X, size(X, 1), :)')
    dF.factors .+= tril(G * U', -1) .+ triu(L' * G)
    return nothing
end

@inline _accumulate_tri_cotangent!(
dL::LinearAlgebra.AbstractTriangular, G::AbstractMatrix) = accumulate_tangent!(dL, G)
@inline _accumulate_tri_cotangent!(
dL::Adjoint{<:Any,<:LinearAlgebra.AbstractTriangular}, G::AbstractMatrix) = accumulate_tangent!(
    parent(dL), adjoint(G))
@inline _accumulate_tri_cotangent!(
dL::Transpose{<:Any,<:LinearAlgebra.AbstractTriangular}, G::AbstractMatrix) = accumulate_tangent!(
    parent(dL), transpose(G))

# Own functions, put in the code by `rewrite_calls!`: rules for `\` itself would change what Enzyme does
@inline _solve(F, B) = F \ B
@inline _solve!(F, B) = ldiv!(F, B)
@inline _rsolve(B, U) = B / U
@inline _rsolve!(B, U) = rdiv!(B, U)

# Keep a private copy of the inverse since callers can overwrite the result.
_dense_inv(A::_RealMat) = inv(A)
function _ER.augmented_primal(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dense_inv)},
        ::Type, A::EnzymeCore.Annotation{<:_RealMat})
    Y = _dense_inv(A.val)
    dY = zero(Y)
    return _ER.AugmentedReturn(Y, dY, (copy(Y), dY))
end
function _ER.reverse(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dense_inv)},
        ::Type, (Y, dY), A::EnzymeCore.Annotation{<:_RealMat})
    if A isa EnzymeCore.Duplicated
        A.dval .-= Y' * dY * Y'
    end
    fill!(dY, zero(eltype(dY)))
    return (nothing,)
end
@inline jvp(::typeof(_dense_inv), xs::Tuple{_RealMat}, dxs::Tuple) = jvp(inv, xs, dxs)
@inline jvp_batch(b::Val, ::typeof(_dense_inv), xs::Tuple{_RealMat}, dxs::Tuple) = jvp_batch(
    b, inv, xs, dxs)

const _RealSymmetricMatrix = Union{Symmetric{<:AbstractFloat,<:StridedMatrix},
    Hermitian{<:AbstractFloat,<:StridedMatrix}}
_logdet(A) = logdet(A)
function _ER.augmented_primal(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_logdet)}, ::Type,
        A::EnzymeCore.Annotation{<:Union{_RealMat,_RealSymmetricMatrix}})
    return _ER.AugmentedReturn(logdet(A.val), nothing, Matrix(A.val))
end
function _ER.reverse(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_logdet)}, dy, Av,
        A::EnzymeCore.Annotation{<:Union{_RealMat,_RealSymmetricMatrix}})
    A isa EnzymeCore.Duplicated && accumulate_natural!(A.dval, dy.val * inv(Av)')
    return (nothing,)
end
@inline jvp(::typeof(_logdet), xs::Tuple{AbstractMatrix}, dxs::Tuple) = jvp(logdet, xs, dxs)

function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_solve)}, ::Type,
        F::EnzymeCore.Annotation{<:_RealFactorization}, B::EnzymeCore.Annotation{<:_RealVecOrMat})
    X = F.val \ B.val
    dX = make_shadow(X)
    return _ER.AugmentedReturn(X, dX, (_copy_factorization(F.val), copy(X), dX))
end
function _ER.reverse(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_solve)}, ::Type, (Fv, X, dX),
        F::EnzymeCore.Annotation{<:_RealFactorization}, B::EnzymeCore.Annotation{<:_RealVecOrMat})
    dB = Fv' \ dX
    F isa EnzymeCore.Duplicated && _solve_factors_rev!(F.dval, Fv, dB, X)
    B isa EnzymeCore.Duplicated && (B.dval .+= dB)
    fill!(dX, zero(eltype(dX)))
    return (nothing, nothing)
end

function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_solve!)}, ::Type,
        F::EnzymeCore.Annotation{<:_RealFactorization}, B::EnzymeCore.Annotation{<:_RealVecOrMat})
    old = copy(B.val)
    ldiv!(F.val, B.val)
    dB = B isa EnzymeCore.Duplicated ? B.dval : nothing
    return _ER.AugmentedReturn(B.val, dB, (_copy_factorization(F.val), copy(B.val), old))
end
function _ER.reverse(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_solve!)}, ::Type, (Fv, X, old),
        F::EnzymeCore.Annotation{<:_RealFactorization}, B::EnzymeCore.Annotation{<:_RealVecOrMat})
    if B isa EnzymeCore.Duplicated
        dB = Fv' \ B.dval
        F isa EnzymeCore.Duplicated && _solve_factors_rev!(F.dval, Fv, dB, X)
        copyto!(B.dval, dB)
    end
    copyto!(B.val, old)
    return (nothing, nothing)
end

function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_solve)}, ::Type,
        F::EnzymeCore.Annotation{<:_RealAdjTransFact}, B::EnzymeCore.Annotation{<:_RealVecOrMat})
    X = F.val \ B.val
    dX = make_shadow(X)
    return _ER.AugmentedReturn(X, dX, (_copy_factorization(F.val), copy(X), dX))
end
function _ER.reverse(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_solve)}, ::Type, (Fv, X, dX),
        F::EnzymeCore.Annotation{<:_RealAdjTransFact}, B::EnzymeCore.Annotation{<:_RealVecOrMat})
    F0 = parent(Fv)
    dB = F0 \ dX
    F isa EnzymeCore.Duplicated && _solve_factors_rev!(parent(F.dval), F0, X, dB)
    B isa EnzymeCore.Duplicated && (B.dval .+= dB)
    fill!(dX, zero(eltype(dX)))
    return (nothing, nothing)
end

function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_solve!)}, ::Type,
        F::EnzymeCore.Annotation{<:_RealAdjTransFact}, B::EnzymeCore.Annotation{<:_RealVecOrMat})
    old = copy(B.val)
    ldiv!(F.val, B.val)
    dB = B isa EnzymeCore.Duplicated ? B.dval : nothing
    return _ER.AugmentedReturn(B.val, dB, (_copy_factorization(F.val), copy(B.val), old))
end
function _ER.reverse(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_solve!)}, ::Type, (Fv, X, old),
        F::EnzymeCore.Annotation{<:_RealAdjTransFact}, B::EnzymeCore.Annotation{<:_RealVecOrMat})
    if B isa EnzymeCore.Duplicated
        F0 = parent(Fv)
        dB = F0 \ B.dval
        F isa EnzymeCore.Duplicated && _solve_factors_rev!(parent(F.dval), F0, X, dB)
        copyto!(B.dval, dB)
    end
    copyto!(B.val, old)
    return (nothing, nothing)
end

function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_solve)}, ::Type,
        L::EnzymeCore.Annotation{<:_RealTriMat}, B::EnzymeCore.Annotation{<:_RealVecOrMat})
    X = L.val \ B.val
    dX = make_shadow(X)
    return _ER.AugmentedReturn(X, dX, (_copy_tri(L.val), copy(X), dX))
end
function _ER.reverse(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_solve)}, ::Type, (Lv, X, dX),
        L::EnzymeCore.Annotation{<:_RealTriMat}, B::EnzymeCore.Annotation{<:_RealVecOrMat})
    dB = Lv' \ dX
    L isa EnzymeCore.Duplicated && _accumulate_tri_cotangent!(L.dval, -(dB * X'))
    B isa EnzymeCore.Duplicated && (B.dval .+= dB)
    fill!(dX, zero(eltype(dX)))
    return (nothing, nothing)
end

function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_solve!)}, ::Type,
        L::EnzymeCore.Annotation{<:_RealTriMat}, B::EnzymeCore.Annotation{<:_RealVecOrMat})
    old = copy(B.val)
    ldiv!(L.val, B.val)
    dB = B isa EnzymeCore.Duplicated ? B.dval : nothing
    return _ER.AugmentedReturn(B.val, dB, (_copy_tri(L.val), copy(B.val), old))
end
function _ER.reverse(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_solve!)}, ::Type, (Lv, X, old),
        L::EnzymeCore.Annotation{<:_RealTriMat}, B::EnzymeCore.Annotation{<:_RealVecOrMat})
    if B isa EnzymeCore.Duplicated
        dB = Lv' \ B.dval
        L isa EnzymeCore.Duplicated && _accumulate_tri_cotangent!(L.dval, -(dB * X'))
        copyto!(B.dval, dB)
    end
    copyto!(B.val, old)
    return (nothing, nothing)
end

function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_rsolve)}, ::Type,
        B::EnzymeCore.Annotation{<:_RealMat}, U::EnzymeCore.Annotation{<:_RealTriMat})
    X = B.val / U.val
    dX = make_shadow(X)
    return _ER.AugmentedReturn(X, dX, (_copy_tri(U.val), copy(X), dX))
end
function _ER.reverse(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_rsolve)}, ::Type, (Uv, X, dX),
        B::EnzymeCore.Annotation{<:_RealMat}, U::EnzymeCore.Annotation{<:_RealTriMat})
    dB = dX / Uv'
    U isa EnzymeCore.Duplicated && _accumulate_tri_cotangent!(U.dval, -(X' * dB))
    B isa EnzymeCore.Duplicated && (B.dval .+= dB)
    fill!(dX, zero(eltype(dX)))
    return (nothing, nothing)
end

function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_rsolve!)}, ::Type,
        B::EnzymeCore.Annotation{<:_RealMat}, U::EnzymeCore.Annotation{<:_RealTriMat})
    old = copy(B.val)
    rdiv!(B.val, U.val)
    dB = B isa EnzymeCore.Duplicated ? B.dval : nothing
    return _ER.AugmentedReturn(B.val, dB, (_copy_tri(U.val), copy(B.val), old))
end
function _ER.reverse(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_rsolve!)}, ::Type, (Uv, X, old),
        B::EnzymeCore.Annotation{<:_RealMat}, U::EnzymeCore.Annotation{<:_RealTriMat})
    if B isa EnzymeCore.Duplicated
        dB = B.dval / Uv'
        U isa EnzymeCore.Duplicated && _accumulate_tri_cotangent!(U.dval, -(X' * dB))
        copyto!(B.dval, dB)
    end
    copyto!(B.val, old)
    return (nothing, nothing)
end

#=============================================================================
 Forward rules for triangular matrices and transposed/adjoint factorizations
=============================================================================#

const _UnitTri = Union{
    UnitLowerTriangular{<:Number},
    UnitUpperTriangular{<:Number},
    Adjoint{<:Number,<:UnitLowerTriangular{<:Number}},
    Transpose{<:Number,<:UnitLowerTriangular{<:Number}},
    Adjoint{<:Number,<:UnitUpperTriangular{<:Number}},
    Transpose{<:Number,<:UnitUpperTriangular{<:Number}}
}
const _TriMat = Union{
    LinearAlgebra.AbstractTriangular{<:Number},
    Adjoint{<:Number,<:LinearAlgebra.AbstractTriangular{<:Number}},
    Transpose{<:Number,<:LinearAlgebra.AbstractTriangular{<:Number}}
}
const _AdjTransLU = Union{
    LinearAlgebra.AdjointFactorization{<:Number,<:_LU},
    LinearAlgebra.TransposeFactorization{<:Number,<:_LU}
}
const _AdjTransCholesky = Union{
    LinearAlgebra.AdjointFactorization{<:Number,<:_Cholesky},
    LinearAlgebra.TransposeFactorization{<:Number,<:_Cholesky}
}
const _AdjTransFact = Union{_AdjTransLU,_AdjTransCholesky}

# Unit triangular matrices have a constant unit diagonal, so their tangent has zero diagonal
@inline _tri_tangent_mat(::LowerTriangular, dL::LowerTriangular) = dL
@inline _tri_tangent_mat(::LowerTriangular, dL::AbstractMatrix) = LowerTriangular(dL)
@inline _tri_tangent_mat(::UpperTriangular, dU::UpperTriangular) = dU
@inline _tri_tangent_mat(::UpperTriangular, dU::AbstractMatrix) = UpperTriangular(dU)
@inline _tri_tangent_mat(::UnitLowerTriangular, dL::UnitLowerTriangular) = tril(
    parent(dL), -1)
@inline _tri_tangent_mat(::UnitLowerTriangular, dL::AbstractMatrix) = tril(dL, -1)
@inline _tri_tangent_mat(::UnitUpperTriangular, dU::UnitUpperTriangular) = triu(
    parent(dU), 1)
@inline _tri_tangent_mat(::UnitUpperTriangular, dU::AbstractMatrix) = triu(dU, 1)
@inline _tri_tangent_mat(
L::Adjoint{<:Any,<:LinearAlgebra.AbstractTriangular}, dL::Adjoint) = adjoint(
    _tri_tangent_mat(parent(L), parent(dL)))
@inline _tri_tangent_mat(
L::Adjoint{<:Any,<:LinearAlgebra.AbstractTriangular}, dL::AbstractMatrix) = adjoint(
    _tri_tangent_mat(parent(L), adjoint(dL)))
@inline _tri_tangent_mat(
L::Transpose{<:Any,<:LinearAlgebra.AbstractTriangular}, dL::Transpose) = transpose(
    _tri_tangent_mat(parent(L), parent(dL)))
@inline _tri_tangent_mat(
L::Transpose{<:Any,<:LinearAlgebra.AbstractTriangular}, dL::AbstractMatrix) = transpose(
    _tri_tangent_mat(parent(L), transpose(dL)))

@inline _tri_wrap_tangent(y, ::Nothing) = nothing
@inline _tri_wrap_tangent(y, dy) = to_tangent(y, dy)
@inline function _tri_wrap_tangent(
        y::LinearAlgebra.AbstractTriangular, dy::AbstractMatrix)
    dy isa typeof(y) && return dy
    z = zero_component(y)
    parent(z) .= dy
    return z
end

@inline function jvp(
        ::typeof(*), xs::Tuple{_UnitTri,Union{_Arr,Number}}, dxs::Tuple)
    A, B = xs
    dA = dxs[1] === nothing ? nothing : _tri_tangent_mat(A, dxs[1])
    y = A * B
    return (y, _tri_wrap_tangent(y, _tadd(_linop(*, dA, B), _linop(*, A, dxs[2]))))
end
@inline function jvp(
        ::typeof(*), xs::Tuple{Union{_Arr,Number},_UnitTri}, dxs::Tuple)
    A, B = xs
    dB = dxs[2] === nothing ? nothing : _tri_tangent_mat(B, dxs[2])
    y = A * B
    return (y, _tri_wrap_tangent(y, _tadd(_linop(*, dxs[1], B), _linop(*, A, dB))))
end
@inline function jvp(::typeof(*), xs::Tuple{_UnitTri,_UnitTri}, dxs::Tuple)
    A, B = xs
    dA = dxs[1] === nothing ? nothing : _tri_tangent_mat(A, dxs[1])
    dB = dxs[2] === nothing ? nothing : _tri_tangent_mat(B, dxs[2])
    y = A * B
    return (y, _tri_wrap_tangent(y, _tadd(_linop(*, dA, B), _linop(*, A, dB))))
end

@inline function jvp(::typeof(\), xs::Tuple{_UnitTri,AbstractVecOrMat}, dxs::Tuple)
    L, B = xs
    X = L \ B
    dL = dxs[1] === nothing ? nothing : _tri_tangent_mat(L, dxs[1])
    rhs = _tadd(dxs[2], _tneg(_linop(*, dL, X)))
    return (X, rhs === nothing ? nothing : _tri_wrap_tangent(X, L \ rhs))
end
@inline function jvp(
        ::typeof(/), xs::Tuple{AbstractMatrix{<:Number},_TriMat}, dxs::Tuple)
    B, U = xs
    Y = B / U
    dU = dxs[2] === nothing ? nothing : _tri_tangent_mat(U, dxs[2])
    rhs = _tadd(dxs[1], _tneg(_linop(*, Y, dU)))
    return (Y, rhs === nothing ? nothing : _tri_wrap_tangent(Y, rhs / U))
end

@inline function jvp(
        ::typeof(LinearAlgebra.ldiv!), xs::Tuple{_TriMat,AbstractVecOrMat}, dxs::Tuple)
    L, B = xs
    dL, dB = dxs
    if dB === nothing
        dL === nothing || _throw_const_write()
        ldiv!(L, B)
        return (B, nothing)
    end
    ldiv!(L, B)
    dL === nothing || (dB .-= _tri_tangent_mat(L, dL) * B)
    ldiv!(L, dB)
    return (B, dB)
end
@inline function jvp(
        ::typeof(LinearAlgebra.rdiv!), xs::Tuple{AbstractMatrix,_TriMat}, dxs::Tuple)
    B, U = xs
    dB, dU = dxs
    if dB === nothing
        dU === nothing || _throw_const_write()
        rdiv!(B, U)
        return (B, nothing)
    end
    rdiv!(B, U)
    dU === nothing || (dB .-= B * _tri_tangent_mat(U, dU))
    rdiv!(dB, U)
    return (B, dB)
end
@inline function jvp(
        ::typeof(LinearAlgebra.lmul!), xs::Tuple{_TriMat,AbstractVecOrMat}, dxs::Tuple)
    L, B = xs
    dL, dB = dxs
    if dB === nothing
        dL === nothing || _throw_const_write()
        lmul!(L, B)
        return (B, nothing)
    end
    dL_term = dL === nothing ? nothing : _tri_tangent_mat(L, dL) * B
    lmul!(L, B)
    lmul!(L, dB)
    dL_term === nothing || (dB .+= dL_term)
    return (B, dB)
end
@inline function jvp(
        ::typeof(LinearAlgebra.rmul!), xs::Tuple{AbstractMatrix,_TriMat}, dxs::Tuple)
    B, U = xs
    dB, dU = dxs
    if dB === nothing
        dU === nothing || _throw_const_write()
        rmul!(B, U)
        return (B, nothing)
    end
    dU_term = dU === nothing ? nothing : B * _tri_tangent_mat(U, dU)
    rmul!(B, U)
    rmul!(dB, U)
    dU_term === nothing || (dB .+= dU_term)
    return (B, dB)
end

@inline _adj_or_trans(::LinearAlgebra.AdjointFactorization, A) = adjoint(A)
@inline _adj_or_trans(::LinearAlgebra.TransposeFactorization, A) = transpose(A)

function _factor_tangent_mul(F::_AdjTransLU, dF::_AdjTransLU, X)
    F0, dF0 = parent(F), parent(dF)
    L, U = UnitLowerTriangular(F0.factors), UpperTriangular(F0.factors)
    dL, dU = tril(dF0.factors, -1), triu(dF0.factors)
    PX = X isa AbstractVector ? X[F0.p] : X[F0.p, :]
    return _adj_or_trans(F, dU) * (_adj_or_trans(F, L) * PX) +
           _adj_or_trans(F, U) * (_adj_or_trans(F, dL) * PX)
end
function _factor_tangent_mul(F::_AdjTransCholesky, dF::_AdjTransCholesky, X)
    F0, dF0 = parent(F), parent(dF)
    if F isa LinearAlgebra.AdjointFactorization || eltype(F0) <: Real
        return _factor_tangent_mul(F0, dF0, X)
    end
    L, dL = F0.L, dF0.L
    return conj(dL) * (transpose(L) * X) + conj(L) * (transpose(dL) * X)
end

@inline function jvp(
        ::typeof(\), xs::Tuple{_AdjTransFact,AbstractVecOrMat}, dxs::Tuple)
    F, B = xs
    X = F \ B
    rhs = _factor_rhs_tangent(F, dxs[1], dxs[2], X)
    return (X, rhs === nothing ? nothing : to_tangent(X, F \ rhs))
end
@inline function jvp(
        ::typeof(LinearAlgebra.ldiv!), xs::Tuple{_AdjTransFact,AbstractVecOrMat}, dxs::Tuple)
    F, B = xs
    dF, dB = dxs
    if dB === nothing
        dF === nothing || _throw_const_write()
        ldiv!(F, B)
        return (B, nothing)
    end
    ldiv!(F, B)
    dF === nothing || (dB .-= _factor_tangent_mul(F, dF, B))
    ldiv!(F, dB)
    return (B, dB)
end

# The pullbacks of ChainRules want a `Tangent` for a factorization (`svd`, `eigen`...)
@inline _chainrule_cotangent(dret) = _natural(dret)
# Vectors that are not used must not count: their cotangent divides by the gaps between the eigenvalues
@inline _field_cotangent(d::AbstractArray{<:Number}) = d
@inline _field_cotangent(d) = ChainRulesCore.NoTangent()
@inline _nonzero_field_cotangent(d::AbstractArray{<:Number}) = all(iszero, d) ?
                                                               ChainRulesCore.ZeroTangent() :
                                                               d
@inline _nonzero_field_cotangent(d) = ChainRulesCore.NoTangent()

@inline @generated function _chainrule_cotangent(
        dret::T) where {T<:LinearAlgebra.Factorization}
    kws = [Expr(:kw, n, :(_field_cotangent(getfield(dret, $(QuoteNode(n))))))
           for n in fieldnames(T)]
    return Expr(:call, ChainRulesCore.Tangent{T}, Expr(:parameters, kws...))
end
@inline @generated function _chainrule_cotangent(dret::T) where {T<:LinearAlgebra.Eigen}
    kws = [Expr(:kw, n, :(_nonzero_field_cotangent(getfield(dret, $(QuoteNode(n))))))
           for n in fieldnames(T)]
    return Expr(:call, ChainRulesCore.Tangent{T}, Expr(:parameters, kws...))
end
@inline @generated function _chainrule_cotangent(dret::T) where {T<:LinearAlgebra.SVD}
    kws = [Expr(:kw, n, :(_nonzero_field_cotangent(getfield(dret, $(QuoteNode(n))))))
           for n in fieldnames(T)]
    return Expr(:call, ChainRulesCore.Tangent{T}, Expr(:parameters, kws...))
end
