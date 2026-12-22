#=============================================================================
 `A \ B` for a dense matrix

 `A` is factorized once, by `_factorize_solve`. The factorization has no derivative of its own (`is_inactive_type`): it only
 serves to apply `A⁺` (`_pinv_mul`) and `A⁺'` (`_pinv_adj_mul`), whose derivatives are written with the two same functions. All
 the orders of derivation follow from it, with the same factorization. `A⁺` is the inverse of a square matrix, and the
 pseudo-inverse of a rectangular one, which must have a full rank.
=============================================================================#

# GPU arrays are also `StridedMatrix`, but have their own rules: see `_is_dense_solve`
const _SolveReal = Union{AbstractFloat,Integer}
const _SolveMatrix = Union{StridedMatrix{<:_SolveReal},
    Adjoint{<:_SolveReal,<:StridedMatrix{<:_SolveReal}},
    Transpose{<:_SolveReal,<:StridedMatrix{<:_SolveReal}}}
const _SolveRHS = StridedVecOrMat{<:_SolveReal}
function _is_dense_solve(A::TypeRef, B::TypeRef)::Bool
    return A.type <: _SolveMatrix && B.type <: _SolveRHS &&
           !is_gpu_array_type(A) && !is_gpu_array_type(B)
end

abstract type _SolveFactor end
struct _SquareFactor{L<:LinearAlgebra.LU} <: _SolveFactor
    lu::L
end
# Of `A` when it has more rows than columns, of `A'` otherwise
struct _TallFactor{Q<:LinearAlgebra.QRPivoted} <: _SolveFactor
    qr::Q
    transposed::Bool
end
_ER.inactive_type(::Type{<:_SolveFactor}) = true

_factorize_square(A::_SolveMatrix) = _SquareFactor(lu!(float(Matrix(A))))
function _factorize_tall(A::_SolveMatrix)
    transposed = size(A, 1) < size(A, 2)
    F = qr!(float(transposed ? Matrix(transpose(A)) : Matrix(A)), ColumnNorm())
    R, n = F.factors, size(F.factors, 2)
    # Same limit as `A \ B`, which takes the solution of least norm below it: the derivative does not exist there
    n == 0 || abs(R[n, n]) > n * eps(eltype(R)) * abs(R[1, 1]) ||
        _throw_rank_deficient()
    return _TallFactor(F, transposed)
end
@noinline _throw_rank_deficient() = throw(ArgumentError(
    "IRDiff cannot differentiate `A \\ b` for a rectangular matrix `A` that does not have full rank."))

_rows(X::AbstractVector, rows) = X[rows]
_rows(X::AbstractMatrix, rows) = X[rows, :]

# T⁺ X and T⁺' X for the factorized matrix T P = Q R
function _tall_pinv_mul(F::LinearAlgebra.QRPivoted, X::AbstractVecOrMat)
    n = size(F.factors, 2)
    U = UpperTriangular(view(F.factors, 1:n, 1:n))
    Y = U \ _rows(F.Q' * X, 1:n)
    return _rows(Y, invperm(F.p))
end
function _tall_pinv_adj_mul(F::LinearAlgebra.QRPivoted, X::AbstractVecOrMat)
    m, n = size(F.factors)
    U = UpperTriangular(view(F.factors, 1:n, 1:n))
    Y = U' \ _rows(X, F.p)
    Z = zeros(eltype(Y), m, size(X, 2))
    copyto!(view(Z, 1:n, :), Y)
    return _like_rhs(F.Q * Z, X)
end
_like_rhs(Z::AbstractMatrix, ::AbstractVector) = vec(Z)
_like_rhs(Z::AbstractMatrix, ::AbstractMatrix) = Z

# `A` is only there for its derivative
_pinv_mul(F::_SquareFactor, A, X) = F.lu \ X
_pinv_adj_mul(F::_SquareFactor, A, X) = F.lu' \ X
function _pinv_mul(F::_TallFactor, A, X)
    F.transposed ? _tall_pinv_adj_mul(F.qr, X) : _tall_pinv_mul(F.qr, X)
end
function _pinv_adj_mul(F::_TallFactor, A, X)
    F.transposed ? _tall_pinv_mul(F.qr, X) : _tall_pinv_adj_mul(F.qr, X)
end

# Put in the code by `rewrite_calls!`
function _solve_dense(A::_SolveMatrix, B::_SolveRHS)
    _check_solve_sizes(A, B)
    if size(A, 1) == size(A, 2)
        return _pinv_mul(_factorize_square(A), A, B)
    else
        return _pinv_mul(_factorize_tall(A), A, B)
    end
end

# `B / A`
_rsolve_dense(B, A) = permutedims(_solve_dense(adjoint(A), permutedims(B)))
function _is_dense_rsolve(B::TypeRef, A::TypeRef)::Bool
    return B.type <: _SolveMatrix && A.type <: _SolveMatrix &&
           !is_gpu_array_type(A) && !is_gpu_array_type(B)
end

@noinline function _check_solve_sizes(A, B)
    size(A, 1) == size(B, 1) || throw(DimensionMismatch(
        "`A \\ B` needs two arrays with the same number of rows"))
    return nothing
end
for f in (:_factorize_square, :_factorize_tall, :_check_solve_sizes)
    @eval _ER.inactive(::typeof($f), args...) = nothing
end

#=============================================================================
 Reverse mode
=============================================================================#

# Cotangent of `A` in X = A⁺ B, from B̄ = A⁺' X̄. The two last terms are zero for a square matrix.
function _solve_matrix_rev!(dA, F::_SolveFactor, A, B, X, dX, dB)
    dA .-= dB * X'
    if F isa _TallFactor
        if F.transposed
            dA .+= _pinv_adj_mul(F, A, X) * (dX .- A' * dB)'
        else
            dA .+= (B .- A * X) * _pinv_mul(F, A, dB)'
        end
    end
    return nothing
end
# The same for Y = A⁺' X: it is a solve with `A'`
function _solve_adjoint_rev!(dA, F::_SolveFactor, A, X, Y, dY, dX)
    dA .-= Y * dX'
    if F isa _TallFactor
        if F.transposed
            dA .+= _pinv_adj_mul(F, A, dX) * (X .- A' * Y)'
        else
            dA .+= (dY .- A * dX) * _pinv_mul(F, A, Y)'
        end
    end
    return nothing
end

for (f, g, matrix_rev!) in ((:_pinv_mul, :_pinv_adj_mul, :_solve_matrix_rev!),
    (:_pinv_adj_mul, :_pinv_mul, :_solve_adjoint_rev!))
    @eval function _ER.augmented_primal(
            ::_ER.RevConfig, ::EnzymeCore.Const{typeof($f)}, ::Type,
            F::EnzymeCore.Annotation{<:_SolveFactor}, A::EnzymeCore.Annotation{<:_SolveMatrix},
            B::EnzymeCore.Annotation{<:_SolveRHS})
        X = $f(F.val, A.val, B.val)
        dX = make_shadow(X)
        # The program may modify `A`, `B` and the result before the reverse pass
        return _ER.AugmentedReturn(X, dX, (F.val, Matrix(A.val), copy(B.val), copy(X), dX))
    end
    @eval function _ER.reverse(
            ::_ER.RevConfig, ::EnzymeCore.Const{typeof($f)}, ::Type, (Fv, Av, Bv, X, dX),
            F::EnzymeCore.Annotation{<:_SolveFactor}, A::EnzymeCore.Annotation{<:_SolveMatrix},
            B::EnzymeCore.Annotation{<:_SolveRHS})
        dB = $g(Fv, Av, dX)
        A isa EnzymeCore.Duplicated && $matrix_rev!(A.dval, Fv, Av, Bv, X, dX, dB)
        B isa EnzymeCore.Duplicated && (B.dval .+= dB)
        fill!(dX, zero(eltype(dX)))
        return (nothing, nothing, nothing)
    end
end

#=============================================================================
 Forward mode
=============================================================================#

# dX for X = A⁺ B, with one or more tangents: `dA` and `dB` are those of one direction
function _solve_tangent(F::_SolveFactor, A, B, X, dA, dB)
    rhs = _tadd(dB, _tneg(_linop(*, dA, X)))
    rhs === nothing && return nothing
    dX = _pinv_mul(F, A, rhs)
    if dA !== nothing && F isa _TallFactor
        if F.transposed
            V = dA' * _pinv_adj_mul(F, A, X)
            dX .+= V .- _pinv_mul(F, A, A * V)
        else
            dX .+= _pinv_mul(F, A, _pinv_adj_mul(F, A, dA' * (B .- A * X)))
        end
    end
    return to_tangent(X, dX)
end
# dY for Y = A⁺' X
function _solve_adjoint_tangent(F::_SolveFactor, A, X, Y, dA, dX)
    rhs = _tadd(dX, _tneg(_linop(*, _adjoint(dA), Y)))
    rhs === nothing && return nothing
    dY = _pinv_adj_mul(F, A, rhs)
    if dA !== nothing && F isa _TallFactor
        if F.transposed
            dY .+= _pinv_adj_mul(F, A, _pinv_mul(F, A, dA * (X .- A' * Y)))
        else
            V = dA * _pinv_mul(F, A, Y)
            dY .+= V .- _pinv_adj_mul(F, A, A' * V)
        end
    end
    return to_tangent(Y, dY)
end
@inline _adjoint(::Nothing) = nothing
@inline _adjoint(dA) = dA'

for (f, tangent) in (
    (:_pinv_mul, :_solve_tangent), (:_pinv_adj_mul, :_solve_adjoint_tangent))
    @eval @inline function jvp(::typeof($f),
            xs::Tuple{_SolveFactor,_SolveMatrix,_SolveRHS}, dxs::Tuple)
        F, A, B = xs
        X = $f(F, A, B)
        return (X, $tangent(F, A, B, X, dxs[2], dxs[3]))
    end
    @eval @inline function jvp_batch(::Val{N}, ::typeof($f),
            xs::Tuple{_SolveFactor,_SolveMatrix,_SolveRHS}, dxs::Tuple) where {N}
        F, A, B = xs
        X = $f(F, A, B)
        dA, dB = dxs[2], dxs[3]
        dA === nothing && dB === nothing && return (X, nothing)
        return (X,
            TangentBatch(ntuple(
                b -> $tangent(F, A, B, X, _lane(dA, b), _lane(dB, b)), Val(N))))
    end
end

# `\` itself stays in the code in forward mode
@inline function jvp(::typeof(\), xs::Tuple{_SolveMatrix,_SolveRHS}, dxs::Tuple)
    A, B = xs
    (is_gpu_array(A) || is_gpu_array(B)) && return _solve_jvp(A, B, dxs...)
    _check_solve_sizes(A, B)
    if size(A, 1) == size(A, 2)
        return jvp(_pinv_mul, (_factorize_square(A), A, B), (nothing, dxs...))
    else
        return jvp(_pinv_mul, (_factorize_tall(A), A, B), (nothing, dxs...))
    end
end
@inline function jvp_batch(
        ::Val{N}, ::typeof(\), xs::Tuple{_SolveMatrix,_SolveRHS}, dxs::Tuple) where {N}
    A, B = xs
    (is_gpu_array(A) || is_gpu_array(B)) && return _solve_jvp_batch(Val(N), A, B, dxs...)
    _check_solve_sizes(A, B)
    if size(A, 1) == size(A, 2)
        return jvp_batch(
            Val(N), _pinv_mul, (_factorize_square(A), A, B), (nothing, dxs...))
    else
        return jvp_batch(Val(N), _pinv_mul, (_factorize_tall(A), A, B), (nothing, dxs...))
    end
end
