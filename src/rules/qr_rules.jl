#=============================================================================
 QR factorization of real matrices with at least as many rows as columns, in both modes

 LinearAlgebra stores `R` above the diagonal of `F.factors`, and the reflectors that make `Q` below it. The shadow (or
 tangent) of the factorization has the same type: it holds the one of `R` above the diagonal, as for any array, and
 below it a matrix `L` that says how `Q` moves: `dQ = Q * (L - L')`, where `L` is strictly lower triangular. The first
 columns of `Q` and `R`, whatever is made of them, are all that this describes: the other columns of `Q` are only
 known up to a rotation. Reading the reflectors or these columns is thus an error.

 The calls are replaced by the functions below, see `rewrite_calls!`.
=============================================================================#

const _RealQR = Union{LinearAlgebra.QRCompactWY{<:AbstractFloat,<:Matrix},
    LinearAlgebra.QR{<:AbstractFloat,<:Matrix}}
const _RealQ = Union{LinearAlgebra.QRCompactWYQ{<:AbstractFloat,<:Matrix},
    LinearAlgebra.QRPackedQ{<:AbstractFloat,<:Matrix}}
const _RealAdjQ = LinearAlgebra.AdjointQ{<:AbstractFloat,<:_RealQ}

@inline _qr_factors(F) = getfield(F, :factors)
@inline _qr_with(F::LinearAlgebra.QRCompactWY, factors) = LinearAlgebra.QRCompactWY(
    factors, zero(getfield(F, :T)))
@inline _qr_with(F::LinearAlgebra.QR, factors) = LinearAlgebra.QR(
    factors, zero(getfield(F, :τ)))
@inline _qr_q(F::LinearAlgebra.QRCompactWY) = LinearAlgebra.QRCompactWYQ(
    getfield(F, :factors), getfield(F, :T))
@inline _qr_q(F::LinearAlgebra.QR) = LinearAlgebra.QRPackedQ(
    getfield(F, :factors), getfield(F, :τ))
@inline _first_rows(X::AbstractVector, n::Int) = X[1:n]
@inline _first_rows(X::AbstractMatrix, n::Int) = X[1:n, :]

@noinline _throw_wide_qr() = throw(ArgumentError(
    "IRDiff can only differentiate the `qr` of a matrix with at least as many rows as columns"))
@noinline _throw_full_q() = throw(ArgumentError(
    "IRDiff: the last columns of the square `Q` of a `qr` have no derivative. Use `Matrix(F.Q)`, which only " *
    "has the first ones, instead of `F.Q`"))

function _qr(A::StridedMatrix)
    size(A, 1) >= size(A, 2) || _throw_wide_qr()
    return qr(A)
end
# Products with the square matrices `Q` and `Q'`
_qmul(Q::_RealQ, X) = LinearAlgebra.lmul!(Q, copy(X))
_qtmul(Q::_RealQ, X) = LinearAlgebra.lmul!(adjoint(Q), copy(X))

# Functions that replace those of LinearAlgebra
function _qr_r(F::_RealQR)
    A = _qr_factors(F)
    return triu(A[1:size(A, 2), :])
end
function _qr_thin(Q::_RealQ)
    A = _qr_factors(Q)
    return _qmul(Q, Matrix{eltype(A)}(I, size(A, 1), size(A, 2)))
end
_is_square_q(Q) = size(_qr_factors(Q), 1) == size(_qr_factors(Q), 2)
function _q_times(Q::_RealQ, B)
    _is_square_q(Q) && return _qmul(Q, B)
    size(B, 1) == size(_qr_factors(Q), 2) || _throw_full_q()
    return _qr_thin(Q) * B
end
function _adjq_times(Q::_RealAdjQ, B)
    _is_square_q(Q.Q) || _throw_full_q()
    return _qtmul(Q.Q, B)
end
function _times_q(B, Q::_RealQ)
    _is_square_q(Q) || _throw_full_q()
    return permutedims(_qtmul(Q, permutedims(B)))
end
function _times_adjq(B, Q::_RealAdjQ)
    _is_square_q(Q.Q) || _throw_full_q()
    return permutedims(_qmul(Q.Q, permutedims(B)))
end
_qr_solve_copy(F::_RealQR, B) = _qr_solve(F, Array{eltype(F)}(B))
function _qr_solve(F::_RealQR, B)
    X = _qtmul(_qr_q(F), B)
    return _solve(UpperTriangular(_qr_r(F)), _first_rows(X, size(_qr_factors(F), 2)))
end

# (L - L') * X, where the last columns of the square matrix `L` are zero and not stored
function _skew_mul(L, X)
    n = size(L, 2)
    Y = L * _first_rows(X, n)
    Z = L' * X
    for j in axes(Z, 2), i in 1:n
        Y[i, j] -= Z[i, j]
    end
    return Y
end
# Cotangent of `L` when the one of `L - L'` is `Z * X'`
function _skew_cotangent(Z, X, n::Int)
    return tril(Z * _first_rows(X, n)' .- X * _first_rows(Z, n)', -1)
end

# With `C = Q' * dA / R`: `L` is below the diagonal of `C`, and what remains above it is `dR / R`
function _qr_tangent(F::_RealQR, dA)
    R = _qr_r(F)
    n = size(R, 1)
    C = _qtmul(_qr_q(F), dA) / UpperTriangular(R)
    dfactors = tril(C, -1)
    top = C[1:n, :]
    dR = (triu(top) .+ permutedims(tril(top, -1))) * R
    for j in 1:n, i in 1:j
        dfactors[i, j] = dR[i, j]
    end
    return _qr_with(F, dfactors)
end
function _qr_cotangent(F::_RealQR, dfactors)
    R = _qr_r(F)
    n = size(R, 1)
    G = triu(dfactors[1:n, :]) * R'
    C = tril(dfactors, -1)
    for j in 1:n, i in 1:n
        C[i, j] += i <= j ? G[i, j] : G[j, i]
    end
    return _qmul(_qr_q(F), C) / UpperTriangular(R)'
end

@inline function jvp(::typeof(_qr), xs::Tuple{StridedMatrix}, dxs::Tuple)
    F = _qr(xs[1])
    return (F, dxs[1] === nothing ? nothing : _qr_tangent(F, dxs[1]))
end
@inline function jvp(::typeof(_qmul), xs::Tuple{_RealQ,Any}, dxs::Tuple)
    Q, X = xs
    dQ, dX = dxs
    dY = _tadd(dX, dQ === nothing ? nothing : _skew_mul(tril(_qr_factors(dQ), -1), X))
    return (_qmul(Q, X), dY === nothing ? nothing : _qmul(Q, dY))
end
@inline function jvp(::typeof(_qtmul), xs::Tuple{_RealQ,Any}, dxs::Tuple)
    Q, X = xs
    dQ, dX = dxs
    Y = _qtmul(Q, X)
    turn = dQ === nothing ? nothing : -_skew_mul(tril(_qr_factors(dQ), -1), Y)
    return (Y, _tadd(dX === nothing ? nothing : _qtmul(Q, dX), turn))
end

function _ER.augmented_primal(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_qr)}, ::Type,
        A::EnzymeCore.Annotation{<:StridedMatrix})
    F = _qr(A.val)
    dF = _qr_with(F, zero(_qr_factors(F)))
    return _ER.AugmentedReturn(F, dF, (F, dF))
end
function _ER.reverse(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_qr)}, ::Type, (F, dF),
        A::EnzymeCore.Annotation{<:StridedMatrix})
    dfactors = _qr_factors(dF)
    A isa EnzymeCore.Duplicated && (A.dval .+= _qr_cotangent(F, dfactors))
    fill!(dfactors, zero(eltype(dfactors)))
    return (nothing,)
end
for (f, adj, X, Z, sgn) in ((:_qmul, :_qtmul, :X, :dX, :+), (:_qtmul, :_qmul, :Y, :dY, :-))
    @eval function _ER.augmented_primal(::_ER.RevConfig, ::EnzymeCore.Const{typeof($f)},
            ::Type, Q::EnzymeCore.Annotation{<:_RealQ}, B::EnzymeCore.Annotation)
        X = copy(B.val)
        Y = $f(Q.val, X)
        dY = zero(Y)
        return _ER.AugmentedReturn(Y, dY, (Q.val, $X === Y ? copy(Y) : X, dY))
    end
    @eval function _ER.reverse(::_ER.RevConfig, ::EnzymeCore.Const{typeof($f)}, ::Type,
            (Qv, $X, dY), Q::EnzymeCore.Annotation{<:_RealQ}, B::EnzymeCore.Annotation)
        dX = $adj(Qv, dY)
        if Q isa EnzymeCore.Duplicated
            dfactors = _qr_factors(Q.dval)
            dfactors .= $sgn.(dfactors, _skew_cotangent($Z, $X, size(dfactors, 2)))
        end
        B isa EnzymeCore.Duplicated && (B.dval .+= dX)
        fill!(dY, zero(eltype(dY)))
        return (nothing, nothing)
    end
end

# The call that replaces `f(args...)`
function _rewritten_qr_call(
        f::FuncRef, args::Vector{Operand}, types::TypeList)::Union{Nothing,Expr}
    n = length(args)
    # The types may still be variables when this is asked (`should_block_inlining`), and `Union{}`, the type of a value that
    # is never made, is below all the types
    all(T -> T.type isa Type && T.type !== Union{}, types) || return nothing
    if n == 1 && types[1].type <: _RealSymmetric
        f.f === sqrt && return Expr(:call, _matrix_sqrt, _raw(args[1]))
        f.f === eigen && return Expr(:call, _dense_eigen, _raw(args[1]))
        f.f === eigvals && return Expr(:call, _dense_eigvals, _raw(args[1]))
    elseif n == 2 && f.f === eigvals && types[1].type <: _RealSymmetric &&
           types[2].type <: UnitRange
        return Expr(:call, _dense_eigvals, _raw(args[1]), _raw(args[2]))
    end
    if n >= 1 && types[1].type <: _SpectralMatrix
        n == 1 && f.f === exp && return Expr(:call, _matrix_exp, _raw(args[1]))
        n == 1 && f.f === svd && return Expr(:call, _dense_svd, _raw(args[1]))
        n == 1 && f.f === svdvals && return Expr(:call, _dense_svdvals, _raw(args[1]))
        if f.f === opnorm && (n == 1 || n == 2 && _int(args[2]) == 2)
            return Expr(:call, _spectral_norm, _raw(args[1]))
        end
    end
    if f.f === LinearAlgebra.cholesky
        # Real dense matrices: the rules of IRDiff (`src/rules/factorization_rules.jl`)
        return n >= 1 && types[1].type isa DataType && types[1].type <: _RealMat &&
               (n == 1 || n == 2 && types[2].type === LinearAlgebra.NoPivot) ?
               Expr(:call, _cholesky, _raw(args[1])) : nothing
    elseif f.f === LinearAlgebra.lu
        return n >= 1 && types[1].type isa DataType && types[1].type <: _RealMat &&
               (n == 1 || n == 2 && types[2].type === LinearAlgebra.RowMaximum) ?
               Expr(:call, _lu, _raw(args[1])) : nothing
    elseif f.f === qr
        return n >= 1 && types[1].type isa DataType && types[1].type <: _RealMat &&
               (n == 1 || n == 2 && types[2].type === LinearAlgebra.NoPivot) ?
               Expr(:call, _qr, _raw(args[1])) : nothing
    elseif f.f === Base.getproperty
        (n == 2 && types[1].type <: _RealQR) || return nothing
        name = _unwrap_quote(_raw(args[2]))
        name === :Q && return Expr(:call, _qr_q, _raw(args[1]))
        name === :R && return Expr(:call, _qr_r, _raw(args[1]))
        throw(ArgumentError(
            "IRDiff can only differentiate the fields `Q` and `R` of a `qr`"))
    elseif f.f === Matrix || f.f === Array
        return n == 1 && types[1].type <: _RealQ ? Expr(:call, _qr_thin, _raw(args[1])) :
               nothing
    elseif _is_type_below(f, Matrix) && n == 1 && types[1].type <: _RealQ
        return f.f === Matrix{_eltype(types[1].type)} ?
               Expr(:call, _qr_thin, _raw(args[1])) :
               nothing
    end
    if f.f === (\) && n == 2 && types[1].type <: _RealQR &&
       types[2].type <: AbstractRange &&
       _eltype(types[1].type) === _eltype(types[2].type)
        return Expr(:call, _qr_solve_copy, _raws(args)...)
    end
    (f.f === (*) || f.f === (\)) && n == 2 || return nothing
    A, B = types
    if B.type <: _RealVecOrMat
        new = f.f === (\) ? (A.type <: _RealQR ? _qr_solve : nothing) :
              A.type <: _RealQ ? _q_times : A.type <: _RealAdjQ ? _adjq_times : nothing
    elseif A.type <: _RealMat && f.f === (*)
        new = B.type <: _RealQ ? _times_q : B.type <: _RealAdjQ ? _times_adjq : nothing
    else
        new = nothing
    end
    # Only asked for matrices: the types of other products may have no such type (`TwicePrecision`)
    return new === nothing || _eltype(A.type) !== _eltype(B.type) ? nothing :
           Expr(:call, new, _raws(args)...)
end
# Calls that must not be inlined before
function _is_qr_call(f::FuncRef, F::TypeRef, arg_params::TypeList)::Bool
    Base.isType(F.type) && (f = FuncRef(_params(F.type)[1]))
    types = _map_types(_unwrap_type, arg_params)
    f.f === Base.getproperty && return length(types) == 2 && types[1].type <: _RealQR
    (f.f === qr || f.f === (*) || f.f === (\) || _is_type_below(f, Array)) || return false
    return _rewritten_qr_call(f, Operand[Operand(nothing) for _ in types], types) !==
           nothing
end
