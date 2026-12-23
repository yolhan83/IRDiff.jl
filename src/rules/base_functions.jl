#=============================================================================
 Functions of Base and LinearAlgebra whose code cannot be differentiated, or only slowly

 Their code calls itself (`cumsum`, the pairwise sums), depends on values that the compiler does not know (`max(x...)`,
 `cat(A, B; dims = 3)`, `sortslices`), or calls LAPACK. The calls are replaced by the functions below
 (`_rewritten_base_call`), which run the function of Julia on the values, and have a rule, or are plain loops.
=============================================================================#

#=
 `cumsum`, `cumprod`
=#

const _Cumulative = Union{typeof(cumsum),typeof(cumprod)}
const _FloatNumber = Union{Base.IEEEFloat,Complex{<:Base.IEEEFloat}}

"""
    _cumulate(dims, f, A)

`f(A; dims)` for `cumsum` and `cumprod`.
"""
@noinline _cumulate(dims::Integer, f::_Cumulative, A::StridedArray) = f(A; dims)
function _cumulate_into!(dims::Integer, f::_Cumulative, B::Array, A::Array)
    axes(B) == axes(A) || throw(DimensionMismatch("shape of B must match A"))
    copyto!(B, _cumulate(dims, f, A))
    return B
end

# The sizes before, along and after the dimension
function _split_sizes(A::AbstractArray, dims::Integer)
    dims > ndims(A) && return (length(A), 1, 1)
    return (prod(size(A)[1:(dims - 1)]), size(A, dims), prod(size(A)[(dims + 1):end]))
end
function _add_cumulated!(::typeof(cumsum), dA, dB, A, B, dims)
    before, n, after = _split_sizes(dB, dims)
    for k in 1:after, i in 1:before
        s = zero(eltype(dB))
        for j in n:-1:1
            at = i + before * ((j - 1) + n * (k - 1))
            s += dB[at]
            dA[at] += s
        end
    end
    return nothing
end
# Without division, which a zero of `A` would forbid: `B[j - 1]` is the product of the entries before `j`, and `s` holds the
# cotangent of the entry `j` from all those that follow
function _add_cumulated!(::typeof(cumprod), dA, dB, A, B, dims)
    before, n, after = _split_sizes(dB, dims)
    for k in 1:after, i in 1:before
        s = zero(eltype(dB))
        for j in n:-1:1
            at = i + before * ((j - 1) + n * (k - 1))
            j == n || (s *= conj(A[at + before]))
            s += dB[at]
            dA[at] += j == 1 ? s : conj(B[at - before]) * s
        end
    end
    return nothing
end
_kept_for_cumulated(::typeof(cumsum), X) = nothing
_kept_for_cumulated(::typeof(cumprod), X) = copy(X)

function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_cumulate)}, ::Type,
        dims::EnzymeCore.Annotation, f::EnzymeCore.Annotation, A::EnzymeCore.Annotation)
    B = _cumulate(dims.val, f.val, A.val)
    dB = make_shadow(B)
    # The program may modify both arrays before the reverse pass
    return _ER.AugmentedReturn(B, dB,
        (dB, _kept_for_cumulated(f.val, A.val), _kept_for_cumulated(f.val, B)))
end
function _ER.reverse(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_cumulate)}, ::Type, (dB, X, B),
        dims::EnzymeCore.Annotation, f::EnzymeCore.Annotation, A::EnzymeCore.Annotation)
    A isa EnzymeCore.Duplicated && _add_cumulated!(f.val, A.dval, dB, X, B, dims.val)
    fill!(dB, zero(eltype(dB)))
    return (nothing, nothing, nothing)
end

#=
 The pairwise reductions of Base, which call themselves. As the other large reductions, the values are reduced from left to
 right: the last bits may differ.
=#

function _reduce_range(f::F, op::O, A, i::Integer, j::Integer) where {F,O}
    i == j && return Base.mapreduce_first(f, op, A[i])
    v = op(f(A[i]), f(A[i + 1]))
    for k in (i + 2):j
        v = op(v, f(A[k]))
    end
    return v
end
# `nothing` when all the entries are missing
function _reduce_present(
        f::F, op::O, itr::Base.SkipMissing, i::Integer, j::Integer) where {F,O}
    A, k = itr.x, i
    while k <= j && ismissing(A[k])
        k += 1
    end
    k > j && return nothing
    v = Base.mapreduce_first(f, op, A[k]::eltype(itr))
    for l in (k + 1):j
        a = A[l]
        ismissing(a) || (v = op(v, f(a)))
    end
    return Some(v)
end

#=
 Floating-point ranges, in reverse mode. Their code looks for a nearby rational start and step, through the bits of the
 numbers. The shadow of the range has one entry for each element, which is `start + (i - 1) * step`.
=#

const _RangeFunction = Union{typeof(Base.range_start_stop_length),
    typeof(Base.range_start_step_length),Colon,Type{LinRange}}
@noinline _float_range(f::_RangeFunction, a::T, b::T, c) where {T<:Base.IEEEFloat} = f(
    a, b, c)
function _range_cotangents(
        ::Union{typeof(Base.range_start_stop_length),Type{LinRange}}, dr)
    n = length(dr)
    start = stop = zero(eltype(dr))
    for i in 1:n
        t = n == 1 ? zero(start) : eltype(dr)(i - 1) / eltype(dr)(n - 1)
        start += (1 - t) * dr[i]
        stop += t * dr[i]
    end
    return (start, stop, nothing)
end
function _range_cotangents(f, dr)
    start = step = zero(eltype(dr))
    for i in 1:length(dr)
        start += dr[i]
        step += (i - 1) * dr[i]
    end
    # `a:step:b` stops before `b`, which does not move the elements
    return (start, step, f isa Colon ? zero(start) : nothing)
end
function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_float_range)}, ::Type,
        f::EnzymeCore.Annotation, args::Vararg{EnzymeCore.Annotation,3})
    r = _float_range(f.val, map(a -> a.val, args)...)
    dr = make_shadow(r)
    return _ER.AugmentedReturn(r, dr, dr)
end
function _ER.reverse(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_float_range)}, ::Type, dr,
        f::EnzymeCore.Annotation, args::Vararg{EnzymeCore.Annotation,3})
    grads = map((a, d) -> a isa EnzymeCore.Active ? d : nothing, args,
        _range_cotangents(f.val, dr))
    fill!(dr, zero(eltype(dr)))
    return (nothing, grads...)
end

_step_of(r) = step(r)
_ER.inactive(::typeof(_step_of), args...) = nothing
# The value is that of Julia, and the derivative that of `r[2] - r[1]`
function _range_step(r::_FloatRange)
    s = _step_of(r)
    length(r) > 1 || return s
    d = r[2] - r[1]
    return s + (d - _without_derivative(d))
end

# `2 .* r`, `r .+ x`: Julia gives another range, whose first and last elements give all the others
const _RangeOperator = Union{typeof(+),typeof(-),typeof(*),typeof(/)}
# A range made of values alone
struct _ConstantRange{R}
    r::R
end
EnzymeCore.EnzymeRules.inactive_type(::Type{<:_ConstantRange}) = true
_operation_on(f::F, a, b) where {F} = _ConstantRange(broadcast(f, a, b))
_ER.inactive(::typeof(_operation_on), args...) = nothing
function _range_operation(f::_RangeOperator, r::_FloatRange, x::Number)
    y = _operation_on(f, r, x)
    n = length(y.r)
    n == 0 && return _range_through(y, zero(eltype(y.r)), zero(eltype(y.r)))
    return _range_through(y, f(r[1], x), f(r[n], x))
end
function _range_operation(f::_RangeOperator, x::Number, r::_FloatRange)
    y = _operation_on(f, x, r)
    n = length(y.r)
    n == 0 && return _range_through(y, zero(eltype(y.r)), zero(eltype(y.r)))
    return _range_through(y, f(x, r[1]), f(x, r[n]))
end
@noinline _range_through(y::_ConstantRange, first, last) = y.r
function _ER.augmented_primal(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_range_through)},
        ::Type, y::EnzymeCore.Annotation, first::EnzymeCore.Annotation,
        last::EnzymeCore.Annotation)
    # By a call, whose rule gives the derivative of the range to a forward mode around this one
    r = _range_through(y.val, first.val, last.val)
    dy = make_shadow(r)
    return _ER.AugmentedReturn(r, dy, dy)
end
function _ER.reverse(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_range_through)}, ::Type, dy,
        y::EnzymeCore.Annotation, first::EnzymeCore.Annotation, last::EnzymeCore.Annotation)
    a, b, _ = _range_cotangents(Base.range_start_stop_length, dy)
    fill!(dy, zero(eltype(dy)))
    return (
        nothing, first isa EnzymeCore.Active ? _value_cotangent(first.val, a) : nothing,
        last isa EnzymeCore.Active ? _value_cotangent(last.val, b) : nothing)
end
@inline function jvp(
        ::typeof(_range_through), xs::Tuple{_ConstantRange,Any,Any}, dxs::Tuple)
    # By a call too, for a forward mode around this one
    y = _range_through(xs...)
    n = max(length(y) - 1, 1)
    a, b = _tangent_or_zero(xs[2], dxs[2]), _tangent_or_zero(xs[3], dxs[3])
    return (y, _range_tangent(y, a, (b - a) / n))
end

#=
 A function called with the elements of a vector: `max(x...)`, `hypot(x...)`, `vcat(xs...)`
=#

const _FOLDED_SPLATS = (max, min, +, *)
function _splat_fold(f::F, x::AbstractVector) where {F}
    isempty(x) && throw(MethodError(f, ()))
    length(x) == 1 && return f(x[1])
    v = x[1]
    for i in 2:length(x)
        v = f(v, x[i])
    end
    return v
end
# `max(a, b, x...)`
function _splat_fold(f::F, first::Tuple{Any,Vararg{Any}}, x::AbstractVector) where {F}
    v = first[1]
    for a in Base.tail(first)
        v = f(v, a)
    end
    length(first) == 1 && isempty(x) && return f(v)
    for i in 1:length(x)
        v = f(v, x[i])
    end
    return v
end

@noinline _splat_hypot(x::Vector{T}) where {T} = hypot(x...)::T
_hypot_partial(h, a) = iszero(h) ? zero(h) : a / h
function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_splat_hypot)}, ::Type,
        x::EnzymeCore.Annotation{<:Vector})
    h = _splat_hypot(x.val)
    return _ER.AugmentedReturn(h, nothing, (h, copy(x.val)))
end
function _ER.reverse(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_splat_hypot)}, dh, (h, a),
        x::EnzymeCore.Annotation{<:Vector})
    if x isa EnzymeCore.Duplicated && dh isa EnzymeCore.Active
        for i in eachindex(a)
            x.dval[i] += dh.val * _hypot_partial(h, a[i])
        end
    end
    return (nothing,)
end
function _hypot_tangent(h, x, dx)
    d = zero(h)
    for i in eachindex(x, dx)
        d += _hypot_partial(h, x[i]) * dx[i]
    end
    return d
end
@inline function jvp(::typeof(_splat_hypot), xs::Tuple{Vector}, dxs::Tuple)
    h = _splat_hypot(xs[1])
    return (h, dxs[1] === nothing ? nothing : _hypot_tangent(h, xs[1], dxs[1]))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(_splat_hypot), xs::Tuple{Vector}, dxs::Tuple) where {B}
    h = _splat_hypot(xs[1])
    dxs[1] === nothing && return (h, nothing)
    return (h,
        TangentBatch(ntuple(b -> _hypot_tangent(h, xs[1], _lane(dxs[1], b)), Val(B))))
end

#=
 `cat(A, B; dims = 3)`: the number of dimensions of the result, `R`, was found by the compiler
=#

@noinline _cat_along(::Type{R}, dims::Int, As::Vararg{Any,N}) where {R,N} = cat(
    As...; dims)::R
_size_along(A::AbstractArray, d::Int) = size(A, d)
_size_along(A::Number, d::Int) = 1
function _cat_block(dY, d::Int, As::Tuple, k::Int)
    before = sum(i -> _size_along(As[i], d), 1:(k - 1); init = 0)
    places = (before + 1):(before + _size_along(As[k], d))
    return view(dY, ntuple(i -> i == d ? places : 1:size(dY, i), Val(ndims(dY)))...)
end
function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_cat_along)}, ::Type,
        R::EnzymeCore.Annotation, dims::EnzymeCore.Annotation,
        As::Vararg{EnzymeCore.Annotation,N}) where {N}
    Y = _cat_along(R.val, dims.val, map(A -> A.val, As)...)
    dY = make_shadow(Y)
    return _ER.AugmentedReturn(Y, dY, dY)
end
function _ER.reverse(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_cat_along)}, ::Type, dY,
        R::EnzymeCore.Annotation, dims::EnzymeCore.Annotation,
        As::Vararg{EnzymeCore.Annotation,N}) where {N}
    vals = map(A -> A.val, As)
    grads = ntuple(Val(N)) do k
        A = As[k]
        if A isa EnzymeCore.Duplicated
            A.dval .+= reshape(_cat_block(dY, dims.val, vals, k), size(A.val))
            nothing
        elseif A isa EnzymeCore.Active
            _value_cotangent(A.val, only(_cat_block(dY, dims.val, vals, k)))
        else
            nothing
        end
    end
    fill!(dY, zero(eltype(dY)))
    return (nothing, nothing, grads...)
end

#=
 `sortslices(A; dims)`: the rows, or the columns, in another order
=#

@noinline _sorted_slices(kw::NamedTuple, A::Matrix) = sortslices(A; kw...)
function _slice_order(kw::NamedTuple, A::Matrix)
    return sortperm(
        collect(eachslice(A; dims = kw.dims)); Base.structdiff(kw, NamedTuple{(:dims,)})...)
end
_slice(A::Matrix, dims::Integer, i::Int) = dims == 1 ? view(A, i, :) : view(A, :, i)
function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_sorted_slices)}, ::Type,
        kw::EnzymeCore.Annotation, A::EnzymeCore.Annotation{<:Matrix})
    Y = _sorted_slices(kw.val, A.val)
    dY = make_shadow(Y)
    return _ER.AugmentedReturn(Y, dY, (dY, _slice_order(kw.val, A.val)))
end
function _ER.reverse(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_sorted_slices)}, ::Type,
        (dY, order), kw::EnzymeCore.Annotation, A::EnzymeCore.Annotation{<:Matrix})
    if A isa EnzymeCore.Duplicated
        for (new, old) in enumerate(order)
            _slice(A.dval, kw.val.dims, old) .+= _slice(dY, kw.val.dims, new)
        end
    end
    fill!(dY, zero(eltype(dY)))
    return (nothing, nothing)
end

#=
 `unique(x)`, in forward mode
=#

function _first_places(x::Vector{T}) where {T}
    seen, places = Set{T}(), Int[]
    for i in eachindex(x)
        x[i] in seen && continue
        push!(seen, x[i])
        push!(places, i)
    end
    return places
end
_ER.inactive(::typeof(_first_places), args...) = nothing
_unique_numbers(x::Vector) = x[_first_places(x)]

#=
 Factorizations in the memory of the matrix: `lu!(A)`, `cholesky!(A)`. They become the factorization of `A`, whose factors
 are then written in `A`, that the result holds.
=#

_check_entries(A) = (LinearAlgebra.LAPACK.chkfinite(A); nothing)
_ER.inactive(::typeof(_check_entries), args...) = nothing
# A singular matrix throws after `A` is written, as in LinearAlgebra
@noinline _lu_unchecked(A::_RealMat) = lu(A; check = false)
function _lu_in_place!(A::_RealMat)
    _check_entries(A)
    F = _lu_unchecked(A)
    copyto!(A, F.factors)
    F.info == 0 || throw(LinearAlgebra.SingularException(F.info))
    return LinearAlgebra.LU{eltype(A),typeof(A),typeof(F.ipiv)}(A, F.ipiv, F.info)
end
function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_lu_unchecked)}, ::Type,
        A::EnzymeCore.Annotation{<:_RealMat})
    F = _lu_unchecked(A.val)
    dF = typeof(F)(zero(F.factors), F.ipiv, F.info)
    # `F` itself: `_lu_in_place!` only reads it
    return _ER.AugmentedReturn(F, dF, (F, dF))
end
function _ER.reverse(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_lu_unchecked)}, ::Type, (F, dF),
        A::EnzymeCore.Annotation{<:_RealMat})
    A isa EnzymeCore.Duplicated && (A.dval .+= _lu_cotangent(F, dF.factors))
    fill!(dF.factors, zero(eltype(dF.factors)))
    return (nothing,)
end
@inline jvp(::typeof(_lu_unchecked), xs::Tuple{_RealMat}, dxs::Tuple) = jvp(lu, xs, dxs)
@inline jvp_batch(b::Val, ::typeof(_lu_unchecked), xs::Tuple{_RealMat}, dxs::Tuple) = jvp_batch(
    b, lu, xs, dxs)

function _write_triangle!(A::AbstractMatrix, F::AbstractMatrix, upper::Bool)
    n = size(A, 1)
    for j in 1:n
        for i in (upper ? 1 : j):(upper ? j : n)
            A[i, j] = F[i, j]
        end
    end
    return nothing
end
_factor_memory(A::StridedMatrix) = A
_factor_memory(A::_RealSymmetricMatrix) = A.data
# The matrix is not modified when it is not positive definite: LinearAlgebra has then written a part of the factor
function _cholesky_in_place!(A::Union{_RealMat,_RealSymmetricMatrix})
    F = cholesky(A)
    D = _factor_memory(A)
    _write_triangle!(D, F.factors, F.uplo == 'U')
    return LinearAlgebra.Cholesky{eltype(D),typeof(D)}(D, F.uplo, F.info)
end

#=
 Cholesky with pivots: that of `A[p, p]`, where the permutation `p` does not move
=#

const _RealPivoted = LinearAlgebra.CholeskyPivoted{<:LinearAlgebra.BlasReal,<:Matrix}
@noinline _cholesky_pivoted(A::_RealMat) = cholesky(A, LinearAlgebra.RowMaximum())
@noinline _solve_pivoted(F::_RealPivoted, B::_RealVecOrMat) = F \ B
_with_factors(F::_RealPivoted, X) = typeof(F)(X, F.uplo, F.piv, F.rank, F.tol, F.info)
_without_pivot(F::_RealPivoted) = LinearAlgebra.Cholesky(F.factors, F.uplo, F.info)

function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_cholesky_pivoted)},
        ::Type, A::EnzymeCore.Annotation{<:_RealMat})
    F = _cholesky_pivoted(A.val)
    dF = _with_factors(F, zero(F.factors))
    return _ER.AugmentedReturn(F, dF, (F, dF))
end
function _ER.reverse(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_cholesky_pivoted)}, ::Type,
        (F, dF), A::EnzymeCore.Annotation{<:_RealMat})
    A isa EnzymeCore.Duplicated &&
        (view(A.dval, F.piv, F.piv) .+= _cholesky_cotangent(_without_pivot(F), dF.factors))
    fill!(dF.factors, zero(eltype(dF.factors)))
    return (nothing,)
end
function _pivoted_tangent(F::_RealPivoted, dA)
    return _with_factors(F, _cholesky_tangent(_without_pivot(F), dA[F.piv, F.piv]).factors)
end

function _ER.augmented_primal(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_solve_pivoted)},
        ::Type, F::EnzymeCore.Annotation{<:_RealPivoted}, B::EnzymeCore.Annotation)
    X = _solve_pivoted(F.val, B.val)
    dX = make_shadow(X)
    return _ER.AugmentedReturn(
        X, dX, (dX, copy(X), _with_factors(F.val, copy(F.val.factors))))
end
function _ER.reverse(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_solve_pivoted)}, ::Type,
        (dX, X, G), F::EnzymeCore.Annotation{<:_RealPivoted}, B::EnzymeCore.Annotation)
    dB = _solve_pivoted(G, dX)
    if F isa EnzymeCore.Duplicated
        _solve_factors_rev!(_without_pivot(F.dval), _without_pivot(G),
            _rows(dB, G.piv), _rows(X, G.piv))
    end
    B isa EnzymeCore.Duplicated && (B.dval .+= dB)
    fill!(dX, zero(eltype(dX)))
    return (nothing, nothing)
end
function _solve_pivoted_tangent(F::_RealPivoted, X, dF, dB)
    R = dB === nothing ? zero(X) : copy(dB)
    if dF !== nothing
        U = F.uplo == 'U' ? triu(F.factors) : Matrix(tril(F.factors)')
        dU = F.uplo == 'U' ? triu(dF.factors) : Matrix(tril(dF.factors)')
        Y = _rows(X, F.piv)
        D = dU' * (U * Y) + U' * (dU * Y)
        ndims(R) == 1 ? (R[F.piv] = R[F.piv] - D) : (R[F.piv, :] = R[F.piv, :] - D)
    end
    return _solve_pivoted(F, R)
end

#=
 The square root of a matrix without structure: `S * dS + dS * S = dA`
=#

@noinline _dense_sqrt(A::_RealMat) = sqrt(A)
# `S * X + X * S = C`
@noinline _sqrt_equation(S::Matrix, C::Matrix) = LinearAlgebra.sylvester(S, S, -C)
_like_factor(S::Matrix, C) = Matrix{eltype(S)}(C)

function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dense_sqrt)}, ::Type,
        A::EnzymeCore.Annotation{<:_RealMat})
    S = _dense_sqrt(A.val)
    dS = make_shadow(S)
    return _ER.AugmentedReturn(S, dS, (copy(S), dS))
end
function _ER.reverse(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_dense_sqrt)}, ::Type, (S, dS),
        A::EnzymeCore.Annotation{<:_RealMat})
    A isa EnzymeCore.Duplicated &&
        (A.dval .+= real(_sqrt_equation(Matrix(S'), Matrix(_natural(dS)))))
    zero_shadow!(dS)
    return (nothing,)
end
_dense_sqrt_tangent(S, dA) = _sqrt_equation(S, _like_factor(S, dA))
function _sqrt_equation_tangent(S, X, dS, dC)
    R = dC === nothing ? zero(X) : _like_factor(X, dC)
    dS === nothing || (R = R - dS * X - X * dS)
    return _sqrt_equation(S, R)
end

for (call, X, tangent) in (
    (:_cholesky_pivoted, :(Tuple{_RealMat}), :((y, xs, d) -> _pivoted_tangent(y, d[1]))),
    (:_solve_pivoted, :(Tuple{_RealPivoted,_RealVecOrMat}),
        :((y, xs, d) -> _solve_pivoted_tangent(xs[1], y, d[1], d[2]))),
    (:_dense_sqrt, :(Tuple{_RealMat}), :((y, xs, d) -> _dense_sqrt_tangent(y, d[1]))),
    (:_sqrt_equation, :(Tuple{Matrix,Matrix}),
        :((y, xs, d) -> _sqrt_equation_tangent(xs[1], y, d[1], d[2]))))
    @eval begin
        @inline function jvp(::typeof($call), xs::$X, dxs::Tuple)
            y = $call(xs...)
            all(isnothing, dxs) && return (y, nothing)
            return (y, to_tangent(y, $tangent(y, xs, dxs)))
        end
        @inline function jvp_batch(
                ::Val{B}, ::typeof($call), xs::$X, dxs::Tuple) where {B}
            y = $call(xs...)
            all(isnothing, dxs) && return (y, nothing)
            return (y,
                TangentBatch(ntuple(
                    b -> to_tangent(y, $tangent(y, xs, _extract_lane(dxs, b))), Val(B))))
        end
    end
end

# The result of a loop, in the type of array that the broadcast of a package gives (`SizedVector` of StaticArrays)
_loop_in(::Type{R}, loop::L, bc) where {R,L} = R(loop(bc))::R

#=
 The calls that these functions replace
=#

const _BASE_CALLS = _functions([
    Base.range_start_stop_length, Base.range_start_step_length, Colon(), Base.unsafe_getindex,
    step, Base.Broadcast.broadcasted, LinRange, first, last, *, /,
    cumsum, cumprod, cumsum!, cumprod!, cat, sortslices, unique,
    LinearAlgebra.lu!, LinearAlgebra.cholesky!, LinearAlgebra.cholesky, sqrt, \])

# `Union{}`, the type of a value that is never made, is below all the types
function _has_type(T::TypeRef, S::TypeRef)
    T.type isa Type && T.type !== Union{} && T.type <: S.type
end
function _is_float_array(T::TypeRef)
    _has_type(T, TypeRef(Array{<:_FloatNumber})) &&
        Base.isconcretetype(T.type)
end
function _is_strided_floats(T::TypeRef)
    return _has_type(T, TypeRef(StridedArray{<:_FloatNumber})) &&
           Base.isconcretetype(T.type)
end
function _range_call(f::FuncRef, types::TypeList)::Symbol
    n = length(types)
    is_range(T) = _has_type(T, TypeRef(_FloatRange)) && Base.isconcretetype(T.type)
    is_float(T) = _has_type(T, TypeRef(Base.IEEEFloat)) && Base.isconcretetype(T.type)
    is_number(T) = is_float(T) || _has_type(T, TypeRef(Base.BitInteger))
    if n == 3 && (f.f === Base.range_start_stop_length ||
        f.f === Base.range_start_step_length || f.f === LinRange || f.f isa Colon)
        third = f.f isa Colon ? types[1] : TypeRef(Integer)
        return is_float(types[1]) && types[1].type === types[2].type &&
               _has_type(types[3], third) ? :range : :none
    elseif f.f === Base.unsafe_getindex
        return n == 2 && is_range(types[1]) && _has_type(types[2], TypeRef(Integer)) ?
               :range_element : :none
    elseif (f.f === first || f.f === last) && n == 1 &&
           _has_type(types[1], TypeRef(LinRange))
        return !is_range(types[1]) ? :none : f.f === first ? :range_first : :range_last
    elseif f.f === step
        return n == 1 && is_range(types[1]) ? :range_step : :none
    elseif f.f === Base.Broadcast.broadcasted && n == 4
        a, b = types[3], types[4]
        return _has_type(types[1], TypeRef(Base.Broadcast.DefaultArrayStyle{1})) &&
               _has_type(types[2], TypeRef(_RangeOperator)) &&
               (is_range(a) && is_number(b) ||
                is_number(a) && is_range(b) && types[2].type !== typeof(/)) ?
               :range_operation : :none
    elseif n == 2 && (f.f === (*) || f.f === (/))
        a, b = types
        return is_range(a) && is_number(b) || f.f === (*) && is_number(a) && is_range(b) ?
               :range_product : :none
    end
    return :none
end
# Which of these functions replaces the call, `:none` for another call. The types may still be variables when this is asked
# (`should_block_inlining`).
function _base_call(f::FuncRef, types::TypeList, forward::Bool)::Symbol
    n = length(types)
    if f.f === Core.kwcall
        n >= 3 && !forward || return :none
        K, G = types[1], types[2]
        _has_type(K, TypeRef(NamedTuple)) && Base.isconcretetype(K.type) &&
            hasfield(K.type, :dims) &&
            fieldtype(K.type, :dims) === Int || return :none
        only_dims = fieldcount(K.type) == 1
        if G.type === typeof(cumsum) || G.type === typeof(cumprod)
            return only_dims && n == 3 && _is_strided_floats(types[3]) ? :cumulate : :none
        elseif G.type === typeof(cumsum!) || G.type === typeof(cumprod!)
            return only_dims && n == 4 && _is_float_array(types[3]) &&
                   types[3].type === types[4].type ? :cumulate! : :none
        elseif G.type === typeof(cat)
            arrays = types[3:n]
            return only_dims && any(_is_float_array, arrays) &&
                   all(T -> _has_type(T, TypeRef(Union{Array{<:Number},Number})), arrays) ?
                   :cat :
                   :none
        elseif G.type === typeof(sortslices)
            return n == 3 && _is_float_array(types[3]) &&
                   _has_type(types[3], TypeRef(Matrix)) ?
                   :sortslices : :none
        end
        return :none
    end
    f in _BASE_CALLS || return :none
    A = n == 0 ? TypeRef(Nothing) : types[1]
    of_range = _range_call(f, types)
    # Forward mode has its own rules for the others
    of_range === :none ||
        return !forward || of_range === :range_operation || of_range === :range_product ?
               of_range : :none
    if f.f === cumsum || f.f === cumprod
        return !forward && n == 1 && _is_strided_floats(A) &&
               _has_type(A, TypeRef(AbstractVector)) ? :cumulate :
               :none
    elseif f.f === cumsum! || f.f === cumprod!
        return !forward && n == 2 && _is_float_array(A) && _has_type(A, TypeRef(Vector)) &&
               types[2].type === A.type ? :cumulate! : :none
    elseif f.f === unique
        return forward && n == 1 && _is_float_array(A) && _has_type(A, TypeRef(Vector)) ?
               :unique :
               :none
    elseif f.f === \
        return n == 2 && _has_type(A, TypeRef(_RealPivoted)) &&
               _has_type(types[2], TypeRef(_RealVecOrMat)) ?
               :solve_pivoted : :none
    end
    is_dense = _has_type(A, TypeRef(StridedMatrix{<:LinearAlgebra.BlasReal}))
    if f.f === sqrt
        return n == 1 && is_dense ? :sqrt : :none
    elseif f.f === LinearAlgebra.cholesky
        return n == 2 && is_dense && types[2].type === LinearAlgebra.RowMaximum ?
               :cholesky_pivoted : :none
    elseif f.f === LinearAlgebra.lu!
        return !forward && is_dense &&
               (n == 1 || n == 2 && types[2].type === LinearAlgebra.RowMaximum) ? :lu! :
               :none
    elseif f.f === LinearAlgebra.cholesky!
        return (is_dense || _has_type(A, TypeRef(_RealSymmetric))) &&
               (n == 1 || n == 2 && types[2].type === LinearAlgebra.NoPivot) ? :cholesky! :
               :none
    end
    return :none
end
