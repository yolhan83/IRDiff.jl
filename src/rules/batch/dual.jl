#=============================================================================
 Register-only `_BatchDual{B,T}` for single-pass fused CPU broadcast & reductions
=============================================================================#

struct _BatchDual{B,T<:Real} <: Real
    val::T
    derivs::NTuple{B,T}
end

@inline function _BatchDual(
        val::T, derivs::Tuple{S,Vararg{S,N}}) where {N,T<:Real,S<:Real}
    PT = promote_type(T, S)
    B = N + 1
    return _BatchDual{B,PT}(
        convert(PT, val), ntuple(i -> convert(PT, @inbounds(derivs[i])), Val(B)))
end

function Base.promote_rule(
        ::Type{_BatchDual{B,T}}, ::Type{S}) where {B,T<:Real,S<:Real}
    return _BatchDual{B,promote_type(T, S)}
end
function Base.promote_rule(
        ::Type{_BatchDual{B,T}}, ::Type{_BatchDual{B,S}}) where {B,T<:Real,S<:Real}
    return _BatchDual{B,promote_type(T, S)}
end
function Base.promote_rule(
        ::Type{_BatchDual{B,T}}, ::Type{_ScalarDual{S}}) where {B,T<:Real,S<:Real}
    return _BatchDual{B,promote_type(T, _ScalarDual{S})}
end
function Base.promote_rule(
        ::Type{_ScalarDual{S}}, ::Type{_BatchDual{B,T}}) where {B,T<:Real,S<:Real}
    return _BatchDual{B,promote_type(T, _ScalarDual{S})}
end

@inline Base.convert(::Type{_BatchDual{B,T}}, x::Real) where {B,T<:Real} = _BatchDual{B,T}(
    convert(T, x), ntuple(_ -> zero(T), Val(B)))
@inline Base.convert(
::Type{_BatchDual{B,T}}, d::_BatchDual{B,T}) where {B,T<:Real} = d
@inline Base.convert(
::Type{_BatchDual{B,T}}, d::_BatchDual{B,S}) where {B,T<:Real,S<:Real} = _BatchDual{B,T}(
    convert(T, d.val), ntuple(i -> convert(T, @inbounds(d.derivs[i])), Val(B)))

@inline _BatchDual{B,T}(x::Real) where {B,T<:Real} = convert(_BatchDual{B,T}, x)
@inline _BatchDual{B,T}(x::_BatchDual{B,T}) where {B,T<:Real} = x

for T in (:Float16, :Float32, :Float64)
    @eval @inline Base.$T(d::_BatchDual{B}) where {B} = _BatchDual{B,$T}(
        $T(d.val), ntuple(i -> $T(@inbounds(d.derivs[i])), Val(B)))
end

@inline Base.float(d::_BatchDual{B}) where {B} = _BatchDual(
    float(d.val), ntuple(i -> float(@inbounds(d.derivs[i])), Val(B)))
@inline Base.zero(::Type{_BatchDual{B,T}}) where {B,T<:Real} = _BatchDual{B,T}(
    zero(T), ntuple(_ -> zero(T), Val(B)))
@inline Base.one(::Type{_BatchDual{B,T}}) where {B,T<:Real} = _BatchDual{B,T}(
    one(T), ntuple(_ -> zero(T), Val(B)))
@inline Base.zero(d::_BatchDual) = zero(typeof(d))
@inline Base.one(d::_BatchDual) = one(typeof(d))
@inline Base.conj(d::_BatchDual) = d
@inline Base.real(d::_BatchDual) = d
@inline Base.imag(d::_BatchDual{B,T}) where {B,T<:Real} = zero(_BatchDual{B,T})
@inline Base.typemax(::Type{_BatchDual{B,T}}) where {B,T<:Real} = _BatchDual{B,T}(
    typemax(T), ntuple(_ -> zero(T), Val(B)))
@inline Base.typemin(::Type{_BatchDual{B,T}}) where {B,T<:Real} = _BatchDual{B,T}(
    typemin(T), ntuple(_ -> zero(T), Val(B)))

@inline _dual_primal(d::_BatchDual) = _dual_primal(d.val)
@inline _is_zero_deriv(d::_BatchDual) = _is_zero_deriv(d.val) &&
                                        all(_is_zero_deriv, d.derivs)
@inline _is_finite_deriv(d::_BatchDual) = _is_finite_deriv(d.val) &&
                                          all(_is_finite_deriv, d.derivs)

@noinline _throw_batch_mismatch(B1::Int, B2::Int) = throw(
    DimensionMismatch("IRDiff: mismatched `_BatchDual` batch sizes ($B1 vs $B2)"))

# Comparisons & predicates (branch on primal `.val`, zero ambiguity with `_ScalarDual` / Base)
for op in (:<, :<=, :(==), :isless)
    @eval begin
        @inline Base.$op(a::_BatchDual, b::_BatchDual) = $op(a.val, b.val)
        @inline Base.$op(a::_BatchDual, b::Real) = $op(a.val, b)
        @inline Base.$op(a::Real, b::_BatchDual) = $op(a, b.val)
        @inline Base.$op(a::_BatchDual, b::_ScalarDual) = $op(a.val, b)
        @inline Base.$op(a::_ScalarDual, b::_BatchDual) = $op(a, b.val)
    end
end
@inline Base.:(==)(a::_BatchDual, b::AbstractIrrational) = a.val == b
@inline Base.:(==)(a::AbstractIrrational, b::_BatchDual) = a == b.val
@inline Base.isequal(a::_BatchDual, b::_BatchDual) = isequal(a.val, b.val)
@inline Base.isless(a::_BatchDual, b::AbstractFloat) = isless(a.val, b)
@inline Base.isless(a::AbstractFloat, b::_BatchDual) = isless(a, b.val)
@inline Base.isfinite(d::_BatchDual) = isfinite(d.val)
@inline Base.isnan(d::_BatchDual) = isnan(d.val)
@inline Base.isinf(d::_BatchDual) = isinf(d.val)
@inline Base.signbit(d::_BatchDual) = signbit(d.val)
@inline Base.iszero(d::_BatchDual) = iszero(d.val)
@inline Base.isone(d::_BatchDual) = isone(d.val)

# Arithmetic helpers for `_BatchDual` + constant `Real` (also used to disambiguate `_ScalarDual`)
@inline _bd_add_r(a::_BatchDual{B}, b) where {B} = _BatchDual(a.val + b, a.derivs)
@inline _bd_r_add(a, b::_BatchDual{B}) where {B} = _BatchDual(a + b.val, b.derivs)
@inline _bd_sub_r(a::_BatchDual{B}, b) where {B} = _BatchDual(a.val - b, a.derivs)
@inline _bd_r_sub(a, b::_BatchDual{B}) where {B} = _BatchDual(
    a - b.val, ntuple(i -> -@inbounds(b.derivs[i]), Val(B)))
@inline _bd_mul_r(a::_BatchDual{B}, b) where {B} = _BatchDual(
    a.val * b, ntuple(i -> @inbounds(a.derivs[i]) * b, Val(B)))
@inline _bd_r_mul(a, b::_BatchDual{B}) where {B} = _BatchDual(
    a * b.val, ntuple(i -> a * @inbounds(b.derivs[i]), Val(B)))
@inline _bd_div_r(a::_BatchDual{B}, b) where {B} = _BatchDual(
    a.val / b, ntuple(i -> @inbounds(a.derivs[i]) / b, Val(B)))
@inline function _bd_r_div(a, b::_BatchDual{B}) where {B}
    q = a / b.val
    c = -q / b.val
    return _BatchDual(q, ntuple(i -> c * @inbounds(b.derivs[i]), Val(B)))
end

@inline Base.:+(d::_BatchDual) = d
@inline Base.:-(d::_BatchDual{B}) where {B} = _BatchDual(
    -d.val, ntuple(i -> -@inbounds(d.derivs[i]), Val(B)))

@inline Base.:+(a::_BatchDual{B}, b::_BatchDual{B}) where {B} = _BatchDual(
    a.val + b.val, ntuple(i -> @inbounds(a.derivs[i]) + @inbounds(b.derivs[i]), Val(B)))
@inline Base.:+(a::_BatchDual{B1}, b::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)
@inline Base.:+(a::_BatchDual, b::Real) = _bd_add_r(a, b)
@inline Base.:+(a::Real, b::_BatchDual) = _bd_r_add(a, b)
@inline Base.:+(a::_BatchDual, b::_ScalarDual) = _bd_add_r(a, b)
@inline Base.:+(a::_ScalarDual, b::_BatchDual) = _bd_r_add(a, b)

@inline Base.:-(a::_BatchDual{B}, b::_BatchDual{B}) where {B} = _BatchDual(
    a.val - b.val, ntuple(i -> @inbounds(a.derivs[i]) - @inbounds(b.derivs[i]), Val(B)))
@inline Base.:-(a::_BatchDual{B1}, b::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)
@inline Base.:-(a::_BatchDual, b::Real) = _bd_sub_r(a, b)
@inline Base.:-(a::Real, b::_BatchDual) = _bd_r_sub(a, b)
@inline Base.:-(a::_BatchDual, b::_ScalarDual) = _bd_sub_r(a, b)
@inline Base.:-(a::_ScalarDual, b::_BatchDual) = _bd_r_sub(a, b)

@inline Base.:*(a::_BatchDual{B}, b::_BatchDual{B}) where {B} = _BatchDual(
    a.val * b.val,
    ntuple(i -> @inbounds(a.derivs[i]) * b.val + a.val * @inbounds(b.derivs[i]), Val(B)))
@inline Base.:*(a::_BatchDual{B1}, b::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)
@inline Base.:*(a::_BatchDual, b::Real) = _bd_mul_r(a, b)
@inline Base.:*(a::Real, b::_BatchDual) = _bd_r_mul(a, b)
@inline Base.:*(a::_BatchDual, b::_ScalarDual) = _bd_mul_r(a, b)
@inline Base.:*(a::_ScalarDual, b::_BatchDual) = _bd_r_mul(a, b)

@inline function Base.:/(a::_BatchDual{B}, b::_BatchDual{B}) where {B}
    q = a.val / b.val
    return _BatchDual(q,
        ntuple(i -> (@inbounds(a.derivs[i]) - q * @inbounds(b.derivs[i])) / b.val, Val(B)))
end
@inline Base.:/(a::_BatchDual{B1}, b::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)
@inline Base.:/(a::_BatchDual, b::Real) = _bd_div_r(a, b)
@inline Base.:/(a::Real, b::_BatchDual) = _bd_r_div(a, b)
@inline Base.:/(a::_BatchDual, b::_ScalarDual) = _bd_div_r(a, b)
@inline Base.:/(a::_ScalarDual, b::_BatchDual) = _bd_r_div(a, b)

@inline Base.:\(a::_BatchDual{B}, b::_BatchDual{B}) where {B} = b / a
@inline Base.:\(a::_BatchDual{B1}, b::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)
@inline Base.:\(a::Real, b::_BatchDual) = b / a
@inline Base.:\(a::_BatchDual, b::Real) = b / a
@inline Base.:\(a::_ScalarDual, b::_BatchDual) = b / a
@inline Base.:\(a::_BatchDual, b::_ScalarDual) = b / a

@inline function Base.fma(
        a::_BatchDual{B}, b::_BatchDual{B}, c::_BatchDual{B}) where {B}
    v = fma(a.val, b.val, c.val)
    return _BatchDual(v,
        ntuple(
            i -> muladd(a.val, @inbounds(b.derivs[i]),
                muladd(b.val, @inbounds(a.derivs[i]), @inbounds(c.derivs[i]))),
            Val(B)))
end
@inline function Base.muladd(
        a::_BatchDual{B}, b::_BatchDual{B}, c::_BatchDual{B}) where {B}
    v = muladd(a.val, b.val, c.val)
    return _BatchDual(v,
        ntuple(
            i -> muladd(a.val, @inbounds(b.derivs[i]),
                muladd(b.val, @inbounds(a.derivs[i]), @inbounds(c.derivs[i]))),
            Val(B)))
end

@inline function _bd_rem_r(a::_BatchDual{B}, b) where {B}
    v = rem(a.val, b)
    return _BatchDual(v, ntuple(i -> oftype(v, @inbounds(a.derivs[i])), Val(B)))
end
@inline function _bd_r_rem(a, b::_BatchDual{B}) where {B}
    v = rem(a, b.val)
    q = _scalar_rem_quot(a, b.val, v)
    return _BatchDual(v, ntuple(i -> oftype(v, -q * @inbounds(b.derivs[i])), Val(B)))
end
@inline function Base.rem(a::_BatchDual{B}, b::_BatchDual{B}) where {B}
    v = rem(a.val, b.val)
    q = _scalar_rem_quot(a.val, b.val, v)
    return _BatchDual(v,
        ntuple(
            i -> oftype(v, @inbounds(a.derivs[i]) - q * @inbounds(b.derivs[i])), Val(B)))
end
@inline Base.rem(a::_BatchDual{B1}, b::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)
@inline Base.rem(a::_BatchDual, b::Real) = _bd_rem_r(a, b)
@inline Base.rem(a::Real, b::_BatchDual) = _bd_r_rem(a, b)
@inline Base.rem(a::_BatchDual, b::_ScalarDual) = _bd_rem_r(a, b)
@inline Base.rem(a::_ScalarDual, b::_BatchDual) = _bd_r_rem(a, b)

@inline function _bd_mod_r(a::_BatchDual{B}, b) where {B}
    v = mod(a.val, b)
    return _BatchDual(v, ntuple(i -> oftype(v, @inbounds(a.derivs[i])), Val(B)))
end
@inline function _bd_r_mod(a, b::_BatchDual{B}) where {B}
    v = mod(a, b.val)
    q = _scalar_mod_quot(a, b.val, v)
    return _BatchDual(v, ntuple(i -> oftype(v, -q * @inbounds(b.derivs[i])), Val(B)))
end
@inline function Base.mod(a::_BatchDual{B}, b::_BatchDual{B}) where {B}
    v = mod(a.val, b.val)
    q = _scalar_mod_quot(a.val, b.val, v)
    return _BatchDual(v,
        ntuple(
            i -> oftype(v, @inbounds(a.derivs[i]) - q * @inbounds(b.derivs[i])), Val(B)))
end
@inline Base.mod(a::_BatchDual{B1}, b::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)
@inline Base.mod(a::_BatchDual, b::Real) = _bd_mod_r(a, b)
@inline Base.mod(a::Real, b::_BatchDual) = _bd_r_mod(a, b)
@inline Base.mod(a::_BatchDual, b::_ScalarDual) = _bd_mod_r(a, b)
@inline Base.mod(a::_ScalarDual, b::_BatchDual) = _bd_r_mod(a, b)

@inline Base.flipsign(d::_BatchDual, y::Real) = signbit(y) ? -d : d
@inline Base.flipsign(x::Real, d::_BatchDual) = flipsign(x, _dual_primal(d))
for T in (:Float16, :Float32, :Float64, :Signed)
    @eval @inline Base.flipsign(x::$T, d::_BatchDual) = flipsign(x, _dual_primal(d))
end
for A in (:_BatchDual, :_ScalarDual), B in (:_BatchDual, :_ScalarDual)
    A === B === :_ScalarDual && continue
    @eval @inline Base.flipsign(d::$A, y::$B) = signbit(y) ? -d : d
end
@inline Base.rem2pi(d::_BatchDual, r::RoundingMode) = _BatchDual(rem2pi(d.val, r), d.derivs)
@inline Base.mod2pi(d::_BatchDual) = _BatchDual(mod2pi(d.val), d.derivs)
@inline Base.ldexp(d::_BatchDual, n::Integer) = _BatchDual(
    ldexp(d.val, n), map(x -> ldexp(x, n), d.derivs))
@inline Base.round(::Type{T}, d::_BatchDual, r::RoundingMode) where {T<:Integer} = round(
    T, d.val, r)
@inline _constant_dual(::Val{B}, q) where {B} = _BatchDual(q, ntuple(_ -> zero(q), Val(B)))
@inline Base.div(a::_BatchDual{B}, b::_BatchDual{B}, r::RoundingMode) where {B} = _constant_dual(
    Val(B), div(a.val, b.val, r))
@inline Base.div(a::_BatchDual{B1}, b::_BatchDual{B2}, ::RoundingMode) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)
for S in (:Real, :_ScalarDual)
    @eval @inline Base.div(a::_BatchDual{B}, b::$S, r::RoundingMode) where {B} = _constant_dual(
        Val(B), div(a.val, b, r))
    @eval @inline Base.div(a::$S, b::_BatchDual{B}, r::RoundingMode) where {B} = _constant_dual(
        Val(B), div(a, b.val, r))
end
@inline Base.floor(d::_BatchDual{B,T}) where {B,T<:Real} = _BatchDual{B,T}(
    floor(d.val), ntuple(_ -> zero(T), Val(B)))
@inline Base.ceil(d::_BatchDual{B,T}) where {B,T<:Real} = _BatchDual{B,T}(
    ceil(d.val), ntuple(_ -> zero(T), Val(B)))
@inline Base.trunc(d::_BatchDual{B,T}) where {B,T<:Real} = _BatchDual{B,T}(
    trunc(d.val), ntuple(_ -> zero(T), Val(B)))
@inline Base.round(d::_BatchDual{B,T}) where {B,T<:Real} = _BatchDual{B,T}(
    round(d.val), ntuple(_ -> zero(T), Val(B)))

for R in (RoundingMode{:ToZero}, RoundingMode{:Down}, RoundingMode{:Up},
    RoundingMode{:Nearest}, RoundingMode{:FromZero},
    RoundingMode{:NearestTiesAway}, RoundingMode{:NearestTiesUp})
    @eval begin
        @inline Base.round(d::_BatchDual{B,T}, r::$R) where {B,T<:Real} = _BatchDual{B,T}(
            round(d.val, r), ntuple(_ -> zero(T), Val(B)))
        @inline function Base.rem(a::_BatchDual{B}, b::_BatchDual{B}, r::$R) where {B}
            v = rem(a.val, b.val, r)
            q = _scalar_rem_quot(a.val, b.val, v)
            return _BatchDual(v,
                ntuple(
                    i -> oftype(v, @inbounds(a.derivs[i]) - q * @inbounds(b.derivs[i])),
                    Val(B)))
        end
        @inline Base.rem(
        a::_BatchDual{B1}, b::_BatchDual{B2}, r::$R) where {B1,B2} = _throw_batch_mismatch(
            B1, B2)
        @inline function Base.rem(a::_BatchDual{B}, b::Real, r::$R) where {B}
            v = rem(a.val, b, r)
            return _BatchDual(v, ntuple(i -> oftype(v, @inbounds(a.derivs[i])), Val(B)))
        end
        @inline function Base.rem(a::Real, b::_BatchDual{B}, r::$R) where {B}
            v = rem(a, b.val, r)
            q = _scalar_rem_quot(a, b.val, v)
            return _BatchDual(
                v, ntuple(i -> oftype(v, -q * @inbounds(b.derivs[i])), Val(B)))
        end
        @inline function Base.rem(a::_BatchDual{B}, b::_ScalarDual, r::$R) where {B}
            v = rem(a.val, b, r)
            return _BatchDual(v, ntuple(i -> oftype(v, @inbounds(a.derivs[i])), Val(B)))
        end
        @inline function Base.rem(a::_ScalarDual, b::_BatchDual{B}, r::$R) where {B}
            v = rem(a, b.val, r)
            q = _scalar_rem_quot(a, b.val, v)
            return _BatchDual(
                v, ntuple(i -> oftype(v, -q * @inbounds(b.derivs[i])), Val(B)))
        end
    end
end

# Powers
@inline _bscale_derivs(c, ds::NTuple{B,Any}) where {B} = map(Base.Fix1(*, c), ds)
@inline function Base.:^(d::_BatchDual{B,T}, n::Integer) where {B,T<:Real}
    if n == 0
        return _BatchDual{B,T}(one(T), ntuple(_ -> zero(T), Val(B)))
    elseif n == 1
        return d
    else
        v = d.val^n
        c = T(n) * (d.val^(n - 1))
        return _BatchDual(v, _bscale_derivs(c, d.derivs))
    end
end
@inline function Base.literal_pow(
        ::typeof(^), d::_BatchDual{B,T}, ::Val{N}) where {B,T<:Real,N}
    if N == 0
        return _BatchDual{B,T}(one(T), ntuple(_ -> zero(T), Val(B)))
    elseif N == 1
        return d
    elseif N == 2
        c2 = T(2) * d.val
        return _BatchDual(d.val * d.val, _bscale_derivs(c2, d.derivs))
    else
        v = Base.literal_pow(^, d.val, Val(N))
        cn = T(N) * Base.literal_pow(^, d.val, Val(N - 1))
        return _BatchDual(v, _bscale_derivs(cn, d.derivs))
    end
end
@inline function _bdual_power(d::_BatchDual{B,T}, p) where {B,T<:Real}
    v = d.val^p
    z = iszero(d.val)
    safe_x = ifelse(z, one(T), d.val)
    c = ifelse(z, isone(p) ? one(v) : zero(v), oftype(v, p * (safe_x^(p - 1))))
    return _BatchDual(v, ntuple(i -> oftype(v, c * @inbounds(d.derivs[i])), Val(B)))
end
@inline function _bdual_r_power(a, d::_BatchDual{B,T}) where {B,T<:Real}
    v = a^d.val
    fa = float(a)
    pos = fa > 0
    safe_a = ifelse(pos, fa, one(fa))
    c = ifelse(pos, v * log(safe_a), zero(v))
    return _BatchDual(v, ntuple(i -> c * @inbounds(d.derivs[i]), Val(B)))
end
@inline Base.:^(d::_BatchDual, p::Real) = _bdual_power(d, p)
@inline Base.:^(d::_BatchDual, p::Rational) = _bdual_power(d, p)
@inline Base.:^(d::_BatchDual, p::_ScalarDual) = _bdual_power(d, p)
@inline Base.:^(::Irrational{:ℯ}, d::_BatchDual) = exp(d)
@inline Base.:^(a::Real, d::_BatchDual) = _bdual_r_power(a, d)
@inline Base.:^(a::_ScalarDual, d::_BatchDual) = _bdual_r_power(a, d)
@inline function Base.:^(a::_BatchDual{B,T}, b::_BatchDual{B,S}) where {B,T<:Real,S<:Real}
    v = a.val^b.val
    PT = promote_type(T, S)
    za = iszero(a.val)
    posa = a.val > 0
    safe_a_pow = ifelse(za, one(PT), PT(a.val))
    safe_a_log = ifelse(posa, PT(a.val), one(PT))
    c1 = ifelse(za, zero(v), oftype(v, b.val * (safe_a_pow^(b.val - 1))))
    c2 = ifelse(posa, oftype(v, v * log(safe_a_log)), zero(v))
    return _BatchDual(v,
        ntuple(i -> c1 * @inbounds(a.derivs[i]) + c2 * @inbounds(b.derivs[i]), Val(B)))
end
@inline Base.:^(a::_BatchDual{B1}, b::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)

# Elementary unary math (primal and scalar derivative evaluated ONCE per element)
for f in _SCALAR_UNARY_FUNCS
    fname = nameof(f)
    if f in _SCALAR_SINGULAR_UNARY_FUNCS
        @eval @inline function Base.$fname(d::_BatchDual{B}) where {B}
            v, dv = value_and_deriv($f, d.val)
            return _BatchDual(v,
                ntuple(i -> _singular_product(dv, @inbounds(d.derivs[i])), Val(B)))
        end
    else
        @eval @inline function Base.$fname(d::_BatchDual{B}) where {B}
            v, dv = value_and_deriv($f, d.val)
            return _BatchDual(v, ntuple(i -> dv * @inbounds(d.derivs[i]), Val(B)))
        end
    end
end

@inline function Base.atan(y::_BatchDual{B}, x::_BatchDual{B}) where {B}
    py, px = _scalar_atan2_partials(y.val, x.val)
    return _BatchDual(atan(y.val, x.val),
        ntuple(i -> py * @inbounds(y.derivs[i]) + px * @inbounds(x.derivs[i]), Val(B)))
end
@inline Base.atan(y::_BatchDual{B1}, x::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)
@inline function _bd_atan_r(y::_BatchDual{B}, x) where {B}
    py, _ = _scalar_atan2_partials(y.val, x)
    return _BatchDual(atan(y.val, x), ntuple(i -> py * @inbounds(y.derivs[i]), Val(B)))
end
@inline function _bd_r_atan(y, x::_BatchDual{B}) where {B}
    _, px = _scalar_atan2_partials(y, x.val)
    return _BatchDual(atan(y, x.val), ntuple(i -> px * @inbounds(x.derivs[i]), Val(B)))
end
@inline Base.atan(y::_BatchDual, x::Real) = _bd_atan_r(y, x)
@inline Base.atan(y::Real, x::_BatchDual) = _bd_r_atan(y, x)
@inline Base.atan(y::_BatchDual, x::_ScalarDual) = _bd_atan_r(y, x)
@inline Base.atan(y::_ScalarDual, x::_BatchDual) = _bd_r_atan(y, x)

@inline function Base.hypot(x::_BatchDual{B}, y::_BatchDual{B}) where {B}
    h, px, py = _scalar_hypot_partials(x.val, y.val)
    return _BatchDual(h,
        ntuple(i -> px * @inbounds(x.derivs[i]) + py * @inbounds(y.derivs[i]), Val(B)))
end
@inline Base.hypot(x::_BatchDual{B1}, y::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)
@inline function _bd_hypot_r(x::_BatchDual{B}, y) where {B}
    h, px, _ = _scalar_hypot_partials(x.val, y)
    return _BatchDual(h, ntuple(i -> px * @inbounds(x.derivs[i]), Val(B)))
end
@inline function _bd_r_hypot(x, y::_BatchDual{B}) where {B}
    h, _, py = _scalar_hypot_partials(x, y.val)
    return _BatchDual(h, ntuple(i -> py * @inbounds(y.derivs[i]), Val(B)))
end
@inline Base.hypot(x::_BatchDual, y::Real) = _bd_hypot_r(x, y)
@inline Base.hypot(x::Real, y::_BatchDual) = _bd_r_hypot(x, y)
@inline Base.hypot(x::_BatchDual, y::_ScalarDual) = _bd_hypot_r(x, y)
@inline Base.hypot(x::_ScalarDual, y::_BatchDual) = _bd_r_hypot(x, y)

@inline function Base.abs(d::_BatchDual{B}) where {B}
    v = abs(d.val)
    z = iszero(d.val)
    s = sign(d.val)
    return _BatchDual(v,
        ntuple(i -> ifelse(z, zero(v), s * @inbounds(d.derivs[i])), Val(B)))
end
@inline function Base.abs2(d::_BatchDual{B}) where {B}
    c = 2 * d.val
    return _BatchDual(abs2(d.val), ntuple(i -> c * @inbounds(d.derivs[i]), Val(B)))
end
@inline Base.sign(d::_BatchDual{B,T}) where {B,T<:Real} = _BatchDual{B,T}(
    sign(d.val), ntuple(_ -> zero(T), Val(B)))

@inline function Base.max(a::_BatchDual{B}, b::_BatchDual{B}) where {B}
    y = max(a.val, b.val)
    gt = a.val > b.val
    lt = a.val < b.val
    return _BatchDual(y,
        ntuple(Val(B)) do i
            dai = oftype(y, @inbounds(a.derivs[i]))
            dbi = oftype(y, @inbounds(b.derivs[i]))
            ifelse(gt, dai, ifelse(lt, dbi, dai / 2 + dbi / 2))
        end)
end
@inline Base.max(a::_BatchDual{B1}, b::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)
@inline function _bd_max_r(a::_BatchDual{B}, b) where {B}
    y = max(a.val, b)
    gt = a.val > b
    lt = a.val < b
    return _BatchDual(y,
        ntuple(Val(B)) do i
            dai = oftype(y, @inbounds(a.derivs[i]))
            ifelse(gt, dai, ifelse(lt, zero(y), dai / 2))
        end)
end
@inline function _bd_r_max(a, b::_BatchDual{B}) where {B}
    y = max(a, b.val)
    gt = a > b.val
    lt = a < b.val
    return _BatchDual(y,
        ntuple(Val(B)) do i
            dbi = oftype(y, @inbounds(b.derivs[i]))
            ifelse(gt, zero(y), ifelse(lt, dbi, dbi / 2))
        end)
end
@inline Base.max(a::_BatchDual, b::Real) = _bd_max_r(a, b)
@inline Base.max(a::Real, b::_BatchDual) = _bd_r_max(a, b)
@inline Base.max(a::_BatchDual, b::_ScalarDual) = _bd_max_r(a, b)
@inline Base.max(a::_ScalarDual, b::_BatchDual) = _bd_r_max(a, b)

@inline function Base.min(a::_BatchDual{B}, b::_BatchDual{B}) where {B}
    y = min(a.val, b.val)
    lt = a.val < b.val
    gt = a.val > b.val
    return _BatchDual(y,
        ntuple(Val(B)) do i
            dai = oftype(y, @inbounds(a.derivs[i]))
            dbi = oftype(y, @inbounds(b.derivs[i]))
            ifelse(lt, dai, ifelse(gt, dbi, dai / 2 + dbi / 2))
        end)
end
@inline Base.min(a::_BatchDual{B1}, b::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)
@inline function _bd_min_r(a::_BatchDual{B}, b) where {B}
    y = min(a.val, b)
    lt = a.val < b
    gt = a.val > b
    return _BatchDual(y,
        ntuple(Val(B)) do i
            dai = oftype(y, @inbounds(a.derivs[i]))
            ifelse(lt, dai, ifelse(gt, zero(y), dai / 2))
        end)
end
@inline function _bd_r_min(a, b::_BatchDual{B}) where {B}
    y = min(a, b.val)
    lt = a < b.val
    gt = a > b.val
    return _BatchDual(y,
        ntuple(Val(B)) do i
            dbi = oftype(y, @inbounds(b.derivs[i]))
            ifelse(lt, zero(y), ifelse(gt, dbi, dbi / 2))
        end)
end
@inline Base.min(a::_BatchDual, b::Real) = _bd_min_r(a, b)
@inline Base.min(a::Real, b::_BatchDual) = _bd_r_min(a, b)
@inline Base.min(a::_BatchDual, b::_ScalarDual) = _bd_min_r(a, b)
@inline Base.min(a::_ScalarDual, b::_BatchDual) = _bd_r_min(a, b)

@inline function Base.clamp(x::_BatchDual{B}, lo::Real, hi::Real) where {B}
    y = clamp(x.val, lo, hi)
    oob = x.val < lo || x.val > hi
    return _BatchDual(y,
        ntuple(i -> ifelse(oob, zero(y), oftype(y, @inbounds(x.derivs[i]))), Val(B)))
end
# `_BatchDual <: Real`: without a method of its own, a dual bound would be taken for a constant
@inline Base.clamp(x::_BatchDual{B}, lo::_BatchDual{B}, hi::_BatchDual{B}) where {B} = _clamp_batch_dual(
    x, lo, hi)
@inline Base.clamp(x::_BatchDual{B}, lo::_BatchDual{B}, hi::Real) where {B} = _clamp_batch_dual(
    x, lo, hi)
@inline Base.clamp(x::_BatchDual{B}, lo::Real, hi::_BatchDual{B}) where {B} = _clamp_batch_dual(
    x, lo, hi)
@inline function _clamp_batch_dual(x::_BatchDual{B}, lo::Real, hi::Real) where {B}
    y = clamp(x.val, _dual_value(lo), _dual_value(hi))
    lt = x.val < _dual_value(lo)
    gt = x.val > _dual_value(hi)
    return _BatchDual(y,
        ntuple(Val(B)) do i
            ifelse(lt, _dual_lane(y, lo, i),
                ifelse(gt, _dual_lane(y, hi, i), oftype(y, @inbounds(x.derivs[i]))))
        end)
end
@inline _dual_value(x::_BatchDual) = x.val
@inline _dual_lane(y, ::Real, i) = zero(y)
@inline _dual_lane(y, x::_BatchDual, i) = oftype(y, @inbounds(x.derivs[i]))

@inline function Base.ifelse(c::Bool, a::_BatchDual{B}, b::_BatchDual{B}) where {B}
    return _BatchDual(ifelse(c, a.val, b.val),
        ntuple(i -> ifelse(c, @inbounds(a.derivs[i]), @inbounds(b.derivs[i])), Val(B)))
end
@inline Base.ifelse(
c::Bool, a::_BatchDual{B1}, b::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)
@inline function _bd_ifelse_r(c::Bool, a::_BatchDual{B}, b) where {B}
    v = ifelse(c, a.val, oftype(a.val, b))
    return _BatchDual(v,
        ntuple(i -> ifelse(c, @inbounds(a.derivs[i]), zero(a.val)), Val(B)))
end
@inline function _bd_r_ifelse(c::Bool, a, b::_BatchDual{B}) where {B}
    v = ifelse(c, oftype(b.val, a), b.val)
    return _BatchDual(v,
        ntuple(i -> ifelse(c, zero(b.val), @inbounds(b.derivs[i])), Val(B)))
end
@inline Base.ifelse(c::Bool, a::_BatchDual, b::Real) = _bd_ifelse_r(c, a, b)
@inline Base.ifelse(c::Bool, a::Real, b::_BatchDual) = _bd_r_ifelse(c, a, b)
@inline Base.ifelse(c::Bool, a::_BatchDual, b::_ScalarDual) = _bd_ifelse_r(c, a, b)
@inline Base.ifelse(c::Bool, a::_ScalarDual, b::_BatchDual) = _bd_r_ifelse(c, a, b)

@inline function Base.sincos(d::_BatchDual{B}) where {B}
    s, c = sincos(d.val)
    return (_BatchDual(s, ntuple(i -> c * @inbounds(d.derivs[i]), Val(B))),
        _BatchDual(c, ntuple(i -> -s * @inbounds(d.derivs[i]), Val(B))))
end
@inline function Base.sincospi(d::_BatchDual{B}) where {B}
    s, c = sincospi(d.val)
    k = _real_float_const(d.val, pi)
    kc = k * c
    ks = -k * s
    return (_BatchDual(s, ntuple(i -> kc * @inbounds(d.derivs[i]), Val(B))),
        _BatchDual(c, ntuple(i -> ks * @inbounds(d.derivs[i]), Val(B))))
end
