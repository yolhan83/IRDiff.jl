#=============================================================================
 Register-Only Scalar Dual AD & Scalar Pullback (GPU Kernel Compatible)
=============================================================================#

struct _ScalarDual{T<:Real} <: Real
    val::T
    deriv::T
end

@inline _ScalarDual(val::T, deriv::S) where {T<:Real,S<:Real} = _ScalarDual{promote_type(
    T, S)}(promote(
    val, deriv)...)

function Base.promote_rule(::Type{_ScalarDual{T}}, ::Type{S}) where {
        T<:Real,S<:Real}
    _ScalarDual{promote_type(T, S)}
end
function Base.promote_rule(::Type{_ScalarDual{T}},
        ::Type{_ScalarDual{S}}) where {T<:Real,S<:Real}
    _ScalarDual{promote_type(T, S)}
end

@inline Base.convert(::Type{_ScalarDual{T}}, x::Real) where {T<:Real} = _ScalarDual{T}(
    convert(T, x), zero(T))
@inline Base.convert(::Type{_ScalarDual{T}}, d::_ScalarDual{T}) where {T<:Real} = d
@inline Base.convert(::Type{_ScalarDual{T}}, d::_ScalarDual{S}) where {
T<:Real,S<:Real} = _ScalarDual{T}(convert(T, d.val), convert(T, d.deriv))

@inline _ScalarDual{T}(x::Real) where {T<:Real} = convert(_ScalarDual{T}, x)
@inline _ScalarDual{T}(x::_ScalarDual{T}) where {T<:Real} = x

# Conversions such as `Float32.(x)`
for T in (:Float16, :Float32, :Float64)
    @eval @inline Base.$T(d::_ScalarDual) = _ScalarDual($T(d.val), $T(d.deriv))
end
@inline Base.BigFloat(d::_ScalarDual) = _ScalarDual(BigFloat(d.val), BigFloat(d.deriv))
@inline Base.big(d::_ScalarDual) = _ScalarDual(big(d.val), big(d.deriv))

@inline Base.float(d::_ScalarDual) = _ScalarDual(float(d.val), float(d.deriv))
@inline Base.zero(::Type{_ScalarDual{T}}) where {T<:Real} = _ScalarDual{T}(zero(T), zero(T))
@inline Base.one(::Type{_ScalarDual{T}}) where {T<:Real} = _ScalarDual{T}(one(T), zero(T))
@inline Base.zero(d::_ScalarDual) = zero(typeof(d))
@inline Base.one(d::_ScalarDual) = one(typeof(d))
@inline Base.conj(d::_ScalarDual) = d
@inline Base.real(d::_ScalarDual) = d
@inline Base.imag(d::_ScalarDual{T}) where {T<:Real} = _ScalarDual{T}(zero(T), zero(T))

# Comparisons & predicates (branch on primal `.val`)
@inline Base.:<(a::_ScalarDual, b::_ScalarDual) = a.val < b.val
@inline Base.:<(a::_ScalarDual, b::Real) = a.val < b
@inline Base.:<(a::Real, b::_ScalarDual) = a < b.val
@inline Base.:<=(a::_ScalarDual, b::_ScalarDual) = a.val <= b.val
@inline Base.:<=(a::_ScalarDual, b::Real) = a.val <= b
@inline Base.:<=(a::Real, b::_ScalarDual) = a <= b.val
@inline Base.:(==)(a::_ScalarDual, b::_ScalarDual) = a.val == b.val
@inline Base.:(==)(a::_ScalarDual, b::Real) = a.val == b
@inline Base.:(==)(a::Real, b::_ScalarDual) = a == b.val
@inline Base.:(==)(a::_ScalarDual, b::AbstractIrrational) = a.val == b
@inline Base.:(==)(a::AbstractIrrational, b::_ScalarDual) = a == b.val
@inline Base.isequal(a::_ScalarDual, b::_ScalarDual) = isequal(a.val, b.val)
@inline Base.isless(a::_ScalarDual, b::_ScalarDual) = isless(a.val, b.val)
@inline Base.isless(a::_ScalarDual, b::Real) = isless(a.val, b)
@inline Base.isless(a::Real, b::_ScalarDual) = isless(a, b.val)
@inline Base.isless(a::_ScalarDual, b::AbstractFloat) = isless(a.val, b)
@inline Base.isless(a::AbstractFloat, b::_ScalarDual) = isless(a, b.val)
@inline Base.isfinite(d::_ScalarDual) = isfinite(d.val)
@inline Base.isnan(d::_ScalarDual) = isnan(d.val)
@inline Base.isinf(d::_ScalarDual) = isinf(d.val)
@inline Base.signbit(d::_ScalarDual) = signbit(d.val)
@inline Base.iszero(d::_ScalarDual) = iszero(d.val)
@inline Base.isone(d::_ScalarDual) = isone(d.val)

# Arithmetic
@inline Base.:+(d::_ScalarDual) = d
@inline Base.:-(d::_ScalarDual) = _ScalarDual(-d.val, -d.deriv)
@inline Base.:+(a::_ScalarDual, b::_ScalarDual) = _ScalarDual(
    a.val + b.val, a.deriv +
                   b.deriv)
@inline Base.:+(a::_ScalarDual, b::Real) = _ScalarDual(a.val + b, a.deriv)
@inline Base.:+(a::Real, b::_ScalarDual) = _ScalarDual(a + b.val, b.deriv)
@inline Base.:-(a::_ScalarDual, b::_ScalarDual) = _ScalarDual(
    a.val - b.val, a.deriv -
                   b.deriv)
@inline Base.:-(a::_ScalarDual, b::Real) = _ScalarDual(a.val - b, a.deriv)
@inline Base.:-(a::Real, b::_ScalarDual) = _ScalarDual(a - b.val, -b.deriv)
@inline Base.:*(a::_ScalarDual, b::_ScalarDual) = _ScalarDual(
    a.val * b.val, a.deriv *
                   b.val +
                   a.val *
                   b.deriv)
@inline Base.:*(a::_ScalarDual, b::Real) = _ScalarDual(a.val * b, a.deriv * b)
@inline Base.:*(a::Real, b::_ScalarDual) = _ScalarDual(a * b.val, a * b.deriv)
@inline Base.:/(a::_ScalarDual, b::_ScalarDual) = _ScalarDual(
    _scalar_div_jvp(a.val, b.val, a.deriv, b.deriv)...)
@inline Base.:/(a::_ScalarDual, b::Real) = _ScalarDual(
    _scalar_div_jvp(a.val, b, a.deriv, nothing)...)
@inline Base.:/(a::Real, b::_ScalarDual) = _ScalarDual(
    _scalar_div_jvp(a, b.val, nothing, b.deriv)...)
@inline Base.:\(a::_ScalarDual, b::_ScalarDual) = b / a
@inline Base.:\(a::Real, b::_ScalarDual) = b / a
@inline Base.:\(a::_ScalarDual, b::Real) = b / a
@inline Base.fma(a::_ScalarDual, b::_ScalarDual, c::_ScalarDual) = a * b + c
@inline Base.muladd(a::_ScalarDual, b::_ScalarDual, c::_ScalarDual) = a * b + c

@inline _dual_primal(d::_ScalarDual) = _dual_primal(d.val)
@inline _is_zero_deriv(d::_ScalarDual) = _is_zero_deriv(d.val) && _is_zero_deriv(d.deriv)
@inline _is_finite_deriv(d::_ScalarDual) = _is_finite_deriv(d.val) &&
                                           _is_finite_deriv(d.deriv)

@inline function Base.rem(a::_ScalarDual, b::_ScalarDual)
    v = rem(a.val, b.val)
    q = _scalar_rem_quot(a.val, b.val, v)
    return _ScalarDual(v, oftype(v, a.deriv - q * b.deriv))
end
@inline function Base.rem(a::_ScalarDual, b::Real)
    v = rem(a.val, b)
    return _ScalarDual(v, oftype(v, a.deriv))
end
@inline function Base.rem(a::Real, b::_ScalarDual)
    v = rem(a, b.val)
    q = _scalar_rem_quot(a, b.val, v)
    return _ScalarDual(v, oftype(v, -q * b.deriv))
end

@inline function Base.mod(a::_ScalarDual, b::_ScalarDual)
    v = mod(a.val, b.val)
    q = _scalar_mod_quot(a.val, b.val, v)
    return _ScalarDual(v, oftype(v, a.deriv - q * b.deriv))
end
@inline function Base.mod(a::_ScalarDual, b::Real)
    v = mod(a.val, b)
    return _ScalarDual(v, oftype(v, a.deriv))
end
@inline function Base.mod(a::Real, b::_ScalarDual)
    v = mod(a, b.val)
    q = _scalar_mod_quot(a, b.val, v)
    return _ScalarDual(v, oftype(v, -q * b.deriv))
end

@inline Base.flipsign(d::_ScalarDual, y::Real) = signbit(y) ? -d : d
@inline Base.flipsign(x::Real, d::_ScalarDual) = flipsign(x, _dual_primal(d))
for T in (:Float16, :Float32, :Float64, :Signed)
    @eval @inline Base.flipsign(x::$T, d::_ScalarDual) = flipsign(x, _dual_primal(d))
end
@inline Base.flipsign(d::_ScalarDual, y::_ScalarDual) = signbit(y) ? -d : d
@inline Base.rem2pi(d::_ScalarDual, r::RoundingMode) = _ScalarDual(
    rem2pi(d.val, r), d.deriv)
@inline Base.mod2pi(d::_ScalarDual) = _ScalarDual(mod2pi(d.val), d.deriv)
@inline Base.ldexp(d::_ScalarDual, n::Integer) = _ScalarDual(
    ldexp(d.val, n), ldexp(d.deriv, n))
# `round(Int, x)`, `floor(Int, x)`...
@inline Base.round(::Type{T}, d::_ScalarDual, r::RoundingMode) where {T<:Integer} = round(
    T, d.val, r)
# An integer number of times: its derivative is zero, here for each type of `div`, `fld` and `cld`
for (A, B) in ((:_ScalarDual, :_ScalarDual), (:_ScalarDual, :Real), (:Real, :_ScalarDual))
    a = A === :Real ? :a : :(a.val)
    b = B === :Real ? :b : :(b.val)
    @eval @inline function Base.div(a::$A, b::$B, r::RoundingMode)
        q = div($a, $b, r)
        return _ScalarDual(q, zero(q))
    end
end
@inline Base.floor(d::_ScalarDual) = _ScalarDual(floor(d.val), zero(d.deriv))
@inline Base.ceil(d::_ScalarDual) = _ScalarDual(ceil(d.val), zero(d.deriv))
@inline Base.trunc(d::_ScalarDual) = _ScalarDual(trunc(d.val), zero(d.deriv))
@inline Base.round(d::_ScalarDual) = _ScalarDual(round(d.val), zero(d.deriv))

for R in (RoundingMode{:ToZero}, RoundingMode{:Down}, RoundingMode{:Up},
    RoundingMode{:Nearest}, RoundingMode{:FromZero},
    RoundingMode{:NearestTiesAway}, RoundingMode{:NearestTiesUp})
    @eval begin
        @inline Base.round(d::_ScalarDual, r::$R) = _ScalarDual(
            round(d.val, r), zero(d.deriv))
        @inline function Base.rem(a::_ScalarDual, b::_ScalarDual, r::$R)
            v = rem(a.val, b.val, r)
            q = _scalar_rem_quot(a.val, b.val, v)
            return _ScalarDual(v, oftype(v, a.deriv - q * b.deriv))
        end
        @inline function Base.rem(a::_ScalarDual, b::Real, r::$R)
            v = rem(a.val, b, r)
            return _ScalarDual(v, oftype(v, a.deriv))
        end
        @inline function Base.rem(a::Real, b::_ScalarDual, r::$R)
            v = rem(a, b.val, r)
            q = _scalar_rem_quot(a, b.val, v)
            return _ScalarDual(v, oftype(v, -q * b.deriv))
        end
    end
end

# Powers (GPU-safe: no unguarded log(<=0) or 0 * NaN inside ifelse!)
@inline function Base.:^(d::_ScalarDual{T}, n::Integer) where {T<:Real}
    if n == 0
        return _ScalarDual(one(T), zero(T))
    elseif n == 1
        return d
    else
        v = d.val^n
        return _ScalarDual(v, T(n) * (d.val^(n - 1)) * d.deriv)
    end
end
@inline function Base.literal_pow(
        ::typeof(^), d::_ScalarDual{T}, ::Val{N}) where {
        T<:Real,N}
    if N == 0
        return _ScalarDual(one(T), zero(T))
    elseif N == 1
        return d
    elseif N == 2
        return _ScalarDual(d.val * d.val, T(2) * d.val * d.deriv)
    else
        v = Base.literal_pow(^, d.val, Val(N))
        return _ScalarDual(v, T(N) * Base.literal_pow(^, d.val, Val(N - 1)) * d.deriv)
    end
end
@inline Base.:^(d::_ScalarDual, p::Real) = _dual_power(d, p)
@inline Base.:^(d::_ScalarDual, p::Rational) = _dual_power(d, p)
@inline Base.:^(::Irrational{:ℯ}, d::_ScalarDual) = exp(d)
@inline function _dual_power(d::_ScalarDual{T}, p::Real) where {T<:Real}
    v = d.val^p
    safe_x = ifelse(iszero(d.val), one(T), d.val)
    deriv = ifelse(iszero(d.val), isone(p) * d.deriv, p * (safe_x^(p - 1)) * d.deriv)
    return _ScalarDual(v, oftype(v, deriv))
end
@inline function Base.:^(a::Real, d::_ScalarDual{T}) where {T<:Real}
    v = a^d.val
    fa = float(a)
    safe_a = ifelse(fa > 0, fa, one(fa))
    deriv = ifelse(fa > 0, v * log(safe_a) * d.deriv, zero(v))
    return _ScalarDual(v, deriv)
end
@inline function Base.:^(a::_ScalarDual{T}, b::_ScalarDual{S}) where {T<:Real,S<:Real}
    v = a.val^b.val
    PT = promote_type(T, S)
    safe_a_pow = ifelse(iszero(a.val), one(PT), PT(a.val))
    safe_a_log = ifelse(a.val > 0, PT(a.val), one(PT))
    t1 = ifelse(iszero(a.val), zero(v), b.val * (safe_a_pow^(b.val - 1)) * a.deriv)
    t2 = ifelse(a.val > 0, v * log(safe_a_log) * b.deriv, zero(v))
    return _ScalarDual(v, t1 + t2)
end

# Elementary math (generated from single source of truth in `scalar_rules.jl`)
for f in _SCALAR_UNARY_FUNCS
    fname = nameof(f)
    if f in _SCALAR_SINGULAR_UNARY_FUNCS
        @eval @inline function Base.$fname(d::_ScalarDual)
            v, dv = value_and_deriv($f, d.val)
            return _ScalarDual(v, _singular_product(dv, d.deriv))
        end
    else
        @eval @inline function Base.$fname(d::_ScalarDual)
            v, dv = value_and_deriv($f, d.val)
            return _ScalarDual(v, dv * d.deriv)
        end
    end
end

@inline function Base.atan(y::_ScalarDual, x::_ScalarDual)
    py, px = _scalar_atan2_partials(y.val, x.val)
    return _ScalarDual(atan(y.val, x.val), py * y.deriv + px * x.deriv)
end
@inline function Base.atan(y::_ScalarDual, x::Real)
    py, _ = _scalar_atan2_partials(y.val, x)
    return _ScalarDual(atan(y.val, x), py * y.deriv)
end
@inline function Base.atan(y::Real, x::_ScalarDual)
    _, px = _scalar_atan2_partials(y, x.val)
    return _ScalarDual(atan(y, x.val), px * x.deriv)
end

@inline function Base.hypot(x::_ScalarDual, y::_ScalarDual)
    h, px, py = _scalar_hypot_partials(x.val, y.val)
    return _ScalarDual(h, px * x.deriv + py * y.deriv)
end
@inline function Base.hypot(x::_ScalarDual, y::Real)
    h, px, _ = _scalar_hypot_partials(x.val, y)
    return _ScalarDual(h, px * x.deriv)
end
@inline function Base.hypot(x::Real, y::_ScalarDual)
    h, _, py = _scalar_hypot_partials(x, y.val)
    return _ScalarDual(h, py * y.deriv)
end

@inline function Base.abs(d::_ScalarDual)
    v = abs(d.val)
    return _ScalarDual(v, ifelse(iszero(d.val), zero(v), sign(d.val) * d.deriv))
end
@inline Base.abs2(d::_ScalarDual) = _ScalarDual(abs2(d.val), 2 * d.val * d.deriv)
@inline Base.sign(d::_ScalarDual{T}) where {T<:Real} = _ScalarDual(sign(d.val), zero(T))

@inline Base.max(a::_ScalarDual, b::_ScalarDual) = _ScalarDual(
    _scalar_max_jvp(a.val, b.val, a.deriv, b.deriv)...)
@inline Base.max(a::_ScalarDual, b::Real) = _ScalarDual(
    _scalar_max_jvp(a.val, b, a.deriv, nothing)...)
@inline Base.max(a::Real, b::_ScalarDual) = _ScalarDual(
    _scalar_max_jvp(a, b.val, nothing, b.deriv)...)

@inline Base.min(a::_ScalarDual, b::_ScalarDual) = _ScalarDual(
    _scalar_min_jvp(a.val, b.val, a.deriv, b.deriv)...)
@inline Base.min(a::_ScalarDual, b::Real) = _ScalarDual(
    _scalar_min_jvp(a.val, b, a.deriv, nothing)...)
@inline Base.min(a::Real, b::_ScalarDual) = _ScalarDual(
    _scalar_min_jvp(a, b.val, nothing, b.deriv)...)

@inline function Base.clamp(x::_ScalarDual, lo::Real, hi::Real)
    y = clamp(x.val, lo, hi)
    return _ScalarDual(
        y, ifelse(x.val < lo || x.val > hi, zero(y), convert(typeof(y), x.deriv)))
end
# `_ScalarDual <: Real`: without a method of its own, a dual bound would be taken for a constant
@inline Base.clamp(x::_ScalarDual, lo::_ScalarDual, hi::_ScalarDual) = _clamp_dual(
    x, lo, hi)
@inline Base.clamp(x::_ScalarDual, lo::_ScalarDual, hi::Real) = _clamp_dual(x, lo, hi)
@inline Base.clamp(x::_ScalarDual, lo::Real, hi::_ScalarDual) = _clamp_dual(x, lo, hi)
@inline function _clamp_dual(x::_ScalarDual, lo::Real, hi::Real)
    y = clamp(x.val, _dual_value(lo), _dual_value(hi))
    d = ifelse(x.val < _dual_value(lo), _dual_deriv(typeof(y), lo),
        ifelse(x.val > _dual_value(hi), _dual_deriv(typeof(y), hi),
            convert(typeof(y), x.deriv)))
    return _ScalarDual(y, d)
end
@inline _dual_value(x::Real) = x
@inline _dual_value(x::_ScalarDual) = x.val
@inline _dual_deriv(::Type{T}, ::Real) where {T} = zero(T)
@inline _dual_deriv(::Type{T}, x::_ScalarDual) where {T} = convert(T, x.deriv)
@inline Base.ifelse(c::Bool, a::_ScalarDual, b::_ScalarDual) = _ScalarDual(
    ifelse(c, a.val, b.val), ifelse(c, a.deriv, b.deriv))
@inline Base.ifelse(c::Bool, a::_ScalarDual, b::Real) = _ScalarDual(
    ifelse(c, a.val, oftype(a.val, b)), ifelse(c, a.deriv, zero(a.deriv)))
@inline Base.ifelse(c::Bool, a::Real, b::_ScalarDual) = _ScalarDual(
    ifelse(c, oftype(b.val, a), b.val), ifelse(c, zero(b.deriv), b.deriv))

@inline Base.sincos(d::_ScalarDual) = (sin(d), cos(d))
@inline Base.sincospi(d::_ScalarDual) = (sinpi(d), cospi(d))

# Derivatives of higher order evaluate these kernels on arguments that are dual numbers already. The new
# perturbation is then one more level of nesting, shared by *all* the arguments: combining numbers of
# different depths would confuse the two perturbations.
@inline _dual_base() = Union{}
@inline _dual_base(a, rest...) = _dual_base(rest...)
@inline _dual_base(a::Union{AbstractFloat,_ScalarDual}, rest...) = promote_type(
    typeof(a), _dual_base(rest...))
# Dual numbers of other packages; their methods and those of `_ScalarDual` would be ambiguous
@inline _dual_base(a::Real, rest...) = is_inactive_type(typeof(a)) ? _dual_base(rest...) :
                                       promote_type(typeof(a), _dual_base(rest...))
@inline _is_nested(args...) = !(_dual_base(args...) <: AbstractFloat)
@inline _nest(::Type{P}, a, seeded::Bool) where {P} = a
@inline _nest(::Type{P}, a::Real, seeded::Bool) where {P} = is_inactive_type(typeof(a)) ?
                                                            a :
                                                            _ScalarDual(
    convert(P, a), seeded ? one(P) : zero(P))

# A complex output cotangent is valid when the inputs being seeded are real.
@inline function _has_complex_dual(dy, args...)
    return any(a -> a isa Complex, args) &&
           any(a -> a isa Union{_ScalarDual,Complex{<:_ScalarDual}}, (dy, args...))
end
@noinline _throw_nested_complex() = throw(ArgumentError("nested dual numbers do not support complex arguments"))

# Compile-time tuple seeding helpers (zero Any, 100% type-stable)
@inline _seed_real(::Val{I}, ::Val{J}) where {I,J} = ()
@inline function _seed_real(::Val{I}, ::Val{J}, a, rest...) where {I,J}
    head = if I === J
        fa = float(a)
        _ScalarDual(fa, one(fa))
    else
        a
    end
    return (head, _seed_real(Val(I), Val(J + 1), rest...)...)
end

@inline _replace_arg(::Val{I}, ::Val{J}, val) where {I,J} = ()
@inline function _replace_arg(::Val{I}, ::Val{J}, val, a, rest...) where {I,J}
    head = (I === J) ? val : a
    return (head, _replace_arg(Val(I), Val(J + 1), val, rest...)...)
end

@inline _extract_deriv(res::_ScalarDual, ::Type{T}) where {T} = convert(T, res.deriv)
@inline _extract_deriv(res::Complex{<:_ScalarDual}, ::Type{T}) where {T} = Complex(
    convert(T, real(res).deriv), convert(T, imag(res).deriv))
@inline _extract_deriv(res, ::Type{T}) where {T} = zero(T)

@inline function _bwd_eval_arg(f::F, dy_el, ::Val{I}, args::Vararg{Any,N}) where {F,I,N}
    a = args[I]
    if dy_el === nothing
        return a isa Number ? zero(float(a)) : nothing
    end
    if a isa Complex
        _has_complex_dual(dy_el, args...) && _throw_nested_complex()
        T = typeof(float(real(a)))
        z_re = Complex(
            _ScalarDual(float(real(a)), one(T)), _ScalarDual(float(imag(a)), zero(T)))
        z_im = Complex(
            _ScalarDual(float(real(a)), zero(T)), _ScalarDual(float(imag(a)), one(T)))
        res_re = f(_replace_arg(Val(I), Val(1), z_re, args...)...)
        res_im = f(_replace_arg(Val(I), Val(1), z_im, args...)...)
        df_dx = _extract_deriv(res_re, T)
        df_dy = _extract_deriv(res_im, T)
        return Complex{T}(real(conj(dy_el) * df_dx), real(conj(dy_el) * df_dy))
    elseif a isa Integer
        return zero(float(a))
    elseif a isa Real
        _has_complex_dual(dy_el, args...) && _throw_nested_complex()
        P = _dual_base(args...)
        if !(P <: AbstractFloat)
            xs = _nest_mask(P, UInt64(1) << (I - 1), args)
            return real(conj(dy_el) * _extract_deriv(f(xs...), P))
        end
        T = typeof(float(a))
        res = f(_seed_real(Val(I), Val(1), args...)...)
        d = _extract_deriv(res, T)
        dy_el isa _ScalarDual && return dy_el * real(d)
        if dy_el isa Complex || d isa Complex
            return convert(T, real(conj(dy_el) * d))
        else
            return convert(T, dy_el * d)
        end
    else
        # Such as the type in `round.(Int, x)`
        return nothing
    end
end

struct _BwdSeeded{F,I}
    f::F
end

@inline function (b::_BwdSeeded{F,I})(dy_el, args::Vararg{Any,N}) where {F,I,N}
    return _bwd_eval_arg(b.f, dy_el, Val(I), args...)
end

@inline function _scalar_pullback_dual(
        f::F, dy, ::Val{J}, args::Vararg{
            Any,N}) where {F,J,N}
    J > N && return ()
    d_j = _bwd_eval_arg(f, dy, Val(J), args...)
    return (d_j, _scalar_pullback_dual(f, dy, Val(J + 1), args...)...)
end

@inline _is_known_prim_unary(f) = _is_scalar_unary_func(f) ||
                                  f === Base.:- || f === abs || f === abs2 ||
                                  f === conj || f === real || f === imag ||
                                  f === Float64 || f === Float32 || f === Float16 ||
                                  f === BigFloat

@inline _is_known_prim_binary(f) = _is_scalar_binary_func(f)

"""
    scalar_pullback(f, dy, args...)

Compute the reverse-mode pullback `(da_1, ..., da_k)` of scalar function `f(args...)`
for output cotangent `dy`. Delegates to IRDiff's `prim_unary_rev`/`prim_binary_rev`
for primitives, handles `Base.Fix1`, `Base.Fix2`, `ComposedFunction`, and falls
back to zero-allocation `_ScalarDual` AD for general functions and flattened broadcasts.
"""
@inline function scalar_pullback(f::Base.Fix1, dy, x)
    return (scalar_pullback(f.f, dy, f.x, x)[2],)
end
@inline function scalar_pullback(f::Base.Fix2, dy, x)
    return (scalar_pullback(f.f, dy, x, f.x)[1],)
end
@inline function scalar_pullback(f::ComposedFunction, dy, x)
    y1 = f.inner(x)
    dy1 = scalar_pullback(f.outer, dy, y1)[1]
    return scalar_pullback(f.inner, dy1, x)
end
@inline _bc_prim_unary_rev(f, x, dy) = dy === nothing ?
                                       (x isa Number ? zero(float(x)) : nothing) :
                                       prim_unary_rev(f, x, dy)

@inline scalar_pullback(::typeof(+), dy, x) = (dy,)
@inline function scalar_pullback(f, dy, x)
    if _is_known_prim_unary(f)
        return (_bc_prim_unary_rev(f, x, dy),)
    end
    return (_bwd_eval_arg(f, dy, Val(1), x),)
end
@inline function scalar_pullback(f, dy, x, y)
    if _is_known_prim_binary(f)
        return prim_binary_rev(f, x, y, dy)
    end
    return _scalar_pullback_dual(f, dy, Val(1), x, y)
end
@inline function scalar_pullback(f, dy, x, y, z)
    if f === clamp || f === ifelse
        return prim_ternary_rev(f, x, y, z, dy)
    end
    return _scalar_pullback_dual(f, dy, Val(1), x, y, z)
end
@inline function scalar_pullback(f, dy, args::Vararg{Any,N}) where {N}
    return _scalar_pullback_dual(f, dy, Val(1), args...)
end
