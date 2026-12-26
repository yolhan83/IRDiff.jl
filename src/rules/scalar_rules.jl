# Single source of truth for scalar derivatives in IRDiff.jl.
# Used by:
#   - `src/rules/primitives.jl` (`prim_unary_rev`, `prim_binary_rev`, `has_primitive_rule`)
#   - `src/rules/forward/scalars.jl` (`value_and_deriv`, `forward_rule` unary & binary)

#=============================================================================
 1. Scalar Tangent Algebra & Dual Hooks
=============================================================================#

@inline _tadd(::Nothing, ::Nothing) = nothing
@inline _tadd(a, ::Nothing) = a
@inline _tadd(::Nothing, b) = b
@inline _tadd(a, b) = a + b

@inline _tsub(::Nothing, ::Nothing) = nothing
@inline _tsub(a, ::Nothing) = a
@inline _tsub(::Nothing, b) = -b
@inline _tsub(a, b) = a - b

@inline _tscale(J, ::Nothing) = nothing
@inline _tscale(J, dx) = J * dx

@inline _tneg(::Nothing) = nothing
@inline _tneg(dx) = -dx

@inline _tdiv(::Nothing, y) = nothing
@inline _tdiv(dx, y) = dx / y

@inline _as_type(y, ::Nothing) = nothing
@inline _as_type(y, dy) = convert(typeof(y), dy)

@inline _tz(::Nothing, y) = zero(y)
@inline _tz(dx, y) = dx

@inline _dual_primal(x) = x
@inline _is_zero_deriv(x) = iszero(x)
@inline _is_finite_deriv(x) = isfinite(x)

# `J * d`, where the derivative `J` may be infinite: a zero tangent stays zero instead of becoming `Inf * 0`.
# The product must be kept when `J` is finite, even if `d` is zero: a second differentiation of this code needs its
# derivative with respect to `d`, which is `J` and not zero (`log1p(x^2)` at 0).
@inline _singular_product(J, d) = ifelse(
    _is_zero_deriv(d) & !_is_finite_deriv(J), zero(J) * d, J * d)

@inline _tscale_singular(J, ::Nothing) = nothing
@inline _tscale_singular(J, dx) = _singular_product(J, dx)

# Type- and precision-preserving real floating constant (works for Float16/32/64, BigFloat,
# Complex, Int, and ForwardDiff.Dual without recursion or Float64 truncation).
@inline _real_float_const(x, c) = oftype(float(real(_dual_primal(x))), c)

#=============================================================================
 2. Canonical Unary Scalar Function Tables
=============================================================================#

const _SCALAR_UNARY_FUNCS = (
    sin, cos, tan, asin, acos, atan,
    sinh, cosh, tanh, asinh, acosh, atanh,
    sinpi, cospi, tanpi,
    exp, exp2, exp10, expm1,
    log, log2, log10, log1p,
    sqrt, cbrt, inv,
    rad2deg, deg2rad
)

# Functions whose derivative can be Inf/NaN at a domain boundary: guard zero tangents/cotangents
# with `_singular_product` while smooth functions emit plain products.
const _SCALAR_SINGULAR_UNARY_FUNCS = (
    sqrt, cbrt, inv,
    log, log2, log10, log1p,
    asin, acos, acosh, atanh
)

const _SCALAR_BINARY_FUNCS = (
    +, -, *, /, \, ^, atan, hypot, max, min, copysign, rem, mod, complex
)

@eval @inline _is_scalar_unary_func(@nospecialize(f))::Bool = $(
    foldr((g, rest) -> :(f === $g || $rest), _SCALAR_UNARY_FUNCS; init = false))

@eval @inline _is_scalar_binary_func(@nospecialize(f))::Bool = $(
    foldr((g, rest) -> :(f === $g || $rest), _SCALAR_BINARY_FUNCS; init = false))

#=============================================================================
 3. Unary Scalar Rules: `value_and_deriv(f, x)` & `scalar_deriv(f, x)`
=============================================================================#

"""
    value_and_deriv(f, x) -> (f(x), f'(x))

Compute primal value and holomorphic/real derivative of scalar unary function `f` at `x`.
Used by forward-mode `forward_rule`.
"""
function value_and_deriv end

@inline value_and_deriv(::typeof(sin), x) = sincos(x)
@inline value_and_deriv(::typeof(cos), x) = ((s, c) = sincos(x); (c, -s))
@inline value_and_deriv(::typeof(tan), x) = (y = tan(x); (y, one(y) + y * y))
@inline value_and_deriv(::typeof(asin), x) = (asin(x), inv(sqrt(one(x) - x * x)))
@inline value_and_deriv(::typeof(acos), x) = (acos(x), -inv(sqrt(one(x) - x * x)))
@inline value_and_deriv(::typeof(atan), x) = (atan(x), scalar_deriv(atan, x))

@inline value_and_deriv(::typeof(sinh), x) = (sinh(x), cosh(x))
@inline value_and_deriv(::typeof(cosh), x) = (cosh(x), sinh(x))
# Near saturation the rounded primal loses the information needed for the slope.
@inline function value_and_deriv(::typeof(tanh), x::Base.IEEEFloat)
    y = tanh(x)
    return y, abs(y) > oftype(y, 0.99) ? scalar_deriv(tanh, x) : one(y) - y * y
end
@inline value_and_deriv(::typeof(tanh), x) = (y = tanh(x); (y, one(y) - y * y))
@inline value_and_deriv(::typeof(asinh), x) = (asinh(x), scalar_deriv(asinh, x))
@inline value_and_deriv(::typeof(acosh), x) = (
    acosh(x), inv(sqrt(x - one(x)) * sqrt(x + one(x))))
@inline value_and_deriv(::typeof(atanh), x) = (atanh(x), inv(one(x) - x * x))

@inline value_and_deriv(::typeof(sinpi), x) = ((s, c) = sincospi(x);
(
    s, _real_float_const(x, pi) * c))
@inline value_and_deriv(::typeof(cospi), x) = ((s, c) = sincospi(x);
(
    c, -_real_float_const(x, pi) * s))
@inline value_and_deriv(::typeof(tanpi), x) = (y = tanpi(x);
(
    y, _real_float_const(x, pi) * (one(y) + y * y)))

@inline value_and_deriv(::typeof(exp), x) = (y = exp(x); (y, y))
@inline value_and_deriv(::typeof(exp2), x) = (y = exp2(x);
(
    y, y * log(_real_float_const(x, 2))))
@inline value_and_deriv(::typeof(exp10), x) = (y = exp10(x);
(
    y, y * log(_real_float_const(x, 10))))
# Reuse the primal in forward mode. The slope rounds to zero when expm1(x) rounds to -1.
@inline value_and_deriv(::typeof(expm1), x) = (y = expm1(x); (y, y + one(y)))

@inline value_and_deriv(::typeof(log), x) = (log(x), inv(x))
@inline value_and_deriv(::typeof(log2), x) = (
    log2(x), inv(x * log(_real_float_const(x, 2))))
@inline value_and_deriv(::typeof(log10), x) = (
    log10(x), scalar_deriv(log10, x))
@inline value_and_deriv(::typeof(log1p), x) = (log1p(x), inv(one(x) + x))

@inline value_and_deriv(::typeof(sqrt), x) = (y = sqrt(x); (y, inv(2 * y)))
@inline value_and_deriv(::typeof(cbrt), x) = (y = cbrt(x); (y, inv(3 * y * y)))
@inline value_and_deriv(::typeof(inv), x) = (y = inv(x); (y, -y * y))

@inline value_and_deriv(::typeof(rad2deg), x) = (
    rad2deg(x), rad2deg(_real_float_const(x, 1)))
@inline value_and_deriv(::typeof(deg2rad), x) = (
    deg2rad(x), deg2rad(_real_float_const(x, 1)))

"""
    scalar_deriv(f, x) -> f'(x)

Derivative of scalar unary function `f` at `x` for reverse-mode `prim_unary_rev`.
Avoids computing `f(x)` when `f'(x)` can be evaluated directly; falls back to
`value_and_deriv(f, x)[2]` when `f(x)` is needed to compute `f'(x)`.
"""
@inline scalar_deriv(f::F, x) where {F} = value_and_deriv(f, x)[2]

@inline scalar_deriv(::typeof(sin), x) = cos(x)
@inline scalar_deriv(::typeof(cos), x) = -sin(x)
@inline scalar_deriv(::typeof(tan), x) = (c = cos(x); inv(c * c))
@inline scalar_deriv(::typeof(asin), x) = inv(sqrt(one(x) - x * x))
@inline scalar_deriv(::typeof(acos), x) = -inv(sqrt(one(x) - x * x))
# Beyond this point x² overflows, and adding one is already below its precision.
@inline scalar_deriv(::typeof(atan), x::Base.IEEEFloat) = abs(x) >
                                                          sqrt(floatmax(typeof(x))) ?
                                                          inv(x)^2 : inv(one(x) + x * x)
@inline scalar_deriv(::typeof(atan), x) = inv(one(x) + x * x)

@inline scalar_deriv(::typeof(sinh), x) = cosh(x)
@inline scalar_deriv(::typeof(cosh), x) = sinh(x)
@inline scalar_deriv(::typeof(tanh), x::Real) = inv(cosh(x))^2
@inline scalar_deriv(::typeof(tanh), x) = (y = tanh(x); one(y) - y * y)
@inline scalar_deriv(::typeof(asinh), x::Base.IEEEFloat) = abs(x) >
                                                           sqrt(floatmax(typeof(x))) ?
                                                           inv(abs(x)) :
                                                           inv(sqrt(x * x + one(x)))
@inline scalar_deriv(::typeof(asinh), x) = inv(sqrt(x * x + one(x)))
@inline scalar_deriv(::typeof(acosh), x) = inv(sqrt(x - one(x)) * sqrt(x + one(x)))
@inline scalar_deriv(::typeof(atanh), x) = inv(one(x) - x * x)

@inline scalar_deriv(::typeof(sinpi), x) = _real_float_const(x, pi) * cospi(x)
@inline scalar_deriv(::typeof(cospi), x) = -_real_float_const(x, pi) * sinpi(x)
@inline scalar_deriv(::typeof(expm1), x) = exp(x)

@inline scalar_deriv(::typeof(log), x) = inv(x)
@inline scalar_deriv(::typeof(log2), x) = inv(x * log(_real_float_const(x, 2)))
@inline scalar_deriv(::typeof(log10), x::Base.IEEEFloat) = inv(log(oftype(x, 10))) / x
@inline scalar_deriv(::typeof(log10), x) = inv(x * log(_real_float_const(x, 10)))
@inline scalar_deriv(::typeof(log1p), x) = inv(one(x) + x)

@inline scalar_deriv(::typeof(rad2deg), x) = rad2deg(_real_float_const(x, 1))
@inline scalar_deriv(::typeof(deg2rad), x) = deg2rad(_real_float_const(x, 1))

#=============================================================================
 4. Shared Binary Scalar Helpers
=============================================================================#

# Division: uses q = x / y to avoid y * y overflow/underflow.
@inline function _scalar_div_rev(x, y, dy)
    q = x / y
    return (dy / conj(y), -conj(q / y) * dy)
end

@inline function _scalar_div_jvp(x, y, dx, dy)
    q = x / y
    return (q, _tdiv(_tsub(dx, _tscale(q, dy)), y))
end

# atan2(y, x): uses h = hypot(y, x) to avoid x^2 + y^2 overflow/underflow, and guards h == 0.
@inline function _scalar_atan2_partials(y, x)
    h = hypot(y, x)
    z = iszero(h)
    safe_h = ifelse(z, one(h), h)
    py = ifelse(z, zero(h), (x / safe_h) / safe_h)
    px = ifelse(z, zero(h), -(y / safe_h) / safe_h)
    return (py, px)
end

# hypot(x, y): returns (h, ∂h/∂x, ∂h/∂y) with h == 0 guarded.
@inline function _scalar_hypot_partials(x, y)
    h = hypot(x, y)
    z = iszero(h)
    safe_h = ifelse(z, one(h), h)
    px = ifelse(z, zero(h), x / safe_h)
    py = ifelse(z, zero(h), y / safe_h)
    return (h, px, py)
end

# rem / mod: x - n * y where the integer quotient n is recovered from z = rem/mod(x, y)
# to avoid rounding drift at half-way boundaries; `_dual_primal` keeps nested duals exact.
@inline _scalar_rem_quot(x, y, z) = round((_dual_primal(x) - _dual_primal(z)) /
                                          _dual_primal(y))
@inline _scalar_mod_quot(x, y, z) = round((_dual_primal(x) - _dual_primal(z)) /
                                          _dual_primal(y))

# max / min: equal 0.5 / 0.5 subgradient split on ties.
@inline function _scalar_max_split(x, y, dy)
    if x > y
        return (convert(typeof(x), dy), zero(y))
    elseif x < y
        return (zero(x), convert(typeof(y), dy))
    else
        return (convert(typeof(x), dy) / 2, convert(typeof(y), dy) / 2)
    end
end

@inline function _scalar_min_split(x, y, dy)
    if x < y
        return (convert(typeof(x), dy), zero(y))
    elseif x > y
        return (zero(x), convert(typeof(y), dy))
    else
        return (convert(typeof(x), dy) / 2, convert(typeof(y), dy) / 2)
    end
end

@inline function _scalar_max_jvp(a, b, da, db)
    y = max(a, b)
    da_y = _as_type(y, _tz(da, y))
    db_y = _as_type(y, _tz(db, y))
    return (y, ifelse(a > b, da_y, ifelse(a < b, db_y, da_y / 2 + db_y / 2)))
end

@inline function _scalar_min_jvp(a, b, da, db)
    y = min(a, b)
    da_y = _as_type(y, _tz(da, y))
    db_y = _as_type(y, _tz(db, y))
    return (y, ifelse(a < b, da_y, ifelse(a > b, db_y, da_y / 2 + db_y / 2)))
end
