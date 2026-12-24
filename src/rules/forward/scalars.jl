#=============================================================================
 Scalar rules (generated from single source of truth in `scalar_rules.jl`)
=============================================================================#

for f in _SCALAR_UNARY_FUNCS
    if f in _SCALAR_SINGULAR_UNARY_FUNCS
        @eval @inline function forward_rule(::typeof($f), xs::Tuple{Number}, dxs::Tuple)
            y, J = value_and_deriv($f, xs[1])
            return (y, _tscale_singular(J, dxs[1]))
        end
    else
        @eval @inline function forward_rule(::typeof($f), xs::Tuple{Number}, dxs::Tuple)
            y, J = value_and_deriv($f, xs[1])
            return (y, _tscale(J, dxs[1]))
        end
    end
end

# Real-linear scalar functions
for f in (+, -, conj, real, imag, complex, float)
    @eval @inline forward_rule(::typeof($f), xs::Tuple{Number}, dxs::Tuple) = (
        $f(xs[1]), $f(dxs[1]))
end
@inline forward_rule(::Type{T}, xs::Tuple{Number}, dxs::Tuple) where {T<:Union{AbstractFloat,Complex}} = (
    T(xs[1]), T(dxs[1]))
# Tuples store the target type as DataType at run time.
@inline function forward_rule(::typeof(convert), xs::Tuple{Type,Number}, dxs::Tuple)
    T = xs[1]
    return (convert(T, xs[2]),
        _is_fwd_inactive(T) || dxs[2] === nothing ? nothing : convert(T, dxs[2]))
end

@inline function forward_rule(
        ::typeof(similar), xs::Tuple{Array{<:Base.IEEEFloat}}, dxs::Tuple)
    y = similar(xs[1])
    return (y, zero_tangent(y))
end

# The pullback of a scalar array read adds to one entry. Differentiate that
# linear update directly so the enclosing reverse loop can inline it.
const _FloatScalar = Union{AbstractFloat,Complex{<:AbstractFloat}}
const _ScalarIndexUpdate = Tuple{Array{T},T,Vararg{Int}} where {T<:_FloatScalar}
@inline function _add_index_tangent!(dA, dv, idx...)
    dv === nothing && return nothing
    dA === nothing && return _check_const_write(dv)
    return prim_getindex_rev!(dA, dv, idx...)
end
@inline function forward_rule(
        ::typeof(prim_getindex_rev!), xs::_ScalarIndexUpdate, dxs::Tuple)
    prim_getindex_rev!(xs...)
    _add_index_tangent!(dxs[1], dxs[2], Base.tail(Base.tail(xs))...)
    return (nothing, nothing)
end

# An unrecorded write only consumes the indexed cotangent and clears its slot.
const _ScalarIndexTake = Tuple{Array,Array{<:_FloatScalar},Nothing,Val{false},Vararg{Int}}
@inline function _take_index_tangent(xs, dA)
    dA === nothing && return nothing
    return prim_setindex_rev!(xs[1], dA, Base.tail(Base.tail(xs))...)
end
@inline function forward_rule(
        ::typeof(prim_setindex_rev!), xs::_ScalarIndexTake, dxs::Tuple)
    return (prim_setindex_rev!(xs...), _take_index_tangent(xs, dxs[2]))
end

@inline function _sum_abs2_tangent!(xs, ddx, tx, tdy)
    _, x, dy = xs
    ddx === nothing && return _check_const_write(tx, tdy)
    tx === nothing || _sum_abs2_rev!(ddx, tx, dy)
    tdy === nothing || _sum_abs2_rev!(ddx, x, tdy)
    return nothing
end

@inline function forward_rule(::typeof(_sum_abs2_rev!), xs::Tuple, dxs::Tuple)
    _sum_abs2_rev!(xs...)
    _sum_abs2_tangent!(xs, dxs...)
    return (nothing, nothing)
end

const _ScalarSumUpdate = Tuple{Array{T},Any,T} where {T<:_FloatScalar}
@inline function _add_sum_tangent!(dx, dv)
    dv === nothing && return nothing
    dx === nothing && return _check_const_write(dv)
    return prim_sum_rev!(dx, nothing, dv)
end
@inline function forward_rule(::typeof(prim_sum_rev!), xs::_ScalarSumUpdate, dxs::Tuple)
    prim_sum_rev!(xs...)
    _add_sum_tangent!(dxs[1], dxs[3])
    return (nothing, nothing)
end

@inline function forward_rule(
        ::typeof(_acquire_shadow!), xs::Tuple{Stack,_ScratchArray}, dxs::Tuple)
    y = _acquire_shadow!(xs...)
    return (y, dxs[1] === nothing ? nothing : _acquire_shadow!(dxs[1], xs[2]))
end

# Second derivatives read a stack for every recorded value, whose type holds those of all the others: a rule saves
# the compilation of one closure per read
for read in (get_stack, _return_shadow)
    @eval @inline function forward_rule(::typeof($read), xs::Tuple{Tape,Val}, dxs::Tuple)
        y = $read(xs...)
        return y, dxs[1] === nothing ? nothing : to_tangent(y, $read(dxs[1], xs[2]))
    end
end

@inline function forward_rule(::Type{_BCShadow}, xs::Tuple{Tuple}, dxs::Tuple)
    y = _BCShadow(xs[1])
    return y, dxs[1] === nothing ? nothing : _BCShadow(to_component(xs[1], dxs[1]))
end

@inline function forward_rule(::typeof(zero_shadow!), xs::Tuple{_ScratchArray}, dxs::Tuple)
    return (zero_shadow!(xs[1]), dxs[1] === nothing ? nothing : zero_shadow!(dxs[1]))
end
@inline forward_rule(::typeof(abs), xs::Tuple{Real}, dxs::Tuple) = (
    abs(xs[1]), sign(xs[1]) * dxs[1])
@inline function forward_rule(::typeof(abs), xs::Tuple{Complex}, dxs::Tuple)
    x = xs[1]
    y = abs(x)
    return (y, ifelse(iszero(y), zero(y), real(conj(x) * dxs[1]) / y))
end
@inline forward_rule(::typeof(abs2), xs::Tuple{Number}, dxs::Tuple) = (
    abs2(xs[1]), 2 * real(conj(xs[1]) *
                          dxs[1]))
@inline function forward_rule(::typeof(sincos), xs::Tuple{Number}, dxs::Tuple)
    s, c = sincos(xs[1])
    return ((s, c), (c * dxs[1], -s * dxs[1]))
end
@inline function forward_rule(::typeof(sincospi), xs::Tuple{Number}, dxs::Tuple)
    s, c = sincospi(xs[1])
    p = _real_float_const(xs[1], pi) * dxs[1]
    return ((s, c), (c * p, -s * p))
end

# Binary
@inline forward_rule(::typeof(+), xs::Tuple{Number,Number}, dxs::Tuple) = (
y = xs[1] + xs[2]; (y, _as_type(y, _tadd(dxs[1], dxs[2]))))
@inline forward_rule(::typeof(-), xs::Tuple{Number,Number}, dxs::Tuple) = (
y = xs[1] - xs[2]; (y, _as_type(y, _tsub(dxs[1], dxs[2]))))
@inline forward_rule(::typeof(*), xs::Tuple{Number,Number}, dxs::Tuple) = (
    xs[1] * xs[2], _tadd(_tscale(xs[2], dxs[1]), _tscale(xs[1], dxs[2])))
@inline forward_rule(::typeof(/), xs::Tuple{Number,Number}, dxs::Tuple) = _scalar_div_jvp(
    xs[1], xs[2], dxs[1], dxs[2])
@inline forward_rule(::typeof(\), xs::Tuple{Number,Number}, dxs::Tuple) = forward_rule(
    /, (xs[2], xs[1]), (dxs[2], dxs[1]))

@inline _pow_dbase(x, p, ::Nothing) = nothing
@inline _pow_dbase(x, p, dx::Number) = ifelse(iszero(p), zero(dx), dx) *
                                       _pow_dbase_coeff(x, p)
# `x^0` is constant. `p * x^(p - 1)` would be `0 * Inf` for `x == 0`, and `ifelse` evaluates both of its values: the
# coefficient itself has to be replaced.
@inline function _pow_dbase_coeff(x, p)
    c = p * x^(p - one(p))
    return ifelse(iszero(p), zero(c), c)
end
@inline _pow_dbase(x, p::Integer, dx::Number) = iszero(p) ? zero(x^p * dx) :
                                                (p * x^(p - 1)) * dx
@inline _pow_dexp(x, p, y, ::Nothing) = nothing
@inline _pow_dexp(x::Real, p, y, dp::Number) = x > 0 ? _pow_log(y, x) * dp : zero(y * dp)
# A negative base has a complex logarithm
@inline _pow_dexp(x::Real, p, y::Complex, dp::Number) = _pow_dexp(complex(x), p, y, dp)
@inline _pow_dexp(x, p, y, dp::Number) = iszero(x) ? zero(y * dp) : _pow_log(y, x) * dp
@inline function forward_rule(::typeof(^), xs::Tuple{Number,Number}, dxs::Tuple)
    x, p = xs
    y = x^p
    return (y, _as_type(y, _tadd(_pow_dbase(x, p, dxs[1]), _pow_dexp(x, p, y, dxs[2]))))
end

@inline function forward_rule(::typeof(atan), xs::Tuple{Real,Real}, dxs::Tuple)
    y, x = xs
    z = atan(y, x)
    py, px = _scalar_atan2_partials(y, x)
    return (z, _as_type(z, _tadd(_tscale(py, dxs[1]), _tscale(px, dxs[2]))))
end
@inline function forward_rule(::typeof(hypot), xs::Tuple{Real,Real}, dxs::Tuple)
    h, px, py = _scalar_hypot_partials(xs[1], xs[2])
    return (h, _as_type(h, _tadd(_tscale(px, dxs[1]), _tscale(py, dxs[2]))))
end
@inline forward_rule(::typeof(max), xs::Tuple{Real,Real}, dxs::Tuple) = _scalar_max_jvp(
    xs[1], xs[2], dxs[1], dxs[2])
@inline forward_rule(::typeof(min), xs::Tuple{Real,Real}, dxs::Tuple) = _scalar_min_jvp(
    xs[1], xs[2], dxs[1], dxs[2])
for f in (copysign, flipsign)
    @eval @inline function forward_rule(::typeof($f), xs::Tuple{Real,Real}, dxs::Tuple)
        y = $f(xs[1], xs[2])
        return (y, _tscale(ifelse(signbit(y) == signbit(xs[1]), one(y), -one(y)), dxs[1]))
    end
end
@inline forward_rule(::typeof(complex), xs::Tuple{Real,Real}, dxs::Tuple) = (
y = complex(xs[1], xs[2]); (y, oftype(y, complex(_tz(dxs[1], xs[1]), _tz(dxs[2], xs[2])))))
@inline function forward_rule(
        ::typeof(rem), xs::Tuple{AbstractFloat,AbstractFloat,RoundingMode}, dxs::Tuple)
    x, y, r = xs
    z = rem(x, y, r)
    dy = dxs[2] === nothing ? nothing : -_scalar_rem_quot(x, y, z) * dxs[2]
    return (z, _as_type(z, _tadd(dxs[1], dy)))
end
@inline function forward_rule(::typeof(rem), xs::Tuple{Real,Real}, dxs::Tuple)
    x, y = xs
    z = rem(x, y)
    dy = dxs[2] === nothing ? nothing : -_scalar_rem_quot(x, y, z) * dxs[2]
    return (z, _as_type(z, _tadd(dxs[1], dy)))
end
@inline function forward_rule(::typeof(mod), xs::Tuple{Real,Real}, dxs::Tuple)
    x, y = xs
    z = mod(x, y)
    dy = dxs[2] === nothing ? nothing : -_scalar_mod_quot(x, y, z) * dxs[2]
    return (z, _as_type(z, _tadd(dxs[1], dy)))
end
@inline forward_rule(::typeof(mod2pi), xs::Tuple{Real}, dxs::Tuple) = (
    mod2pi(xs[1]), dxs[1])
@inline forward_rule(::typeof(rem2pi), xs::Tuple{Real,RoundingMode}, dxs::Tuple) = (
    rem2pi(xs...), dxs[1])
@inline forward_rule(::typeof(ldexp), xs::Tuple{AbstractFloat,Integer}, dxs::Tuple) = (
    ldexp(xs...), ldexp(dxs[1], xs[2]))

# Ternary
for f in (muladd, fma)
    @eval @inline function forward_rule(
            ::typeof($f), xs::Tuple{Number,Number,Number}, dxs::Tuple)
        a, b, c = xs
        dab = _tadd(_tscale(b, dxs[1]), _tscale(a, dxs[2]))
        return ($f(a, b, c), _tadd(dab, dxs[3]))
    end
end
@inline function forward_rule(::typeof(clamp), xs::Tuple{Real,Real,Real}, dxs::Tuple)
    x, lo, hi = xs
    y = clamp(x, lo, hi)
    d = ifelse(x < lo, _as_type(y, _tz(dxs[2], y)),
        ifelse(x > hi, _as_type(y, _tz(dxs[3], y)), _as_type(y, _tz(dxs[1], y))))
    return (y, d)
end

# n-ary `+` and `*`, folded left like Base
@inline function forward_rule(
        f::Union{typeof(+),typeof(*)}, xs::Tuple{Any,Any,Any,Vararg}, dxs::Tuple)
    y, dy = forward_rule(f, (xs[1], xs[2]), (dxs[1], dxs[2]))
    return forward_rule(
        f, (y, Base.tail(Base.tail(xs))...), (dy, Base.tail(Base.tail(dxs))...))
end
