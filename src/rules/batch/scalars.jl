#=============================================================================
 Batched scalar tangent algebra & scalar `jvp_batch` rules
=============================================================================#

@inline _btadd(::Nothing, ::Nothing) = nothing
@inline _btadd(a::TangentBatch, ::Nothing) = a
@inline _btadd(::Nothing, b::TangentBatch) = b
@inline _btadd(a::TangentBatch{B}, b::TangentBatch{B}) where {B} = TangentBatch(
    ntuple(i -> @inbounds(a.vals[i]) + @inbounds(b.vals[i]), Val(B)))

@inline _btsub(::Nothing, ::Nothing) = nothing
@inline _btsub(a::TangentBatch, ::Nothing) = a
@inline _btsub(::Nothing, b::TangentBatch{B}) where {B} = TangentBatch(
    ntuple(i -> -@inbounds(b.vals[i]), Val(B)))
@inline _btsub(a::TangentBatch{B}, b::TangentBatch{B}) where {B} = TangentBatch(
    ntuple(i -> @inbounds(a.vals[i]) - @inbounds(b.vals[i]), Val(B)))

@inline _btscale(J, ::Nothing) = nothing
@inline _btscale(J, dx::TangentBatch{B}) where {B} = TangentBatch(
    ntuple(i -> J * @inbounds(dx.vals[i]), Val(B)))

@inline _btneg(::Nothing) = nothing
@inline _btneg(dx::TangentBatch{B}) where {B} = TangentBatch(
    ntuple(i -> -@inbounds(dx.vals[i]), Val(B)))

@inline _btdiv(::Nothing, y) = nothing
@inline _btdiv(dx::TangentBatch{B}, y) where {B} = TangentBatch(
    ntuple(i -> @inbounds(dx.vals[i]) / y, Val(B)))

@inline _btas_type(y, ::Nothing) = nothing
@inline _btas_type(y::T, dy::TangentBatch{B,T}) where {B,T} = dy
@inline _btas_type(y, dy::TangentBatch{B}) where {B} = TangentBatch(
    ntuple(i -> convert(typeof(y), @inbounds(dy.vals[i])), Val(B)))

@inline _btscale_singular(J, ::Nothing, y) = nothing
@inline _btscale_singular(J, dx::TangentBatch{B}, y) where {B} = TangentBatch(
    ntuple(Val(B)) do i
    d = @inbounds dx.vals[i]
    ifelse(_is_zero_deriv(d), zero(y) * d, J * d)
end)

@inline function _btz(::Val{B}, ::Nothing, y) where {B}
    z = zero(y)
    return TangentBatch(ntuple(_ -> z, Val(B)))
end
@inline _btz(::Val{B}, dx::TangentBatch{B}, y) where {B} = dx

"""
    jvp_batch(::Val{B}, f, xs::Tuple, dxs::Tuple) -> (y, dy)

Batched built-in forward rule for `y = f(xs...)` with `B` tangent lanes.
Each `dxs[i]` is `nothing` or a `TangentBatch{B}` (or lazy struct/tuple tangent).
Mutating functions mutate their primal ONCE and update all `B` tangent lanes in place.
"""
function jvp_batch end

# Second order: the tangent of a stack is emptied like the stack itself. The code of `reset!` cannot be differentiated: an
# entry may be assigned in the stack and not in its tangent.
@inline function jvp(::typeof(reset!), xs::Tuple{Stack}, dxs::Tuple)
    dxs[1] === nothing || reset!(dxs[1])
    return (reset!(xs[1]), dxs[1])
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(reset!), xs::Tuple{Stack}, dxs::Tuple) where {B}
    dxs[1] === nothing || foreach(reset!, dxs[1].vals)
    return (reset!(xs[1]), dxs[1])
end

# Unary elementary functions (primal and derivative computed ONCE)
for f in _SCALAR_UNARY_FUNCS
    if f in _SCALAR_SINGULAR_UNARY_FUNCS
        @eval @inline function jvp_batch(
                ::Val{B}, ::typeof($f), xs::Tuple{Number}, dxs::Tuple) where {B}
            y, J = value_and_deriv($f, xs[1])
            return (y, _btscale_singular(J, dxs[1], y))
        end
    else
        @eval @inline function jvp_batch(
                ::Val{B}, ::typeof($f), xs::Tuple{Number}, dxs::Tuple) where {B}
            y, J = value_and_deriv($f, xs[1])
            return (y, _btscale(J, dxs[1]))
        end
    end
end

# Real-linear scalar functions
for f in (+, -, conj, real, imag, complex, float)
    @eval @inline function jvp_batch(
            ::Val{B}, ::typeof($f), xs::Tuple{Number}, dxs::Tuple) where {B}
        y = $f(xs[1])
        dx = dxs[1]
        dx === nothing && return (y, nothing)
        return (y, TangentBatch(ntuple(i -> $f(@inbounds(dx.vals[i])), Val(B))))
    end
end

@inline function jvp_batch(
        ::Val{B}, ::Type{T}, xs::Tuple{Number}, dxs::Tuple) where {
        B,T<:Union{AbstractFloat,Complex}}
    y = T(xs[1])
    dx = dxs[1]
    dx === nothing && return (y, nothing)
    return (y, TangentBatch(ntuple(i -> T(@inbounds(dx.vals[i])), Val(B))))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(convert), xs::Tuple{Type,Number}, dxs::Tuple) where {B}
    T = xs[1]
    y = convert(T, xs[2])
    (_is_fwd_inactive(T) || dxs[2] === nothing) && return (y, nothing)
    dx = dxs[2]
    return (y, TangentBatch(ntuple(i -> convert(T, @inbounds(dx.vals[i])), Val(B))))
end

@inline function jvp_batch(::Val{B}, ::typeof(abs), xs::Tuple{Real}, dxs::Tuple) where {B}
    x = xs[1]
    return (abs(x), _btscale(sign(x), dxs[1]))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(abs), xs::Tuple{Complex}, dxs::Tuple) where {B}
    x = xs[1]
    y = abs(x)
    dx = dxs[1]
    dx === nothing && return (y, nothing)
    z = iszero(y)
    sy = ifelse(z, one(y), y)
    cx = conj(x)
    dy = TangentBatch(ntuple(
        i -> ifelse(z, zero(y), real(cx * @inbounds(dx.vals[i])) / sy), Val(B)))
    return (y, dy)
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(abs2), xs::Tuple{Number}, dxs::Tuple) where {B}
    x = xs[1]
    y = abs2(x)
    dx = dxs[1]
    dx === nothing && return (y, nothing)
    cx = 2 * conj(x)
    return (y, TangentBatch(ntuple(i -> real(cx * @inbounds(dx.vals[i])), Val(B))))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(sincos), xs::Tuple{Number}, dxs::Tuple) where {B}
    s, c = sincos(xs[1])
    dx = dxs[1]
    dx === nothing && return ((s, c), nothing)
    dy = TangentBatch(ntuple(Val(B)) do i
        d = @inbounds dx.vals[i]
        (c * d, -s * d)
    end)
    return ((s, c), dy)
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(sincospi), xs::Tuple{Number}, dxs::Tuple) where {B}
    s, c = sincospi(xs[1])
    dx = dxs[1]
    dx === nothing && return ((s, c), nothing)
    k = _real_float_const(xs[1], pi)
    dy = TangentBatch(ntuple(Val(B)) do i
        p = k * @inbounds dx.vals[i]
        (c * p, -s * p)
    end)
    return ((s, c), dy)
end

# Binary scalar ops
@inline function jvp_batch(
        ::Val{B}, ::typeof(+), xs::Tuple{Number,Number}, dxs::Tuple) where {B}
    y = xs[1] + xs[2]
    return (y, _btas_type(y, _btadd(dxs[1], dxs[2])))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(-), xs::Tuple{Number,Number}, dxs::Tuple) where {B}
    y = xs[1] - xs[2]
    return (y, _btas_type(y, _btsub(dxs[1], dxs[2])))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(*), xs::Tuple{Number,Number}, dxs::Tuple) where {B}
    return (xs[1] * xs[2], _btadd(_btscale(xs[2], dxs[1]), _btscale(xs[1], dxs[2])))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(/), xs::Tuple{Number,Number}, dxs::Tuple) where {B}
    q = xs[1] / xs[2]
    return (q, _btdiv(_btsub(dxs[1], _btscale(q, dxs[2])), xs[2]))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(\), xs::Tuple{Number,Number}, dxs::Tuple) where {B}
    return jvp_batch(Val(B), /, (xs[2], xs[1]), (dxs[2], dxs[1]))
end

@inline _bpow_dbase(x, p, ::Nothing) = nothing
@inline function _bpow_dbase(x, p, dx::TangentBatch{B}) where {B}
    z = iszero(p)
    c = _pow_dbase_coeff(x, p)
    return TangentBatch(ntuple(Val(B)) do i
        d = @inbounds dx.vals[i]
        ifelse(z, zero(d), d) * c
    end)
end
@inline function _bpow_dbase(x, p::Integer, dx::TangentBatch{B}) where {B}
    if iszero(p)
        return TangentBatch(ntuple(i -> zero(x^p * @inbounds(dx.vals[i])), Val(B)))
    end
    c = p * x^(p - 1)
    return TangentBatch(ntuple(i -> c * @inbounds(dx.vals[i]), Val(B)))
end
@inline _bpow_dexp(x, p, y, ::Nothing) = nothing
@inline function _bpow_dexp(x::Real, p, y, dp::TangentBatch{B}) where {B}
    if x > 0
        c = _pow_log(y, x)
        return TangentBatch(ntuple(i -> c * @inbounds(dp.vals[i]), Val(B)))
    end
    return TangentBatch(ntuple(i -> zero(y * @inbounds(dp.vals[i])), Val(B)))
end
# A negative base has a complex logarithm
@inline _bpow_dexp(x::Real, p, y::Complex, dp::TangentBatch{B}) where {B} = _bpow_dexp(
    complex(x), p, y, dp)
@inline function _bpow_dexp(x, p, y, dp::TangentBatch{B}) where {B}
    if iszero(x)
        return TangentBatch(ntuple(i -> zero(y * @inbounds(dp.vals[i])), Val(B)))
    end
    c = _pow_log(y, x)
    return TangentBatch(ntuple(i -> c * @inbounds(dp.vals[i]), Val(B)))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(^), xs::Tuple{Number,Number}, dxs::Tuple) where {B}
    x, p = xs
    y = x^p
    return (
        y, _btas_type(y, _btadd(_bpow_dbase(x, p, dxs[1]), _bpow_dexp(x, p, y, dxs[2]))))
end

@inline function jvp_batch(
        ::Val{B}, ::typeof(atan), xs::Tuple{Real,Real}, dxs::Tuple) where {B}
    y, x = xs
    z = atan(y, x)
    py, px = _scalar_atan2_partials(y, x)
    return (z, _btas_type(z, _btadd(_btscale(py, dxs[1]), _btscale(px, dxs[2]))))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(hypot), xs::Tuple{Real,Real}, dxs::Tuple) where {B}
    h, px, py = _scalar_hypot_partials(xs[1], xs[2])
    return (h, _btas_type(h, _btadd(_btscale(px, dxs[1]), _btscale(py, dxs[2]))))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(max), xs::Tuple{Real,Real}, dxs::Tuple) where {B}
    a, b = xs
    y = max(a, b)
    da = _btas_type(y, _btz(Val(B), dxs[1], y))
    db = _btas_type(y, _btz(Val(B), dxs[2], y))
    gt = a > b
    lt = a < b
    dy = TangentBatch(ntuple(Val(B)) do i
        dai = @inbounds da.vals[i]
        dbi = @inbounds db.vals[i]
        ifelse(gt, dai, ifelse(lt, dbi, dai / 2 + dbi / 2))
    end)
    return (y, dy)
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(min), xs::Tuple{Real,Real}, dxs::Tuple) where {B}
    a, b = xs
    y = min(a, b)
    da = _btas_type(y, _btz(Val(B), dxs[1], y))
    db = _btas_type(y, _btz(Val(B), dxs[2], y))
    lt = a < b
    gt = a > b
    dy = TangentBatch(ntuple(Val(B)) do i
        dai = @inbounds da.vals[i]
        dbi = @inbounds db.vals[i]
        ifelse(lt, dai, ifelse(gt, dbi, dai / 2 + dbi / 2))
    end)
    return (y, dy)
end
for f in (copysign, flipsign)
    @eval @inline function jvp_batch(
            ::Val{B}, ::typeof($f), xs::Tuple{Real,Real}, dxs::Tuple) where {B}
        y = $f(xs[1], xs[2])
        s = ifelse(signbit(y) == signbit(xs[1]), one(y), -one(y))
        return (y, _btscale(s, dxs[1]))
    end
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(complex), xs::Tuple{Real,Real}, dxs::Tuple) where {B}
    y = complex(xs[1], xs[2])
    da = _btz(Val(B), dxs[1], xs[1])
    db = _btz(Val(B), dxs[2], xs[2])
    dy = TangentBatch(ntuple(
        i -> oftype(y, complex(@inbounds(da.vals[i]), @inbounds(db.vals[i]))), Val(B)))
    return (y, dy)
end
@inline function jvp_batch(::Val{B}, ::typeof(rem),
        xs::Tuple{AbstractFloat,AbstractFloat,RoundingMode}, dxs::Tuple) where {B}
    x, y, r = xs
    z = rem(x, y, r)
    dy = dxs[2] === nothing ? nothing : _btscale(-_scalar_rem_quot(x, y, z), dxs[2])
    return (z, _btas_type(z, _btadd(dxs[1], dy)))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(rem), xs::Tuple{Real,Real}, dxs::Tuple) where {B}
    x, y = xs
    z = rem(x, y)
    dy = dxs[2] === nothing ? nothing : _btscale(-_scalar_rem_quot(x, y, z), dxs[2])
    return (z, _btas_type(z, _btadd(dxs[1], dy)))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(mod), xs::Tuple{Real,Real}, dxs::Tuple) where {B}
    x, y = xs
    z = mod(x, y)
    dy = dxs[2] === nothing ? nothing : _btscale(-_scalar_mod_quot(x, y, z), dxs[2])
    return (z, _btas_type(z, _btadd(dxs[1], dy)))
end
@inline jvp_batch(::Val{B}, ::typeof(mod2pi), xs::Tuple{Real}, dxs::Tuple) where {B} = (
    mod2pi(xs[1]), dxs[1])
@inline jvp_batch(
::Val{B}, ::typeof(rem2pi), xs::Tuple{Real,RoundingMode}, dxs::Tuple) where {B} = (
    rem2pi(xs...), dxs[1])
@inline function jvp_batch(
        ::Val{B}, ::typeof(ldexp), xs::Tuple{AbstractFloat,Integer}, dxs::Tuple) where {B}
    y = ldexp(xs...)
    dx = dxs[1]
    dx === nothing && return (y, nothing)
    return (y, TangentBatch(ntuple(i -> ldexp(@inbounds(dx.vals[i]), xs[2]), Val(B))))
end

# Ternary & n-ary scalar ops
for f in (muladd, fma)
    @eval @inline function jvp_batch(
            ::Val{B}, ::typeof($f), xs::Tuple{Number,Number,Number}, dxs::Tuple) where {B}
        a, b, c = xs
        dab = _btadd(_btscale(b, dxs[1]), _btscale(a, dxs[2]))
        return ($f(a, b, c), _btadd(dab, dxs[3]))
    end
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(clamp), xs::Tuple{Real,Real,Real}, dxs::Tuple) where {B}
    x, lo, hi = xs
    y = clamp(x, lo, hi)
    d1 = _btas_type(y, _btz(Val(B), dxs[1], y))
    d2 = _btas_type(y, _btz(Val(B), dxs[2], y))
    d3 = _btas_type(y, _btz(Val(B), dxs[3], y))
    lt = x < lo
    gt = x > hi
    dy = TangentBatch(ntuple(Val(B)) do i
        ifelse(lt, @inbounds(d2.vals[i]),
            ifelse(gt, @inbounds(d3.vals[i]), @inbounds(d1.vals[i])))
    end)
    return (y, dy)
end
for f in (+, *)
    @eval @inline function jvp_batch(
            ::Val{B}, ::typeof($f), xs::Tuple{Any,Any,Any,Vararg}, dxs::Tuple) where {B}
        y, dy = jvp_batch(Val(B), $f, (xs[1], xs[2]), (dxs[1], dxs[2]))
        return jvp_batch(Val(B), $f, (y, Base.tail(Base.tail(xs))...),
            (dy, Base.tail(Base.tail(dxs))...))
    end
end

# Float-part scalar rules (matching `src/rules/float_parts.jl`)
for f in (nextfloat, prevfloat)
    @eval @inline function jvp_batch(::Val{B}, ::typeof($f),
            xs::Tuple{AbstractFloat,Vararg{Integer}}, dxs::Tuple) where {B}
        return ($f(xs...), _btz(Val(B), dxs[1], xs[1]))
    end
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(significand), xs::Tuple{AbstractFloat}, dxs::Tuple) where {B}
    a, b = _significand_scales(xs[1])
    d = _btz(Val(B), dxs[1], xs[1])
    return (significand(xs[1]),
        TangentBatch(ntuple(i -> @inbounds(d.vals[i]) * a * b, Val(B))))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(frexp), xs::Tuple{AbstractFloat}, dxs::Tuple) where {B}
    a, b = _significand_scales(xs[1])
    y = frexp(xs[1])
    d = _btz(Val(B), dxs[1], xs[1])
    return (y, TangentBatch(ntuple(i -> (@inbounds(d.vals[i]) * a * b / 2, y[2]), Val(B))))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(modf), xs::Tuple{AbstractFloat}, dxs::Tuple) where {B}
    y = modf(xs[1])
    d = _btz(Val(B), dxs[1], xs[1])
    return (y,
        TangentBatch(ntuple(i -> (di = @inbounds(d.vals[i]); (di, zero(di))), Val(B))))
end
