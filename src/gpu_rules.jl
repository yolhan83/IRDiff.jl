# High-level GPU AD rules (Module 6) for IRDiff.jl
# Generic over AbstractGPUArray with strictly zero scalar indexing and 100% type stability.

#=============================================================================
 1. Detection & Boundary Predicates
=============================================================================#

"""
    is_gpu_array(x)::Bool

Return `true` if `x` is an `AbstractGPUArray` or a structural wrapper
(`SubArray`, `ReshapedArray`, `Transpose`, `Adjoint`, `PermutedDimsArray`)
whose parent is an `AbstractGPUArray`.
"""
@inline is_gpu_array(::AbstractGPUArray)::Bool = true
@inline is_gpu_array(x::Union{SubArray,Base.ReshapedArray,LinearAlgebra.Transpose,
LinearAlgebra.Adjoint,PermutedDimsArray})::Bool = is_gpu_array(parent(x))
@inline is_gpu_array(@nospecialize(x))::Bool = false

"""
    is_gpu_array_type(T)::Bool

Return `true` if `T` is `<: AbstractGPUArray`, a wrapper type whose parent type
is a GPU array type, or a `Base.Broadcast.Broadcasted` containing any GPU array type.
"""
function is_gpu_array_type(T::TypeRef)::Bool
    T.type isa Type || return false
    T.type === Union{} && return false
    if T.type isa Union
        return is_gpu_array_type(TypeRef(T.type.a)) || is_gpu_array_type(TypeRef(T.type.b))
    end
    T.type <: AbstractGPUArray && return true
    DT = TypeRef(Base.unwrap_unionall(T.type))
    DT.type isa DataType || return false
    if DT.type <: SubArray || DT.type <: Base.ReshapedArray
        length(_params(DT.type)) >= 3 &&
            return is_gpu_array_type(TypeRef(_params(DT.type)[3]))
        return false
    elseif DT.type <: LinearAlgebra.Transpose || DT.type <: LinearAlgebra.Adjoint
        length(_params(DT.type)) >= 2 &&
            return is_gpu_array_type(TypeRef(_params(DT.type)[2]))
        return false
    elseif DT.type <: PermutedDimsArray
        length(_params(DT.type)) >= 5 &&
            return is_gpu_array_type(TypeRef(_params(DT.type)[5]))
        return false
    elseif DT.type <: Base.Broadcast.Broadcasted
        if length(_params(DT.type)) >= 4
            ArgsT = TypeRef(Base.unwrap_unionall(_params(DT.type)[4]))
            if ArgsT.type isa DataType && ArgsT.type <: Tuple
                for p in _params(ArgsT.type)
                    is_gpu_array_type(TypeRef(p)) && return true
                end
            end
        end
        return false
    end
    return false
end

@inline function _is_supported_gpu_op(f::FuncRef)::Bool
    return f.f === Base.Broadcast.materialize ||
           f.f === Base.Broadcast.materialize! ||
           f.f === Base.sum ||
           f.f === Base.prod ||
           f.f === Base.maximum ||
           f.f === Base.minimum ||
           f.f === Base.mapreduce ||
           f.f === Base.:* ||
           f.f === LinearAlgebra.mul! ||
           f.f === LinearAlgebra.dot ||
           f.f === LinearAlgebra.norm ||
           f.f === LinearAlgebra.tr ||
           f.f === Base.:\ ||
           f.f === LinearAlgebra.det ||
           f.f === LinearAlgebra.logdet ||
           f.f === Base.view ||
           f.f === Base.reshape ||
           f.f === Base.vec ||
           f.f === Base.permutedims ||
           f.f === LinearAlgebra.transpose ||
           f.f === LinearAlgebra.adjoint ||
           f.f === Base.copy ||
           f.f === Base.copyto! ||
           f.f === Base.cat ||
           f.f === Base.vcat ||
           f.f === Base.hcat ||
           f.f === Base.fill! ||
           f.f === Base.getindex ||
           f.f === Base.setindex!
end

"""
    has_gpu_rule(f, argtypes)::Bool

Return `true` when `f` is a supported high-level GPU operation and at least one
argument type satisfies `is_gpu_array_type`.
"""
function has_gpu_rule(f::FuncRef, argtypes::TypeRef)::Bool
    if f.f === Base.Broadcast.materialize || f.f === Base.Broadcast.materialize!
        return true
    end
    _is_supported_gpu_op(f) || return false
    for T in _type_list(argtypes.type)
        is_gpu_array_type(T) && return true
    end
    return false
end

#=============================================================================
 2. GPU-Native Unbroadcast Helpers (Zero Scalar Indexing)
=============================================================================#

@inline _reduced_dims_rec(::Val{D}, ::Val{N}, sx::NTuple{M,Int},
sy::NTuple{N,Int}) where {D,M,N} = @inbounds begin
    if D > N
        return ()
    end
    rest = _reduced_dims_rec(Val(D + 1), Val(N), sx, sy)
    if D > M || (sx[D] == 1 && sy[D] > 1)
        return (D, rest...)
    else
        return rest
    end
end

@inline unbroadcast_add!(::Nothing, dval) = nothing

@inline function unbroadcast_add!(dx::AbstractArray, dval::Number)
    dx .+= dval
    return dx
end

"""
    unbroadcast_add!(dx, dval)

Accumulate broadcast cotangent `dval` into `dx` on-device without scalar indexing,
summing along any dimensions where `dx` was broadcast to match `dval`.
"""
function unbroadcast_add!(dx::AbstractArray{T,M}, dval::AbstractArray{S,N}) where {T,S,M,N}
    if size(dx) == size(dval)
        dx .+= dval
        return dx
    end
    if M == 0
        dx .+= sum(dval)
        return dx
    end
    dims = _reduced_dims_rec(Val(1), Val(N), size(dx), size(dval))
    if isempty(dims)
        dx .+= reshape(dval, size(dx))
    else
        r = sum(dval; dims = dims)
        dx .+= reshape(r, size(dx))
    end
    return dx
end

@inline unbroadcast_scalar(::Nothing) = nothing
@inline unbroadcast_scalar(dval::Number) = dval
@inline unbroadcast_scalar(dval::Union{Tuple,AbstractArray}) = sum(dval)

# Same for a tuple, which is broadcast along the first dimension. Integers have no cotangent.
for T in (Any, Tuple, AbstractArray)
    @eval @inline unbroadcast_tuple(d::Tuple{Any}, dval::$T) = (_add_cotangent(
        d[1], unbroadcast_scalar(dval)),)
end
@inline unbroadcast_tuple(d::Tuple, dval::Tuple) = map(_add_cotangent, d, dval)
@inline unbroadcast_tuple(d::Tuple, dval::AbstractArray) = ntuple(
    i -> _add_cotangent(d[i], sum(selectdim(dval, 1, i))), Val(length(d)))
@inline _add_cotangent(::Nothing, dval) = nothing
@inline _add_cotangent(d, ::Nothing) = d
@inline _add_cotangent(::Nothing, ::Nothing) = nothing
@inline _add_cotangent(d, dval) = d + dval

#=============================================================================
 3. Register-Only Scalar Dual AD & Scalar Pullback (GPU Kernel Compatible)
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
            return _ScalarDual(v, ifelse(_is_zero_deriv(d.deriv), zero(v), dv * d.deriv))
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
        return zero(float(typeof(a)))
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

#=============================================================================
 3b. Fused Broadcast AD (Out-of-place & In-place)
=============================================================================#

#=
 Same as `Base.Broadcast.flatten`, which builds recursive closures. Derivatives of higher order nest flattened
 kernels, and inference gives up on this recursion: here the whole expression is written out when compiling.
 `Tree` is `(i, children...)`: the function `fs[i]` called on arguments (integers) or on other calls (tuples).
=#
struct _Fused{Tree,F<:Tuple}
    fs::F
end
_Fused{Tree}(fs::F) where {Tree,F<:Tuple} = _Fused{Tree,F}(fs)
# A type kept in a tuple would lose its value
struct _Constructor{T} end
@inline (::_Constructor{T})(args::Vararg{Any,N}) where {T,N} = T(args...)
@inline @generated function (k::_Fused{Tree})(args::Vararg{Any,N}) where {Tree,N}
    ex(t::Int) = :(getfield(args, $t))
    ex(t::Tuple) = Expr(:call, :(getfield(fs, $(t[1]))), map(ex, Base.tail(t))...)
    return Expr(:block, Expr(:meta, :inline), :(fs = getfield(k, :fs)), ex(Tree))
end
@inline @generated function _flatten(bc::BC) where {S,BC<:Base.Broadcast.Broadcasted{S}}
    any(T -> T <: Base.Broadcast.Broadcasted, fieldtypes(fieldtype(BC, :args))) ||
        return :(bc)
    fs, args = Any[], Any[]
    function walk(@nospecialize(B), ex)
        F = fieldtype(B, :f)
        push!(fs, Base.isType(F) ? :(_Constructor{$(F.parameters[1])}()) : :($ex.f))
        i, As = length(fs), fieldtype(B, :args)
        return (i,
            map(1:fieldcount(As)) do j
                T, a = fieldtype(As, j), :($ex.args[$j])
                T <: Base.Broadcast.Broadcasted && return walk(T, a)
                push!(args, a)
                return length(args)
            end...)
    end
    tree = walk(BC, :bc)
    return :(Base.Broadcast.Broadcasted{S}(
        _Fused{$tree}($(Expr(:tuple, fs...))), $(Expr(:tuple, args...)), bc.axes))
end

"""
    gpu_materialize_fwd(bc)

Forward pass for out-of-place `Base.Broadcast.materialize(bc)`.
Returns `(y, bc)` where `y = Base.Broadcast.materialize(bc)`.
"""
@inline function gpu_materialize_fwd(bc::Base.Broadcast.Broadcasted)
    y = Base.Broadcast.materialize(bc)
    return (y, bc)
end

# Fast single-arg fused pullback kernel using prim_unary_rev when possible
@inline function _bc_arg_deriv(f::F, ::Val{I}, dy, flat_args::Tuple) where {F,I}
    if length(flat_args) == 1 && _is_known_prim_unary(f)
        return _bc_prim_unary_rev.(f, flat_args[1], dy)
    else
        return _BwdSeeded{F,I}(f).(dy, flat_args...)
    end
end

@inline function _bc_arg_add_inplace!(
        dx::AbstractArray, f::F, ::Val{I}, dy, flat_args::Tuple) where {F,I}
    dx isa PartialMatrix &&
        return accumulate_natural!(dx, Array(_bc_arg_deriv(f, Val(I), dy, flat_args)))
    if size(dx) == size(dy)
        if length(flat_args) == 1 && _is_known_prim_unary(f)
            dx .+= _bc_prim_unary_rev.(f, flat_args[1], dy)
        else
            dx .+= _BwdSeeded{F,I}(f).(dy, flat_args...)
        end
        return dx
    else
        dval = _bc_arg_deriv(f, Val(I), dy, flat_args)
        return unbroadcast_add!(dx, dval)
    end
end

# Multi-argument bitmask seeding for aliased broadcast operands (100% type-stable:
# `mask::UInt64` is a runtime value field so zero dynamic dispatch & zero recompilation,
# while all AbstractFloat args uniformly become `_ScalarDual{T}` and Integer/other args stay untouched).
@inline _seed_mask(mask::UInt64, ::Val{J}) where {J} = ()
@inline function _seed_mask(mask::UInt64, ::Val{J}, a, rest...) where {J}
    head = if a isa AbstractFloat
        bit = ((mask >> (J - 1)) & UInt64(1)) != UInt64(0)
        _ScalarDual(a, ifelse(bit, one(a), zero(a)))
    else
        a
    end
    return (head, _seed_mask(mask, Val(J + 1), rest...)...)
end

# Written out for each argument: their types differ
@inline @generated function _nest_mask(::Type{P}, mask::UInt64, args::A) where {P,A<:Tuple}
    return Expr(:tuple,
        (:(_nest(P, args[$j], (mask >> $(j - 1)) & UInt64(1) != UInt64(0)))
        for j in 1:fieldcount(A))...)
end

struct _BwdSeededMask{F}
    f::F
    mask::UInt64
end

@inline function (b::_BwdSeededMask{F})(dy_el, args::Vararg{Any,N}) where {F,N}
    P = _dual_base(args...)
    if dy_el === nothing
        return P === Union{} ? nothing : zero(P)
    end
    if P <: _ScalarDual
        xs = _nest_mask(P, b.mask, args)
        return dy_el * _extract_deriv(b.f(xs...), P)
    end
    res = b.f(_seed_mask(b.mask, Val(1), args...)...)
    d = _extract_deriv(res, typeof(float(dy_el)))
    return convert(typeof(dy_el), dy_el * d)
end

@inline _is_noncomplex_bc_arg(a) = !(a isa Complex || a isa AbstractArray{<:Complex})
@inline _all_real_bc_args(::Tuple{}) = true
@inline _all_real_bc_args(t::Tuple) = _is_noncomplex_bc_arg(t[1]) &&
                                      _all_real_bc_args(Base.tail(t))

@inline @generated function _already_seen_alias(
        ::Val{I}, dargs::D, flat_args::A)::Bool where {I,D<:Tuple,A<:Tuple}
    I <= 1 && return false
    ex = :(getfield(dargs, 1) === getfield(dargs, $I) &&
           getfield(flat_args, 1) === getfield(flat_args, $I))
    for j in 2:(I - 1)
        ex = :($ex || (getfield(dargs, $j) === getfield(dargs, $I) &&
                getfield(flat_args, $j) === getfield(flat_args, $I)))
    end
    return ex
end

@inline @generated function _alias_mask(
        ::Val{I}, darg_ref, arg_ref, dargs::D, flat_args::A)::UInt64 where {
        I,D<:Tuple,A<:Tuple}
    N = fieldcount(A)
    (I::Int) > N && return UInt64(0)
    ex = :((getfield(dargs, $I) === darg_ref && getfield(flat_args, $I) === arg_ref) ?
           $(UInt64(1) << (I - 1)) : UInt64(0))
    for k in (I + 1):N
        bit = :((getfield(dargs, $k) === darg_ref && getfield(flat_args, $k) === arg_ref) ?
                $(UInt64(1) << (k - 1)) : UInt64(0))
        ex = :($ex | $bit)
    end
    return ex
end

@inline function _bc_arg_add_inplace_mask!(
        dx::AbstractArray, f::F, mask::UInt64, dy, flat_args::Tuple) where {F}
    kern = _BwdSeededMask{F}(f, mask)
    dx isa PartialMatrix &&
        return accumulate_natural!(dx, Array(kern.(dy, flat_args...)))
    if size(dx) == size(dy)
        dx .+= kern.(dy, flat_args...)
        return dx
    else
        dval = kern.(dy, flat_args...)
        return unbroadcast_add!(dx, dval)
    end
end

# Written out for each argument: inference gives up on the types of a recursion over `Val`
@inline @generated function _bc_rev_steps(
        dargs::Tuple, dy, f::F, flat_args::A) where {F,A<:Tuple}
    N = fieldcount(A)
    return Expr(:tuple,
        (:(_bc_rev_step(Val($i), Val($N), dargs, dy, f, flat_args)) for i in 1:N)...)
end
@inline function _bc_rev_step(
        ::Val{I}, ::Val{N}, dargs::Tuple, dy, f::F, flat_args::Tuple) where {I,N,F}
    darg = dargs[I]
    return if darg === nothing
        nothing
    elseif darg isa AbstractArray
        if N <= 64 && eltype(darg) <: AbstractFloat &&
           eltype(dy) <: AbstractFloat && _all_real_bc_args(flat_args)
            if _already_seen_alias(Val(I), dargs, flat_args)
                darg
            else
                mask = _alias_mask(Val(I), darg, flat_args[I], dargs, flat_args)
                if count_ones(mask) > 1
                    _bc_arg_add_inplace_mask!(darg, f, mask, dy, flat_args)
                else
                    _bc_arg_add_inplace!(darg, f, Val(I), dy, flat_args)
                end
            end
        else
            _bc_arg_add_inplace!(darg, f, Val(I), dy, flat_args)
        end
    elseif darg isa Base.RefValue
        dval = _bc_arg_deriv(f, Val(I), dy, flat_args)
        if darg[] isa Tuple
            darg[] = unbroadcast_tuple(darg[], dval)
        else
            darg[] += unbroadcast_scalar(dval)
        end
        darg
    elseif darg isa Number
        dval = _bc_arg_deriv(f, Val(I), dy, flat_args)
        darg + unbroadcast_scalar(dval)
    else
        nothing
    end
end

@inline function _default_bc_dargs(::Val{I}, ::Val{N}, flat_args::Tuple) where {I,N}
    I > N && return ()
    a = flat_args[I]
    d = if a isa AbstractArray{<:AbstractFloat} ||
           a isa AbstractArray{<:Complex{<:AbstractFloat}}
        fill!(similar(a), zero(eltype(a)))
    elseif a isa AbstractFloat || a isa Complex{<:AbstractFloat}
        zero(a)
    elseif a isa Base.RefValue &&
           (a[] isa AbstractFloat || a[] isa Complex{<:AbstractFloat})
        zero(a[])
    else
        nothing
    end
    return (d, _default_bc_dargs(Val(I + 1), Val(N), flat_args)...)
end

#=============================================================================
 3c. Single-Pass Reverse Kernel for CPU Fused Broadcasts (O(1) kernel evals)
=============================================================================#

@inline function _node_pullback(
        ::typeof(Base.literal_pow), dy, ::typeof(^), x, ::Val{P}) where {P}
    return (nothing, prim_binary_rev(^, x, P, dy)[1], nothing)
end
@inline _node_pullback(f::F, dy, args::Vararg{Any,N}) where {F,N} = scalar_pullback(
    f, dy, args...)

@inline _bc_elem(a::AbstractArray, i) = @inbounds a[i]
@inline _bc_elem(a::Base.RefValue, i) = a[]
@inline _bc_elem(a, i) = a

@inline _can_fused_rev_arg(::Type{T}) where {T} = !(T <: _ScalarDual ||
                                                    T <: AbstractArray{<:_ScalarDual} ||
                                                    T <: Complex ||
                                                    T <: AbstractArray{<:Complex} ||
                                                    T <: AbstractGPUArray ||
                                                    T <: PartialMatrix)
@inline _can_fused_rev_darg(::Type{Nothing}) = true
@inline _can_fused_rev_darg(::Type{T}) where {T<:AbstractArray{<:AbstractFloat}} = !(
    T <: AbstractGPUArray || T <: PartialMatrix)
@inline _can_fused_rev_darg(::Type{Base.RefValue{T}}) where {T<:AbstractFloat} = true
@inline _can_fused_rev_darg(::Type{T}) where {T<:AbstractFloat} = true
@inline _can_fused_rev_darg(::Type) = false

@generated function _can_use_fused_rev(
        ::Type{D}, ::Type{DY}, ::Type{F}, ::Type{A}) where {D<:Tuple,DY,F,A<:Tuple}
    (DY <: AbstractArray && !(DY <: AbstractGPUArray) && !(DY <: PartialMatrix) &&
     eltype(DY) <: AbstractFloat && !(eltype(DY) <: _ScalarDual)) || return false
    F <: _Fused || return false
    N = fieldcount(A)
    fieldcount(D) == N || return false
    for i in 1:N
        _can_fused_rev_darg(fieldtype(D, i)) || return false
        _can_fused_rev_arg(fieldtype(A, i)) || return false
    end
    return true
end

@inline _same_axes_all(ax, ::Tuple{}) = true
@inline function _same_axes_all(ax, t::Tuple)
    h = t[1]
    ok = !(h isa AbstractArray) || axes(h) == ax
    return ok && _same_axes_all(ax, Base.tail(t))
end

struct _BCRef
    kind::Symbol
    index::Int
    active::Bool
    value::Union{Expr,Symbol}
end

@generated function _fused_pullback_kernel(
        k::_Fused{Tree,Fs}, ::Val{ActMask}, dy, args::Vararg{Any,N}) where {
        Tree,Fs,ActMask,N}
    fwd_stmts = Expr[]
    rev_stmts = Expr[]
    leaf_grad = Dict{Int,Symbol}()

    # Post-order walk: emit forward SSA values for non-root internal nodes, track active subtrees
    node_counter = Ref(0)
    node_info = Dict{Int,Tuple{Int,Vector{_BCRef},Bool,Symbol}}()
    node_deriv = Dict{Int,Tuple{Symbol,Bool}}() # nid => (deriv_sym, is_singular) for fused unary nodes
    node_order = Int[]

    function walk(t, is_root::Bool)::_BCRef
        if t isa Int
            return _BCRef(:leaf, t, ActMask[t], :(getfield(args, $t)))
        end
        fn_idx = t[1]::Int
        children = Base.tail(t)
        child_refs = _BCRef[]
        sub_act = false
        for c in children
            r = walk(c, false)::_BCRef
            push!(child_refs, r)
            sub_act |= r.active
        end
        node_counter[] += 1
        nid = node_counter[]
        vsym = Symbol(:v_, nid)
        if !is_root
            cvals = Union{Expr,Symbol}[r.value for r in child_refs]
            FT = fieldtype(Fs, fn_idx)
            if sub_act && length(cvals) == 1 && FT isa DataType &&
               Base.issingletontype(FT) &&
               _is_scalar_unary_func(FT.instance)
                psym = Symbol(:vd_, nid)
                dfsym = Symbol(:df_, nid)
                push!(fwd_stmts,
                    :($psym = value_and_deriv(getfield(fs, $fn_idx), $(cvals[1]))))
                push!(fwd_stmts, :($vsym = getfield($psym, 1)))
                push!(fwd_stmts, :($dfsym = getfield($psym, 2)))
                node_deriv[nid] = (dfsym, FT.instance in _SCALAR_SINGULAR_UNARY_FUNCS)
            else
                push!(fwd_stmts, :($vsym = getfield(fs, $fn_idx)($(cvals...))))
            end
        end
        node_info[nid] = (fn_idx, child_refs, sub_act, vsym)
        push!(node_order, nid)
        return _BCRef(:node, nid, sub_act, vsym)
    end

    root_ref = walk(Tree, true)
    if root_ref.kind === :leaf
        if ActMask[root_ref.index]
            leaf_grad[root_ref.index] = :dy
        end
    else
        root_nid = root_ref.index
        d_syms = Dict{Int,Symbol}(root_nid => :dy)
        for nid in reverse(node_order)
            fn_idx, child_refs, sub_act, _ = node_info[nid]
            sub_act || continue
            dsym = d_syms[nid]
            cvals = Union{Expr,Symbol}[r.value for r in child_refs]
            if haskey(node_deriv, nid)
                dfsym, is_sing = node_deriv[nid]
                r = child_refs[1]
                ck_sym = Symbol(:d_, nid, :_1)
                if is_sing
                    push!(rev_stmts,
                        :($ck_sym = ifelse(_is_zero_deriv($dsym),
                            zero(float($(cvals[1]))) * $dsym, conj($dfsym) * $dsym)))
                else
                    push!(rev_stmts, :($ck_sym = conj($dfsym) * $dsym))
                end
                if r.kind === :node
                    d_syms[r.index] = ck_sym
                else
                    leaf_grad[r.index] = ck_sym
                end
            else
                gsym = Symbol(:g_, nid)
                push!(rev_stmts,
                    :($gsym = _node_pullback(getfield(fs, $fn_idx), $dsym, $(cvals...))))
                for (k_i, r) in enumerate(child_refs)
                    r.active || continue
                    ck_sym = Symbol(:d_, nid, :_, k_i)
                    push!(rev_stmts, :($ck_sym = getfield($gsym, $k_i)))
                    if r.kind === :node
                        d_syms[r.index] = ck_sym
                    else
                        leaf_grad[r.index] = ck_sym
                    end
                end
            end
        end
    end

    ret_elems = Any[haskey(leaf_grad, j) ? leaf_grad[j] : :nothing for j in 1:N]
    return Expr(:block,
        Expr(:meta, :inline),
        :(fs = getfield(k, :fs)),
        fwd_stmts...,
        rev_stmts...,
        Expr(:tuple, ret_elems...))
end

@generated function _bc_fused_rev!(
        dargs::D, dy::DY, f::F, flat_args::A) where {
        D<:Tuple,DY<:AbstractArray,F<:_Fused,A<:Tuple}
    N = fieldcount(A)
    act_mask = ntuple(i -> fieldtype(D, i) !== Nothing, N)
    init_stmts = Expr[]
    elem_exprs = Any[]
    arr_types = Type[DY]
    accum_stmts = Expr[]
    fin_stmts = Expr[]
    ret_elems = Any[]
    for i in 1:N
        AT = fieldtype(A, i)
        if AT <: AbstractArray
            asym = Symbol(:a_, i)
            push!(init_stmts, :($asym = getfield(flat_args, $i)))
            push!(arr_types, AT)
            push!(elem_exprs, :(@inbounds $asym[idx]))
        else
            push!(elem_exprs, :(_bc_elem(getfield(flat_args, $i), idx)))
        end
        DT = fieldtype(D, i)
        if DT === Nothing
            push!(ret_elems, :nothing)
        elseif DT <: AbstractArray
            dsym = Symbol(:da_, i)
            push!(init_stmts, :($dsym = getfield(dargs, $i)))
            push!(arr_types, DT)
            push!(accum_stmts,
                :(@inbounds $dsym[idx] += convert(eltype($dsym), getfield(gs, $i))))
            push!(ret_elems, dsym)
        elseif DT <: Base.RefValue
            dsym = Symbol(:dr_, i)
            ssym = Symbol(:sr_, i)
            ET = eltype(DT)
            push!(init_stmts, :($dsym = getfield(dargs, $i)))
            push!(init_stmts, :($ssym = zero($ET)))
            push!(accum_stmts, :($ssym += convert($ET, getfield(gs, $i))))
            push!(fin_stmts, :($dsym[] += $ssym))
            push!(ret_elems, dsym)
        else
            ssym = Symbol(:sn_, i)
            push!(init_stmts, :($ssym = getfield(dargs, $i)))
            push!(accum_stmts, :($ssym += convert($DT, getfield(gs, $i))))
            push!(ret_elems, ssym)
        end
    end
    # `_bc_fused_rev!` is only called after `_same_axes_all` verified every array matches `axes(dy)`.
    # Avoid multi-arg `eachindex(a1, a2, ...)` which pulls in Base's dynamic `_join_comma_and` error path.
    use_linear = all(T -> IndexStyle(T) === IndexLinear(), arr_types)
    iter_ex = use_linear ? :(eachindex(IndexLinear(), dy)) : :(CartesianIndices(axes(dy)))
    call_ex = Expr(:call, :_fused_pullback_kernel, :f, :(Val{$act_mask}()), :(dy[idx]),
        elem_exprs...)
    loop_ex = quote
        @inbounds for idx in $iter_ex
            gs = $call_ex
            $(accum_stmts...)
        end
    end
    return Expr(:block,
        init_stmts...,
        loop_ex,
        fin_stmts...,
        Expr(:tuple, ret_elems...))
end

@inline function _is_dual_safe_bc_fn_type(@nospecialize(F))::Bool
    F isa DataType && Base.issingletontype(F) || return false
    f = F.instance
    return _is_scalar_unary_func(f) ||
           f === Base.:+ || f === Base.:- || f === Base.:* ||
           f === Base.:/ || f === Base.:\ || f === Base.:^ ||
           f === Base.literal_pow || f === abs2 || f === conj ||
           f === atan || f === hypot
end

@inline @generated function _all_dual_safe_bc(::Type{_Fused{Tree,Fs}}) where {Tree,Fs}
    return all(i -> _is_dual_safe_bc_fn_type(fieldtype(Fs, i)), 1:fieldcount(Fs))
end
@inline _all_dual_safe_bc(::Type) = false

# Alias for primitive-only CPU fused reverse loops: inlined in 1st-order reverse mode,
# intercepted by fused `_ScalarDual`/`_BatchDual` rules in 2nd-order forward-over-reverse.
@inline _bc_fused_rev_prim!(dargs::Tuple, dy::AbstractArray, f::_Fused, flat_args::Tuple) = _bc_fused_rev!(
    dargs, dy, f, flat_args)

"""
    gpu_materialize_rev!(dargs, dy, bc)

Reverse pass for `Base.Broadcast.materialize(bc)`.
Flattens `bc` via `_flatten(bc)`. On CPU with matching array axes, executes a single
fused reverse loop (`O(1)` kernel evaluations regardless of argument count); otherwise
executes a fused GPU broadcast per active argument in `dargs` with `unbroadcast_add!`.
"""
function gpu_materialize_rev!(dargs::Tuple, dy, bc::Base.Broadcast.Broadcasted)
    flat = _flatten(bc)
    if _can_use_fused_rev(typeof(dargs), typeof(dy), typeof(flat.f), typeof(flat.args)) &&
       _same_axes_all(axes(dy), flat.args) && _same_axes_all(axes(dy), dargs)
        return eltype(dy) <: Base.IEEEFloat && _all_dual_safe_bc(typeof(flat.f)) ?
               _bc_fused_rev_prim!(dargs, dy, flat.f, flat.args) :
               _bc_fused_rev!(dargs, dy, flat.f, flat.args)
    end
    return _bc_rev_steps(dargs, dy, flat.f, flat.args)
end

function gpu_materialize_rev!(::Nothing, dy, bc::Base.Broadcast.Broadcasted)
    flat = _flatten(bc)
    N = length(flat.args)
    dargs = _default_bc_dargs(Val(1), Val(N), flat.args)
    if _can_use_fused_rev(typeof(dargs), typeof(dy), typeof(flat.f), typeof(flat.args)) &&
       _same_axes_all(axes(dy), flat.args) && _same_axes_all(axes(dy), dargs)
        return eltype(dy) <: Base.IEEEFloat && _all_dual_safe_bc(typeof(flat.f)) ?
               _bc_fused_rev_prim!(dargs, dy, flat.f, flat.args) :
               _bc_fused_rev!(dargs, dy, flat.f, flat.args)
    end
    return _bc_rev_steps(dargs, dy, flat.f, flat.args)
end

@inline function _any_alias(::Tuple{}, target)
    return false
end
@inline function _any_alias(t::Tuple, target)
    t1 = t[1]
    hit = (t1 !== nothing) && (_root_parent(t1) === _root_parent(target))
    return hit || _any_alias(Base.tail(t), target)
end

"""
    gpu_materialize_inplace_fwd!(dest, bc, ::Val{NeedSave})

Forward pass for in-place `Base.Broadcast.materialize!(dest, bc)`.
Saves `copy(dest)` only when `NeedSave == true`.
"""
@inline function gpu_materialize_inplace_fwd!(
        dest, bc::Base.Broadcast.Broadcasted, ::Val{NeedSave}) where {NeedSave}
    saved = NeedSave ? copy(dest) : nothing
    Base.Broadcast.materialize!(dest, bc)
    return (dest, saved)
end

"""
    gpu_materialize_inplace_rev!(ddest, dargs, dest, saved_dest, bc, ::Val{NeedSave}, ::Val{IsAccum})

Reverse pass for `Base.Broadcast.materialize!(dest, bc)`.
Restores `dest` from `saved_dest` BEFORE evaluating the reverse pass so overlapping
views read pre-write primal values.
- `IsAccum == true` (`y .+= rhs` where `rhs` does not alias `y`): propagates `ddest`
  to RHS operands without copying/zeroing `ddest`.
- Otherwise (`IsAccum == false` or `rhs` aliases `dest`): copies and zeros `ddest` when
  any RHS shadow shares memory with `ddest`, then accumulates into `dargs`.
"""
function gpu_materialize_inplace_rev!(
        ddest,
        dargs::Tuple,
        dest,
        saved_dest,
        bc::Base.Broadcast.Broadcasted,
        ::Val{NeedSave},
        ::Val{true}
) where {NeedSave}
    if NeedSave && saved_dest !== nothing
        copyto!(dest, saved_dest)
    end
    if ddest === nothing
        return dargs
    end
    # Fast accumulation path: y .+= rhs, ONLY valid when rhs does not alias y!
    if bc.f === Base.:+ && length(bc.args) == 2 && bc.args[1] === dest
        rhs = bc.args[2]
        if rhs isa Base.Broadcast.Broadcasted
            rhs_flat = _flatten(rhs)
            n_rhs = length(rhs_flat.args)
            rhs_dargs = length(dargs) == n_rhs + 1 ? Base.tail(dargs) : dargs
            if !_any_alias(rhs_dargs, ddest)
                rhs_grads = gpu_materialize_rev!(rhs_dargs, ddest, rhs)
                return length(dargs) == n_rhs + 1 ? (ddest, rhs_grads...) : rhs_grads
            end
        else
            rhs_darg = length(dargs) == 2 ? dargs[2] : dargs[1]
            if rhs_darg === nothing || _root_parent(rhs_darg) !== _root_parent(ddest)
                grad_rhs = if rhs_darg === nothing
                    nothing
                elseif rhs_darg isa AbstractArray
                    unbroadcast_add!(rhs_darg, ddest)
                elseif rhs_darg isa Base.RefValue
                    rhs_darg[] += unbroadcast_scalar(ddest)
                    rhs_darg
                elseif rhs_darg isa Number
                    rhs_darg + unbroadcast_scalar(ddest)
                else
                    nothing
                end
                return length(dargs) == 2 ? (ddest, grad_rhs) : (grad_rhs,)
            end
        end
    end
    # Fallback when RHS aliases dest (e.g., overlapping views): use exact general reverse
    return gpu_materialize_inplace_rev!(
        ddest, dargs, dest, nothing, bc, Val(false), Val(false))
end

function gpu_materialize_inplace_rev!(
        ddest,
        dargs::Tuple,
        dest,
        saved_dest,
        bc::Base.Broadcast.Broadcasted,
        ::Val{NeedSave},
        ::Val{false}
) where {NeedSave}
    # Restore primal dest FIRST so all overlapping views in `bc` see pre-write values
    if NeedSave && saved_dest !== nothing
        copyto!(dest, saved_dest)
    end
    if ddest === nothing
        return dargs
    end
    aliased = _any_alias(dargs, ddest)
    dy_prop = aliased ? copy(_natural(ddest)) : _natural(ddest)
    if aliased
        fill!(ddest, zero(eltype(ddest)))
    end
    grads = gpu_materialize_rev!(dargs, dy_prop, bc)
    if !aliased
        fill!(ddest, zero(eltype(ddest)))
    end
    return grads
end

#=============================================================================
 4. GPU-Native Reductions (Zero Scalar Indexing)
=============================================================================#

"""
    gpu_sum_rev!(dx, x, dy; dims=Colon())

GPU-native reverse rule for `sum(x; dims=dims)`. Delegates to `prim_sum_rev!`.
"""
@inline function gpu_sum_rev!(dx, x, dy; dims = Colon())
    prim_sum_rev!(dx, x, dy)
    return dx
end

"""
    gpu_prod_rev!(dx, x, y, dy; dims=Colon())

GPU-native reverse rule for `y = prod(x; dims=dims)` with safe zero handling
and zero scalar indexing.
"""
function gpu_prod_rev!(dx, x::AbstractArray{T}, y, dy; dims = Colon()) where {T}
    dx === nothing && return nothing
    zero_mask = iszero.(x)
    if dims === Colon()
        nzeros = Int(sum(zero_mask))
        if nzeros == 0
            dx .+= dy .* (y ./ x)
        elseif nzeros == 1
            safe_x = ifelse.(zero_mask, one(T), x)
            prod_nz = prod(safe_x)
            dx .+= ifelse.(zero_mask, dy .* prod_nz, zero(eltype(dx)))
        end
        return dx
    else
        nzeros = sum(zero_mask; dims = dims)
        safe_x = ifelse.(zero_mask, one(T), x)
        prod_nz = prod(safe_x; dims = dims)
        deriv_nz = y ./ safe_x
        dx .+= dy .*
               ifelse.(
            nzeros .== 0,
            deriv_nz,
            ifelse.(nzeros .== 1, ifelse.(zero_mask, prod_nz, zero(T)), zero(T))
        )
        return dx
    end
end

"""
    gpu_maximum_rev!(dx, x, m, dy; dims=Colon())

GPU-native reverse rule for `m = maximum(x; dims=dims)`. Ties share `dy` equally.
Delegates to `prim_extrema_rev!`.
"""
@inline function gpu_maximum_rev!(dx, x, m, dy; dims = Colon())
    prim_extrema_rev!(dx, x, m, dy; dims = dims)
    return dx
end

"""
    gpu_minimum_rev!(dx, x, m, dy; dims=Colon())

GPU-native reverse rule for `m = minimum(x; dims=dims)`. Ties share `dy` equally.
Delegates to `prim_extrema_rev!`.
"""
@inline function gpu_minimum_rev!(dx, x, m, dy; dims = Colon())
    prim_extrema_rev!(dx, x, m, dy; dims = dims)
    return dx
end

"""
    gpu_mapreduce_fwd(f, op, x; dims=Colon())

Forward pass for `mapreduce(f, op, x; dims=dims)`.
"""
@inline gpu_mapreduce_fwd(f, op, x; dims = Colon()) = mapreduce(f, op, x; dims = dims)

"""
    gpu_mapreduce_rev!(dx, f, op, x, y, dy; dims=Colon())

GPU-native reverse pass for `y = mapreduce(f, op, x; dims=dims)`.
Supports `op === +`, `op === max`, `op === min`, and `op === *`.
"""
function gpu_mapreduce_rev!(dx, f::F, op, x, y, dy; dims = Colon()) where {F}
    dx === nothing && return nothing
    if op === Base.:+ || op === Base.add_sum
        dx .+= _BwdSeeded{F,1}(f).(dy, x)
        return dx
    elseif op === max || op === Base.max || op === min || op === Base.min
        fx = f.(x)
        mask = (fx .== y)
        counts = max.(sum(mask; dims = dims), 1)
        dfx = ifelse.(mask, dy ./ counts, zero(eltype(fx)))
        dx .+= _BwdSeeded{F,1}(f).(dfx, x)
        return dx
    elseif op === Base.:* || op === Base.mul_prod
        fx = f.(x)
        dfx = fill!(similar(fx), zero(eltype(fx)))
        gpu_prod_rev!(dfx, fx, y, dy; dims = dims)
        dx .+= _BwdSeeded{F,1}(f).(dfx, x)
        return dx
    else
        throw(ArgumentError("Unsupported GPU mapreduce operator: $op"))
    end
end

#=============================================================================
 5. Structural Zero-Copy GPU Operations
=============================================================================#

@inline function gpu_permutedims_rev!(dx, dy, perm)
    dx === nothing && return nothing
    dx .+= permutedims(dy, invperm(perm))
    return dx
end

@inline function gpu_permutedims_rev!(dx, dy)
    dx === nothing && return nothing
    dx .+= permutedims(dy)
    return dx
end

@inline gpu_copy_rev!(dx, dy) = (dx === nothing || dy === nothing ? nothing :
                                 accumulate_tangent!(dx, dy))

@inline function gpu_copyto_fwd!(dst, src, ::Val{NeedSave}) where {NeedSave}
    saved = NeedSave ? copy(dst) : nothing
    copyto!(dst, src)
    return (dst, saved)
end

@inline function gpu_copyto_rev!(ddst, dsrc, dst, saved, v::Val, n::Int = length(dst))
    prim_copyto!_rev!(ddst, dsrc, dst, saved, v, n)
    return dsrc
end

@inline _cat_dim_size(A::AbstractArray, d::Int) = size(A, d)
@inline _cat_dim_size(A::Number, d::Int) = 1

function _cat_rev_loop!(
        ::Val{K}, ::Val{N}, offset::Int, dAs::Tuple, dy, As::Tuple, dims::Int) where {K,N}
    K > N && return nothing
    len_k = _cat_dim_size(As[K], dims)
    dA_k = dAs[K]
    if dA_k !== nothing
        sl = selectdim(dy, dims, offset:(offset + len_k - 1))
        if dA_k isa AbstractArray
            unbroadcast_add!(dA_k, sl)
        end
    end
    return _cat_rev_loop!(Val(K + 1), Val(N), offset + len_k, dAs, dy, As, dims)
end

# Cotangents of the numbers among the concatenated values, which have no shadow: those of the arrays are `nothing`
@inline _cat_number_cotangents(::Tuple{}, dy, ::Int, ::Int) = ()
@inline function _cat_number_cotangents(As::Tuple, dy, offset::Int, dims::Int)
    n = _cat_dim_size(As[1], dims)
    return (_cat_number_cotangent(As[1], dy, offset, dims),
        _cat_number_cotangents(Base.tail(As), dy, offset + n, dims)...)
end
@inline _cat_number_cotangent(A, dy, ::Int, ::Int) = nothing
@inline function _cat_number_cotangent(A::T, dy, offset::Int, dims::Int) where {T<:Number}
    is_inactive_type(T) && return nothing
    # A reduction, since the entry cannot be read from the device alone
    d = sum(selectdim(dy, dims, offset:offset))
    return convert(T, T <: Real ? real(d) : d)
end

@inline function _cat_slice_ranges(offsets::Tuple, A, ::Val{ND}, dims::Tuple) where {ND}
    return ntuple(Val(ND)) do d
        pos = findfirst(==(d), dims)
        if pos === nothing
            return Colon()
        else
            off = offsets[pos]
            len = _cat_dim_size(A, d)
            return off:(off + len - 1)
        end
    end
end

function gpu_cat_rev!(dAs::NTuple{N,Any}, dy, As::NTuple{N,Any}; dims) where {N}
    if dims isa Integer
        _cat_rev_loop!(Val(1), Val(N), 1, dAs, dy, As, Int(dims))
        return dAs
    elseif dims isa Tuple
        # General multi-dim cat along tuple `dims`
        offsets = ntuple(_ -> 1, length(dims))
        nd = ndims(dy)
        for k in 1:N
            A_k = As[k]
            dA_k = dAs[k]
            ranges = _cat_slice_ranges(offsets, A_k, Val(nd), dims)
            if dA_k !== nothing && dA_k isa AbstractArray
                unbroadcast_add!(dA_k, view(dy, ranges...))
            end
            offsets = offsets .+ map(d -> _cat_dim_size(A_k, d), dims)
        end
        return dAs
    else
        throw(ArgumentError("Unsupported cat dims type: $(typeof(dims))"))
    end
end

@inline gpu_vcat_rev!(dAs::Tuple, dy, As::Tuple) = gpu_cat_rev!(dAs, dy, As; dims = 1)
@inline gpu_hcat_rev!(dAs::Tuple, dy, As::Tuple) = gpu_cat_rev!(dAs, dy, As; dims = 2)

#=============================================================================
 6. GPU Slicing & Zero-Scalar-Indexing Scatter-Add
=============================================================================#

"""
    gpu_getindex_slice_rev!(dx, dy, idx...)

Reverse pass for slice `getindex(x, idx...)` using ranges/Colons.
"""
@inline function gpu_getindex_slice_rev!(dx, dy, idx...)
    dx === nothing && return nothing
    v = view(dx, idx...)
    if v isa AbstractArray
        unbroadcast_add!(v, dy)
    else
        v .= dy
    end
    return dx
end

"""
    gpu_scatter_add!(dx, idx, dy)

Accumulate `dx[idx[k]] += dy[k]` (handling duplicate indices in `idx`) with
zero scalar indexing on `AbstractGPUArray`.
"""
function gpu_scatter_add!(
        dx::AbstractArray{T}, idx::AbstractArray{<:Integer}, dy::AbstractArray) where {T}
    if !(dx isa AbstractGPUArray || idx isa AbstractGPUArray || dy isa AbstractGPUArray)
        @inbounds for (k, i) in pairs(idx)
            dx[i] += dy[k]
        end
        return dx
    end
    N = length(dx)
    M = length(idx)
    (N == 0 || M == 0) && return dx

    dx_vec = vec(dx)
    idx_flat = vec(idx)
    dy_flat = vec(dy)
    grid = copyto!(similar(idx, Int, N), collect(1:N))

    # Chunk along M so the equality mask never exceeds ~1M elements in VRAM
    chunk = max(1, fld(1_000_000, N))
    S = T <: Integer ? float(T) : T
    for start in 1:chunk:M
        stop = min(start + chunk - 1, M)
        idx_c = view(idx_flat, start:stop)
        dy_c = view(dy_flat, start:stop)
        mask = S.(grid .== permutedims(idx_c))
        LinearAlgebra.mul!(dx_vec, mask, S.(dy_c), one(S), one(S))
    end
    return dx
end

@inline gpu_scatter_add!(::Nothing, idx, dy) = nothing

"""
    gpu_getindex_gather_rev!(dx, dy, idx...)

Reverse pass for `getindex(x, idx...)` supporting slice indices as well as
indirect GPU integer array indices (`x[idx_gpu]`, `x[:, idx_gpu]`, `x[idx_gpu, :]`).
"""
function gpu_getindex_gather_rev!(dx, dy, idx::AbstractArray{<:Integer})
    dx === nothing && return nothing
    return gpu_scatter_add!(dx, idx, dy)
end

function gpu_getindex_gather_rev!(dx::AbstractMatrix{T}, dy::AbstractMatrix,
        ::Colon, idx::AbstractArray{<:Integer}) where {T}
    if !(dx isa AbstractGPUArray || idx isa AbstractGPUArray || dy isa AbstractGPUArray)
        @inbounds for (k, j) in pairs(idx)
            view(dx, :, j) .+= view(dy, :, k)
        end
        return dx
    end
    N2 = size(dx, 2)
    M = length(idx)
    (N2 == 0 || M == 0) && return dx
    idx_flat = vec(idx)
    grid = copyto!(similar(idx, Int, N2), collect(1:N2))
    chunk = max(1, fld(1_000_000, N2))
    S = T <: Integer ? float(T) : T
    for start in 1:chunk:M
        stop = min(start + chunk - 1, M)
        idx_c = view(idx_flat, start:stop)
        dy_c = view(dy, :, start:stop)
        mask = S.(grid .== permutedims(idx_c))
        LinearAlgebra.mul!(dx, S.(dy_c), transpose(mask), one(S), one(S))
    end
    return dx
end

function gpu_getindex_gather_rev!(dx::AbstractMatrix{T}, dy::AbstractMatrix,
        idx::AbstractArray{<:Integer}, ::Colon) where {T}
    if !(dx isa AbstractGPUArray || idx isa AbstractGPUArray || dy isa AbstractGPUArray)
        @inbounds for (k, i) in pairs(idx)
            view(dx, i, :) .+= view(dy, k, :)
        end
        return dx
    end
    N1 = size(dx, 1)
    M = length(idx)
    (N1 == 0 || M == 0) && return dx
    idx_flat = vec(idx)
    grid = copyto!(similar(idx, Int, N1), collect(1:N1))
    chunk = max(1, fld(1_000_000, N1))
    S = T <: Integer ? float(T) : T
    for start in 1:chunk:M
        stop = min(start + chunk - 1, M)
        idx_c = view(idx_flat, start:stop)
        dy_c = view(dy, start:stop, :)
        mask = S.(grid .== permutedims(idx_c))
        LinearAlgebra.mul!(dx, mask, S.(dy_c), one(S), one(S))
    end
    return dx
end

# Indices for which a view of the shadow receives each cotangent once
const _SliceIndex = Union{Integer,Colon,AbstractUnitRange,StepRange}
# `Bool <: Integer`, but a mask selects the positions where it is true
function gpu_getindex_gather_rev!(dx::AbstractArray, dy, mask::AbstractArray{Bool})
    return gpu_scatter_add!(dx, _device_index(dx, _mask_positions(mask)), dy)
end
function gpu_getindex_gather_rev!(
        dx::AbstractMatrix, dy::AbstractMatrix, ::Colon, mask::AbstractArray{Bool})
    return gpu_getindex_gather_rev!(dx, dy, :, _device_index(dx, _mask_positions(mask)))
end
function gpu_getindex_gather_rev!(
        dx::AbstractMatrix, dy::AbstractMatrix, mask::AbstractArray{Bool}, ::Colon)
    return gpu_getindex_gather_rev!(dx, dy, _device_index(dx, _mask_positions(mask)), :)
end
# Any other combination may repeat an entry: the positions are computed on the host, from the indices of an array of
# the same size
function gpu_getindex_gather_rev!(dx, dy, idx...)
    dx === nothing && return nothing
    all(i -> i isa _SliceIndex, idx) && return gpu_getindex_slice_rev!(dx, dy, idx...)
    positions = LinearIndices(axes(dx))[map(_host_index, idx)...]
    return gpu_scatter_add!(dx, _device_index(dx, vec(collect(positions))), dy)
end

_host_index(i) = i
_host_index(i::AbstractArray) = i isa AbstractRange || !is_gpu_array(i) ? i : Array(i)
_mask_positions(mask::AbstractArray{Bool}) = findall(vec(_host_index(mask)))
function _device_index(dx, idx::AbstractArray)
    is_gpu_array(dx) && !is_gpu_array(idx) ?
    copyto!(similar(dx, Int, length(idx)), idx) : idx
end

@inline function gpu_setindex_fwd!(A, v, ::Val{NeedSave}, idx...) where {NeedSave}
    saved = NeedSave ? copy(view(A, idx...)) : nothing
    setindex!(A, v, idx...)
    return (A, saved)
end

@inline function gpu_setindex_rev!(
        dA, dv, A, saved, ::Val{NeedSave}, idx...) where {NeedSave}
    if NeedSave && saved !== nothing
        copyto!(view(A, idx...), saved)
    end
    ret_dv = if dA === nothing
        dv
    else
        v_dA = view(dA, idx...)
        aliased = dv isa AbstractArray && _root_parent(dv) === _root_parent(dA)
        d_prop = aliased ? copy(v_dA) : v_dA
        if aliased
            fill!(v_dA, zero(eltype(dA)))
        end
        out = if dv === nothing
            nothing
        elseif dv isa AbstractArray
            unbroadcast_add!(dv, d_prop)
        elseif dv isa Base.RefValue
            dv[] += unbroadcast_scalar(d_prop)
            dv
        elseif dv isa Number
            dv + unbroadcast_scalar(d_prop)
        else
            nothing
        end
        if !aliased
            fill!(v_dA, zero(eltype(dA)))
        end
        out
    end
    return ret_dv
end

#=============================================================================
 7. GPU LinearAlgebra Rules (100% GPU-Native, Zero Scalar Indexing)
=============================================================================#

"""
    gpu_matmul_rev!(dA, dB, A, B, dC)

Reverse pass for `C = A * B` covering matrix-matrix, matrix-vector,
adjoint-vector * vector, vector * adjoint-vector, and scalar-array products.
Array-array products delegate to `prim_matmul_rev!`.
"""
@inline function gpu_matmul_rev!(dA, dB, A::AbstractArray, B::AbstractArray, dC)
    prim_matmul_rev!(dA, dB, A, B, dC)
    return (dA, dB)
end

function gpu_matmul_rev!(dA, dB, A::AbstractArray, b::Number, dC::AbstractArray)
    if dA !== nothing
        dA .+= conj(b) .* dC
    end
    db_grad = (dB === nothing) ? nothing : LinearAlgebra.dot(A, dC)
    if dB isa Base.RefValue
        dB[] += db_grad
    end
    return (dA, dB isa Number ? dB + db_grad : (dB isa Base.RefValue ? dB : db_grad))
end

function gpu_matmul_rev!(dA, dB, a::Number, B::AbstractArray, dC::AbstractArray)
    da_grad = (dA === nothing) ? nothing : LinearAlgebra.dot(B, dC)
    if dA isa Base.RefValue
        dA[] += da_grad
    end
    if dB !== nothing
        dB .+= conj(a) .* dC
    end
    return (dA isa Number ? dA + da_grad : (dA isa Base.RefValue ? dA : da_grad), dB)
end

@inline function gpu_mul_fwd!(C, A, B, ::Val{NeedSave}) where {NeedSave}
    saved = NeedSave ? copy(C) : nothing
    LinearAlgebra.mul!(C, A, B)
    return (C, saved)
end

@inline function gpu_mul_rev!(dC, dA, dB, C, saved_C, A, B, v::Val)
    prim_mul!_rev!(dC, dA, dB, C, A, B, saved_C, v)
    return (dA, dB)
end

@inline function gpu_mul5_fwd!(C, A, B, α, β, ::Val{NeedSave}) where {NeedSave}
    saved = NeedSave ? copy(C) : nothing
    LinearAlgebra.mul!(C, A, B, α, β)
    return (C, saved)
end

@inline _accum_scalar_arg(::Nothing, g) = nothing
@inline _accum_scalar_arg(d::Base.RefValue, g) = (d[] += g; d)
@inline _accum_scalar_arg(d, g) = d + g

@inline function gpu_mul5_rev!(
        dC, dA, dB, dα, dβ, C, saved_C, A, B, α, β, v::Val)
    gα, gβ = prim_mul!_rev!(dC, dA, dB, C, A, B, α, β, saved_C, v)
    return (dA, dB, _accum_scalar_arg(dα, gα), _accum_scalar_arg(dβ, gβ))
end

@inline function gpu_dot_rev!(dx, dy, x, y, dz)
    prim_dot_rev!(dx, dy, x, y, dz)
    return (dx, dy)
end

function gpu_norm_rev!(dx, x, y, dy; p::Real = 2)
    dx === nothing && return nothing
    if p == 2
        iszero(y) && return dx
        dx .+= (dy / y) .* x
        return dx
    elseif p == 1
        dx .+= dy .* sign.(x)
        return dx
    elseif p == Inf || p == -Inf
        mask = (abs.(x) .== y)
        counts = max(sum(mask), 1)
        dx .+= (dy / counts) .* mask .* sign.(x)
        return dx
    else
        iszero(y) && return dx
        ax = abs.(x)
        if p < 1
            safe_ax = ifelse.(iszero.(x), one(eltype(ax)), ax)
            dx .+= ifelse.(
                iszero.(x),
                zero(eltype(dx)),
                (dy * (y^(1 - p))) .* (safe_ax .^ (p - 1)) .* sign.(x)
            )
        else
            dx .+= (dy * (y^(1 - p))) .* (ax .^ (p - 1)) .* sign.(x)
        end
        return dx
    end
end

function gpu_tr_rev!(dA::AbstractMatrix{T}, A, dy) where {T}
    dA === nothing && return nothing
    if !(dA isa AbstractGPUArray)
        n = min(size(dA, 1), size(dA, 2))
        @inbounds for i in 1:n
            dA[i, i] += dy
        end
        return dA
    end
    m, n = size(dA)
    rows = copyto!(similar(dA, Int, m), collect(1:m))
    cols = copyto!(similar(dA, Int, n), collect(1:n))
    dA .+= ifelse.(rows .== permutedims(cols), dy, zero(T))
    return dA
end
@inline gpu_tr_rev!(::Nothing, A, dy) = nothing

function _gpu_identity_like(A::AbstractMatrix{T}) where {T}
    n = size(A, 1)
    rows = copyto!(similar(A, Int, n), collect(1:n))
    cols = copyto!(similar(A, Int, n), collect(1:n))
    return ifelse.(rows .== permutedims(cols), one(T), zero(T))
end

@inline _gpu_inv(A::AbstractMatrix) = is_gpu_array(A) ? (A \ _gpu_identity_like(A)) : inv(A)

# With `X = A⁺ B`, the cotangent of `B` is `Y = A⁺ᴴ dX` and that of `A` is `-Y Xᴴ`. When `A` is not square, `A` also
# acts through the residual `B - A X` (more rows than columns) or through the part of `dX` outside of the image of
# `Aᴴ` (more columns), as in `_solve_matrix_rev!` on the CPU. `\` applies `A⁺` and `A⁺ᴴ`.
function gpu_ldiv_rev!(dA, dB, A, B, X, dX)
    (dA === nothing && dB === nothing) && return (dA, dB)
    Y = adjoint(A) \ dX
    m, n = size(A, 1), size(A, 2)
    if m > n
        _check_full_rank(adjoint(A), Y, dX)
        dA === nothing ||
            _add_outer!(dA, B .- A * X, A \ Y)
    elseif m < n
        _check_full_rank(A, X, B)
        dA === nothing ||
            _add_outer!(dA, adjoint(A) \ X, dX .- adjoint(A) * Y)
    end
    if dB !== nothing
        dB .+= Y
    end
    if dA !== nothing
        if X isa AbstractVector
            LinearAlgebra.mul!(
                dA, reshape(Y, :, 1), adjoint(X), -one(eltype(dA)), one(eltype(dA)))
        else
            LinearAlgebra.mul!(dA, Y, adjoint(X), -one(eltype(dA)), one(eltype(dA)))
        end
    end
    return (dA, dB)
end

# dA += U Vᴴ
_as_columns(U::AbstractVector) = reshape(U, :, 1)
_as_columns(U::AbstractMatrix) = U
function _add_outer!(dA, U, V)
    T = eltype(dA)
    LinearAlgebra.mul!(dA, _as_columns(U), adjoint(_as_columns(V)), one(T), one(T))
    return nothing
end
# A wide matrix has full rank only if `W Z = C` has a solution for any `C`. The derivative of `A \ B` does not exist
# otherwise, and the CPU rule throws the same error.
function _check_full_rank(W, Z, C)
    r = LinearAlgebra.norm(W * Z .- C)
    scale = LinearAlgebra.norm(W) * LinearAlgebra.norm(Z) + LinearAlgebra.norm(C)
    r <= sqrt(eps(typeof(r))) * scale || _throw_rank_deficient()
    return nothing
end

@inline function gpu_det_rev!(dA, A, y, dy)
    prim_det_rev!(dA, A, y, dy)
    return dA
end

function gpu_logdet_rev!(dA, A, dy)
    dA === nothing && return nothing
    invA = _gpu_inv(A)
    dA .+= dy .* adjoint(invA)
    return dA
end
@inline gpu_logdet_rev!(dA, A, y, dy) = gpu_logdet_rev!(dA, A, dy)

#=============================================================================
 8. Unified Type-Stable High-Level Array/GPU Rule Dispatcher (gpu_fwd / gpu_rev)
=============================================================================#

"""
    _BCShadow{A<:Tuple}

Lightweight parallel shadow tree mirroring a `Base.Broadcast.Broadcasted` tree.
`_flatten_bc_shadows` flattens it in the exact same leaf order as `Base.Broadcast.flatten`.
"""
struct _BCShadow{A<:Tuple}
    args::A
end

@inline _bc_shadow_args(::Nothing) = nothing
@inline _bc_shadow_args(s::_BCShadow) = s.args
@inline _bc_shadow_args(s::Base.Broadcast.Broadcasted) = s.args
@inline _bc_shadow_args(s::NamedTuple{(:style, :f, :args, :axes)}) = s.args
@inline _bc_shadow_args(s::Tuple) = s
@inline _bc_shadow_args(s) = nothing

@inline _bc_leaf_shadow(a, ::Nothing) = nothing
@inline _bc_leaf_shadow(a::T, sh) where {T} = is_inactive_type(T) ? nothing : sh

@inline _flatten_bc_nothings(a::Base.Broadcast.Broadcasted) = _flatten_bc_guided(
    a.args, nothing)
@inline _flatten_bc_nothings(a) = (nothing,)

@inline _flatten_bc_leaf(a::Base.Broadcast.Broadcasted, sh) = _flatten_bc_guided(
    a.args, _bc_shadow_args(sh))
@inline _flatten_bc_leaf(a, sh) = (_bc_leaf_shadow(a, sh),)

@inline _flatten_bc_guided(::Tuple{}, ::Nothing) = ()
@inline _flatten_bc_guided(::Tuple{}, ::Tuple) = ()
@inline function _flatten_bc_guided(args::Tuple, ::Nothing)
    return (_flatten_bc_nothings(args[1])...,
        _flatten_bc_guided(Base.tail(args), nothing)...)
end
@inline function _flatten_bc_guided(args::Tuple, sh::Tuple)
    return (_flatten_bc_leaf(args[1], sh[1])...,
        _flatten_bc_guided(Base.tail(args), Base.tail(sh))...)
end

@inline _flatten_bc_shadows(sh, bc::Base.Broadcast.Broadcasted) = _flatten_bc_guided(
    bc.args, _bc_shadow_args(sh))

@inline _flatten_bc_shadows(::Nothing) = nothing
@inline _flatten_bc_shadows(s::_BCShadow) = _flatten_bc_tuple(s.args)
@inline _flatten_bc_shadows(s::Base.Broadcast.Broadcasted) = _flatten_bc_tuple(s.args)
@inline _flatten_bc_shadows(s::NamedTuple{(:style, :f, :args, :axes)}) = _flatten_bc_shadows(
    s.args)
@inline _flatten_bc_shadows(t::Tuple) = _flatten_bc_tuple(t)
@inline _flatten_bc_shadows(x) = (x,)

@inline _flatten_bc_tuple(::Tuple{}) = ()
@inline function _flatten_bc_tuple(t::Tuple)
    h = t[1]
    rest = _flatten_bc_tuple(Base.tail(t))
    if h isa _BCShadow || h isa Base.Broadcast.Broadcasted
        return (_flatten_bc_tuple(h.args)..., rest...)
    elseif h isa NamedTuple{(:style, :f, :args, :axes)} && h.args isa Tuple
        return (_flatten_bc_tuple(h.args)..., rest...)
    else
        return (h, rest...)
    end
end

# Unified forward dispatcher: returns (primal_result, tape_for_rev)
# The usual push records this result after the broadcast completes.
@inline function _broadcast_buffer(s::Stack{A}, bc) where {A<:Array}
    i = s.ptr + 1
    if i <= length(s.data) && isassigned(s.data, i)
        y = @inbounds s.data[i]
        axes(y) == axes(bc) && return y
    end
    return similar(bc, eltype(A))
end
@inline function _buffered_broadcast(s, bc)
    ibc = Base.Broadcast.instantiate(bc)
    return (copyto!(_broadcast_buffer(s, ibc), ibc), nothing)
end

@inline function gpu_fwd(
        ::typeof(Base.Broadcast.materialize), bc::Base.Broadcast.Broadcasted)
    return (Base.Broadcast.materialize(bc), nothing)
end
@inline function gpu_fwd(::typeof(Base.Broadcast.materialize), x)
    return (Base.Broadcast.materialize(x), nothing)
end
@inline function gpu_fwd(
        ::typeof(Base.Broadcast.materialize!), dest, bc::Base.Broadcast.Broadcasted)
    need_save = _any_alias(_flatten(bc).args, dest)
    return need_save ? gpu_materialize_inplace_fwd!(dest, bc, Val(true)) :
           gpu_materialize_inplace_fwd!(dest, bc, Val(false))
end
@inline function _gpu_materialize_inplace_fwd_checked!(
        ::Val{true}, dest, bc::Base.Broadcast.Broadcasted)
    return gpu_materialize_inplace_fwd!(dest, bc, Val(true))
end
@inline function _gpu_materialize_inplace_fwd_checked!(
        ::Val{false}, dest, bc::Base.Broadcast.Broadcasted)
    return gpu_fwd(Base.Broadcast.materialize!, dest, bc)
end
@inline function _gpu_materialize_inplace_fwd_checked!(
        ::Val{ForceSave}, dest, src) where {ForceSave}
    return gpu_fwd(Base.Broadcast.materialize!, dest, src)
end
@inline function gpu_fwd(::typeof(Base.Broadcast.materialize!), dest, src)
    saved = copy(dest)
    Base.Broadcast.materialize!(dest, src)
    return (dest, saved)
end
@inline gpu_fwd(::typeof(Base.sum), x) = (sum(x), nothing)
@inline gpu_fwd(::typeof(Base.sum), f, x) = (sum(f, x), nothing)
@inline gpu_fwd(::typeof(Base.prod), x) =
    let y = prod(x)
        (y, y)
    end
@inline gpu_fwd(::typeof(Base.maximum), x) =
    let y = maximum(x)
        (y, y)
    end
@inline gpu_fwd(::typeof(Base.minimum), x) =
    let y = minimum(x)
        (y, y)
    end
@inline gpu_fwd(::typeof(Base.mapreduce), f, op, x) =
    let y = mapreduce(f, op, x)
        (y, y)
    end
@inline gpu_fwd(::typeof(Base.:*), A, B) = (A * B, nothing)
@inline gpu_fwd(::typeof(Base.:+), A, B) = (A + B, nothing)
@inline gpu_fwd(::typeof(Base.:-), A, B) = (A - B, nothing)
@inline gpu_fwd(::typeof(Base.:-), A) = (-A, nothing)
@inline gpu_fwd(::typeof(LinearAlgebra.mul!), C, A, B) = gpu_mul_fwd!(C, A, B, Val(true))
@inline gpu_fwd(::typeof(LinearAlgebra.mul!), C, A, B, α, β) = gpu_mul5_fwd!(
    C, A, B, α, β, Val(true))
@inline gpu_fwd(::typeof(LinearAlgebra.dot), x, y) = (LinearAlgebra.dot(x, y), nothing)
@inline gpu_fwd(::typeof(LinearAlgebra.norm), x) =
    let y = LinearAlgebra.norm(x)
        (y, y)
    end
@inline gpu_fwd(::typeof(LinearAlgebra.tr), A) = (LinearAlgebra.tr(A), nothing)
@inline gpu_fwd(::typeof(Base.:\), A, B) =
    let X = A \ B
        (X, X)
    end
@inline gpu_fwd(::typeof(LinearAlgebra.det), A) =
    let y = LinearAlgebra.det(A)
        (y, y)
    end
@inline gpu_fwd(::typeof(LinearAlgebra.logdet), A) = (LinearAlgebra.logdet(A), nothing)
@inline gpu_fwd(::typeof(Base.permutedims), A, perm) = (permutedims(A, perm), nothing)
@inline gpu_fwd(::typeof(Base.permutedims), A) = (permutedims(A), nothing)
@inline gpu_fwd(::typeof(Base.copy), A) = (copy(A), nothing)
@inline gpu_fwd(::typeof(Base.copyto!), dst, src) = gpu_copyto_fwd!(dst, src, Val(true))
@inline gpu_fwd(::typeof(Base.vcat), As...) = (vcat(As...), nothing)
@inline gpu_fwd(::typeof(Base.hcat), As...) = (hcat(As...), nothing)
@inline gpu_fwd(::typeof(Base.fill!), A, v) =
    let saved = copy(A)
        fill!(A, v)
        (A, saved)
    end
@inline gpu_fwd(::typeof(Base.getindex), A, idx...) = (getindex(A, idx...), nothing)
@inline gpu_fwd(::typeof(Base.setindex!), A, v, idx...) = gpu_setindex_fwd!(
    A, v, Val(true), idx...)
@inline gpu_fwd(fn, args...) = (fn(args...), nothing)

# Unified reverse dispatcher: accumulates into shadows in-place & returns tuple of active scalar grads
function gpu_rev(f, dy, rtape, args::Tuple, shadows::Tuple)
    throw(ArgumentError("IRDiff reverse mode has no rule for `$f` over GPU arrays with arguments of types \
        $(map(typeof, args))"))
end
@inline function gpu_rev(
        ::typeof(Base.Broadcast.materialize), dy, rtape, args::Tuple, shadows::Tuple)
    dy === nothing && return (nothing,)
    bc = args[1]
    sh_bc = shadows[1]
    if bc isa Base.Broadcast.Broadcasted
        flat_dargs = _flatten_bc_shadows(sh_bc, bc)
        gpu_materialize_rev!(flat_dargs, _natural(dy), bc)
    elseif bc === nothing
        error("IRDiff internal error: the arguments of a broadcast were not recorded")
    elseif sh_bc !== nothing
        accumulate_tangent!(sh_bc, dy)
    end
    return (nothing,)
end

@inline function gpu_rev(
        ::typeof(Base.Broadcast.materialize!), dy, rtape, args::Tuple, shadows::Tuple)
    dest, bc = args[1], args[2]
    ddest, sh_bc = shadows[1], shadows[2]
    if bc isa Base.Broadcast.Broadcasted
        flat_dargs = _flatten_bc_shadows(sh_bc, bc)
        need_save = rtape !== nothing
        is_accum = (bc.f === Base.:+ && length(bc.args) == 2 && bc.args[1] === dest)
        if is_accum
            gpu_materialize_inplace_rev!(
                ddest, flat_dargs, dest, rtape, bc, Val(need_save), Val(true))
        else
            gpu_materialize_inplace_rev!(
                ddest, flat_dargs, dest, rtape, bc, Val(need_save), Val(false))
        end
    else
        gpu_copyto_rev!(ddest, sh_bc, dest, rtape, Val(rtape !== nothing))
    end
    return (nothing, nothing)
end

@inline function gpu_rev(
        ::typeof(Base.sum), dy, rtape, args::Tuple{Any}, shadows::Tuple{Any})
    dy === nothing && return (nothing,)
    gpu_sum_rev!(shadows[1], args[1], dy)
    return (nothing,)
end

@inline function gpu_rev(
        ::typeof(Base.sum), dy, rtape, args::Tuple{Any,Any}, shadows::Tuple{Any,Any})
    dy === nothing && return (nothing, nothing)
    gpu_mapreduce_rev!(shadows[2], args[1], Base.:+, args[2], rtape, dy)
    return (nothing, nothing)
end

@inline function gpu_rev(
        ::typeof(Base.prod), dy, rtape, args::Tuple{Any}, shadows::Tuple{Any})
    dy === nothing && return (nothing,)
    gpu_prod_rev!(shadows[1], args[1], rtape, dy)
    return (nothing,)
end

@inline function gpu_rev(
        ::typeof(Base.maximum), dy, rtape, args::Tuple{Any}, shadows::Tuple{Any})
    dy === nothing && return (nothing,)
    gpu_maximum_rev!(shadows[1], args[1], rtape, dy)
    return (nothing,)
end

@inline function gpu_rev(
        ::typeof(Base.minimum), dy, rtape, args::Tuple{Any}, shadows::Tuple{Any})
    dy === nothing && return (nothing,)
    gpu_minimum_rev!(shadows[1], args[1], rtape, dy)
    return (nothing,)
end

@inline function gpu_rev(::typeof(Base.mapreduce), dy, rtape,
        args::Tuple{Any,Any,Any}, shadows::Tuple{Any,Any,Any})
    dy === nothing && return (nothing, nothing, nothing)
    gpu_mapreduce_rev!(shadows[3], args[1], args[2], args[3], rtape, dy)
    return (nothing, nothing, nothing)
end

@inline function gpu_rev(
        ::typeof(Base.:*), dy, rtape, args::Tuple{Any,Any}, shadows::Tuple{Any,Any})
    dy === nothing && return (nothing, nothing)
    A, B = args[1], args[2]
    dA, dB = shadows[1], shadows[2]
    if A isa Number && B isa AbstractArray
        gA = LinearAlgebra.dot(B, dy)
        dB !== nothing && (dB .+= conj(A) .* dy)
        return (gA, nothing)
    elseif A isa AbstractArray && B isa Number
        dA !== nothing && (dA .+= conj(B) .* dy)
        gB = LinearAlgebra.dot(A, dy)
        return (nothing, gB)
    else
        gpu_matmul_rev!(dA, dB, A, B, dy)
        return (nothing, nothing)
    end
end

@inline function gpu_rev(
        ::typeof(Base.:+), dy, rtape, args::Tuple{Any,Any}, shadows::Tuple{Any,Any})
    dy === nothing && return (nothing, nothing)
    shadows[1] !== nothing && (shadows[1] .+= dy)
    shadows[2] !== nothing && (shadows[2] .+= dy)
    return (nothing, nothing)
end

@inline function gpu_rev(
        ::typeof(Base.:-), dy, rtape, args::Tuple{Any,Any}, shadows::Tuple{Any,Any})
    dy === nothing && return (nothing, nothing)
    shadows[1] !== nothing && (shadows[1] .+= dy)
    shadows[2] !== nothing && (shadows[2] .-= dy)
    return (nothing, nothing)
end

@inline function gpu_rev(
        ::typeof(Base.:-), dy, rtape, args::Tuple{Any}, shadows::Tuple{Any})
    dy === nothing && return (nothing,)
    shadows[1] !== nothing && (shadows[1] .-= dy)
    return (nothing,)
end

@inline function gpu_rev(::typeof(LinearAlgebra.mul!), dy, rtape,
        args::Tuple{Any,Any,Any}, shadows::Tuple{Any,Any,Any})
    gpu_mul_rev!(shadows[1], shadows[2], shadows[3], args[1],
        rtape, args[2], args[3], Val(rtape !== nothing))
    return (nothing, nothing, nothing)
end

@inline function gpu_rev(::typeof(LinearAlgebra.mul!), dy, rtape,
        args::Tuple{Any,Any,Any,Any,Any}, shadows::Tuple{Any,Any,Any,Any,Any})
    gα, gβ = prim_mul!_rev!(
        shadows[1], shadows[2], shadows[3], args[1],
        args[2], args[3], args[4], args[5], rtape, Val(rtape !== nothing))
    return (nothing, nothing, nothing, gα, gβ)
end

@inline function gpu_rev(::typeof(LinearAlgebra.dot), dy, rtape,
        args::Tuple{Any,Any}, shadows::Tuple{Any,Any})
    dy === nothing && return (nothing, nothing)
    gpu_dot_rev!(shadows[1], shadows[2], args[1], args[2], dy)
    return (nothing, nothing)
end

@inline function gpu_rev(
        ::typeof(LinearAlgebra.norm), dy, rtape, args::Tuple{Any}, shadows::Tuple{Any})
    dy === nothing && return (nothing,)
    gpu_norm_rev!(shadows[1], args[1], rtape, dy)
    return (nothing,)
end

@inline function gpu_rev(
        ::typeof(LinearAlgebra.tr), dy, rtape, args::Tuple{Any}, shadows::Tuple{Any})
    dy === nothing && return (nothing,)
    gpu_tr_rev!(shadows[1], args[1], dy)
    return (nothing,)
end

@inline function gpu_rev(
        ::typeof(Base.:\), dy, rtape, args::Tuple{Any,Any}, shadows::Tuple{Any,Any})
    dy === nothing && return (nothing, nothing)
    gpu_ldiv_rev!(shadows[1], shadows[2], args[1], args[2], rtape, dy)
    return (nothing, nothing)
end

@inline function gpu_rev(
        ::typeof(LinearAlgebra.det), dy, rtape, args::Tuple{Any}, shadows::Tuple{Any})
    dy === nothing && return (nothing,)
    gpu_det_rev!(shadows[1], args[1], rtape, dy)
    return (nothing,)
end

@inline function gpu_rev(
        ::typeof(LinearAlgebra.logdet), dy, rtape, args::Tuple{Any}, shadows::Tuple{Any})
    dy === nothing && return (nothing,)
    gpu_logdet_rev!(shadows[1], args[1], dy)
    return (nothing,)
end

@inline function gpu_rev(::typeof(Base.permutedims), dy, rtape,
        args::Tuple{Any,Any}, shadows::Tuple{Any,Any})
    dy === nothing && return (nothing, nothing)
    gpu_permutedims_rev!(shadows[1], dy, args[2])
    return (nothing, nothing)
end

@inline function gpu_rev(
        ::typeof(Base.permutedims), dy, rtape, args::Tuple{Any}, shadows::Tuple{Any})
    dy === nothing && return (nothing,)
    gpu_permutedims_rev!(shadows[1], dy)
    return (nothing,)
end

@inline function gpu_rev(
        ::typeof(Base.copy), dy, rtape, args::Tuple{Any}, shadows::Tuple{Any})
    dy === nothing && return (nothing,)
    gpu_copy_rev!(shadows[1], dy)
    return (nothing,)
end

@inline function gpu_rev(
        ::typeof(Base.copyto!), dy, rtape, args::Tuple{Any,Any}, shadows::Tuple{Any,Any})
    gpu_copyto_rev!(
        shadows[1], shadows[2], args[1], rtape, Val(rtape !== nothing), length(args[2]))
    return (nothing, nothing)
end

@inline function gpu_rev(::typeof(Base.vcat), dy, rtape, args::Tuple, shadows::Tuple)
    dy === nothing && return map(_ -> nothing, args)
    gpu_vcat_rev!(shadows, dy, args)
    return _cat_number_cotangents(args, dy, 1, 1)
end

@inline function gpu_rev(::typeof(Base.hcat), dy, rtape, args::Tuple, shadows::Tuple)
    dy === nothing && return map(_ -> nothing, args)
    gpu_hcat_rev!(shadows, dy, args)
    return _cat_number_cotangents(args, dy, 1, 2)
end

@inline function gpu_rev(
        ::typeof(Base.fill!), dy, rtape, args::Tuple{Any,Any}, shadows::Tuple{Any,Any})
    dv = prim_fill!_rev!(shadows[1], args[1], rtape, Val(rtape !== nothing))
    return (nothing, dv === nothing ? zero(args[2]) : dv)
end

@inline function gpu_rev(::typeof(Base.getindex), dy, rtape, args::Tuple, shadows::Tuple)
    dy === nothing && return map(_ -> nothing, args)
    gpu_getindex_gather_rev!(shadows[1], dy, Base.tail(args)...)
    return map(_ -> nothing, args)
end

@inline function gpu_rev(::typeof(Base.setindex!), dy, rtape, args::Tuple, shadows::Tuple)
    A, v = args[1], args[2]
    idxs = Base.tail(Base.tail(args))
    dA, dv_sh = shadows[1], shadows[2]
    dv = gpu_setindex_rev!(
        dA, dv_sh === nothing ? (v isa Number ? zero(v) : nothing) : dv_sh,
        A, rtape, Val(rtape !== nothing), idxs...)
    return (nothing, v isa Number ? dv : nothing, map(_ -> nothing, idxs)...)
end
