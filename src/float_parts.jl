#=============================================================================
 Functions that work on the digits of a number

 `frexp`, `modf`, `nextfloat`... read or change the bits of a number, or call MPFR for a `BigFloat`: nothing can be
 differentiated in their code. They are replaced by the arithmetic that they stand for, where what comes from the
 digits (an exponent, an integer part) is a constant. Where this arithmetic may differ from the function (infinities,
 signed zeros, several roundings), `_with_value` keeps the value that Base returns.
=============================================================================#

# Constants of these formulas
_next_value(f::F, x, n...) where {F} = f(x, n...)
_fractional_part(x) = modf(x)[1]
_ldexp_value(x, n) = ldexp(x, n)
# `x * a * b` is the significand of `x`; two factors, because one could overflow
function _significand_scales(x::T) where {T<:AbstractFloat}
    (isfinite(x) && !iszero(x)) || return (one(T), one(T))
    e = exponent(x)
    k = e ÷ 2
    return (T(ldexp(one(T), -k)), T(ldexp(one(T), -(e - k))))
end
_frexp_exponent(x) = isfinite(x) && !iszero(x) ? Int(exponent(x)) + 1 : 0
_integer_part(x) = trunc(x)
for f in (_next_value, _fractional_part, _ldexp_value, _significand_scales,
    _frexp_exponent, _integer_part)
    @eval _ER.inactive(::typeof($f), args...) = nothing
end

# The value `y`, with the derivative of `x`
@inline _with_value(y::T, x::T) where {T<:AbstractFloat} = y
@inline jvp(::typeof(_with_value), xs::Tuple{T,T}, dxs::Tuple) where {T<:AbstractFloat} = (
    xs[1], _tz(dxs[2], xs[2]))
@inline function jvp_batch(::Val{B}, ::typeof(_with_value), xs::Tuple{T,T},
        dxs::Tuple) where {B,T<:AbstractFloat}
    return (xs[1], _btz(Val(B), dxs[2], xs[2]))
end
function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_with_value)}, ::Type,
        y::EnzymeCore.Annotation{<:AbstractFloat}, x::EnzymeCore.Annotation{<:AbstractFloat})
    # Not `y.val`: forward mode over this pass must find the derivative of `x`
    return _ER.AugmentedReturn(_with_value(y.val, x.val), nothing, nothing)
end
function _ER.reverse(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_with_value)},
        dy::EnzymeCore.Active, _, y::EnzymeCore.Annotation{<:AbstractFloat},
        x::EnzymeCore.Annotation{<:AbstractFloat})
    return (_zero_if_active(y), _rounded_cotangent(x, dy))
end
_zero_if_active(::EnzymeCore.Annotation) = nothing
_zero_if_active(y::EnzymeCore.Active) = zero(y.val)

function _float_next(f::F, x::AbstractFloat, n...) where {F}
    return _with_value(_next_value(f, x, n...), x)
end
function _float_significand(x::AbstractFloat)
    a, b = _significand_scales(x)
    return x * a * b
end
function _float_frexp(x::AbstractFloat)
    e = _frexp_exponent(x)
    return (e == 0 && (iszero(x) || !isfinite(x)) ? x : _float_significand(x) / 2, e)
end
function _float_modf(x::AbstractFloat)
    i = _integer_part(x)
    return (_with_value(_fractional_part(x), x), i)
end
# `x * a * b` is `ldexp(x, n)`
function _ldexp_scales(::Type{T}, n) where {T}
    k = n ÷ 2
    return (ldexp(one(T), k), ldexp(one(T), n - k))
end
_ER.inactive(::typeof(_ldexp_scales), args...) = nothing
function _float_ldexp(x::AbstractFloat, n::Integer)
    a, b = _ldexp_scales(typeof(x), n)
    return _with_value(_ldexp_value(x, n), x * a * b)
end

const _FLOAT_PARTS = IdDict{Any,Any}(nextfloat => _float_next, prevfloat => _float_next,
    significand => _float_significand, frexp => _float_frexp, modf => _float_modf,
    ldexp => _float_ldexp)

#=
 `setprecision(f, BigFloat, n)` catches exceptions to restore the precision, which cannot be differentiated. It becomes
 `_with_precision(n, f)`: the call of `f` is differentiated like any other one, and each of its passes runs with the
 precision `n`.
=#
function _with_precision(n::Integer, f::F, args::Vararg{Any,N}) where {F,N}
    setprecision(
        () -> f(args...), BigFloat, n)
end

function _is_precision_call(f::FuncRef, types::TypeList)::Bool
    f.f === setprecision && length(types) in (2, 3) || return false
    T = types[1]
    T.type isa DataType && !(T.type <: Union{Type,Integer}) &&
        types[end].type isa DataType &&
        types[end].type <: Integer || return false
    return length(types) == 2 ||
           (Base.isType(types[2].type) && _params(types[2].type)[1] === BigFloat)
end
# What a call differentiates: `[f, xs...]` for `f(xs...)`
function _called_values(f::FuncRef, f_raw::Operand, args::Vector{Operand})
    f.f === _call_value && return args
    f.f === _with_precision && return args[2:end]
    return Operand[f_raw, args...]
end
# The call of the closure made for it
function _child_call(@nospecialize(f), n, @nospecialize(oc), args...)
    f === _with_precision ?
    Expr(:call, f, n, oc, args...) :
    Expr(:call, oc, args...)
end

# `deepcopy` goes through the memory in C
_deepcopy(x) = deepcopy(x)
# The shadow of a copy has the same shape as that of the original. Two references to one object count once.
_add_copy!(dst, src) = (_add_copy!(dst, src, IdDict{Any,Nothing}()); nothing)
function _add_copy!(dst::Array{<:AbstractFloat}, src::Array{<:AbstractFloat})
    (accumulate_tangent!(
        dst, src);
    nothing)
end
function _add_copy!(dst::D, src::D, seen::IdDict{Any,Nothing}) where {D<:IdDict}
    haskey(seen, src) && return nothing
    seen[src] = nothing
    for (key, v) in src
        haskey(dst, key) ||
            throw(ArgumentError("IRDiff: the `IdDict` was modified, or has mutable keys, since `deepcopy` copied it"))
        classify_type(typeof(v)) == ACT_DUPLICATED ? _add_copy!(dst[key], v, seen) :
        (dst[key] = accumulate_tangent(dst[key], v))
    end
    return nothing
end
function _add_copy!(dst::T, src::T, seen::IdDict{Any,Nothing}) where {T}
    (is_inactive_type(T) || dst === src || haskey(seen, src)) && return nothing
    ismutable(src) && (seen[src] = nothing)
    if src isa Union{Array,Core.GenericMemory}
        for i in eachindex(src)
            isassigned(src, i) || continue
            if classify_type(typeof(src[i])) == ACT_DUPLICATED
                isassigned(dst, i) || (dst[i] = _zero_field(src[i], IdDict{Any,Any}()))
                _add_copy!(dst[i], src[i], seen)
            else
                dst[i] = isassigned(dst, i) ? accumulate_tangent(dst[i], src[i]) : src[i]
            end
        end
        return nothing
    end
    for i in 1:fieldcount(T)
        isdefined(src, i) || continue
        s = getfield(src, i)
        c = classify_type(typeof(s))
        if c == ACT_DUPLICATED
            _add_copy!(getfield(dst, i), s, seen)
        elseif c != ACT_CONST
            ismutabletype(T) ||
                throw(ArgumentError("IRDiff reverse mode cannot differentiate `deepcopy` of a `$T`"))
            setfield!(dst, i, accumulate_tangent(getfield(dst, i), s))
        end
    end
    return nothing
end
@inline function jvp(::typeof(_add_copy!), xs::Tuple{Any,Any}, dxs::Tuple)
    _add_copy!(xs...)
    dxs[2] === nothing && return (nothing, nothing)
    dxs[1] === nothing && _throw_const_write()
    _add_copy!(dxs...)
    return (nothing, nothing)
end
_clear_copy!(d) = (zero_shadow!(d); nothing)
@inline function jvp(::typeof(_clear_copy!), xs::Tuple{Any}, dxs::Tuple)
    _clear_copy!(xs[1])
    dxs[1] === nothing || _clear_copy!(dxs[1])
    return (nothing, nothing)
end
@inline jvp(::typeof(_deepcopy), xs::Tuple{Any}, dxs::Tuple) = jvp(deepcopy, xs, dxs)

function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_deepcopy)}, ::Type, x::EnzymeCore.Annotation)
    y = deepcopy(x.val)
    dy = x isa EnzymeCore.Duplicated ? make_shadow(y) : nothing
    return _ER.AugmentedReturn(y, dy, dy)
end
function _ER.reverse(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_deepcopy)}, ::Type, dy,
        x::EnzymeCore.Annotation)
    if x isa EnzymeCore.Duplicated
        _add_copy!(x.dval, dy)
        _clear_copy!(dy)
    end
    return (nothing,)
end
function _ER.reverse(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_deepcopy)},
        dy::EnzymeCore.Active, _, ::EnzymeCore.Annotation)
    return (dy.val,)
end

# Types that the rule of `deepcopy` copies: arrays, mutable objects, numbers
function _is_copied(T::TypeRef)::Bool
    T.type isa DataType && Base.isconcretetype(T.type) || return false
    return _activity(T.type) == ACT_DUPLICATED || T.type <: AbstractFloat
end

# The call that replaces `f(args...)`
function _rewritten_float_part(
        f::FuncRef, args::Vector{Operand}, types::TypeList)::Union{Nothing,Expr}
    r = _rounding_call(f, types)
    r === nothing || return Expr(:call, r[1].f, _raws(args[r[2]])...)
    _is_precision_call(f, types) &&
        return Expr(:call, _with_precision, _raw(args[end]), _raw(args[1]))
    f.f === deepcopy && length(types) == 1 && _is_copied(types[1]) &&
        return Expr(:call, _deepcopy, _raws(args)...)
    _is_float_part(f, types) || return nothing
    g = FuncRef(_FLOAT_PARTS[f.f])
    return g.f === _float_next ? Expr(:call, g.f, f.f, _raws(args)...) :
           Expr(:call, g.f, _raws(args)...)
end
function _is_float_part(f::FuncRef, types::TypeList)::Bool
    haskey(_FLOAT_PARTS, f.f) && !isempty(types) || return false
    T = types[1]
    return T.type isa DataType && T.type <: AbstractFloat && Base.isconcretetype(T.type) &&
           (length(types) == 1 && f.f !== ldexp ||
            length(types) == 2 && types[2].type isa DataType && types[2].type <: Integer &&
            (f.f === ldexp || _FLOAT_PARTS[f.f] === _float_next))
end

@inline function jvp(f::Union{typeof(nextfloat),typeof(prevfloat)},
        xs::Tuple{AbstractFloat,Vararg{Integer}}, dxs::Tuple)
    return (f(xs...), _tz(dxs[1], xs[1]))
end
@inline function jvp(::typeof(significand), xs::Tuple{AbstractFloat}, dxs::Tuple)
    a, b = _significand_scales(xs[1])
    return (significand(xs[1]), _tz(dxs[1], xs[1]) * a * b)
end
@inline function jvp(::typeof(frexp), xs::Tuple{AbstractFloat}, dxs::Tuple)
    a, b = _significand_scales(xs[1])
    return (frexp(xs[1]), (_tz(dxs[1], xs[1]) * a * b / 2, nothing))
end
@inline function jvp(::typeof(modf), xs::Tuple{AbstractFloat}, dxs::Tuple)
    d = _tz(dxs[1], xs[1])
    return (modf(xs[1]), (d, zero(d)))
end

# Whether the code of the method `m` calls a foreign function
function _calls_foreign_code(m::Method)::Bool
    isdefined(m, :source) || return false
    return any(s -> _has_foreigncall(s), Base.uncompressed_ir(m).code)
end
function _has_foreigncall(@nospecialize(s))
    s isa Expr &&
        (s.head === :foreigncall || any(_has_foreigncall, s.args))
end

#=============================================================================
 Conversions with a chosen precision or rounding: `BigFloat(x; precision = 128)`, `Float64(x, RoundUp)`
=============================================================================#

# `_Rounded{T}()(x, r)` is `T(x, r)`, and `_RoundedKw{T}()(kw, x, r...)` is `T(x, r...; kw...)`
struct _Rounded{T} end
struct _RoundedKw{T} end
(::_Rounded{T})(x, r) where {T} = T(x, r)
(::_RoundedKw{T})(kw::NamedTuple, x, r...) where {T} = T(x, r...; kw...)

@inline function jvp(f::_Rounded{T}, xs::Tuple{AbstractFloat,Any}, dxs::Tuple) where {T}
    return (f(xs...), convert(T, _tz(dxs[1], xs[1])))
end
@inline function jvp(
        f::_RoundedKw{T}, xs::Tuple{NamedTuple,AbstractFloat,Vararg}, dxs::Tuple) where {T}
    return (f(xs...), convert(T, _tz(dxs[2], xs[2])))
end

function _ER.augmented_primal(::_ER.RevConfig, f::EnzymeCore.Const{<:_Rounded}, ::Type,
        x::EnzymeCore.Annotation{<:AbstractFloat}, r::EnzymeCore.Annotation)
    return _ER.AugmentedReturn(f.val(x.val, r.val), nothing, nothing)
end
function _ER.reverse(
        ::_ER.RevConfig, ::EnzymeCore.Const{<:_Rounded}, dy::EnzymeCore.Active, _,
        x::EnzymeCore.Annotation{<:AbstractFloat}, r::EnzymeCore.Annotation)
    return (_rounded_cotangent(x, dy), nothing)
end
function _ER.augmented_primal(::_ER.RevConfig, f::EnzymeCore.Const{<:_RoundedKw}, ::Type,
        kw::EnzymeCore.Annotation, x::EnzymeCore.Annotation{<:AbstractFloat})
    return _ER.AugmentedReturn(f.val(kw.val, x.val), nothing, nothing)
end
function _ER.reverse(
        ::_ER.RevConfig, ::EnzymeCore.Const{<:_RoundedKw}, dy::EnzymeCore.Active, _,
        kw::EnzymeCore.Annotation, x::EnzymeCore.Annotation{<:AbstractFloat})
    return (nothing, _rounded_cotangent(x, dy))
end
function _ER.augmented_primal(::_ER.RevConfig, f::EnzymeCore.Const{<:_RoundedKw}, ::Type,
        kw::EnzymeCore.Annotation, x::EnzymeCore.Annotation{<:AbstractFloat}, r::EnzymeCore.Annotation)
    return _ER.AugmentedReturn(f.val(kw.val, x.val, r.val), nothing, nothing)
end
function _ER.reverse(
        ::_ER.RevConfig, ::EnzymeCore.Const{<:_RoundedKw}, dy::EnzymeCore.Active, _,
        kw::EnzymeCore.Annotation, x::EnzymeCore.Annotation{<:AbstractFloat}, r::EnzymeCore.Annotation)
    return (nothing, _rounded_cotangent(x, dy), nothing)
end
_rounded_cotangent(x::EnzymeCore.Annotation, dy) = nothing
_rounded_cotangent(::EnzymeCore.Active{T}, dy) where {T} = convert(T, dy.val)

# For a call `f(args...)` of this kind: the function to call, and the arguments of `f` that it takes
function _rounding_call(
        f::FuncRef, types::TypeList)::Union{Nothing,Tuple{FuncRef,Vector{Int}}}
    function isfloat(T::TypeRef)
        T.type isa DataType && T.type <: AbstractFloat && Base.isconcretetype(T.type)
    end
    if f.f === Core.kwcall
        length(types) >= 3 && types[1].type isa DataType && types[1].type <: NamedTuple ||
            return nothing
        T = types[2]
        (Base.isType(T.type) && _params(T.type)[1] === BigFloat && isfloat(types[3])) ||
            return nothing
        return (FuncRef(_RoundedKw{BigFloat}()), [1; 3:length(types)])
    end
    f.f isa DataType && isfloat(TypeRef(f.f)) && length(types) == 2 && isfloat(types[1]) ||
        return nothing
    (f.f === BigFloat || types[1].type === BigFloat) || return nothing
    types[2].type isa DataType &&
        types[2].type <: Union{RoundingMode,Base.MPFR.MPFRRoundingMode} ||
        return nothing
    return (FuncRef(_construct(_Rounded{f.f})), [1, 2])
end
