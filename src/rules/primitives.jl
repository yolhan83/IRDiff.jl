# Primitives of reverse mode: which calls have a rule, then the rules of the functions of numbers

#=============================================================================
 Compile-time predicate helpers
=============================================================================#

@inline _is_number_type(T::TypeRef)::Bool = T.type isa Type && T.type <: Number

@inline _is_array_type(T::TypeRef)::Bool = T.type isa Type && T.type <: AbstractArray

@inline _is_vec_or_mat_type(T::TypeRef)::Bool = T.type isa Type &&
                                                T.type <: AbstractVecOrMat

@inline _is_mat_type(T::TypeRef)::Bool = T.type isa Type && T.type <: AbstractMatrix

@inline _is_vec_type(T::TypeRef)::Bool = T.type isa Type && T.type <: AbstractVector

@inline _is_memoryref_type(T::TypeRef)::Bool = T.type isa Type && T.type <: Core.MemoryRef

const _NormArray = Union{Array{Float32},Array{Float64}}
# Views by ranges: no element is seen twice
const _NormView{T} = SubArray{T,N,<:Array{T},<:Tuple{Vararg{Base.RangeIndex}}} where {N}
const _NormSource = Union{_NormArray,_NormView{Float32},_NormView{Float64}}
_is_float_sum(T::TypeRef)::Bool = T.type <:
                                  Union{Tuple{_NormSource},Tuple{typeof(abs2),_NormSource}}

"""
    has_primitive_rule(f, argtypes)::Bool

Compile-time predicate returning `true` when `f` applied to `argtypes` has a
built-in type-stable core primitive rule in `IRDiff`.
"""
function has_primitive_rule(f::FuncRef, @nospecialize(argtypes))::Bool
    types = _type_list(argtypes)
    return _is_number_primitive(f, types) ||
           _with_function(_accepts, f, _PRIMITIVES, false, types)
end

# Functions of numbers, for any type of number, by number of arguments. The intrinsics share a single type: they are
# told apart by comparisons, not by dispatch.
const _UNARY_PRIMITIVES = _functions([-, abs, abs2, conj, real, imag, sincos, complex,
    Float64, Float32, Float16, BigFloat, Core.Intrinsics.neg_float,
    Core.Intrinsics.abs_float, Core.Intrinsics.sqrt_llvm])
const _BINARY_PRIMITIVES = _functions([
    Core.Intrinsics.add_float, Core.Intrinsics.sub_float, Core.Intrinsics.mul_float,
    Core.Intrinsics.div_float, Core.Intrinsics.max_float, Core.Intrinsics.min_float,
    Core.Intrinsics.copysign_float, flipsign])
const _TERNARY_PRIMITIVES = _functions([
    muladd, fma, clamp, Core.Intrinsics.fma_float, Core.Intrinsics.muladd_float])
# Their first argument is a type
const _CONVERSION_PRIMITIVES = _functions([
    Core.Intrinsics.fpext, Core.Intrinsics.fptrunc, Core.Intrinsics.sitofp])

function _is_number_primitive(f::FuncRef, types::TypeList)::Bool
    n = length(types)
    n == 2 && f in _CONVERSION_PRIMITIVES && return _is_number_type(types[2])
    all(_is_number_type, types.refs) || return false
    n == 1 && return _is_scalar_unary_func(f.f) || f in _UNARY_PRIMITIVES
    n == 2 && return _is_scalar_binary_func(f.f) || f in _BINARY_PRIMITIVES
    return n == 3 && f in _TERNARY_PRIMITIVES
end

# The other primitives: `_accepts(f, types)` tells whether the rule of `f` takes arguments of these types
const _PRIMITIVES = (similar, sum, copy, Base.maximum, Base.minimum, LinearAlgebra.det, *,
    LinearAlgebra.dot, copyto!, fill!, LinearAlgebra.lmul!, LinearAlgebra.rmul!,
    LinearAlgebra.mul!, LinearAlgebra.axpy!, LinearAlgebra.axpby!, getindex, setindex!,
    ifelse, Core.ifelse, rem, Core.memoryrefget, Core.memoryrefset!)

function _accepts(::typeof(similar), ts::TypeList)
    length(ts) == 1 &&
        ts[1].type <: Array{<:Base.IEEEFloat}
end
function _accepts(::typeof(sum), ts::TypeList)
    return length(ts) == 1 && _is_array_type(ts[1]) ||
           length(ts) == 2 && ts[1].type === typeof(abs2) && ts[2].type <: _NormSource
end
function _accepts(
        ::Union{typeof(copy),typeof(Base.maximum),typeof(Base.minimum)}, ts::TypeList)
    return length(ts) == 1 && _is_array_type(ts[1])
end
function _accepts(::typeof(LinearAlgebra.det), ts::TypeList)
    return length(ts) == 1 && _is_mat_type(ts[1]) &&
           _eltype(ts[1].type) <: Union{AbstractFloat,Complex{<:AbstractFloat}}
end
function _accepts(::typeof(*), ts::TypeList)
    return length(ts) == 2 && _is_mat_type(ts[1]) &&
           (_is_mat_type(ts[2]) || _is_vec_type(ts[2]))
end
function _accepts(::typeof(LinearAlgebra.dot), ts::TypeList)
    return length(ts) == 2 &&
           (all(_is_array_type, ts.refs) || all(_is_number_type, ts.refs))
end
function _accepts(::typeof(copyto!), ts::TypeList)
    n = length(ts)
    return n == 2 && _is_array_type(ts[1]) && _is_array_type(ts[2]) ||
           n == 5 && _is_array_type(ts[1]) && ts[2].type <: Integer &&
           _is_array_type(ts[3]) && ts[4].type <: Integer && ts[5].type <: Integer
end
_accepts(::typeof(fill!), ts::TypeList) = length(ts) == 2 && _is_array_type(ts[1])
function _accepts(::typeof(LinearAlgebra.lmul!), ts::TypeList)
    return length(ts) == 2 && _is_number_type(ts[1]) && _is_array_type(ts[2])
end
function _accepts(::typeof(LinearAlgebra.rmul!), ts::TypeList)
    return length(ts) == 2 && _is_array_type(ts[1]) && _is_number_type(ts[2])
end
function _accepts(::typeof(LinearAlgebra.mul!), ts::TypeList)
    return length(ts) in (3, 5) && _is_vec_or_mat_type(ts[1]) &&
           _is_vec_or_mat_type(ts[2]) && _is_vec_or_mat_type(ts[3])
end
function _accepts(::typeof(LinearAlgebra.axpy!), ts::TypeList)
    return length(ts) == 3 && _is_number_type(ts[1]) && _is_array_type(ts[2]) &&
           _is_array_type(ts[3])
end
function _accepts(::typeof(LinearAlgebra.axpby!), ts::TypeList)
    return length(ts) == 4 && _is_number_type(ts[1]) && _is_array_type(ts[2]) &&
           _is_number_type(ts[3]) && _is_array_type(ts[4])
end
_accepts(::typeof(getindex), ts::TypeList) = length(ts) >= 2 && _is_array_type(ts[1]) &&
                                             _is_writable_array(ts[1], get_world_counter())
_accepts(::typeof(setindex!), ts::TypeList) = length(ts) >= 3 && _is_array_type(ts[1])
_accepts(::Union{typeof(ifelse),typeof(Core.ifelse)}, ts::TypeList) = length(ts) == 3
function _accepts(::typeof(rem), ts::TypeList)
    return length(ts) == 3 && ts[1].type <: AbstractFloat && ts[2].type <: AbstractFloat &&
           ts[3].type <: RoundingMode
end
function _accepts(::typeof(Core.memoryrefget), ts::TypeList)
    length(ts) == 3 &&
        _is_memoryref_type(ts[1])
end
function _accepts(::typeof(Core.memoryrefset!), ts::TypeList)
    length(ts) == 4 &&
        _is_memoryref_type(ts[1])
end

#=============================================================================
 Unary float & math primitives
=============================================================================#

@inline prim_unary_rev(::typeof(-), x, dy) = -dy

@inline function prim_unary_rev(f::Core.IntrinsicFunction, x, dy)
    if f === Core.Intrinsics.neg_float
        return -dy
    elseif f === Core.Intrinsics.abs_float
        return prim_unary_rev(abs, x, dy)
    elseif f === Core.Intrinsics.sqrt_llvm
        return prim_unary_rev(sqrt, x, dy)
    else
        error("Unsupported unary intrinsic in IRDiff: $f")
    end
end

@inline function prim_unary_rev(::typeof(abs), x::Real, dy)
    return ifelse(iszero(x), zero(x) * dy, copysign(one(x), x) * dy)
end
@inline function prim_unary_rev(::typeof(abs), x::Complex, dy)
    return ifelse(iszero(x), zero(x), (x / abs(x)) * real(dy))
end

@inline prim_unary_rev(::typeof(abs2), x, dy) = (2 * x) * real(dy)

for f in _SCALAR_UNARY_FUNCS
    if f in _SCALAR_SINGULAR_UNARY_FUNCS
        @eval @inline prim_unary_rev(::typeof($f), x, dy) = _singular_product(
            conj(scalar_deriv($f, x)), dy)
    else
        @eval @inline prim_unary_rev(::typeof($f), x, dy) = conj(scalar_deriv($f, x)) * dy
    end
end

@inline prim_unary_rev(::typeof(conj), x, dy) = conj(dy)
@inline prim_unary_rev(::typeof(real), x::Real, dy) = oftype(x, real(dy))
@inline prim_unary_rev(::typeof(real), x::Complex{T}, dy) where {T} = Complex{T}(
    real(dy), zero(T))
@inline prim_unary_rev(::typeof(imag), x::Real, dy) = zero(x)
@inline prim_unary_rev(::typeof(imag), x::Complex{T}, dy) where {T} = Complex{T}(
    zero(T), real(dy))

@inline prim_unary_rev(::typeof(complex), x::Real, dy) = real(dy)
@inline prim_unary_rev(::typeof(complex), x::Complex, dy) = dy

@inline prim_unary_rev(::Type{Float64}, x, dy) = prim_convert_rev(Float64, x, dy)
@inline prim_unary_rev(::Type{Float32}, x, dy) = prim_convert_rev(Float32, x, dy)
@inline prim_unary_rev(::Type{Float16}, x, dy) = prim_convert_rev(Float16, x, dy)
@inline prim_unary_rev(::Type{BigFloat}, x, dy) = prim_convert_rev(BigFloat, x, dy)

"""
    prim_convert_rev(::Type{T}, x::S, dy)

Reverse pullback for scalar numeric conversions (`Float64`, `Float32`, `Float16`,
`fpext`, `fptrunc`, `sitofp`). Returns `convert(S, dy)` for floats/complex-floats and
`nothing` for integers.
"""
@inline prim_convert_rev(::Type{T}, x::S, dy) where {T,S<:Real} = convert(S, dy)
@inline prim_convert_rev(::Type{T}, x::S, dy) where {
T,S<:Complex{<:AbstractFloat}} = convert(S, dy)
@inline prim_convert_rev(::Type{T}, x::Integer, dy) where {T} = nothing
@inline prim_convert_rev(::Type{T}, x, dy) where {T} = nothing

"""
    prim_sincos_rev(x, dsc)

Reverse pullback for `sincos(x)` given cotangent tuple `dsc = (ds, dc)`.
"""
@inline prim_unary_rev(::typeof(sincos), x, dsc) = prim_sincos_rev(x, dsc)
@inline function prim_sincos_rev(x, dsc)
    ds, dc = dsc
    return conj(cos(x)) * ds - conj(sin(x)) * dc
end

#=============================================================================
 Binary & ternary primitives
=============================================================================#

@inline prim_binary_rev(::typeof(+), x, y, dy) = (dy, dy)
@inline prim_binary_rev(::typeof(-), x, y, dy) = (dy, -dy)
@inline prim_binary_rev(::typeof(*), x, y, dy) = (dy * conj(y), conj(x) * dy)
# An operand that is not recorded, because the other one is constant
@inline prim_binary_rev(::typeof(*), ::Nothing, y, dy) = (dy * conj(y), nothing)
@inline prim_binary_rev(::typeof(*), x, ::Nothing, dy) = (nothing, conj(x) * dy)
@inline prim_binary_rev(::typeof(*), ::Nothing, ::Nothing, dy) = (nothing, nothing)
@inline prim_binary_rev(::typeof(/), x, y, dy) = _scalar_div_rev(x, y, dy)
# The numerator is not recorded when the denominator is constant
@inline prim_binary_rev(::typeof(/), ::Nothing, y, dy) = (dy / conj(y), nothing)
@inline prim_binary_rev(::typeof(\), x, ::Nothing, dy) = (nothing, dy / conj(x))
@inline function prim_binary_rev(::typeof(\), x, y, dy)
    dy2, dx2 = _scalar_div_rev(y, x, dy)
    return (dx2, dy2)
end

@inline function prim_binary_rev(f::Core.IntrinsicFunction, x, y, dy)
    if f === Core.Intrinsics.add_float
        return (dy, dy)
    elseif f === Core.Intrinsics.sub_float
        return (dy, -dy)
    elseif f === Core.Intrinsics.mul_float
        return (dy * y, x * dy)
    elseif f === Core.Intrinsics.div_float
        return _scalar_div_rev(x, y, dy)
    elseif f === Core.Intrinsics.copysign_float
        return prim_binary_rev(copysign, x, y, dy)
    elseif f === Core.Intrinsics.max_float
        return prim_binary_rev(max, x, y, dy)
    elseif f === Core.Intrinsics.min_float
        return prim_binary_rev(min, x, y, dy)
    else
        error("Unsupported binary intrinsic in IRDiff: $f")
    end
end

# Cotangents of operands of different types, each one in the type `C` of its operand
@inline function _mixed_binary_rev(::Type{C}, f, x, y, dy) where {C<:Tuple}
    return _project_numbers(C, prim_binary_rev(f, x, y, dy))
end
# A real and a complex operand: the cotangent of the real one is real. That of a constant is not used, and may be of another type.
@inline function _real_and_complex_rev(::Type{C}, f, x, y, dy) where {C<:Tuple}
    dx1, dx2 = prim_binary_rev(f, x, y, dy)
    return (_real_cotangent(fieldtype(C, 1), dx1), _real_cotangent(fieldtype(C, 2), dx2))
end
@inline _real_cotangent(::Type, d) = d
@inline _real_cotangent(::Type{<:Real}, d::Complex) = real(d)
@inline _project_numbers(::Type{C}, ds::Tuple) where {C<:Tuple} = ntuple(
    i -> _project_number(fieldtype(C, i), ds[i]), Val(fieldcount(C)))
@inline _project_number(::Type{Nothing}, d) = nothing
@inline _project_number(::Type{C}, d) where {C} = convert(C, d)
@inline _project_number(::Type{C}, d) where {C<:Real} = convert(C, real(d))
# The operand is constant: its cotangent is not used
@inline _project_number(::Type{Nothing}, ::Nothing) = nothing
@inline _project_number(::Type{C}, ::Nothing) where {C} = zero(C)
@inline _project_number(::Type{C}, ::Nothing) where {C<:Real} = zero(C)

# `z * log(x)` with the precision of `z`: the logarithm of an integer is a `Float64`
@inline _pow_log(z, x) = z * log(x)
@inline _pow_log(z::AbstractFloat, x::Real) = z * log(oftype(z, x))
@inline function prim_binary_rev(::typeof(^), x::Number, y::Integer, dy)
    dx = iszero(y) ? zero(x) * dy : conj(y * x^(y - 1)) * dy
    return (dx, nothing)
end
@inline function prim_binary_rev(::typeof(^), x::Real, y::Integer, dy)
    dx = iszero(y) ? zero(x) * dy : y * x^(y - 1) * dy
    return (dx, nothing)
end
@inline function prim_binary_rev(::typeof(^), x::Real, y::Real, dy)
    dx = iszero(y) ? zero(x) * dy : (y * x^(y - 1)) * dy
    dy_out = x > 0 ? _pow_log(x^y, x) * dy : zero(y)
    return (dx, dy_out)
end
@inline function prim_binary_rev(::typeof(^), x::Number, y::Number, dy)
    dx = iszero(y) ? zero(x) * dy : conj(y * x^(y - 1)) * dy
    dy_out = !iszero(x) ? conj(_pow_log(x^y, complex(x))) * dy : zero(y)
    return (_cotangent_of(x, dx), _cotangent_of(y, dy_out))
end
# The cotangent of a real number is real
@inline _cotangent_of(::Number, d) = d
@inline _cotangent_of(::Real, d::Number) = real(d)

@inline function prim_binary_rev(::typeof(atan), y, x, dy)
    py, px = _scalar_atan2_partials(y, x)
    return (py * dy, px * dy)
end

@inline function prim_binary_rev(::typeof(hypot), x, y, dy)
    _, px, py = _scalar_hypot_partials(x, y)
    return (px * dy, py * dy)
end

@inline prim_binary_rev(::typeof(max), x, y, dy) = _scalar_max_split(x, y, dy)
@inline prim_binary_rev(::typeof(min), x, y, dy) = _scalar_min_split(x, y, dy)

@inline function prim_binary_rev(::typeof(copysign), x, y, dy)
    dx = ifelse(signbit(x) == signbit(y), dy, -dy)
    return (dx, zero(y))
end

@inline prim_binary_rev(::typeof(flipsign), x, y, dy) = (
    ifelse(signbit(y), -dy, dy), zero(y))

# `x - n * y`, where the integer `n` does not move; compute `n` from `rem`/`mod` to avoid rounding drift
@inline function prim_binary_rev(::typeof(rem), x, y, dy)
    q = _scalar_rem_quot(x, y, rem(x, y))
    return (dy, -q * dy)
end
@inline function prim_binary_rev(::typeof(mod), x, y, dy)
    q = _scalar_mod_quot(x, y, mod(x, y))
    return (dy, -q * dy)
end
@inline prim_binary_rev(::typeof(complex), x, y, dy) = (real(dy), imag(dy))

# Ternary primitives
# A factor is `nothing` when the derivative that needs it is not asked for
@inline _scale_cotangent(::Nothing, dy) = nothing
@inline _scale_cotangent(x, dy) = dy * conj(x)
@inline prim_ternary_rev(::typeof(muladd), x, y, z, dy) = (
    _scale_cotangent(y, dy), _scale_cotangent(x, dy), dy)
# `rem(x, y, r) = x - n * y`, where the integer `n` does not move
@inline prim_ternary_rev(::typeof(rem), x, y, r, dy) = (
    dy, -_scalar_rem_quot(x, y, rem(x, y, r)) * dy, nothing)
@inline prim_ternary_rev(::typeof(fma), x, y, z, dy) = (
    _scale_cotangent(y, dy), _scale_cotangent(x, dy), dy)
@inline function prim_ternary_rev(f::Core.IntrinsicFunction, x, y, z, dy)
    if f === Core.Intrinsics.fma_float || f === Core.Intrinsics.muladd_float
        return (dy * y, x * dy, dy)
    else
        error("Unsupported ternary intrinsic in IRDiff: $f")
    end
end

@inline function prim_ternary_rev(::typeof(clamp), x, lo, hi, dy)
    dx = lo <= x <= hi ? convert(typeof(x), dy) : zero(x)
    dlo = x < lo ? convert(typeof(lo), dy) : zero(lo)
    dhi = x > hi ? convert(typeof(hi), dy) : zero(hi)
    return (dx, dlo, dhi)
end

@inline function _ifelse_branch_cotangent(take::Bool, a::Union{Real,Complex}, dy)
    return take ? convert(typeof(a), dy) : zero(a)
end
@inline _ifelse_branch_cotangent(::Bool, a::Union{Real,Complex}, ::Nothing) = zero(a)
@inline function _ifelse_branch_cotangent(take::Bool, ::Nothing, dy)
    return take ? dy : zero_rgrad(typeof(dy))
end
@inline _ifelse_branch_cotangent(::Bool, ::Nothing, ::Nothing) = nothing
# Immutable values made of numbers; a selection between references to memory is a branch (`_branch_on_memory!`)
@inline function _ifelse_branch_cotangent(take::Bool, a, dy)
    is_inactive_type(typeof(a)) && return nothing
    return take ? dy : zero_rgrad(typeof(a))
end

@inline function prim_ternary_rev(::typeof(ifelse), c::Bool, @nospecialize(a), b, dy)
    da = _ifelse_branch_cotangent(c, a, dy)
    db = _ifelse_branch_cotangent(!c, b, dy)
    return (nothing, da, db)
end

@inline function prim_ternary_rev(::typeof(Core.ifelse), c::Bool, @nospecialize(a), b, dy)
    da = _ifelse_branch_cotangent(c, a, dy)
    db = _ifelse_branch_cotangent(!c, b, dy)
    return (nothing, da, db)
end
