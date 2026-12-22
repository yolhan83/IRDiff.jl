# Core AD primitives (compile-time predicate + @inline type-stable runtime rules)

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

"""
    has_primitive_rule(f, argtypes)::Bool

Compile-time predicate returning `true` when `f` applied to `argtypes` has a
built-in type-stable core primitive rule in `IRDiff`.
"""
function has_primitive_rule(f::FuncRef, @nospecialize(argtypes))::Bool
    types = _type_list(argtypes)
    n = length(types)

    # Unary math & float intrinsics
    if n == 1
        t1 = types[1]
        if _is_number_type(t1)
            if _is_scalar_unary_func(f.f) ||
               f.f === (-) || f.f === Core.Intrinsics.neg_float ||
               f.f === abs || f.f === Core.Intrinsics.abs_float ||
               f.f === abs2 || f.f === Core.Intrinsics.sqrt_llvm ||
               f.f === conj || f.f === real || f.f === imag ||
               f.f === sincos || f.f === complex ||
               f.f === Float64 || f.f === Float32 || f.f === Float16 || f.f === BigFloat
                return true
            end
        end
        f.f === similar && t1.type <: Array{<:Base.IEEEFloat} && return true
        if (f.f === sum || f.f === copy || f.f === Base.maximum || f.f === Base.minimum) &&
           _is_array_type(t1)
            return true
        end
        if f.f === LinearAlgebra.det && _is_mat_type(t1) &&
           (_eltype(t1.type) <: AbstractFloat ||
            _eltype(t1.type) <: Complex{<:AbstractFloat})
            return true
        end
        return false
    end

    # Binary math, intrinsics, conversions, and 2-arg array/linear algebra ops
    if n == 2
        t1 = types[1]
        t2 = types[2]
        f.f === sum && t1.type === typeof(abs2) &&
            t2.type <: _NormArray && return true

        if f.f === Core.Intrinsics.fpext || f.f === Core.Intrinsics.fptrunc ||
           f.f === Core.Intrinsics.sitofp
            return _is_number_type(t2)
        end

        if _is_number_type(t1) && _is_number_type(t2)
            if _is_scalar_binary_func(f.f) ||
               f.f === Core.Intrinsics.add_float ||
               f.f === Core.Intrinsics.sub_float ||
               f.f === Core.Intrinsics.mul_float ||
               f.f === Core.Intrinsics.div_float ||
               f.f === Core.Intrinsics.max_float || f.f === Core.Intrinsics.min_float ||
               f.f === Core.Intrinsics.copysign_float
                return true
            end
        end

        if f.f === (*) && _is_mat_type(t1) && (_is_mat_type(t2) || _is_vec_type(t2))
            return true
        end
        if f.f === LinearAlgebra.dot && ((_is_array_type(t1) && _is_array_type(t2)) ||
            (_is_number_type(t1) && _is_number_type(t2)))
            return true
        end
        if f.f === copyto! && _is_array_type(t1) && _is_array_type(t2)
            return true
        end
        if f.f === fill! && _is_array_type(t1)
            return true
        end
        if f.f === LinearAlgebra.lmul! && _is_number_type(t1) && _is_array_type(t2)
            return true
        end
        if f.f === LinearAlgebra.rmul! && _is_array_type(t1) && _is_number_type(t2)
            return true
        end
        if f.f === getindex && _is_array_type(t1)
            return true
        end
        return false
    end

    # Ternary math, intrinsics, and 3-arg array/memory ops
    if n == 3
        t1 = types[1]
        t2 = types[2]
        t3 = types[3]

        if f.f === muladd || f.f === fma || f.f === Core.Intrinsics.fma_float ||
           f.f === Core.Intrinsics.muladd_float
            return _is_number_type(t1) && _is_number_type(t2) && _is_number_type(t3)
        end
        if f.f === clamp
            return _is_number_type(t1) && _is_number_type(t2) && _is_number_type(t3)
        end
        if f.f === ifelse || f.f === Core.ifelse
            return true
        end
        if f.f === rem
            return t1.type <: AbstractFloat && t2.type <: AbstractFloat &&
                   t3.type <: RoundingMode
        end
        if f.f === LinearAlgebra.mul! && _is_vec_or_mat_type(t1) &&
           _is_vec_or_mat_type(t2) &&
           _is_vec_or_mat_type(t3)
            return true
        end
        if f.f === LinearAlgebra.axpy! && _is_number_type(t1) && _is_array_type(t2) &&
           _is_array_type(t3)
            return true
        end
        if f.f === getindex && _is_array_type(t1)
            return true
        end
        if f.f === setindex! && _is_array_type(t1)
            return true
        end
        if f.f === Core.memoryrefget && _is_memoryref_type(t1)
            return true
        end
        return false
    end

    # Higher-arity getindex / setindex! / memoryrefset! / 5-arg mul! / axpby! / 5-arg copyto!
    t1 = n >= 1 ? types[1] : TypeRef(Any)
    if f.f === getindex && n >= 2 && _is_array_type(t1)
        return true
    end
    if f.f === setindex! && n >= 3 && _is_array_type(t1)
        return true
    end
    if f.f === Core.memoryrefset! && n == 4 && _is_memoryref_type(t1)
        return true
    end
    if f.f === LinearAlgebra.axpby! && n == 4
        t2 = types[2]
        t3 = types[3]
        t4 = types[4]
        return _is_number_type(t1) && _is_array_type(t2) && _is_number_type(t3) &&
               _is_array_type(t4)
    end
    if f.f === Base.copyto! && n == 5
        t2 = types[2]
        t3 = types[3]
        t4 = types[4]
        t5 = types[5]
        return _is_array_type(t1) && t2.type <: Integer && _is_array_type(t3) &&
               t4.type <: Integer && t5.type <: Integer
    end
    if f.f === LinearAlgebra.mul! && n == 5
        t2 = types[2]
        t3 = types[3]
        return _is_vec_or_mat_type(t1) && _is_vec_or_mat_type(t2) && _is_vec_or_mat_type(t3)
    end

    return false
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
        @eval @inline prim_unary_rev(::typeof($f), x, dy) = ifelse(
            _is_zero_deriv(dy), zero(float(x)) * dy, conj(scalar_deriv($f, x)) * dy)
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

#=============================================================================
 Array, Memory & LinearAlgebra CPU/GPU primitives
=============================================================================#

@inline _is_scalar_index(::Integer) = true
@inline _is_scalar_index(::CartesianIndex) = true
@inline _is_scalar_index(::Any) = false

@inline _all_scalar_indices() = true
@inline _all_scalar_indices(i, rest...) = _is_scalar_index(i) &&
                                          _all_scalar_indices(rest...)

# Adds a cotangent to an element of a shadow, which has the type of the original element
@inline _accumulate_element(cur, dy) = accumulate_tangent(cur, dy)
@inline _accumulate_element(cur, ::Nothing) = cur
@inline _accumulate_element(cur::Tuple, dy::Tuple) = map(_accumulate_element, cur, dy)
@generated function _accumulate_element(cur::T, dy::NamedTuple) where {T}
    T <: AbstractZero && return :dy
    parts = [:(_accumulate_element(getfield(cur, $i), getfield(dy, $i)))
             for i in 1:fieldcount(T)]
    return Expr(:new, T, parts...)
end

"""
    prim_getindex_rev!(dA, dy, idx...)

Accumulate cotangent `dy` into shadow array `dA` at indices `idx...`.
"""
@inline prim_getindex_rev!(::Nothing, dy, idx...) = nothing
@inline function prim_getindex_rev!(dA::PartialMatrix, dy, idx...)
    dy === nothing && return nothing
    if _all_scalar_indices(idx...)
        I = length(idx) == 2 ? idx : Tuple(CartesianIndices(dA)[idx...])
        _add_entry!(dA, dy, Int(I[1]), Int(I[2]))
    else
        G = fill!(similar(parent(dA), eltype(dA), size(dA)), zero(eltype(dA)))
        v = view(G, idx...)
        v .+= dy
        accumulate_natural!(dA, G)
    end
    return nothing
end
# IRStructurizer drops the flags of the statements, so `@inbounds` has to be inside a function
@inline _getindex_inbounds(A, idx...) = @inbounds A[idx...]
@inline function prim_getindex_rev!(dA::AbstractArray, dy, idx...)
    dy === nothing && return nothing
    if _all_scalar_indices(idx...)
        @inbounds dA[idx...] = _accumulate_element(dA[idx...], dy)
    else
        v = view(dA, idx...)
        v .+= dy
    end
    return nothing
end

@inline _is_unique_index(::Union{
Integer,CartesianIndex,Colon,AbstractUnitRange,StepRange,AbstractArray{Bool}}) = true
# The step of a `StepRangeLen` may be zero
@inline _is_unique_index(r::AbstractRange) = length(r) <= 1 || !iszero(step(r))
@inline _is_unique_index(::Any) = false

@inline _all_unique_indices() = true
@inline _all_unique_indices(i, rest...) = _is_unique_index(i) &&
                                          _all_unique_indices(rest...)

@inline function _root_parent(x)
    while x isa SubArray || x isa Base.ReshapedArray || x isa LinearAlgebra.Transpose ||
              x isa LinearAlgebra.Adjoint || x isa PermutedDimsArray
        x = parent(x)
    end
    return x
end

"""
    prim_setindex_rev!(A, dA, saved_old, ::Val{R}, idx...)

Reverse pass for `setindex!`: reads and zeros `dA[idx...]`, restores `A[idx...]`
when `R == true`, and returns the extracted cotangent `dv`. Handles duplicate indices
in reverse write order so earlier overwritten entries receive zero cotangent.
"""
@inline function prim_setindex_rev!(
        A::AbstractArray, ::Nothing, saved_old, ::Val{R}, idx...) where {R}
    if R
        if _all_scalar_indices(idx...)
            @inbounds A[idx...] = saved_old
        else
            view(A, idx...) .= saved_old
        end
    end
    return nothing
end

@inline function prim_setindex_rev!(
        A::AbstractArray, dA::AbstractArray, saved_old, ::Val{R}, idx...) where {R}
    if _all_scalar_indices(idx...)
        @inbounds dv = dA[idx...]
        @inbounds dA[idx...] = _zero_bits(typeof(dv))
        if R
            @inbounds A[idx...] = saved_old
        end
        return dv
    else
        v_dA = view(dA, idx...)
        if _all_unique_indices(idx...)
            dv = copy(v_dA)
            fill!(v_dA, zero(eltype(dA)))
        else
            dv = similar(v_dA)
            z = zero(eltype(dA))
            @inbounds for k in reverse(eachindex(dv))
                dv[k] = v_dA[k]
                v_dA[k] = z
            end
        end
        if R
            view(A, idx...) .= saved_old
        end
        return dv
    end
end

# Arrays whose elements are arrays: the shadow holds the shadows of the elements. An element that is replaced is
# saved, unless it was never assigned.
@inline _saved_element(A::AbstractArray, idx...) = isassigned(A, idx...) ?
                                                   @inbounds(A[idx...]) : nothing
@inline _saved_element(A::Core.MemoryRef, rest...) = Core.memoryref_isassigned(
    A, :not_atomic, false) ?
                                                     Core.memoryrefget(
    A, :not_atomic, false) : nothing
# Number about to be overwritten in an array of references; an undefined one is worth zero
@inline _saved_number(A, idx...) = (x = _saved_element(A, idx...);
x === nothing ? _zero_bits(eltype(A)) : x)
# `Base._unsetindex!` calls itself forever on a view
@inline _unset_element!(A::AbstractArray, i::Int) = _unsetindex!(A, i)
@inline _unset_element!(A::Base.ReshapedArray, i::Int) = _unset_element!(parent(A), i)
@inline function _unset_element!(A::SubArray, i::Int)
    P = parent(A)
    J = Base.reindex(parentindices(A), Tuple(CartesianIndices(A)[i]))
    return _unset_element!(P, LinearIndices(P)[J...])
end
@inline _restore_element!(::Nothing, saved, idx...) = nothing
@inline _restore_element!(A::AbstractArray, ::Nothing, idx...) = (
_unset_element!(
    A, LinearIndices(A)[idx...]);
nothing)
@inline _restore_element!(A::Core.MemoryRef, ::Nothing, rest...) = (
_unsetindex!(A); nothing)
@inline _restore_element!(A::AbstractArray, saved, idx...) = (
@inbounds(A[idx...]=saved); nothing)
@inline _restore_element!(A::Core.MemoryRef, saved, rest...) = (
Core.memoryrefset!(A, saved, :not_atomic, false); nothing)

# `push!` may have moved the vector to another memory. What was recorded before refers to the old one, which must
# receive the cotangents.
function _restore_shadow_memory!(dv::Vector{T}, dref::Core.MemoryRef{T}) where {T}
    dv.ref === dref && return nothing
    new = copy(dv)
    setfield!(dv, :ref, dref)
    for i in eachindex(dv)
        isassigned(new, i) || continue
        @inbounds dv[i] = classify_type(T) == ACT_DUPLICATED ? new[i] :
                          _accumulate_element(dv[i], new[i])
    end
    return nothing
end

# The cotangent `dy` of `x` as an element of a shadow
@inline _element_of_cotangent(x::Number, dy) = dy
@inline _element_of_cotangent(x::Number, ::Nothing) = zero(x)
@inline _element_of_cotangent(x, dy) = _accumulate_element(
    _zero_field(x, IdDict{Any,Any}()), dy)

# Growing vectors (see `rewrite_calls!`)
@inline _push!(v::Vector, x) = (push!(v, x); nothing)
@inline _pop!(v::Vector) = pop!(v)

@inline function EnzymeCore.EnzymeRules.augmented_primal(
        cfg::EnzymeCore.EnzymeRules.RevConfig, ::EnzymeCore.Const{typeof(_push!)}, ::Type,
        v::EnzymeCore.Annotation{<:Vector}, x::EnzymeCore.Annotation)
    before = (v.val.ref, v isa EnzymeCore.Duplicated ? v.dval.ref : nothing)
    push!(v.val, x.val)
    v isa EnzymeCore.Duplicated &&
        push!(v.dval,
            x isa EnzymeCore.Duplicated ? x.dval : _zero_field(x.val, IdDict{Any,Any}()))
    return EnzymeCore.EnzymeRules.AugmentedReturn(nothing, nothing, before)
end
@inline function EnzymeCore.EnzymeRules.reverse(
        cfg::EnzymeCore.EnzymeRules.RevConfig, ::EnzymeCore.Const{typeof(_push!)}, ::Type, (
            ref, dref),
        v::EnzymeCore.Annotation{<:Vector}, x::EnzymeCore.Annotation)
    pop!(v.val)
    dx = v isa EnzymeCore.Duplicated ? pop!(v.dval) : nothing
    v.val.ref === ref || setfield!(v.val, :ref, ref)
    v isa EnzymeCore.Duplicated && _restore_shadow_memory!(v.dval, dref)
    return (nothing, x isa EnzymeCore.Active ? dx : nothing)
end
@inline function EnzymeCore.EnzymeRules.augmented_primal(
        cfg::EnzymeCore.EnzymeRules.RevConfig, ::EnzymeCore.Const{typeof(_pop!)}, ::Type,
        v::EnzymeCore.Annotation{<:Vector})
    x = pop!(v.val)
    dx = v isa EnzymeCore.Duplicated ? pop!(v.dval) : nothing
    return EnzymeCore.EnzymeRules.AugmentedReturn(x, dx, (x, dx))
end
@inline function EnzymeCore.EnzymeRules.reverse(
        cfg::EnzymeCore.EnzymeRules.RevConfig, ::EnzymeCore.Const{typeof(_pop!)}, dret, (
            x, dx),
        v::EnzymeCore.Annotation{<:Vector})
    push!(v.val, x)
    v isa EnzymeCore.Duplicated && push!(v.dval,
        dret isa EnzymeCore.Active ? _element_of_cotangent(x, dret.val) : dx)
    return (nothing,)
end

"""
    prim_memoryrefget_rev!(dref, dy)

Accumulate `dy` into `Core.MemoryRef` shadow `dref`.
"""
@inline prim_memoryrefget_rev!(::Nothing, dy) = nothing
@inline prim_memoryrefget_rev!(dref::Core.MemoryRef, ::Nothing) = nothing
@inline function prim_memoryrefget_rev!(dref::Core.MemoryRef{T}, dy) where {T}
    @inbounds cur = Core.memoryrefget(dref, :not_atomic, false)
    @inbounds Core.memoryrefset!(dref, _accumulate_element(cur, dy), :not_atomic, false)
    return nothing
end

"""
    prim_memoryrefset_rev!(ref, dref, saved_old, ::Val{R})

Reverse pass for `Core.memoryrefset!`: reads and zeros `dref`, restores `ref`
when `R == true`, and returns `dv`.
"""
@inline function prim_memoryrefset_rev!(
        ref::Core.MemoryRef{T}, ::Nothing, saved_old, ::Val{R}) where {
        T,R}
    if R
        @inbounds Core.memoryrefset!(ref, saved_old, :not_atomic, false)
    end
    return nothing
end

@inline function prim_memoryrefset_rev!(
        ref::Core.MemoryRef{T}, dref::Core.MemoryRef{T}, saved_old, ::Val{R}) where {T,R}
    @inbounds dv = Core.memoryrefget(dref, :not_atomic, false)
    @inbounds Core.memoryrefset!(dref, _zero_bits(T), :not_atomic, false)
    if R
        @inbounds Core.memoryrefset!(ref, saved_old, :not_atomic, false)
    end
    return dv
end

"""
    prim_dot_rev!(dx, dy_arr, x, y, dret)

Reverse pass for `LinearAlgebra.dot(x, y)`.
"""
@inline prim_dot_rev!(dx, dy_arr, x, y, ::Nothing) = nothing
@inline function prim_dot_rev!(dx, dy_arr, x, y, dret)
    dx === nothing || _add_scaled!(dx, conj(dret), y)
    dy_arr === nothing || _add_scaled!(dy_arr, dret, x)
    return nothing
end

@inline _add_scaled!(dx, a, y) = (dx .+= a .* y; dx)
@inline _add_scaled!(dx::PartialMatrix, a, y) = accumulate_natural!(dx, a * y)

# Accumulate the squared-norm pullback directly into the input shadow.
@inline function _sum_abs2_rev!(dx, x, dy)
    @inbounds @simd for i in eachindex(dx, x)
        dx[i] += (2 * x[i]) * dy
    end
    return nothing
end

"""
    prim_sum_rev!(dx, x, dret)

Reverse pass for `sum(x)` (and `sum(x; dims=...)`).
"""
@inline prim_sum_rev!(::Nothing, x, dret) = nothing
@inline function prim_sum_rev!(dx::AbstractArray, x, dret)
    dret === nothing && return nothing
    if dx isa PartialMatrix
        accumulate_natural!(dx, fill(dret, size(dx)))
    else
        dx .+= dret
    end
    return nothing
end
@inline function prim_sum_rev!(dx::AbstractArray{<:Union{AbstractArray,Tuple}}, x, dret)
    dret === nothing && return nothing
    # Mutable elements may share their shadow with an input, even repeatedly.
    if eltype(dx) <: AbstractArray && !_is_value_array(eltype(dx))
        for d in dx
            accumulate_tangent!(d, dret)
        end
    else
        map!(d -> accumulate_tangent(d, dret), dx, dx)
    end
    return nothing
end

# `dst .+= α * A * B` (CPU BLAS & GPU-safe, zero scalar indexing)
@inline function _add_product!(dst, A, B, α)
    if is_gpu_array(dst)
        A_eff = (A isa AbstractVector &&
                 B isa Union{LinearAlgebra.Adjoint{<:Any,<:AbstractVector},
            LinearAlgebra.Transpose{<:Any,<:AbstractVector}}) ?
                reshape(A, :, 1) : A
        α_eff = α === true ? one(eltype(dst)) : α
        return LinearAlgebra.mul!(dst, A_eff, B, α_eff, one(eltype(dst)))
    end
    return LinearAlgebra.mul!(dst, A, B, α, true)
end
@inline _add_product!(dst::PartialMatrix, A, B, α) = accumulate_natural!(
    dst, α * (A * B))

@inline function _scale_shadow!(dst, β)
    if iszero(β)
        fill!(dst, zero(eltype(dst)))
    elseif is_gpu_array(dst)
        dst .*= conj(β)
    else
        LinearAlgebra.rmul!(dst, conj(β))
    end
    return dst
end

"""
    prim_matmul_rev!(dA, dB, A, B, dC)

Reverse pass for matrix/mat-vec/row-vec multiplication `C = A * B` (CPU & GPU).
"""
@inline prim_matmul_rev!(dA, dB, A, B, ::Nothing) = nothing
@inline function prim_matmul_rev!(
        dA,
        dB,
        A::Union{LinearAlgebra.Adjoint{<:Any,<:AbstractVector},
            LinearAlgebra.Transpose{<:Any,<:AbstractVector}},
        B::AbstractVector,
        dC::Number
)
    dA === nothing || _add_scaled!(dA, dC, adjoint(B))
    dB === nothing || _add_scaled!(dB, dC, adjoint(A))
    return nothing
end
@inline function prim_matmul_rev!(dA, dB, A, B, dC)
    if dA !== nothing
        _add_product!(dA, dC, adjoint(B), true)
    end
    if dB !== nothing
        _add_product!(dB, adjoint(A), dC, true)
    end
    return nothing
end

"""
    prim_mul!_rev!(dC, dA, dB, C, A, B, saved_C, ::Val{R})
    prim_mul!_rev!(dC, dA, dB, C, A, B, α, β, saved_C, ::Val{R})

Reverse pass for 3-arg `mul!(C, A, B)` and 5-arg `mul!(C, A, B, α, β)` (CPU & GPU).
Restores `C` first so overlapping views of `A` or `B` see pre-write values, and copies
`dC` before zeroing when `dC` shares storage with `dA` or `dB`.
"""
@inline function prim_mul!_rev!(dC, dA, dB, C, A, B, saved_C, ::Val{R}) where {R}
    if R && saved_C !== nothing
        copyto!(C, saved_C)
    end
    if dC !== nothing
        rC = _root_parent(dC)
        aliased = (dA !== nothing && _root_parent(dA) === rC) ||
                  (dB !== nothing && _root_parent(dB) === rC)
        dC_prop = aliased ? copy(_natural(dC)) : dC
        if aliased
            fill!(dC, zero(eltype(dC)))
        end
        prim_matmul_rev!(dA, dB, A, B, dC_prop)
        if !aliased
            fill!(dC, zero(eltype(dC)))
        end
    end
    return nothing
end

@inline function prim_mul!_rev!(dC, dA, dB, C, A, B, α, β, saved_C, ::Val{R}) where {R}
    if R && saved_C !== nothing
        copyto!(C, saved_C)
    end
    dα = zero(α)
    dβ = zero(β)
    if dC !== nothing
        rC = _root_parent(dC)
        aliased = (dA !== nothing && _root_parent(dA) === rC) ||
                  (dB !== nothing && _root_parent(dB) === rC)
        dC_prop = aliased ? copy(_natural(dC)) : dC
        if aliased
            _scale_shadow!(dC, β)
        end
        if dA !== nothing
            _add_product!(dA, dC_prop, adjoint(B), conj(α))
        end
        if dB !== nothing
            _add_product!(dB, adjoint(A), dC_prop, conj(α))
        end
        # `true` and integers have no derivative
        is_inactive_type(typeof(α)) ||
            (dα = convert(typeof(α), LinearAlgebra.dot(A * B, dC_prop)))
        if !is_inactive_type(typeof(β)) && saved_C !== nothing
            dβ = convert(typeof(β), LinearAlgebra.dot(saved_C, dC_prop))
        end
        if !aliased
            _scale_shadow!(dC, β)
        end
    end
    return (dα, dβ)
end

"""
    prim_copyto!_rev!(ddst, dsrc, dst, saved_dst, ::Val{R}, n)

Reverse pass for `copyto!(dst, src)` of `n` elements (handles overlapping views safely).
"""
@inline function prim_copyto!_rev!(
        ddst, dsrc, dst, saved_dst, ::Val{R}, n::Int = length(dst)) where {R}
    if R && saved_dst !== nothing
        copyto!(dst, saved_dst)
    end
    if ddst !== nothing
        # The elements of the destination after the `n` first ones keep their derivative
        n == length(dst) || return _copyto_start_rev!(ddst, dsrc, n)
        if dsrc !== nothing
            if _root_parent(ddst) === _root_parent(dsrc)
                tmp = copy(_natural(ddst))
                zero_shadow!(ddst)
                accumulate_tangent!(dsrc, tmp)
            else
                accumulate_tangent!(dsrc, ddst)
                zero_shadow!(ddst)
            end
        else
            zero_shadow!(ddst)
        end
    end
    return nothing
end

@noinline function _copyto_start_rev!(ddst, dsrc, n::Int)
    d = view(vec(ddst), 1:n)
    tmp = copy(d)
    zero_shadow!(d)
    dsrc === nothing || accumulate_tangent!(vec(dsrc), tmp)
    return nothing
end

@inline function _save_copyto5(dst, doffs::Integer, n::Integer)
    return copy(view(vec(dst), Int(doffs):(Int(doffs) + Int(n) - 1)))
end

@inline function prim_copyto5!_rev!(
        ddst, dsrc, dst, doffs::Integer, soffs::Integer, n::Integer,
        saved_dst, ::Val{R}) where {R}
    di = Int(doffs):(Int(doffs) + Int(n) - 1)
    si = Int(soffs):(Int(soffs) + Int(n) - 1)
    if R && saved_dst !== nothing
        copyto!(view(vec(dst), di), saved_dst)
    end
    if ddst !== nothing
        vd = view(vec(ddst), di)
        if dsrc !== nothing
            vs = view(vec(dsrc), si)
            if _root_parent(ddst) === _root_parent(dsrc)
                tmp = copy(vd)
                fill!(vd, zero(eltype(vd)))
                vs .+= tmp
            else
                vs .+= vd
                fill!(vd, zero(eltype(vd)))
            end
        else
            fill!(vd, zero(eltype(vd)))
        end
    end
    return nothing
end

@inline function prim_axpy!_rev!(dy, dx, y, α, x, saved_y, ::Val{R}) where {R}
    dα = zero(α)
    aliased_primal = _root_parent(x) === _root_parent(y)
    if aliased_primal && !(x isa AbstractGPUArray || y isa AbstractGPUArray)
        # Sequential reverse loop matches BLAS/Julia forward loop for any overlap direction
        want_α = !is_inactive_type(typeof(α))
        @inbounds for i in reverse(eachindex(x, y))
            if R && saved_y !== nothing
                y[i] = saved_y[i]
            end
            if dy !== nothing
                d = dy[i]
                if want_α
                    dα += convert(typeof(α), conj(x[i]) * d)
                end
                if dx !== nothing
                    dx[i] += conj(α) * d
                end
            end
        end
        return dα
    end
    if R && saved_y !== nothing
        copyto!(y, saved_y)
    end
    if dy !== nothing
        aliased = dx !== nothing && _root_parent(dx) === _root_parent(dy)
        dy_prop = aliased ? copy(_natural(dy)) : dy
        if !is_inactive_type(typeof(α))
            dα = convert(typeof(α), LinearAlgebra.dot(x, dy_prop))
        end
        if dx !== nothing
            _add_scaled!(dx, conj(α), dy_prop)
        end
    end
    return dα
end

@inline function prim_axpby!_rev!(dy, dx, y, α, x, β, saved_y, ::Val{R}) where {R}
    dα = zero(α)
    dβ = zero(β)
    aliased_primal = _root_parent(x) === _root_parent(y)
    if aliased_primal && !(x isa AbstractGPUArray || y isa AbstractGPUArray)
        want_α = !is_inactive_type(typeof(α))
        want_β = !is_inactive_type(typeof(β)) && saved_y !== nothing
        zβ = iszero(β)
        @inbounds for i in reverse(eachindex(x, y))
            if R && saved_y !== nothing
                y[i] = saved_y[i]
            end
            if dy !== nothing
                d = dy[i]
                if want_α
                    dα += convert(typeof(α), conj(x[i]) * d)
                end
                if want_β
                    dβ += convert(typeof(β), conj(saved_y[i]) * d)
                end
                dy[i] = zβ ? zero(d) : conj(β) * d
                if dx !== nothing
                    dx[i] += conj(α) * d
                end
            end
        end
        return (dα, dβ)
    end
    if R && saved_y !== nothing
        copyto!(y, saved_y)
    end
    if dy !== nothing
        aliased = dx !== nothing && _root_parent(dx) === _root_parent(dy)
        dy_prop = aliased ? copy(_natural(dy)) : dy
        if aliased
            if iszero(β)
                fill!(dy, zero(eltype(dy)))
            else
                LinearAlgebra.rmul!(dy, conj(β))
            end
        end
        if !is_inactive_type(typeof(α))
            dα = convert(typeof(α), LinearAlgebra.dot(x, dy_prop))
        end
        if !is_inactive_type(typeof(β)) && saved_y !== nothing
            dβ = convert(typeof(β), LinearAlgebra.dot(saved_y, dy_prop))
        end
        if dx !== nothing
            _add_scaled!(dx, conj(α), dy_prop)
        end
        if !aliased
            if iszero(β)
                fill!(dy, zero(eltype(dy)))
            else
                LinearAlgebra.rmul!(dy, conj(β))
            end
        end
    end
    return (dα, dβ)
end

@inline function prim_lmul!_rev!(dB, B, α, saved_B, ::Val{R}) where {R}
    if R && saved_B !== nothing
        copyto!(B, saved_B)
    end
    dα = zero(α)
    if dB !== nothing
        if !is_inactive_type(typeof(α)) && saved_B !== nothing
            dα = convert(typeof(α), LinearAlgebra.dot(saved_B, dB))
        end
        if iszero(α)
            fill!(dB, zero(eltype(dB)))
        else
            LinearAlgebra.rmul!(dB, conj(α))
        end
    end
    return dα
end

@inline prim_rmul!_rev!(dA, A, β, saved_A, ::Val{R}) where {R} = prim_lmul!_rev!(
    dA, A, β, saved_A, Val(R))

@inline function prim_extrema_rev!(dx::AbstractArray, x, y, dy; dims = Colon())
    (dx === nothing || dy === nothing) && return nothing
    if dims === Colon() && !(dx isa PartialMatrix) && !is_gpu_array(dx) && !is_gpu_array(x)
        c = 0
        @inbounds for xi in x
            c += (xi == y)
        end
        c == 0 && return nothing
        w = dy / c
        @inbounds for i in eachindex(dx, x)
            if x[i] == y
                dx[i] += w
            end
        end
        return nothing
    end
    mask = (x .== y)
    counts = max.(sum(mask; dims = dims), 1)
    if dx isa PartialMatrix
        accumulate_natural!(dx, (dy ./ counts) .* mask)
    else
        dx .+= dy .* mask ./ counts
    end
    return nothing
end
@inline prim_extrema_rev!(::Nothing, x, y, dy; dims = Colon()) = nothing

function _det_adjugate_t(A::AbstractMatrix)
    F = LinearAlgebra.svd(A)
    U, s, Vt = F.U, F.S, F.Vt
    n = length(s)
    c = similar(s)
    @inbounds for i in 1:n
        p = one(eltype(s))
        for j in 1:n
            j == i && continue
            p *= s[j]
        end
        c[i] = p
    end
    return conj(LinearAlgebra.det(U) * LinearAlgebra.det(Vt)) .*
           (U * LinearAlgebra.Diagonal(c) * Vt)
end

function _det_grad_matrix(A::AbstractMatrix, yv)
    if is_gpu_array(A)
        if iszero(yv)
            G_cpu = _det_adjugate_t(Array(A))
            return copyto!(similar(A, eltype(G_cpu), size(G_cpu)), G_cpu)
        end
        return conj(yv) .* adjoint(_gpu_inv(A))
    else
        if iszero(yv)
            return _det_adjugate_t(A)
        end
        F = LinearAlgebra.lu(A isa Matrix ? A : Matrix(A); check = false)
        return LinearAlgebra.issuccess(F) ? (conj(yv) .* adjoint(inv(F))) :
               _det_adjugate_t(A)
    end
end

function prim_det_rev!(dA, A::AbstractMatrix, y, dy)
    (dA === nothing || dy === nothing) && return nothing
    yv = y === nothing ? LinearAlgebra.det(A) : y
    G = _det_grad_matrix(A, yv)
    if dA isa PartialMatrix
        accumulate_natural!(dA, dy .* G)
    else
        dA .+= dy .* G
    end
    return nothing
end

"""
    prim_fill!_rev!(dA, A, saved_A, ::Val{R})

Reverse pass for `fill!(A, val)`: returns sum of `dA`, zeros `dA`, and restores
`A` when `R == true`.
"""
@inline function prim_fill!_rev!(dA, A, saved_A, ::Val{R}) where {R}
    dv = dA === nothing ? nothing : sum(dA)
    if dA !== nothing
        fill!(dA, zero(eltype(dA)))
    end
    if R && saved_A !== nothing
        copyto!(A, saved_A)
    end
    return dv
end

#=============================================================================
 Constant memory that the program overwrites

 The reverse of `y = x .* c` reads `c`: when the program modifies `c` afterwards, its content is recorded first, and
 written back by the reverse pass.
=============================================================================#

_save_memory(xs...) = map(_save_content, xs)
@inline function _save_content(x::X) where {X}
    X <: StridedArray && _is_value_type(eltype(X)) && return x => copy(x)
    objects = IdDict{Any,Any}()
    _save_objects!(objects, x)
    return objects
end

# `BigFloat` and the like, strings, types... are never modified in place
function _is_value_type(::Type{T}) where {T}
    isbitstype(T) ||
        T <: Union{Number,AbstractString,Symbol,Type,Module,
            IO,Task,Base.AbstractLock,AbstractADPlan,Core.OpaqueClosure,MistyClosure}
end

# The content of all the mutable objects that can be reached from `x`
function _save_objects!(objects::IdDict{Any,Any}, @nospecialize(x))
    (_is_value_type(typeof(x)) || haskey(objects, x)) && return nothing
    if x isa Union{Array,Memory,AbstractGPUArray}
        objects[x] = copy(x)
        _is_value_type(eltype(x)) && return nothing
        for i in eachindex(x)
            isassigned(x, i) && _save_objects!(objects, x[i])
        end
        return nothing
    end
    n = nfields(x)
    if ismutable(x)
        objects[x] = Any[isdefined(x, i) ? Some{Any}(getfield(x, i)) : nothing for i in 1:n]
    end
    for i in 1:n
        isdefined(x, i) && _save_objects!(objects, getfield(x, i))
    end
    return nothing
end

@inline function _save_element(ref::Core.GenericMemoryRef{<:Any,T}) where {T}
    isbitstype(T) && return ref => Core.memoryrefget(ref, :not_atomic, false)
    old = Core.memoryref_isassigned(ref, :not_atomic, false) ?
          Some{T}(Core.memoryrefget(ref, :not_atomic, false)) : nothing
    return Pair{typeof(ref),Union{Nothing,Some{T}}}(ref, old)
end

# `push!` leaves the other elements alone
_save_length(x::Vector) = x => length(x)

_restore_memory!(saved::Tuple) = (foreach(_restore_memory!, saved); nothing)
function _restore_memory!((x, content)::Pair{<:AbstractArray,<:AbstractArray})
    x isa Vector && length(x) != length(content) && resize!(x, length(content))
    copyto!(x, content)
    return nothing
end
_restore_memory!((x, n)::Pair{<:Vector,Int}) = (resize!(x, n); nothing)
@inline function _restore_memory!((ref, old)::Pair{<:Core.GenericMemoryRef})
    old === nothing && return nothing
    Core.memoryrefset!(ref, old isa Some ? something(old) : old, :not_atomic, false)
    return nothing
end
function _restore_memory!(objects::IdDict{Any,Any})
    for (x, content) in objects
        if x isa Union{Array,Memory,AbstractGPUArray}
            _restore_memory!(x => content)
        else
            for (i, v) in enumerate(content)
                v === nothing || isconst(typeof(x), i) || setfield!(x, i, something(v))
            end
        end
    end
    return nothing
end
