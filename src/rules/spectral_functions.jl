#=============================================================================
 Functions of a real symmetric matrix: `A^2.5`, `exp(A)`, `cos(A)`, `cbrt(A)`...

 LinearAlgebra computes them as `V * Diagonal(f.(λ)) * V'`. The vectors `V` have no derivative when two eigenvalues are
 equal, although the result has one: in the basis of `V`, the derivative in the direction `E` is `E[i, j]` times the
 divided difference of `f` between `λ[i]` and `λ[j]`, which is `f'(λ[i])` when they are equal (Daleckii and Krein). The second
 derivative uses the divided differences of order two in the same way.
=============================================================================#

# `x^p * log(x)^N`, the `N`-th derivative of `x^p` with respect to `p`
struct _Power{N} end

const _SPECTRAL_FUNCTIONS = (
    exp, cos, sin, tan, cosh, sinh, tanh, atan, asinh, cbrt, abs, cis)

_scaled(c, x) = iszero(c) ? zero(c * one(x)) : c * x
_spectral_value(f, ::Nothing, x) = f(x)
function _spectral_value(::_Power{N}, p::Real, x) where {N}
    N == 0 && return x^p
    iszero(x) && return p > 0 ? zero(x^p) : oftype(x^p, NaN)
    # An integer power of a negative number has a derivative with respect to the number, not to the power
    x isa Real && x < 0 && return oftype(x^p, NaN)
    return x^p * log(x)^N
end

# First and second derivatives
_slope(::typeof(exp), ::Nothing, x) = exp(x)
_curvature(::typeof(exp), ::Nothing, x) = exp(x)
_slope(::typeof(cis), ::Nothing, x) = im * cis(x)
_curvature(::typeof(cis), ::Nothing, x) = -cis(x)
_slope(::typeof(cos), ::Nothing, x) = -sin(x)
_curvature(::typeof(cos), ::Nothing, x) = -cos(x)
_slope(::typeof(sin), ::Nothing, x) = cos(x)
_curvature(::typeof(sin), ::Nothing, x) = -sin(x)
_slope(::typeof(tan), ::Nothing, x) = 1 + tan(x)^2
_curvature(::typeof(tan), ::Nothing, x) = 2 * tan(x) * (1 + tan(x)^2)
_slope(::typeof(cosh), ::Nothing, x) = sinh(x)
_curvature(::typeof(cosh), ::Nothing, x) = cosh(x)
_slope(::typeof(sinh), ::Nothing, x) = cosh(x)
_curvature(::typeof(sinh), ::Nothing, x) = sinh(x)
_slope(::typeof(tanh), ::Nothing, x) = 1 - tanh(x)^2
_curvature(::typeof(tanh), ::Nothing, x) = -2 * tanh(x) * (1 - tanh(x)^2)
_slope(::typeof(atan), ::Nothing, x) = inv(1 + x^2)
_curvature(::typeof(atan), ::Nothing, x) = -2 * x / (1 + x^2)^2
_slope(::typeof(asinh), ::Nothing, x) = inv(sqrt(1 + x^2))
_curvature(::typeof(asinh), ::Nothing, x) = -x / sqrt(1 + x^2)^3
_slope(::typeof(cbrt), ::Nothing, x) = inv(3 * cbrt(x)^2)
_curvature(::typeof(cbrt), ::Nothing, x) = -2 / (9 * cbrt(x)^5)
_slope(::typeof(abs), ::Nothing, x) = sign(x)
_curvature(::typeof(abs), ::Nothing, x) = zero(x)
function _slope(f::_Power{N}, p, x) where {N}
    y = _scaled(p, _spectral_value(f, p - 1, x))
    return N == 0 ? y : y + N * _spectral_value(_Power{max(N - 1, 0)}(), p - 1, x)
end
function _curvature(f::_Power{N}, p, x) where {N}
    y = _scaled(p, _slope(f, p - 1, x))
    return N == 0 ? y : y + N * _slope(_Power{max(N - 1, 0)}(), p - 1, x)
end

# The size of the interval in which the function varies: that of the eigenvalues for a power, and 1 for the others
_variation(::Union{_Power,typeof(cbrt),typeof(abs)}, a, b) = max(abs(a), abs(b))
_variation(f, a, b) = max(abs(a), abs(b), one(real(a)))

# Close eigenvalues take the derivative at the middle: the limits balance its error with that of a difference of close
# numbers
function _divided_difference(f, p, a::T, b::T) where {T}
    abs(a - b) <= cbrt(eps(real(T))) * _variation(f, a, b) &&
        return _slope(f, p, (a + b) / 2)
    return (_spectral_value(f, p, a) - _spectral_value(f, p, b)) / (a - b)
end
function _divided_difference(f, p, a::T, b::T, c::T) where {T}
    lo, mid, hi = sort!(T[a, b, c]; by = real)
    abs(hi - lo) <= sqrt(sqrt(eps(real(T)))) * _variation(f, lo, hi) &&
        return _curvature(f, p, (lo + mid + hi) / 3) / 2
    return (_divided_difference(f, p, hi, mid) - _divided_difference(f, p, mid, lo)) /
           (hi - lo)
end

# A power that is not an integer is complex for negative eigenvalues
_spectrum(f, p, λ) = λ
_spectrum(::_Power, p, λ) = isinteger(p) || all(>=(0), λ) ? λ : complex.(λ)

"""
    _spectral_matrix(f, p, A)

`V * Diagonal(f.(λ)) * V'` for the eigenvalues and the eigenvectors of `A`. `p` is the power of a `_Power`, `nothing` for
another function.
"""
function _spectral_matrix(f, p, A)
    F = eigen(A)
    λ = _spectrum(f, p, F.values)
    return F.vectors * Diagonal(map(x -> _spectral_value(f, p, x), λ)) * F.vectors'
end

"""
    _spectral_direction(f, p, A, E)

The derivative of `_spectral_matrix(f, p, A)` when `A` moves in the direction `E`. This map is its own adjoint.
"""
function _spectral_direction(f, p, A, E)
    F = eigen(A)
    V, λ = F.vectors, _spectrum(f, p, F.values)
    X = V' * E * V
    Y = [_singular_product(_divided_difference(f, p, λ[i], λ[j]), X[i, j])
         for i in eachindex(λ), j in eachindex(λ)]
    return V * Y * V'
end
# Its derivative when `A` moves in the direction `H`
function _spectral_direction_2(f, p, A, E, H)
    F = eigen(A)
    V, λ = F.vectors, _spectrum(f, p, F.values)
    X, Z = V' * E * V, V' * H * V
    Y = [sum(eachindex(λ)) do k
             _singular_product(_divided_difference(f, p, λ[i], λ[k], λ[j]),
                 Z[i, k] * X[k, j] + X[i, k] * Z[k, j])
         end
         for i in eachindex(λ), j in eachindex(λ)]
    return V * Y * V'
end
_with_log(::_Power{N}) where {N} = _Power{N + 1}()

function _spectral_matrix_tangent(f, p, A, dp, dA)
    dY = dA === nothing ? nothing : _spectral_direction(f, p, A, dA)
    dp === nothing && return dY
    return _tadd(dY, _spectral_matrix(_with_log(f), p, A) .* dp)
end
function _spectral_direction_tangent(f, p, A, E, dp, dA, dE)
    dY = dE === nothing ? nothing : _spectral_direction(f, p, A, dE)
    dA === nothing || (dY = _tadd(dY, _spectral_direction_2(f, p, A, E, dA)))
    dp === nothing && return dY
    return _tadd(dY, _spectral_direction(_with_log(f), p, A, E) .* dp)
end

# The calls of the program. The value is the one of LinearAlgebra.
_call_spectral(f, ::Nothing, A) = f(A)
_call_spectral(::_Power{0}, p::Real, A) = A^p

"""
    _spectral_map(f, p, A)

`f(A)`, or `A^p` for a `_Power`. The result is complex for `cis`, and for a power that is not an integer when `A` has
negative eigenvalues.
"""
@noinline _spectral_map(f, p, A::_RealSymmetric) = _call_spectral(f, p, A)

function _ER.augmented_primal(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_spectral_map)},
        ::Type, f::EnzymeCore.Annotation, p::EnzymeCore.Annotation,
        A::EnzymeCore.Annotation{<:_RealSymmetric})
    Y = _spectral_map(f.val, p.val, A.val)
    dY = make_shadow(Y)
    # The program may modify `A` before the reverse pass
    return _ER.AugmentedReturn(Y, dY, (copy(A.val), dY))
end
function _ER.reverse(::_ER.RevConfig, ::EnzymeCore.Const{typeof(_spectral_map)},
        ::Type, (X, dY), f::EnzymeCore.Annotation, p::EnzymeCore.Annotation,
        A::EnzymeCore.Annotation{<:_RealSymmetric})
    # The cotangent `G` of a complex result stands for `real(sum(conj(G) .* dY))`
    G = conj(Matrix(_natural(dY)))
    A isa EnzymeCore.Duplicated &&
        accumulate_natural!(A.dval, real(_spectral_direction(f.val, p.val, X, G)))
    dp = p isa EnzymeCore.Active ?
         convert(typeof(p.val),
        real(sum(G .* _spectral_matrix(_with_log(f.val), p.val, X)))) : nothing
    zero_shadow!(dY)
    return (nothing, dp, nothing)
end

for (call, X, value, tangent) in (
    (:_spectral_map, :(Tuple{Any,Any,_RealSymmetric}), :(_spectral_map(xs...)),
        :((xs, d) -> _spectral_matrix_tangent(xs..., d[2], d[3]))),
    (:_spectral_matrix, :(Tuple{Any,Any,Any}), :(_spectral_matrix(xs...)),
        :((xs, d) -> _spectral_matrix_tangent(xs..., d[2], d[3]))),
    (:_spectral_direction, :(Tuple{Any,Any,Any,Any}), :(_spectral_direction(xs...)),
        :((xs, d) -> _spectral_direction_tangent(xs..., d[2], d[3], d[4]))))
    @eval begin
        @inline function jvp(::typeof($call), xs::$X, dxs::Tuple)
            y = $value
            all(isnothing, dxs) && return (y, nothing)
            return (y, to_tangent(y, $tangent(xs, dxs)))
        end
        @inline function jvp_batch(
                ::Val{B}, ::typeof($call), xs::$X, dxs::Tuple) where {B}
            y = $value
            all(isnothing, dxs) && return (y, nothing)
            return (y,
                TangentBatch(ntuple(
                    b -> to_tangent(y, $tangent(xs, _extract_lane(dxs, b))), Val(B))))
        end
    end
end

# The calls that these functions replace. A type may still be a variable when this is asked (`should_block_inlining`).
function _is_spectral_call(f::FuncRef, types::TypeList)::Bool
    n = length(types)
    n == 1 && _among(f.f, _SPECTRAL_FUNCTIONS) ||
        n == 2 && f.f === (^) || return false
    types[1].type isa Type && types[1].type <: _RealSymmetric || return false
    return n == 1 || types[2].type isa Type && types[2].type <: Base.IEEEFloat
end
function _rewritten_spectral_call(f::FuncRef, args::Vector{Operand}, types::TypeList)
    _is_spectral_call(f, types) || return nothing
    return f.f === (^) ?
           Expr(:call, _spectral_map, _Power{0}(), _raw(args[2]), _raw(args[1])) :
           Expr(:call, _spectral_map, f.f, nothing, _raw(args[1]))
end
