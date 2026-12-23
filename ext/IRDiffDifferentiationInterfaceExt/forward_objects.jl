#=============================================================================
 Forward gradient with respect to a tuple, a struct, or an array of arrays

 DifferentiationInterface makes the directions of the gradient for arrays of numbers. For any other object, one direction is
 made here for each number that it holds, and the gradient is an object of the same type, as in reverse mode.
=============================================================================#

struct IRDiffObjectGradientPrep{SIG,P} <: DI.GradientPrep{SIG}
    _sig::Val{SIG}
    pushforward_prep::P
end

const _PlainArgument = Union{Number,AbstractArray{<:Number}}

function DI.prepare_gradient_nokwarg(strict::Val, f::F, backend::IRDiff.AutoIRDiffForward,
        x, contexts::Vararg{DI.Context,C}) where {F,C}
    IRDiff._check_input(x)
    x isa _PlainArgument &&
        return invoke(DI.prepare_gradient_nokwarg,
            Tuple{Val,F,IRDiff.ADTypes.AbstractADType,typeof(x),Vararg{DI.Context,C}},
            strict, f, backend, x, contexts...)
    sig = DI.signature(f, backend, x, contexts...; strict)
    direction = _object_direction(x, 1)
    p = DI.prepare_pushforward_nokwarg(strict, f, backend, x, (direction,), contexts...)
    return IRDiffObjectGradientPrep(sig, p)
end

"""
    _map_numbers(f, x)

An object like `x` where each floating point number `a` is `f(a)`, called in the order of the fields and of the elements.
What has no derivative is kept as it is.
"""
_map_numbers(f::F, x::AbstractFloat) where {F} = f(x)
_map_numbers(f::F, x::Complex{<:AbstractFloat}) where {F} = Complex(f(real(x)), f(imag(x)))
_map_numbers(f::F, x::Union{Tuple,NamedTuple}) where {F} = map(a -> _map_numbers(f, a), x)
function _map_numbers(f::F, x::AbstractArray) where {F}
    IRDiff._is_fwd_inactive(typeof(x)) && return x
    y = map(a -> _map_numbers(f, a), x)
    return y isa typeof(x) ? y : convert(typeof(x), y)
end
function _map_numbers(f::F, x::T) where {F,T}
    IRDiff._is_fwd_inactive(T) && return x
    fields = ntuple(i -> _map_numbers(f, getfield(x, i)), Val(fieldcount(T)))
    return IRDiff._new_from_components(x, fields)
end

# The direction of the number `k`
function _object_direction(x, k::Int)
    seen = Ref(0)
    return _map_numbers(a -> (seen[] += 1; seen[] == k ? one(a) : zero(a)), x)
end
function _count_numbers(x)
    n = Ref(0)
    _map_numbers(a -> (n[] += 1; a), x)
    return n[]
end

# The form that the reverse mode gives: `nothing` for a part without derivative, and then a `NamedTuple` for a struct
function _as_gradient(dx::T) where {T}
    IRDiff._is_fwd_inactive(T) && return nothing
    IRDiff.cotangent_type(T) === T && return dx
    dx isa Union{Tuple,NamedTuple} && return map(_as_gradient, dx)
    dx isa AbstractArray && return dx
    return NamedTuple{fieldnames(T)}(ntuple(
        i -> _as_gradient(getfield(dx, i)), Val(fieldcount(T))))
end

function DI.value_and_gradient(f::F, prep::IRDiffObjectGradientPrep,
        backend::IRDiff.AutoIRDiffForward, x, contexts::Vararg{DI.Context,C}) where {F,C}
    DI.check_prep(f, prep, backend, x, contexts...)
    n = _count_numbers(x)
    n == 0 && return (f(x, _unwrap_contexts(contexts...)...), nothing)
    function pushforward(k)
        DI.value_and_pushforward(
            f, prep.pushforward_prep, backend, x, (_object_direction(x, k),), contexts...)
    end
    y, dy = pushforward(1)
    slopes = [only(dy)]
    for k in 2:n
        push!(slopes, only(pushforward(k)[2]))
    end
    k = Ref(0)
    return (y, _as_gradient(_map_numbers(a -> convert(typeof(a), slopes[k[] += 1]), x)))
end
function DI.gradient(
        f::F, prep::IRDiffObjectGradientPrep, backend::IRDiff.AutoIRDiffForward,
        x, contexts::Vararg{DI.Context,C}) where {F,C}
    return DI.value_and_gradient(f, prep, backend, x, contexts...)[2]
end

# The arrays of `grad` receive the derivative; an object without array is made again
_store_object!(grad, dx) = dx
_store_object!(grad::AbstractArray{<:Number}, dx::AbstractArray) = copyto!(grad, dx)
function _store_object!(grad::AbstractArray, dx::AbstractArray)
    axes(grad) == axes(dx) || throw(DimensionMismatch("gradient size"))
    for i in eachindex(grad, dx)
        grad[i] = _store_object!(grad[i], dx[i])
    end
    return grad
end
function _store_object!(grad::Union{Tuple,NamedTuple}, dx::Union{Tuple,NamedTuple})
    map(
        _store_object!, grad, dx)
end
function DI.value_and_gradient!(f::F, grad, prep::IRDiffObjectGradientPrep,
        backend::IRDiff.AutoIRDiffForward, x, contexts::Vararg{DI.Context,C}) where {F,C}
    y, dx = DI.value_and_gradient(f, prep, backend, x, contexts...)
    return (y, _store_object!(grad, dx))
end
function DI.gradient!(f::F, grad, prep::IRDiffObjectGradientPrep,
        backend::IRDiff.AutoIRDiffForward, x, contexts::Vararg{DI.Context,C}) where {F,C}
    return DI.value_and_gradient!(f, grad, prep, backend, x, contexts...)[2]
end
