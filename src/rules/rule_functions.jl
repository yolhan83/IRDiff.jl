#=============================================================================
 Functions that keep their rules in the code of a GPU

 The rules for broadcasts and reductions call the function on dual numbers. On a CPU, a function that follows a rule of its
 own takes the general way instead (see `compiler/own_rules.jl`). A GPU has no other way than a broadcast: there, the
 function is wrapped in a `_RuleFunction`, whose value on dual numbers comes from the derivative that IRDiff generates for
 it, with its rules. This derivative is a scalar one in forward mode, so that it needs no tape.
=============================================================================#

"""
    _RuleFunction{T}(f, plan, next)

`f`, for elements of types `T`, a `Tuple` type. On dual numbers it calls `plan`, the static closure of the forward derivative of
`f`. On dual numbers of dual numbers it calls `next`, the `_RuleFunction` of `plan`, and so on: `next` is `nothing` after the
last derivative that was generated.
"""
struct _RuleFunction{T<:Tuple,F,P,Q}
    f::F
    plan::P
    next::Q
end
function _RuleFunction{T}(f::F, plan::P, next::Q) where {T,F,P,Q}
    _RuleFunction{T,F,P,Q}(
        f, plan, next)
end
# The arrays that `f` captures become those of the device
function Adapt.adapt_structure(to, w::_RuleFunction{T}) where {T}
    return _RuleFunction{T}(Adapt.adapt(to, w.f), w.plan, w.next)
end

@inline (w::_RuleFunction)(xs::Vararg{Any,N}) where {N} = _call_with_rules(
    _dual_type(xs...), w, xs)
@inline _call_with_rules(::Type{Union{}}, w::_RuleFunction, xs::Tuple) = w.f(xs...)
@inline function _call_with_rules(::Type{D}, w::_RuleFunction{T}, xs::Tuple) where {D,T}
    ps = map((x, t) -> _as_dual(D, t, x), xs, _element_types(T))
    return _dual_call(D, w, map(_dual_primal_part, ps), ps)
end
@inline @generated _element_types(::Type{T}) where {T<:Tuple} = Expr(
    :tuple, (:(Val($(fieldtype(T, i)))) for i in 1:fieldcount(T))...)

# The type of dual number that holds all the arguments, `Union{}` without dual numbers
@inline _dual_type(xs...) = _only_dual(_number_type(xs...))
@inline _only_dual(::Type{T}) where {T} = Union{}
@inline _only_dual(::Type{Union{}}) = Union{}
@inline _only_dual(::Type{T}) where {T<:_AnyDual} = T
@inline _number_type() = Union{}
@inline _number_type(x, rest...) = _number_type(rest...)
@inline _number_type(x::Union{AbstractFloat,_AnyDual}, rest...) = promote_type(
    typeof(x), _number_type(rest...))
@inline _number_type(x::Complex, rest...) = _number_type(real(x), rest...)

# Each argument as a dual number, except those without derivative (integers)
@inline _as_dual(::Type{D}, ::Val{T}, x) where {D,T} = x
@inline _as_dual(::Type{D}, ::Val{T}, x::Real) where {D,T<:AbstractFloat} = convert(D, x)
@inline _as_dual(::Type{D}, ::Val{T}, x::Number) where {D,T<:Complex} = Complex(
    convert(D, real(x)), convert(D, imag(x)))

@inline _dual_primal_part(x) = x
@inline _dual_primal_part(x::_AnyDual) = x.val
@inline _dual_primal_part(x::Complex{<:_AnyDual}) = Complex(real(x).val, imag(x).val)
# Derivative in the direction `b`
@inline _part(x, b) = nothing
@inline _part(x::_ScalarDual, b) = x.deriv
@inline _part(x::_BatchDual, b) = @inbounds x.derivs[b]
@inline _part(x::Complex{<:_AnyDual}, b) = Complex(_part(real(x), b), _part(imag(x), b))

@inline function _dual_call(::Type{<:_ScalarDual}, w::_RuleFunction, vs::Tuple, ps::Tuple)
    y, dy = _value_and_part(_dual_type(vs...), w, vs, map(p -> _part(p, 1), ps))
    return _join_part(y, dy)
end
@inline function _dual_call(
        ::Type{<:_BatchDual{B}}, w::_RuleFunction, vs::Tuple, ps::Tuple) where {B}
    rs = ntuple(
        b -> _value_and_part(_dual_type(vs...), w, vs, map(p -> _part(p, b), ps)), Val(B))
    return _join_parts(Val(B), rs[1][1], map(last, rs))
end

# The value of `f` and its derivative in one direction. `vs` and `ds` hold plain numbers
@inline function _value_and_part(
        ::Type{Union{}}, w::_RuleFunction{T}, vs::Tuple, ds::Tuple) where {T}
    ts = _element_types(T)
    return w.plan(
        w.f, map(_to_element, ts, vs)..., nothing, map(_to_element, ts, ds)..., true)
end
# They hold dual numbers, and so do the value and the derivative that `plan` gives
@inline _value_and_part(::Type{<:_AnyDual}, w::_RuleFunction, vs::Tuple, ds::Tuple) = _generated(w.next)(
    w.f, vs..., nothing, ds..., true)
@inline _generated(next::_RuleFunction) = next
@inline _generated(::Nothing) = _throw_no_next()
@noinline _throw_no_next() = throw(ArgumentError(
    "IRDiff: no further derivative of a function that has a rule, or that captures numbers, in a broadcast over GPU arrays"))
@inline _to_element(::Val, x) = x
@inline _to_element(::Val{T}, x::Number) where {T<:Union{AbstractFloat,Complex}} = convert(
    T, x)

# Each derivative calls the next one, by the same methods and with larger types. Inference would give up there, and a GPU cannot
# run a call whose type is not known. The calls end with the dual numbers.
for f in (_call_with_rules, _dual_call, _value_and_part), m in methods(f)
    m.recursion_relation = Returns(true)
end
for m in methods(_RuleFunction{Tuple{},Nothing,Nothing,Nothing}(nothing, nothing, nothing))
    m.recursion_relation = Returns(true)
end

@inline _join_part(y, ::Nothing) = y
@inline _join_part(y::Real, dy::Real) = _ScalarDual(y, dy)
@inline _join_part(y::Complex, dy::Number) = Complex(
    _ScalarDual(real(y), real(dy)), _ScalarDual(imag(y), imag(dy)))
@inline _join_part(y::Tuple, dy::Tuple) = map(_join_part, y, dy)
@inline _join_parts(::Val, y, ::Tuple{Nothing,Vararg{Nothing}}) = y
@inline _join_parts(::Val{B}, y::Real, dys::NTuple{B,Real}) where {B} = _BatchDual(y, dys)
@inline _join_parts(::Val{B}, y::Complex, dys::NTuple{B,Number}) where {B} = Complex(
    _BatchDual(real(y), map(real, dys)), _BatchDual(imag(y), map(imag, dys)))
@inline _join_parts(w::Val{B}, y::Tuple, dys::NTuple{B,Tuple}) where {B} = ntuple(
    k -> _join_parts(w, y[k], map(d -> d[k], dys)), Val(length(y)))

#=============================================================================
 Functions that capture numbers

 `(t -> a * t).(x)` has a derivative with respect to `a`, or may have one. A loop follows it on a CPU. On a GPU, the numbers
 that the function captures become arguments of the broadcast.
=============================================================================#

"""
    _Uncaptured{F,Tree}(rest)

Function that takes the arguments of a function of type `F`, then the numbers that it captures. `rest` holds what else it captures.
`Tree` follows the fields of `F`: `k` for the number `k`, `-k` for the entry `k` of `rest`, and a tuple for a field that is a
struct.
"""
struct _Uncaptured{F,Tree,R<:Tuple}
    rest::R
end
_n_numbers(k::Int)::Int = k > 0
_n_numbers(tree::Tuple)::Int = sum(_n_numbers, tree; init = 0)
@inline @generated function (u::_Uncaptured{F,Tree})(xs::Vararg{Any,N}) where {F,Tree,N}
    n = N - _n_numbers(Tree)
    build(T, k::Int) = k > 0 ? :(getfield(xs, $(n + k))) : :(getfield(rest, $(-k)))
    function build(T, tree::Tuple)
        Expr(
            :new, T, (build(fieldtype(T, i), tree[i]) for i in eachindex(tree))...)
    end
    return Expr(:block, Expr(:meta, :inline), :(rest = getfield(u, :rest)),
        Expr(:call, build(F, Tree), (:(getfield(xs, $i)) for i in 1:n)...))
end
#=============================================================================
 Reverse rules in a forward derivative

 In reverse mode `f` must follow its reverse rules: its derivative in one direction is read from their pullback.
=============================================================================#

"""
    transposed_chainrule(rcfg, f, df, xs::Tuple, dxs::Tuple) -> (y, dy)
    transposed_enzyme(cfg, R, f, df, xs::Tuple, dxs::Tuple) -> (y, dy)

Same as `chainrule_forward` and `enzyme_forward`, with the rule of the reverse mode (an `rrule`, or the methods
`augmented_primal` and `reverse` of `EnzymeRules`), for a function of numbers.
"""
@inline function transposed_chainrule(
        rcfg::IRDiffRuleConfig, f::F, df, xs::Tuple, dxs::Tuple) where {F}
    res = ChainRulesCore.rrule(rcfg, f, xs...)
    res === nothing && _throw_unsupported_forward("`$f` (its `rrule` returned `nothing`)")
    y, pullback = res
    return (y, _transposed(ybar -> Base.tail(pullback(ybar)), y, dxs))
end
@inline function transposed_enzyme(
        cfg::IRDiffRevConfig, ::Type{R}, f::F, df, xs::Tuple, dxs::Tuple) where {R,F}
    anns = map(_transposed_annotation, xs, dxs)
    A = EnzymeCore.Active{R}
    y, _, tape = enzyme_augmented_primal(cfg, A, EnzymeCore.Const(f), anns...)
    pullback = ybar -> enzyme_reverse(cfg, A, EnzymeCore.Const(f), ybar, tape, anns...)
    return (y, _transposed(pullback, y, dxs))
end
@inline _transposed_annotation(x, ::Nothing) = EnzymeCore.Const(x)
@inline _transposed_annotation(x, dx) = EnzymeCore.Active(x)

# One call of the pullback for each real number of `y`
@inline _transposed(pullback, y, dxs::Tuple) = nothing
@inline _transposed(pullback::P, y::AbstractFloat, dxs::Tuple) where {P} = convert(
    typeof(y), _pairing(pullback(one(y)), dxs))
@inline function _transposed(
        pullback::P, y::Complex{T}, dxs::Tuple) where {P,T<:AbstractFloat}
    return Complex{T}(_pairing(pullback(Complex(one(T), zero(T))), dxs),
        _pairing(pullback(Complex(zero(T), one(T))), dxs))
end
@inline function _transposed(pullback::P, y::Tuple, dxs::Tuple) where {P}
    return ntuple(Val(length(y))) do i
        _transposed(
            ybar -> pullback(ntuple(
                j -> j == i ? ybar : zero_rgrad(typeof(y[j])), Val(length(y)))),
            y[i],
            dxs)
    end
end
@inline _pairing(::Tuple{}, ::Tuple{}) = false
@inline _pairing(xbars::Tuple, dxs::Tuple) = _add_pairing(
    _pair(xbars[1], dxs[1]), _pairing(Base.tail(xbars), Base.tail(dxs)))
@inline _add_pairing(a, b) = a + b
@inline _pair(xbar, ::Nothing) = false
@inline _pair(::Union{Nothing,AbstractZero}, dx) = false
@inline _pair(::Union{Nothing,AbstractZero}, ::Nothing) = false
@inline _pair(xbar::ChainRulesCore.AbstractThunk, dx) = _pair(unthunk(xbar), dx)
@inline _pair(::ChainRulesCore.AbstractThunk, ::Nothing) = false
@inline _pair(xbar::Number, dx::Number) = real(conj(xbar) * dx)
@inline _pair(xbar::Tuple, dx::Tuple) = _pairing(xbar, dx)
@inline _pair(xbar::Tangent, dx::Tuple) = _pairing(ChainRulesCore.backing(xbar), dx)
