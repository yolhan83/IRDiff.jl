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
@inline _transposed(pullback::P, y::AbstractFloat, dxs::Tuple{Vararg{Union{Nothing,TangentBatch}}}) where {P} = _transposed_lanes(
    pullback, y, dxs)
@inline _transposed(pullback::P, y::Complex{T}, dxs::Tuple{Vararg{Union{Nothing,TangentBatch}}}) where {P,T<:AbstractFloat} = _transposed_lanes(
    pullback, y, dxs)
@inline _transposed(pullback::P, y::Tuple, dxs::Tuple{Vararg{Union{Nothing,TangentBatch}}}) where {P} = _transposed_lanes(
    pullback, y, dxs)
# One direction at a time
@inline function _transposed_lanes(pullback::P, y, dxs::Tuple) where {P}
    w = _batch_width(dxs...)
    w === nothing && return nothing
    return TangentBatch(ntuple(
        b -> _transposed(pullback, y, map(d -> _lane(d, b), dxs)), w))
end
@inline _batch_width() = nothing
@inline _batch_width(::Nothing, rest...) = _batch_width(rest...)
@inline _batch_width(::TangentBatch{B}, rest...) where {B} = Val(B)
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
