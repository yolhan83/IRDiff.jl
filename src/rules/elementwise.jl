#=============================================================================
 The derivative of a function applied to each element: `f.(x, y)`, `map(f, x)`, `sum(f, x)`

 Before the code is differentiated, `f` is replaced by a `_Derived`, which holds the derivative that IRDiff writes from the code of `f`
 for the numbers of the user (`compiler/derived_functions.jl`). One call gives the value and the partial derivatives:

     y, (∂x, ∂y) = f′(x, y)

 The rules of both modes only multiply them, on any kind of array:

     forward:   dy  =  ∂x * dx + ∂y * dy
     reverse:   dx += ∂x * d;  dy += ∂y * d
=============================================================================#

"""
    _Derived{T}(f, closures)

`f`, with its forward derivatives for elements of types `T`, a `Tuple` type: a closure for each argument, `nothing` for one without
derivative. It takes one direction for a float, two for a complex number. An argument that does not move is a constant of its closure:
a zero tangent instead would give `Inf * 0` in the derivative of `x * y`.
"""
struct _Derived{T<:Tuple,F,C<:Tuple}
    f::F
    closures::C
end
_Derived{T}(f::F, c::C) where {T,F,C} = _Derived{T,F,C}(f, c)
@inline (w::_Derived)(xs::Vararg{Any,N}) where {N} = w.f(xs...)
Base.mapreduce_empty(w::_Derived, op, T) = Base.mapreduce_empty(w.f, op, T)

# The broadcast of the user, for its values: LinearAlgebra and the packages of arrays have methods for some functions
@inline _plain(x) = x
@inline _plain(bc::Base.Broadcast.Broadcasted{S}) where {S} = Base.Broadcast.Broadcasted{S}(
    _plain_function(bc.f), map(_plain, bc.args), bc.axes)
@inline _plain_function(f) = f
@inline _plain_function(::Type{T}) where {T} = T
@inline _plain_function(w::_Derived) = _plain_function(w.f)
@inline _plain_function(::_Constructor{T}) where {T} = T

function Adapt.adapt_structure(to, w::_Derived{T}) where {T}
    return _Derived{T}(Adapt.adapt(to, w.f), w.closures)
end

function _n_partials(T::TypeRef)::Int
    T.type isa DataType && Base.isconcretetype(T.type) || return 0
    return T.type <: AbstractFloat ? 1 : T.type <: Complex{<:AbstractFloat} ? 2 : 0
end
# For each argument the place of its first partial, or 0, and the number of partials
function _partial_places(As::TypeRef)::Tuple{Vector{Int},Int}
    places, n = Int[], 0
    for T in _field_types(As.type)
        k = _n_partials(T)
        push!(places, k == 0 ? 0 : n + 1)
        n += k
    end
    return places, n
end

# The value, and for each argument in `Needed` its partial derivatives, one or two
@inline @generated function _with_partials(w::_Derived{T}, ::Val{Needed},
        xs::Vararg{Any,N}) where {T<:Tuple,Needed,N}
    code, value = Expr[], nothing
    args = [_n_partials(TypeRef(fieldtype(T, i))) == 0 ? :(xs[$i]) :
            :(convert($(fieldtype(T, i)), xs[$i])) for i in 1:N]
    partials = map(1:N) do i
        E = fieldtype(T, i)
        n = _n_partials(TypeRef(E))
        Needed[i] && n > 0 || return :nothing
        seed = n == 1 ? :(one($E)) : :(TangentBatch((one($E), $E(im))))
        seeds = [k == i ? seed : :nothing for k in 1:N]
        y, d = Symbol(:y, i), Symbol(:d, i)
        push!(code, :(($y, $d) = w.closures[$i](w.f, $(args...), nothing, $(seeds...))))
        value === nothing && (value = y)
        return :(_partials(Val($n), $d))
    end
    value === nothing && (value = :(w.f(xs...)))
    return quote
        $(Expr(:meta, :inline))
        $(code...)
        return ($value, ($(partials...),))
    end
end
@inline _partials(::Val{1}, d) = (d,)
@inline _partials(::Val{2}, d::TangentBatch{2}) = d.vals
@inline _partials(::Val{2}, ::Nothing) = (nothing, nothing)

# Whether a partial may be infinite where the element does not move: a zero tangent must then stay zero. It never is for these
# functions, or their product is that of the scalar rules. The code of any other function may contain a `sqrt`.
const _PLAIN_PRODUCTS = (
    +, -, *, /, \, muladd, fma, abs, abs2, max, min, identity, conj, real, imag)
function _may_be_singular(@nospecialize(F), @nospecialize(T))::Bool
    F isa DataType && isdefined(F, :instance) || return true
    f = F.instance
    f === Base.literal_pow &&
        return !(fieldtype(T, 3) <: Val && fieldtype(T, 3).parameters[1] isa Integer &&
                 fieldtype(T, 3).parameters[1] >= 1)
    return !(f in _PLAIN_PRODUCTS ||
             _is_scalar_unary_func(f) && !(f in _SCALAR_SINGULAR_UNARY_FUNCS))
end

# Products with a partial, with the guard of `_singular_product` or without it. `d` is a tuple for several directions.
@inline _product(::Val{true}, ∂, d) = _singular_product(∂, d)
@inline _product(::Val{false}, ∂, d) = ∂ * d
@inline _times(g::Val, ∂, d::Number) = _product(g, ∂, d)
@inline _times(g::Val, ∂, d::Tuple) = map(e -> _product(g, ∂, e), d)
@inline _times(::Val, ::Nothing, d) = nothing
@inline _times(::Val, ::Nothing, d::Number) = nothing
@inline _times(::Val, ::Nothing, d::Tuple) = nothing
@inline _times(::Val, ∂, ::Nothing) = nothing
@inline _times(::Val, ::Nothing, ::Nothing) = nothing
@inline _plus(a, b) = a + b
@inline _plus(::Nothing, ::Nothing) = nothing
@inline _plus(a, ::Nothing) = a
@inline _plus(::Nothing, b) = b
@inline _plus(a::Tuple, b::Tuple) = map(_plus, a, b)
@inline _real_part(d) = map(real, d)
@inline _real_part(::Nothing) = nothing
@inline _imag_part(d) = map(imag, d)
@inline _imag_part(::Nothing) = nothing
# The cotangent of a real number, then of a complex one, from that of the result
@inline _pull(::Val, ::Nothing, d) = nothing
@inline _pull(g::Val, ∂::Tuple{Any}, d) = _pull_part(g, ∂[1], d)
@inline _pull(g::Val, ∂::Tuple{Any,Any}, d) = _pull_complex(
    _pull_part(g, ∂[1], d), _pull_part(g, ∂[2], d))
@inline _pull_part(g::Val, ∂, d) = real(_product(g, conj(∂), d))
@inline _pull_part(::Val, ::Nothing, d) = nothing
@inline _pull_part(::Val, ∂, ::Nothing) = nothing
@inline _pull_part(::Val, ::Nothing, ::Nothing) = nothing
@inline _pull_complex(re, im) = Complex(re, im)
@inline _pull_complex(::Nothing, ::Nothing) = nothing

#=
 The kernels of an expression: `Tree` is that of `_Fused`, its functions are `_Derived`
=#

function _derived_function(@nospecialize(F))
    return F <: _WithType ? _derived_function(fieldtype(F, :f)) : F
end
_derived_types(@nospecialize(F)) = _derived_function(F).parameters[1]
function _guard(@nospecialize(F))
    D = _derived_function(F)
    return Val(_may_be_singular(D.parameters[2], D.parameters[1]))
end
@inline _with_partials(w::_WithType{T}, needed::Val, _, xs::Vararg{Any,N}) where {T,N} = _with_partials(
    w.f, needed, T, xs...)

# Calls of the functions from the leaves to the root, with the partials of the children that are `needed`. `value(t)` is then the variable of a node, or the expression of a leaf.
function _emit_values!(
        code::Vector{Expr}, @nospecialize(tree), needed, nodes::Vector{Any})
    tree isa Int && return :(getfield(xs, $tree))
    children = Any[_emit_values!(code, t, needed, nodes) for t in Base.tail(tree)]
    y, p = Symbol(:y, tree[1]), Symbol(:p, tree[1])
    push!(code,
        :(($y, $p) = _with_partials(getfield(fs, $(tree[1])),
            Val($(map(needed, Base.tail(tree)))), $(children...))))
    push!(nodes, tree)
    return y
end

"""
    _Tangent{Mask}(f)

Called with the elements, then the tangents of those in `Mask`: gives the value and the tangent of the result.
"""
struct _Tangent{Mask,F}
    f::F
end
_Tangent{Mask}(f::F) where {Mask,F} = _Tangent{Mask,F}(f)
@inline @generated function (k::_Tangent{Mask,<:_Fused{Tree,Fs}})(xs::Vararg{
        Any,M}) where {Mask,Tree,Fs,M}
    code, nodes = Expr[], Any[]
    moves(t::Int) = Mask[t]
    moves(t::Tuple) = any(moves, Base.tail(t))
    y = _emit_values!(code, Tree, moves, nodes)
    place = cumsum(Int[m for m in Mask]) .+ length(Mask)
    active = Dict{Int,Bool}()
    tangent(t::Int) = Mask[t] ? :(getfield(xs, $(place[t]))) : nothing
    tangent(t::Tuple) = active[t[1]] ? Symbol(:d, t[1]) : nothing
    for t in nodes
        i, p = t[1], Symbol(:p, t[1])
        F = fieldtype(Fs, i)
        T, guard = _derived_types(F), _guard(F)
        terms = Any[]
        for (k, child) in enumerate(Base.tail(t))
            n, d = _n_partials(TypeRef(fieldtype(T, k))), tangent(child)
            (n == 0 || d === nothing) && continue
            push!(terms,
                n == 1 ? :(_times($guard, $p[$k][1], $d)) :
                :(_plus(_times($guard, $p[$k][1], _real_part($d)),
                    _times($guard, $p[$k][2], _imag_part($d)))))
        end
        active[i] = !isempty(terms)
        isempty(terms) ||
            push!(code, :($(Symbol(:d, i)) = $(foldl((a, b) -> :(_plus($a, $b)), terms))))
    end
    return quote
        $(Expr(:meta, :inline))
        fs = k.f.fs
        $(code...)
        return _ValueAndTangent($y, _tangent_batch($(tangent(Tree))))
    end
end

"""
    _Cotangents{Mask}(f)

Called with the cotangent of the result, then the elements: gives the tuple of the cotangents of the elements, `nothing` for those out of
`Mask`.
"""
struct _Cotangents{Mask,F}
    f::F
end
_Cotangents{Mask}(f::F) where {Mask,F} = _Cotangents{Mask,F}(f)
@inline @generated function (k::_Cotangents{Mask,<:_Fused{Tree,Fs}})(
        dy, xs::Vararg{Any,M}) where {Mask,Tree,Fs,M}
    code, nodes = Expr[], Any[]
    needed(t::Int) = Mask[t]
    needed(t::Tuple) = any(needed, Base.tail(t))
    _emit_values!(code, Tree, needed, nodes)
    out = Any[:nothing for _ in Mask]
    push!(code, :($(Symbol(:c, Tree[1])) = dy))
    for t in reverse(nodes)
        i, p = t[1], Symbol(:p, t[1])
        for (j, child) in enumerate(Base.tail(t))
            needed(child) || continue
            ex = :(_pull($(_guard(fieldtype(Fs, i))), $p[$j], $(Symbol(:c, i))))
            child isa Int ? (out[child] = ex) :
            push!(code, :($(Symbol(:c, child[1])) = $ex))
        end
    end
    return quote
        $(Expr(:meta, :inline))
        fs = k.f.fs
        $(code...)
        return ($(out...),)
    end
end
# The cotangent of one element: zero for a function without derivative, such as `round(Int, x)`
struct _Cotangent{I,K}
    k::K
end
_Cotangent{I}(k::K) where {I,K} = _Cotangent{I,K}(k)
@inline (c::_Cotangent{I})(dy, xs::Vararg{Any,M}) where {I,M} = _or_zero(
    getfield(c.k(dy, xs...), I), xs[I])
@inline _or_zero(d, x) = d
@inline _or_zero(::Nothing, x) = zero(x)

# In place of the closure of a function whose code IRDiff cannot differentiate
struct _FailedDerivative
    message::String
end
(e::_FailedDerivative)(xs::Vararg{Any,N}) where {N} = throw(ArgumentError(e.message))

# Whether each function of a flattened broadcast has its derivative. A call that is only known at run time has none yet.
@generated function _all_derived(::_Fused{Tree,Fs}) where {Tree,Fs}
    return all(F -> F <: Union{_Derived,_WithType{<:Any,<:_Derived}}, fieldtypes(Fs))
end
@inline function _flatten_derived(bc::Base.Broadcast.Broadcasted)
    flat = _flatten(bc)
    return _all_derived(flat.f) ? flat : _derive_now(flat)
end
