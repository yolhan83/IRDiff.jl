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
    _Derived{T}(f, closure)

`f`, with its forward derivative for elements of types `T`, a `Tuple` type. `closure` has one direction for each real number of the
arguments: one for a float, two for a complex number.
"""
struct _Derived{T<:Tuple,F,C}
    f::F
    closure::C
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
    return _Derived{T}(Adapt.adapt(to, w.f), w.closure)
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

# The value, and the tuple of the partial derivatives: `nothing` for a result without derivative
@inline @generated function _with_partials(
        w::_Derived{T}, xs::Vararg{Any,N}) where {T<:Tuple,N}
    places, n = _partial_places(TypeRef(T))
    n == 0 && return :((w.f(xs...), ()))
    seeds = map(1:N) do i
        E, at = fieldtype(T, i), places[i]
        at == 0 && return :nothing
        lanes = [b == at ? :(one($E)) :
                 b == at + 1 && _n_partials(TypeRef(E)) == 2 ? :($E(im)) : :(zero($E))
                 for b in 1:n]
        return n == 1 ? lanes[1] : :(TangentBatch(($(lanes...),)))
    end
    args = [places[i] == 0 ? :(xs[$i]) : :(convert($(fieldtype(T, i)), xs[$i]))
            for i in 1:N]
    return quote
        $(Expr(:meta, :inline))
        y, d = w.closure(w.f, $(args...), nothing, $(seeds...))
        return (y, _partials(Val($n), d))
    end
end
@inline _partials(::Val{N}, ::Nothing) where {N} = ntuple(Returns(nothing), Val(N))
@inline _partials(::Val{1}, d) = (d,)
@inline _partials(::Val{1}, ::Nothing) = (nothing,)
@inline _partials(::Val{1}, d::TangentBatch{1}) = d.vals
@inline _partials(::Val{N}, d::TangentBatch{N}) where {N} = d.vals

# Products with a partial. It may be infinite where the element does not move. `d` is a tuple for several directions.
@inline _times(∂, d::Number) = _singular_product(∂, d)
@inline _times(::Nothing, d) = nothing
@inline _times(::Nothing, d::Tuple) = nothing
@inline _times(::Nothing, d::Number) = nothing
@inline _times(∂, ::Nothing) = nothing
@inline _times(::Nothing, ::Nothing) = nothing
@inline _times(∂, d::Tuple) = map(e -> _times(∂, e), d)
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
@inline _pull(::Nothing, d) = nothing
@inline _pull(∂, d) = real(_singular_product(conj(∂), d))
@inline _pull(::Nothing, ::Nothing, d) = nothing
@inline _pull(∂re, ∂im, d) = Complex(_pull(∂re, d), _pull(∂im, d))

#=
 The kernels of an expression: `Tree` is that of `_Fused`, its functions are `_Derived`
=#

function _derived_types(@nospecialize(F))
    F <: _WithType ? _derived_types(fieldtype(F, :f)) : F.parameters[1]
end
@inline _with_partials(w::_WithType{T}, _, xs::Vararg{Any,N}) where {T,N} = _with_partials(
    w.f, T, xs...)

# Calls of the functions from the leaves to the root. `value(t)` is then the variable of a node, or the expression of a leaf.
function _emit_values!(
        code::Vector{Expr}, @nospecialize(tree), @nospecialize(Fs), nodes::Vector{Any})
    tree isa Int && return :(getfield(xs, $tree))
    children = Any[_emit_values!(code, t, Fs, nodes) for t in Base.tail(tree)]
    y, p = Symbol(:y, tree[1]), Symbol(:p, tree[1])
    push!(code, :(($y, $p) = _with_partials(getfield(fs, $(tree[1])), $(children...))))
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
    y = _emit_values!(code, Tree, Fs, nodes)
    place = cumsum(Int[m for m in Mask]) .+ length(Mask)
    tangent(t::Int) = Mask[t] ? :(getfield(xs, $(place[t]))) : nothing
    active = Dict{Int,Bool}()
    tangent(t::Tuple) = active[t[1]] ? Symbol(:d, t[1]) : nothing
    for t in nodes
        i, p = t[1], Symbol(:p, t[1])
        T = _derived_types(fieldtype(Fs, i))
        places, _ = _partial_places(TypeRef(T))
        terms = Any[]
        for (k, child) in enumerate(Base.tail(t))
            at = get(places, k, 0)
            d = tangent(child)
            (at == 0 || d === nothing) && continue
            push!(terms,
                _n_partials(TypeRef(fieldtype(T, k))) == 1 ?
                :(_times(getfield($p, $at), $d)) :
                :(_plus(_times(getfield($p, $at), _real_part($d)),
                    _times(getfield($p, $(at + 1)), _imag_part($d)))))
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
    _emit_values!(code, Tree, Fs, nodes)
    needed(t::Int) = Mask[t]
    needed(t::Tuple) = any(needed, Base.tail(t))
    out = Any[:nothing for _ in Mask]
    push!(code, :($(Symbol(:c, Tree[1])) = dy))
    for t in reverse(nodes)
        needed(t) || continue
        i, p = t[1], Symbol(:p, t[1])
        T = _derived_types(fieldtype(Fs, i))
        places, _ = _partial_places(TypeRef(T))
        for (j, child) in enumerate(Base.tail(t))
            at = get(places, j, 0)
            needed(child) || continue
            ex = at == 0 ? :nothing :
                 _n_partials(TypeRef(fieldtype(T, j))) == 1 ?
                 :(_pull(getfield($p, $at), $(Symbol(:c, i)))) :
                 :(_pull(getfield($p, $at), getfield($p, $(at + 1)), $(Symbol(:c, i))))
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
@inline _pull(∂, ::Nothing) = nothing
@inline _pull(::Nothing, ::Nothing) = nothing
@inline _pull(∂re, ∂im, ::Nothing) = nothing
@inline _pull(::Nothing, ::Nothing, ::Nothing) = nothing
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
