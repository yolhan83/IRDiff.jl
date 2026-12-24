#=============================================================================
 Fused Broadcast AD (Out-of-place & In-place)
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
# So would one given to a function, as in `floor.(Int, x)`: `T` takes the place of the first argument
struct _WithType{T,F}
    f::F
end
_WithType{T}(f::F) where {T,F} = _WithType{T,F}(f)
@inline (w::_WithType{T})(_, args::Vararg{Any,N}) where {T,N} = w.f(T, args...)
@inline @generated function (k::_Fused{Tree})(args::Vararg{Any,N}) where {Tree,N}
    ex(t::Int) = :(getfield(args, $t))
    ex(t::Tuple) = Expr(:call, :(getfield(fs, $(t[1]))), map(ex, Base.tail(t))...)
    return Expr(:block, Expr(:meta, :inline), :(fs = getfield(k, :fs)), ex(Tree))
end
@inline @generated function _flatten(bc::BC) where {S,BC<:Base.Broadcast.Broadcasted{S}}
    fs, args = Any[], Any[]
    function walk(@nospecialize(B), ex)
        F = fieldtype(B, :f)
        As = fieldtype(B, :args)
        A = fieldcount(As) == 0 ? Nothing : fieldtype(As, 1)
        takes_type = !Base.isType(F) && A <: Base.RefValue && Base.isType(eltype(A))
        push!(fs,
            Base.isType(F) ? :(_Constructor{$(F.parameters[1])}()) :
            takes_type ? :(_WithType{$(eltype(A).parameters[1])}($ex.f)) : :($ex.f))
        i = length(fs)
        return (i,
            map(1:fieldcount(As)) do j
                T, a = fieldtype(As, j), :($ex.args[$j])
                T <: Base.Broadcast.Broadcasted && return walk(T, a)
                push!(args, takes_type && j == 1 ? :(Ref(nothing)) : a)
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
    y = Base.Broadcast.materialize(_plain(bc))
    return (y, bc)
end

# The cotangent of the argument `I`
@inline @generated function _bc_arg_deriv(
        f::F, ::Val{I}, dy, flat_args::A) where {F,I,A<:Tuple}
    mask = ntuple(==(I), fieldcount(A))
    return :(_Cotangent{I}(_Cotangents{$mask}(f)).(dy, flat_args...))
end
@inline function _bc_arg_add_inplace!(
        dx::AbstractArray, f::F, i::Val, dy, flat_args::Tuple) where {F}
    dval = _bc_arg_deriv(f, i, dy, flat_args)
    return dx isa PartialMatrix ? _accumulate_broadcast!(dx, dval) :
           unbroadcast_add!(dx, dval)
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
        _bc_arg_add_inplace!(darg, f, Val(I), dy, flat_args)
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
