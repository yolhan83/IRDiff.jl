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
    any(T -> T <: Base.Broadcast.Broadcasted, fieldtypes(fieldtype(BC, :args))) ||
        return :(bc)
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
    y = Base.Broadcast.materialize(bc)
    return (y, bc)
end

# Fast single-arg fused pullback kernel using prim_unary_rev when possible
@inline function _bc_arg_deriv(f::F, ::Val{I}, dy, flat_args::Tuple) where {F,I}
    if length(flat_args) == 1 && _is_known_prim_unary(f)
        return _bc_prim_unary_rev.(f, flat_args[1], dy)
    else
        return _BwdSeeded{F,I}(f).(dy, flat_args...)
    end
end

@inline function _bc_arg_add_inplace!(
        dx::AbstractArray, f::F, ::Val{I}, dy, flat_args::Tuple) where {F,I}
    dx isa PartialMatrix &&
        return _accumulate_broadcast!(dx, _bc_arg_deriv(f, Val(I), dy, flat_args))
    if size(dx) == size(dy)
        if length(flat_args) == 1 && _is_known_prim_unary(f)
            dx .+= _bc_prim_unary_rev.(f, flat_args[1], dy)
        else
            dx .+= _BwdSeeded{F,I}(f).(dy, flat_args...)
        end
        return dx
    else
        dval = _bc_arg_deriv(f, Val(I), dy, flat_args)
        return unbroadcast_add!(dx, dval)
    end
end

# Multi-argument bitmask seeding for aliased broadcast operands (100% type-stable:
# `mask::UInt64` is a runtime value field so zero dynamic dispatch & zero recompilation,
# while all AbstractFloat args uniformly become `_ScalarDual{T}` and Integer/other args stay untouched).
@inline _seed_mask(mask::UInt64, ::Val{J}) where {J} = ()
@inline function _seed_mask(mask::UInt64, ::Val{J}, a, rest...) where {J}
    head = if a isa AbstractFloat
        bit = ((mask >> (J - 1)) & UInt64(1)) != UInt64(0)
        _ScalarDual(a, ifelse(bit, one(a), zero(a)))
    else
        a
    end
    return (head, _seed_mask(mask, Val(J + 1), rest...)...)
end

# Written out for each argument: their types differ
@inline @generated function _nest_mask(::Type{P}, mask::UInt64, args::A) where {P,A<:Tuple}
    return Expr(:tuple,
        (:(_nest(P, args[$j], (mask >> $(j - 1)) & UInt64(1) != UInt64(0)))
        for j in 1:fieldcount(A))...)
end

struct _BwdSeededMask{F}
    f::F
    mask::UInt64
end

@inline function (b::_BwdSeededMask{F})(dy_el, args::Vararg{Any,N}) where {F,N}
    P = _dual_base(args...)
    if dy_el === nothing
        return P === Union{} ? nothing : zero(P)
    end
    if P <: _ScalarDual
        xs = _nest_mask(P, b.mask, args)
        return dy_el * _extract_deriv(b.f(xs...), P)
    end
    res = b.f(_seed_mask(b.mask, Val(1), args...)...)
    d = _extract_deriv(res, typeof(float(dy_el)))
    return convert(typeof(dy_el), dy_el * d)
end

@inline _is_noncomplex_bc_arg(a) = !(a isa Complex || a isa AbstractArray{<:Complex})
@inline _all_real_bc_args(::Tuple{}) = true
@inline _all_real_bc_args(t::Tuple) = _is_noncomplex_bc_arg(t[1]) &&
                                      _all_real_bc_args(Base.tail(t))

@inline @generated function _already_seen_alias(
        ::Val{I}, dargs::D, flat_args::A)::Bool where {I,D<:Tuple,A<:Tuple}
    I <= 1 && return false
    ex = :(getfield(dargs, 1) === getfield(dargs, $I) &&
           getfield(flat_args, 1) === getfield(flat_args, $I))
    for j in 2:(I - 1)
        ex = :($ex || (getfield(dargs, $j) === getfield(dargs, $I) &&
                getfield(flat_args, $j) === getfield(flat_args, $I)))
    end
    return ex
end

@inline @generated function _alias_mask(
        ::Val{I}, darg_ref, arg_ref, dargs::D, flat_args::A)::UInt64 where {
        I,D<:Tuple,A<:Tuple}
    N = fieldcount(A)
    (I::Int) > N && return UInt64(0)
    ex = :((getfield(dargs, $I) === darg_ref && getfield(flat_args, $I) === arg_ref) ?
           $(UInt64(1) << (I - 1)) : UInt64(0))
    for k in (I + 1):N
        bit = :((getfield(dargs, $k) === darg_ref && getfield(flat_args, $k) === arg_ref) ?
                $(UInt64(1) << (k - 1)) : UInt64(0))
        ex = :($ex | $bit)
    end
    return ex
end

@inline function _bc_arg_add_inplace_mask!(
        dx::AbstractArray, f::F, mask::UInt64, dy, flat_args::Tuple) where {F}
    kern = _BwdSeededMask{F}(f, mask)
    dx isa PartialMatrix &&
        return _accumulate_broadcast!(dx, kern.(dy, flat_args...))
    if size(dx) == size(dy)
        dx .+= kern.(dy, flat_args...)
        return dx
    else
        dval = kern.(dy, flat_args...)
        return unbroadcast_add!(dx, dval)
    end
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
        if N <= 64 && eltype(darg) <: AbstractFloat &&
           eltype(dy) <: AbstractFloat && _all_real_bc_args(flat_args)
            if _already_seen_alias(Val(I), dargs, flat_args)
                darg
            else
                mask = _alias_mask(Val(I), darg, flat_args[I], dargs, flat_args)
                if count_ones(mask) > 1
                    _bc_arg_add_inplace_mask!(darg, f, mask, dy, flat_args)
                else
                    _bc_arg_add_inplace!(darg, f, Val(I), dy, flat_args)
                end
            end
        else
            _bc_arg_add_inplace!(darg, f, Val(I), dy, flat_args)
        end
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
