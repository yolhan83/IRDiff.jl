#=============================================================================
 Elementwise kernels shared by broadcast and reductions
=============================================================================#

@inline _mkdual(x::AbstractFloat, dx) = _ScalarDual(x, dx)
@inline _mkdual(x::Complex{<:AbstractFloat}, dx) = Complex(
    _ScalarDual(real(x), real(dx)), _ScalarDual(imag(x), imag(dx)))

@inline _dual_val(r::_ScalarDual) = r.val
@inline _dual_val(r::Complex{<:_ScalarDual}) = Complex(real(r).val, imag(r).val)
@inline _dual_val(r) = r
@inline _dual_deriv(r::_ScalarDual) = r.deriv
@inline _dual_deriv(r::Complex{<:_ScalarDual}) = Complex(real(r).deriv, imag(r).deriv)
@inline _dual_deriv(r) = _zero_element(r)

"""
    _DualKernel{F, Mask}

`f` evaluated on dual numbers. Called with the primal arguments followed by the tangents of the
arguments whose `Mask` entry is `true`, so that it can be broadcast over plain arrays (CPU and GPU).
"""
struct _DualKernel{F,Mask}
    f::F
end

@inline function _apply_kernel(k::_DualKernel, xs::Tuple, ds::Tuple)
    _is_nested(xs..., ds...) && return k.f(_nest_duals(_dual_base(xs..., ds...), xs, ds)...)
    return k.f(_pair_duals(xs, ds)...)
end
@inline _nest_duals(::Type, ::Tuple{}, ::Tuple{}) = ()
@inline _nest_duals(::Type{P}, xs::Tuple, ds::Tuple) where {P} = (
    _nest_dual(P, xs[1], ds[1]), _nest_duals(P, Base.tail(xs), Base.tail(ds))...)
@inline _nest_dual(::Type{P}, x, ::Nothing) where {P} = _nest(P, x, false)
@inline _nest_dual(::Type{P}, x::Union{AbstractFloat,_ScalarDual}, dx::Real) where {P} = _ScalarDual(
    convert(P, x), convert(P, dx))
# Written out for each argument: a recursion loses the types among the arguments, as in `floor.(Int, x)`
@inline @generated function _pair_duals(xs::X, ds::Tuple) where {X<:Tuple}
    return Expr(:tuple,
        (:(_pair_dual(getfield(xs, $i), getfield(ds, $i))) for i in 1:fieldcount(X))...)
end
@inline _pair_dual(x, ::Nothing) = x
@inline _pair_dual(x, dx) = _mkdual(x, dx)
@inline _pair_dual(x::AbstractArray, dx::AbstractArray) = _DualArray(x, dx)

"""
    _DualArray(x, dx)

Array of dual numbers, for elementwise functions that index into a whole array (`getindex.(Ref(x), i)`).
"""
struct _DualArray{T,N,A<:AbstractArray,D<:AbstractArray} <: AbstractArray{T,N}
    x::A
    dx::D
end
@inline function _DualArray(
        x::A, dx::D) where {V,N,A<:AbstractArray{V,N},D<:AbstractArray{V,N}}
    return _DualArray{_dual_eltype(V),N,A,D}(x, dx)
end
_dual_eltype(::Type{T}) where {T<:AbstractFloat} = _ScalarDual{T}
_dual_eltype(::Type{Complex{T}}) where {T<:AbstractFloat} = Complex{_ScalarDual{T}}
Base.size(a::_DualArray) = size(a.x)
Base.IndexStyle(::Type{<:_DualArray{T,N,A}}) where {T,N,A} = IndexStyle(A)
Base.@propagate_inbounds Base.getindex(a::_DualArray, i::Int) = _mkdual(a.x[i], a.dx[i])
Base.@propagate_inbounds Base.getindex(a::_DualArray{T,N}, i::Vararg{Int,N}) where {T,N} = _mkdual(
    a.x[i...], a.dx[i...])
Base.@propagate_inbounds Base.getindex(a::_DualArray{T,1}, i::Int) where {T} = _mkdual(
    a.x[i], a.dx[i])

"""
    _PlanKernel{Mask}

Same calling convention as `_DualKernel`, for functions that do not accept dual numbers: runs their own
forward plan on each element.
"""
struct _PlanKernel{Mask,F,DF,C}
    f::F
    df::DF
    closure::C
end

@inline function _apply_kernel(k::_PlanKernel, xs::Tuple, ds::Tuple)
    y, dy = k.closure(k.f, xs..., k.df, ds...)
    return _join_dual(y, dy)
end
@inline _join_dual(y::Union{AbstractFloat,Complex{<:AbstractFloat}}, dy::Number) = _mkdual(
    y, dy)
@inline _join_dual(y, ::Nothing) = y
@inline _join_dual(y, dy) = _ValueAndTangent(y, dy)
# Element that is not a number (a tuple for instance)
struct _ValueAndTangent{Y,D}
    val::Y
    deriv::D
end
@inline _dual_val(r::_ValueAndTangent) = r.val
@inline _dual_deriv(r::_ValueAndTangent) = to_component(r.val, r.deriv)

@inline (k::_DualKernel{F,Mask})(vals::Vararg{Any,M}) where {F,Mask,M} = _apply_kernel(
    k, _kernel_primals(Val(Mask), vals), _kernel_tangents(Val(Mask), vals))
@inline (k::_PlanKernel{Mask})(vals::Vararg{Any,M}) where {Mask,M} = _apply_kernel(
    k, _kernel_primals(Val(Mask), vals), _kernel_tangents(Val(Mask), vals))

@inline @generated function _kernel_primals(::Val{Mask}, vals::Tuple) where {Mask}
    return Expr(:tuple, (:(getfield(vals, $i)) for i in 1:length(Mask))...)
end
@inline @generated function _kernel_tangents(::Val{Mask}, vals::Tuple) where {Mask}
    j = length(Mask)
    return Expr(:tuple, (m ? :(getfield(vals, $(j += 1))) : :nothing for m in Mask)...)
end

struct _KernelValue{K}
    k::K
end
@inline (v::_KernelValue)(vals::Vararg{Any,M}) where {M} = _dual_val(v.k(vals...))
struct _KernelDeriv{K}
    k::K
end
@inline (v::_KernelDeriv)(vals::Vararg{Any,M}) where {M} = _dual_deriv(v.k(vals...))

@inline _drop_nothing(::Tuple{}) = ()
@inline _drop_nothing(t::Tuple{Nothing,Vararg}) = _drop_nothing(Base.tail(t))
@inline _drop_nothing(t::Tuple) = (t[1], _drop_nothing(Base.tail(t))...)

@generated function _tangent_mask(::D) where {D<:Tuple}
    return Val(Tuple(fieldtype(D, i) !== Nothing for i in 1:fieldcount(D)))
end

# A function whose rules the reductions of the forward mode must follow
struct _WithRules{F}
    f::F
end
@inline (w::_WithRules)(xs::Vararg{Any,N}) where {N} = w.f(xs...)

"""
    elementwise_kernel(f, df, args::Tuple, dargs::Tuple)

Kernel computing `f` and its derivative on the elements of `args`/`dargs`. Uses dual numbers when inference
proves that `f` accepts them, the forward plan of `f` otherwise.
"""
@inline function elementwise_kernel(f::F, df::DF, args::Tuple, dargs::Tuple) where {F,DF}
    mask = _tangent_mask(dargs)
    k = _dual_kernel(f, mask)
    # Whole CPU arrays are better served by the rules of the forward plan (BLAS, reductions, ...)
    _has_host_array(dargs...) && return _select_kernel(Union{}, k, f, df, mask, args, dargs)
    T = Base.promote_op(
        k, map(_bc_eltype, args)..., map(_bc_eltype, _drop_nothing(dargs))...)
    return _select_kernel(T, k, f, df, mask, args, dargs)
end
@inline elementwise_kernel(f::_WithRules, df, args::Tuple, dargs::Tuple) = _plan_kernel(
    f.f, nothing, _tangent_mask(dargs), args, dargs)
@inline _has_host_array() = false
@inline _has_host_array(d, rest...) = _is_host_array(_bc_eltype(d)) ||
                                      _has_host_array(rest...)
@inline _has_host_array(::Nothing, rest...) = _has_host_array(rest...)
_is_host_array(::Type) = false
_is_host_array(::Type{<:Array}) = true
_is_host_array(::Type{<:SubArray{<:Any,<:Any,P}}) where {P} = _is_host_array(P)
@inline _bc_eltype(a) = Base.Broadcast._broadcast_getindex_eltype(a)
@inline _dual_kernel(f::F, ::Val{Mask}) where {F,Mask} = _DualKernel{F,Mask}(f)
@inline _dual_kernel(::Type{T}, ::Val{Mask}) where {T,Mask} = _DualKernel{Type{T},Mask}(T)

const _DualResult = Union{
    _ScalarDual,Complex{<:_ScalarDual},AbstractFloat,Complex{<:AbstractFloat}}
@inline _select_kernel(::Type{T}, k, f, ::Nothing, mask, args, dargs) where {T<:_DualResult} = k
@inline _select_kernel(::Type{Union{}}, k, f, ::Nothing, mask, args, dargs) = _plan_kernel(
    f, nothing, mask, args, dargs)
@inline _select_kernel(::Type{T}, k, f, df, mask, args, dargs) where {T} = _plan_kernel(
    f, df, mask, args, dargs)

Base.@constprop :aggressive @noinline function _plan_kernel(
        f::F, df::DF, ::Val{Mask}, args::Tuple, dargs::Tuple) where {F,DF,Mask}
    tt = Tuple{Core.Typeof(f),map(_bc_eltype, args)...}
    plan = _forward_plan(
        tt, (df !== nothing, Mask...), IRDiffConfig(forward = true))
    c = plan.closure
    return _PlanKernel{Mask,F,DF,typeof(c)}(f, df, c)
end
