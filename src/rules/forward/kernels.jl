#=============================================================================
 Elementwise kernels shared by broadcast and reductions
=============================================================================#

@inline _dual_val(r) = r
@inline _dual_deriv(r) = _zero_element(r)

"""
    _PlanKernel{Mask}

Same calling convention as `_Tangent`, for elements that are not all numbers: runs the forward plan of the function on
each element.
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
@inline _join_dual(y, ::Nothing) = y
@inline _join_dual(y, dy) = _ValueAndTangent(y, dy)
# Element that is not a number (a tuple for instance)
struct _ValueAndTangent{Y,D}
    val::Y
    deriv::D
end
@inline _dual_val(r::_ValueAndTangent) = r.val
@inline _dual_deriv(r::_ValueAndTangent) = to_component(r.val, r.deriv)
@inline _tangent_batch(d) = d
@inline _tangent_batch(d::Tuple) = TangentBatch(d)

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

"""
    elementwise_kernel(f, df, args::Tuple, dargs::Tuple)

Kernel computing `f` and its derivative on the elements of `args`/`dargs`: products with the partial derivatives of `f` when all the
elements are numbers, the forward plan of `f` otherwise.
"""
@inline function elementwise_kernel(f::F, df::DF, args::Tuple, dargs::Tuple) where {F,DF}
    k = _as_fused(f, Val(length(args)))
    mask = _tangent_mask(dargs)
    return df === nothing && _all_derived(k) && _all_numbers(k, args) ?
           _tangent_kernel(mask, k) : _plan_kernel(f, df, mask, args, dargs)
end
@inline _tangent_kernel(::Val{Mask}, f::F) where {Mask,F} = _Tangent{Mask}(f)
@inline _as_fused(f::_Fused, ::Val) = f
@inline _as_fused(f::F, ::Val{N}) where {F,N} = _Fused{(1, ntuple(identity, Val(N))...)}((f,))
@inline _all_numbers(k, args::Tuple) = _are_numbers(map(_bc_eltype, args)...) &&
                                       Base.promote_op(k, map(_bc_eltype, args)...) <:
                                       Number
@inline _are_numbers() = true
@inline _are_numbers(::Type{T}, Ts...) where {T} = (T <: Number || _is_fwd_inactive(T)) &&
                                                   _are_numbers(Ts...)
_is_host_array(::Type) = false
_is_host_array(::Type{<:Array}) = true
_is_host_array(::Type{<:SubArray{<:Any,<:Any,P}}) where {P} = _is_host_array(P)
@inline _bc_eltype(a) = Base.Broadcast._broadcast_getindex_eltype(a)

Base.@constprop :aggressive @noinline function _plan_kernel(
        f::F, df::DF, ::Val{Mask}, args::Tuple, dargs::Tuple) where {F,DF,Mask}
    tt = Tuple{Core.Typeof(f),map(_bc_eltype, args)...}
    plan = _forward_plan(
        tt, (df !== nothing, Mask...), IRDiffConfig(forward = true))
    c = plan.closure
    return _PlanKernel{Mask,F,DF,typeof(c)}(f, df, c)
end
