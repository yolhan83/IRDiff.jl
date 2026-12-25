# Forward mode in several directions at once: batched tangents (`TangentBatch{B,T}`) and their rules
#
# Evaluates `B` directional derivatives simultaneously in a single primal pass.
# All mutating operations mutate the primal ONCE and update all `B` tangent lanes.
# Broadcasts and reductions compute the partial derivatives of each element once, for all the lanes (`rules/elementwise.jl`).
# GPU operations never perform scalar indexing (`allowscalar(false)` safe).

#=============================================================================
 Lane helpers
=============================================================================#

@inline _lane(b::TangentBatch, i::Int) = @inbounds b.vals[i]
@inline _lane(::Nothing, ::Int) = nothing
@inline _lane(d::StructTangent{T}, i::Int) where {T} = StructTangent{T}(
    _extract_lane(d.fields, i))
@inline _lane(d::Tuple, i::Int) = _extract_lane(d, i)
@inline _lane(d::NamedTuple{N}, i::Int) where {N} = NamedTuple{N}(
    _extract_lane(values(d), i))
@inline _lane(x, ::Int) = x

@inline @generated function _extract_lane(dxs::D, i::Int) where {D<:Tuple}
    return Expr(:tuple, (:(_lane(getfield(dxs, $k), i)) for k in 1:fieldcount(D))...)
end

@inline _pack_batch(y, ::Nothing, rest::Tuple) = nothing
@inline _pack_batch(y, d1, rest::Tuple) = TangentBatch(
    (to_component(y, d1), map(d -> to_component(y, d), rest)...))

#=============================================================================
 Batched tangent lifecycle & builtin helpers
=============================================================================#

# The lanes may share a zero made of bits, but not the memory that the array of a kernel refers to
@inline function zero_tangent_batch(::Val{B}, x::T) where {B,T}
    _is_fwd_inactive(T) && return nothing
    if isbitstype(T) && !(T <: KernelArray)
        z = zero_tangent(x)
        return TangentBatch(ntuple(_ -> z, Val(B)))
    end
    return TangentBatch(ntuple(_ -> zero_tangent(x), Val(B)))
end

@inline function zero_component_batch(::Val{B}, x::T) where {B,T}
    if isbitstype(T) && !(T <: KernelArray)
        z = zero_component(x)
        return TangentBatch(ntuple(_ -> z, Val(B)))
    end
    return TangentBatch(ntuple(_ -> zero_component(x), Val(B)))
end

@inline to_tangent_batch(::Val{B}, y, ::Nothing) where {B} = zero_tangent_batch(Val(B), y)
@inline to_tangent_batch(::Val{B}, y::T, d::TangentBatch{B,T}) where {B,T} = _is_fwd_inactive(T) ?
                                                                             nothing : d
@inline function to_tangent_batch(::Val{B}, y::T, d::TangentBatch{B}) where {B,T}
    _is_fwd_inactive(T) && return nothing
    return TangentBatch(map(di -> to_tangent(y, di), d.vals))
end
@inline function to_tangent_batch(::Val{B}, y::T, d::StructTangent{T}) where {B,T}
    _is_fwd_inactive(T) && return nothing
    return TangentBatch(ntuple(
        b -> _new_from_components(y, _extract_lane(d.fields, b)), Val(B)))
end
@inline function to_tangent_batch(::Val{B}, y::Tuple, d::Tuple) where {B}
    _is_fwd_inactive(typeof(y)) && return nothing
    return TangentBatch(ntuple(
        b -> _materialize_tuple(y, _extract_lane(d, b)), Val(B)))
end
@inline function to_tangent_batch(::Val{B}, y::NamedTuple{N}, d::NamedTuple{N}) where {B,N}
    _is_fwd_inactive(typeof(y)) && return nothing
    return TangentBatch(ntuple(
        b -> NamedTuple{N}(map(to_component, values(y), _extract_lane(values(d), b))),
        Val(B)))
end
@inline function to_tangent_batch(::Val{B}, y::T, d) where {B,T}
    _is_fwd_inactive(T) && return nothing
    return TangentBatch(ntuple(b -> to_tangent(y, _lane(d, b)), Val(B)))
end

@inline to_tangent_or_nothing_batch(::Val{B}, x, ::Nothing) where {B} = nothing
@inline to_tangent_or_nothing_batch(::Val{B}, x, dx) where {B} = to_tangent_batch(
    Val(B), x, dx)

@inline to_component_batch(::Val{B}, x::T, d::TangentBatch{B,T}) where {B,T} = d
@inline to_component_batch(::Val{B}, x::T, ::Nothing) where {B,T} = zero_component_batch(
    Val(B), x)
@inline to_component_batch(::Val{B}, x, d) where {B} = TangentBatch(ntuple(
    b -> to_component(x, _lane(d, b)), Val(B)))

@inline reset_tangent_batch(::Val{B}, ::Nothing) where {B} = nothing
@inline reset_tangent_batch(::Val{B}, d::TangentBatch{B}) where {B} = TangentBatch(
    map(reset_tangent, d.vals))

@inline function new_tangent_batch(::Val{B}, y::Dict{K,V}, d::D) where {B,K,V,D<:Tuple}
    return TangentBatch(ntuple(Val(B)) do b
        db = _extract_lane(d, b)
        keys = is_inactive_type(K) ? copy(y.keys) : to_component(y.keys, db[2])
        _dict_with(y, copy(y.slots), keys, to_component(y.vals, db[3]))
    end)
end

@inline @generated function new_tangent_batch(::Val{B}, y::T, d::D) where {B,T,D<:Tuple}
    n = fieldcount(D)
    missing_field = any(
        i -> fieldtype(D, i) === Nothing && !_is_fwd_inactive(fieldtype(T, i)), 1:n)
    # The constant arguments of a broadcast are in a tuple: an array of zeros for one of them would give `Inf * 0`
    missing_field |= T <: Base.Broadcast.Broadcasted
    if !ismutabletype(T) && n == fieldcount(T) && missing_field
        return :(StructTangent{$T}(d))
    end
    lane_exprs = [begin
                      dy = Expr(:new, T,
                          (:(to_component(getfield(y, $i), _lane(getfield(d, $i), $b)))
                          for i in 1:n)...)
                      T <: AbstractGPUArray ? :(_check_gpu_storage(y, $dy)) : dy
                  end
                  for b in 1:B]
    return :(TangentBatch($(Expr(:tuple, lane_exprs...))))
end

@inline tangent_getfield_batch(::Val{B}, y, ::Nothing, f, rest...) where {B} = nothing
@inline @generated function _batch_getfield_val(
        dx::TangentBatch{B,T}, ::Val{F}, rest::Vararg{Any,M}) where {B,T,F,M}
    rargs = [:(rest[$k]) for k in 1:M]
    qf = F isa Symbol ? QuoteNode(F) : F
    lanes = [:(getfield(getfield(dx.vals, $b), $qf, $(rargs...))) for b in 1:B]
    return :(TangentBatch($(Expr(:tuple, lanes...))))
end
@inline function tangent_getfield_batch(
        ::Val{B}, y::Y, dx::TangentBatch{B}, f::Val, rest...) where {B,Y}
    _is_fwd_inactive(Y) && return nothing
    return _batch_getfield_val(dx, f, rest...)
end
@inline function tangent_getfield_batch(
        ::Val{B}, y::Y, dx::TangentBatch{B,Core.Box}, ::Val{F}, rest...) where {B,Y,F}
    _is_fwd_inactive(Y) && return nothing
    return TangentBatch(map(d -> getfield(d, F, rest...)::Y, dx.vals))
end
Base.@constprop :aggressive @inline function tangent_getfield_batch(
        ::Val{B}, y::Y, dx::TangentBatch{B}, f, rest...) where {B,Y}
    _is_fwd_inactive(Y) && return nothing
    # A run-time index into a mixed tuple loses the field type. Each materialized
    # direction has the same field type as the primal.
    return TangentBatch(map(d -> getfield(d, f, rest...)::Y, dx.vals))
end
@inline tangent_getfield_batch(
::Val{B}, y, dx::StructTangent{T}, f::Int, rest...) where {B,T} = getfield(
    dx.fields, f)
@inline tangent_getfield_batch(
::Val{B}, y, dx::StructTangent{T}, f::Symbol, rest...) where {B,T} = getfield(
    dx.fields, Base.fieldindex(T, f))
@inline tangent_getfield_batch(::Val{B}, y, dx::Tuple, f::Int, rest...) where {B} = getfield(
    dx, f)
@inline tangent_getfield_batch(::Val{B}, y, dx::Union{Tuple,StructTangent}, ::Val{F},
rest...) where {B,F} = tangent_getfield_batch(Val(B), y, dx, F, rest...)

@inline tangent_setfield_batch!(
::Val{B}, ::Nothing, f, v, ::Nothing, rest...) where {B} = nothing
@inline tangent_setfield_batch!(
::Val{B}, ::Nothing, f, v, dv, rest...) where {B} = _check_const_write(dv)
Base.@constprop :aggressive @inline function tangent_setfield_batch!(
        ::Val{B}, ds::TangentBatch{B}, f, v::V, dv, rest...) where {B,V}
    cs = ntuple(Val(B)) do b
        c = to_component(v, _lane(dv, b))
        setfield!(@inbounds(ds.vals[b]), f, c, rest...)
        c
    end
    return _is_fwd_inactive(V) ? nothing : TangentBatch(cs)
end

@inline tangent_memoryrefget_batch(::Val{B}, y, ::Nothing, rest...) where {B} = nothing
@inline function tangent_memoryrefget_batch(
        ::Val{B}, y::Y, dref::TangentBatch{B}, rest...) where {B,Y}
    _is_fwd_inactive(Y) && return nothing
    return TangentBatch(map(r -> Core.memoryrefget(r, rest...), dref.vals))
end

@inline tangent_memoryrefset_batch!(
::Val{B}, ::Nothing, v, ::Nothing, rest...) where {B} = nothing
@inline tangent_memoryrefset_batch!(
::Val{B}, ::Nothing, v, dv, rest...) where {B} = _check_const_write(dv)
@inline function tangent_memoryrefset_batch!(
        ::Val{B}, dref::TangentBatch{B}, v::V, dv, rest...) where {B,V}
    cs = ntuple(Val(B)) do b
        c = _to_element(v, _lane(dv, b))
        Core.memoryrefset!(@inbounds(dref.vals[b]), c, rest...)
        c
    end
    return _is_fwd_inactive(V) ? nothing : TangentBatch(cs)
end

@inline tangent_memoryrefnew_batch(::Val{B}, ::Nothing, rest...) where {B} = nothing
@inline tangent_memoryrefnew_batch(
::Val{B}, dref::TangentBatch{B}, rest...) where {B} = TangentBatch(
    map(r -> Core.memoryrefnew(r, rest...), dref.vals))

@inline function tangent_pointerset_batch!(
        ::Val{B}, dptr::TangentBatch{B}, v, dv, rest...) where {B}
    ntuple(Val(B)) do b
        Core.Intrinsics.pointerset(
            @inbounds(dptr.vals[b]), to_component(v, _lane(dv, b)), rest...)
    end
    return dptr
end

@inline function jvp_ifelse_batch(::Val{B}, c, a, b, da, db) where {B}
    return (Core.ifelse(c, a, b),
        Core.ifelse(c, to_tangent_batch(Val(B), a, da), to_tangent_batch(Val(B), b, db)))
end

@inline @generated function _linear_lane_args(
        fargs::A, ds::D, b::Int) where {A<:Tuple,D<:Tuple}
    return Expr(:tuple,
        (fieldtype(D, k) === Nothing ? :(getfield(fargs, $k)) :
         :(_lane(getfield(ds, $k), b)) for k in 1:fieldcount(A))...)
end
Base.@constprop :aggressive @inline function tangent_linear_intrinsic_batch(
        ::Val{B}, f::F, fargs::Tuple, ds::Tuple) where {B,F}
    return TangentBatch(ntuple(b -> f(_linear_lane_args(fargs, ds, b)...), Val(B)))
end
