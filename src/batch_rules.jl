# Forward mode, part 1b: batched tangents (`TangentBatch{B,T}`), `_BatchDual{B,T}`, and `jvp_batch` rules
#
# Evaluates `B` directional derivatives simultaneously in a single primal pass.
# All mutating operations mutate the primal ONCE and update all `B` tangent lanes.
# CPU fused broadcasts and reductions use register-only `_BatchDual{B,T}` so LLVM can SIMD-vectorize
# across the `B` lanes while evaluating transcendental/elementary primal math once per element.
# GPU operations never perform scalar indexing (`allowscalar(false)` safe).

#=============================================================================
 1. Lane helpers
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
 2. Batched tangent lifecycle & builtin helpers
=============================================================================#

@inline function zero_tangent_batch(::Val{B}, x::T) where {B,T}
    _is_fwd_inactive(T) && return nothing
    if isbitstype(T)
        z = zero_tangent(x)
        return TangentBatch(ntuple(_ -> z, Val(B)))
    end
    return TangentBatch(ntuple(_ -> zero_tangent(x), Val(B)))
end

@inline function zero_component_batch(::Val{B}, x::T) where {B,T}
    if isbitstype(T)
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

#=============================================================================
 3. Batched scalar tangent algebra & scalar `jvp_batch` rules
=============================================================================#

@inline _btadd(::Nothing, ::Nothing) = nothing
@inline _btadd(a::TangentBatch, ::Nothing) = a
@inline _btadd(::Nothing, b::TangentBatch) = b
@inline _btadd(a::TangentBatch{B}, b::TangentBatch{B}) where {B} = TangentBatch(
    ntuple(i -> @inbounds(a.vals[i]) + @inbounds(b.vals[i]), Val(B)))

@inline _btsub(::Nothing, ::Nothing) = nothing
@inline _btsub(a::TangentBatch, ::Nothing) = a
@inline _btsub(::Nothing, b::TangentBatch{B}) where {B} = TangentBatch(
    ntuple(i -> -@inbounds(b.vals[i]), Val(B)))
@inline _btsub(a::TangentBatch{B}, b::TangentBatch{B}) where {B} = TangentBatch(
    ntuple(i -> @inbounds(a.vals[i]) - @inbounds(b.vals[i]), Val(B)))

@inline _btscale(J, ::Nothing) = nothing
@inline _btscale(J, dx::TangentBatch{B}) where {B} = TangentBatch(
    ntuple(i -> J * @inbounds(dx.vals[i]), Val(B)))

@inline _btneg(::Nothing) = nothing
@inline _btneg(dx::TangentBatch{B}) where {B} = TangentBatch(
    ntuple(i -> -@inbounds(dx.vals[i]), Val(B)))

@inline _btdiv(::Nothing, y) = nothing
@inline _btdiv(dx::TangentBatch{B}, y) where {B} = TangentBatch(
    ntuple(i -> @inbounds(dx.vals[i]) / y, Val(B)))

@inline _btas_type(y, ::Nothing) = nothing
@inline _btas_type(y::T, dy::TangentBatch{B,T}) where {B,T} = dy
@inline _btas_type(y, dy::TangentBatch{B}) where {B} = TangentBatch(
    ntuple(i -> convert(typeof(y), @inbounds(dy.vals[i])), Val(B)))

@inline _btscale_singular(J, ::Nothing, y) = nothing
@inline _btscale_singular(J, dx::TangentBatch{B}, y) where {B} = TangentBatch(
    ntuple(Val(B)) do i
    d = @inbounds dx.vals[i]
    ifelse(_is_zero_deriv(d), zero(y) * d, J * d)
end)

@inline function _btz(::Val{B}, ::Nothing, y) where {B}
    z = zero(y)
    return TangentBatch(ntuple(_ -> z, Val(B)))
end
@inline _btz(::Val{B}, dx::TangentBatch{B}, y) where {B} = dx

"""
    jvp_batch(::Val{B}, f, xs::Tuple, dxs::Tuple) -> (y, dy)

Batched built-in forward rule for `y = f(xs...)` with `B` tangent lanes.
Each `dxs[i]` is `nothing` or a `TangentBatch{B}` (or lazy struct/tuple tangent).
Mutating functions mutate their primal ONCE and update all `B` tangent lanes in place.
"""
function jvp_batch end

# Second order: the tangent of a stack is emptied like the stack itself. The code of `reset!` cannot be differentiated: an
# entry may be assigned in the stack and not in its tangent.
@inline function jvp(::typeof(reset!), xs::Tuple{Stack}, dxs::Tuple)
    dxs[1] === nothing || reset!(dxs[1])
    return (reset!(xs[1]), dxs[1])
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(reset!), xs::Tuple{Stack}, dxs::Tuple) where {B}
    dxs[1] === nothing || foreach(reset!, dxs[1].vals)
    return (reset!(xs[1]), dxs[1])
end

# Unary elementary functions (primal and derivative computed ONCE)
for f in _SCALAR_UNARY_FUNCS
    if f in _SCALAR_SINGULAR_UNARY_FUNCS
        @eval @inline function jvp_batch(
                ::Val{B}, ::typeof($f), xs::Tuple{Number}, dxs::Tuple) where {B}
            y, J = value_and_deriv($f, xs[1])
            return (y, _btscale_singular(J, dxs[1], y))
        end
    else
        @eval @inline function jvp_batch(
                ::Val{B}, ::typeof($f), xs::Tuple{Number}, dxs::Tuple) where {B}
            y, J = value_and_deriv($f, xs[1])
            return (y, _btscale(J, dxs[1]))
        end
    end
end

# Real-linear scalar functions
for f in (+, -, conj, real, imag, complex, float)
    @eval @inline function jvp_batch(
            ::Val{B}, ::typeof($f), xs::Tuple{Number}, dxs::Tuple) where {B}
        y = $f(xs[1])
        dx = dxs[1]
        dx === nothing && return (y, nothing)
        return (y, TangentBatch(ntuple(i -> $f(@inbounds(dx.vals[i])), Val(B))))
    end
end

@inline function jvp_batch(
        ::Val{B}, ::Type{T}, xs::Tuple{Number}, dxs::Tuple) where {
        B,T<:Union{AbstractFloat,Complex}}
    y = T(xs[1])
    dx = dxs[1]
    dx === nothing && return (y, nothing)
    return (y, TangentBatch(ntuple(i -> T(@inbounds(dx.vals[i])), Val(B))))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(convert), xs::Tuple{Type,Number}, dxs::Tuple) where {B}
    T = xs[1]
    y = convert(T, xs[2])
    (_is_fwd_inactive(T) || dxs[2] === nothing) && return (y, nothing)
    dx = dxs[2]
    return (y, TangentBatch(ntuple(i -> convert(T, @inbounds(dx.vals[i])), Val(B))))
end

@inline function jvp_batch(::Val{B}, ::typeof(abs), xs::Tuple{Real}, dxs::Tuple) where {B}
    x = xs[1]
    return (abs(x), _btscale(sign(x), dxs[1]))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(abs), xs::Tuple{Complex}, dxs::Tuple) where {B}
    x = xs[1]
    y = abs(x)
    dx = dxs[1]
    dx === nothing && return (y, nothing)
    z = iszero(y)
    sy = ifelse(z, one(y), y)
    cx = conj(x)
    dy = TangentBatch(ntuple(
        i -> ifelse(z, zero(y), real(cx * @inbounds(dx.vals[i])) / sy), Val(B)))
    return (y, dy)
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(abs2), xs::Tuple{Number}, dxs::Tuple) where {B}
    x = xs[1]
    y = abs2(x)
    dx = dxs[1]
    dx === nothing && return (y, nothing)
    cx = 2 * conj(x)
    return (y, TangentBatch(ntuple(i -> real(cx * @inbounds(dx.vals[i])), Val(B))))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(sincos), xs::Tuple{Number}, dxs::Tuple) where {B}
    s, c = sincos(xs[1])
    dx = dxs[1]
    dx === nothing && return ((s, c), nothing)
    dy = TangentBatch(ntuple(Val(B)) do i
        d = @inbounds dx.vals[i]
        (c * d, -s * d)
    end)
    return ((s, c), dy)
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(sincospi), xs::Tuple{Number}, dxs::Tuple) where {B}
    s, c = sincospi(xs[1])
    dx = dxs[1]
    dx === nothing && return ((s, c), nothing)
    k = _real_float_const(xs[1], pi)
    dy = TangentBatch(ntuple(Val(B)) do i
        p = k * @inbounds dx.vals[i]
        (c * p, -s * p)
    end)
    return ((s, c), dy)
end

# Binary scalar ops
@inline function jvp_batch(
        ::Val{B}, ::typeof(+), xs::Tuple{Number,Number}, dxs::Tuple) where {B}
    y = xs[1] + xs[2]
    return (y, _btas_type(y, _btadd(dxs[1], dxs[2])))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(-), xs::Tuple{Number,Number}, dxs::Tuple) where {B}
    y = xs[1] - xs[2]
    return (y, _btas_type(y, _btsub(dxs[1], dxs[2])))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(*), xs::Tuple{Number,Number}, dxs::Tuple) where {B}
    return (xs[1] * xs[2], _btadd(_btscale(xs[2], dxs[1]), _btscale(xs[1], dxs[2])))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(/), xs::Tuple{Number,Number}, dxs::Tuple) where {B}
    q = xs[1] / xs[2]
    return (q, _btdiv(_btsub(dxs[1], _btscale(q, dxs[2])), xs[2]))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(\), xs::Tuple{Number,Number}, dxs::Tuple) where {B}
    return jvp_batch(Val(B), /, (xs[2], xs[1]), (dxs[2], dxs[1]))
end

@inline _bpow_dbase(x, p, ::Nothing) = nothing
@inline function _bpow_dbase(x, p, dx::TangentBatch{B}) where {B}
    z = iszero(p)
    c = _pow_dbase_coeff(x, p)
    return TangentBatch(ntuple(Val(B)) do i
        d = @inbounds dx.vals[i]
        ifelse(z, zero(d), d) * c
    end)
end
@inline function _bpow_dbase(x, p::Integer, dx::TangentBatch{B}) where {B}
    if iszero(p)
        return TangentBatch(ntuple(i -> zero(x^p * @inbounds(dx.vals[i])), Val(B)))
    end
    c = p * x^(p - 1)
    return TangentBatch(ntuple(i -> c * @inbounds(dx.vals[i]), Val(B)))
end
@inline _bpow_dexp(x, p, y, ::Nothing) = nothing
@inline function _bpow_dexp(x::Real, p, y, dp::TangentBatch{B}) where {B}
    if x > 0
        c = _pow_log(y, x)
        return TangentBatch(ntuple(i -> c * @inbounds(dp.vals[i]), Val(B)))
    end
    return TangentBatch(ntuple(i -> zero(y * @inbounds(dp.vals[i])), Val(B)))
end
# A negative base has a complex logarithm
@inline _bpow_dexp(x::Real, p, y::Complex, dp::TangentBatch{B}) where {B} = _bpow_dexp(
    complex(x), p, y, dp)
@inline function _bpow_dexp(x, p, y, dp::TangentBatch{B}) where {B}
    if iszero(x)
        return TangentBatch(ntuple(i -> zero(y * @inbounds(dp.vals[i])), Val(B)))
    end
    c = _pow_log(y, x)
    return TangentBatch(ntuple(i -> c * @inbounds(dp.vals[i]), Val(B)))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(^), xs::Tuple{Number,Number}, dxs::Tuple) where {B}
    x, p = xs
    y = x^p
    return (
        y, _btas_type(y, _btadd(_bpow_dbase(x, p, dxs[1]), _bpow_dexp(x, p, y, dxs[2]))))
end

@inline function jvp_batch(
        ::Val{B}, ::typeof(atan), xs::Tuple{Real,Real}, dxs::Tuple) where {B}
    y, x = xs
    z = atan(y, x)
    py, px = _scalar_atan2_partials(y, x)
    return (z, _btas_type(z, _btadd(_btscale(py, dxs[1]), _btscale(px, dxs[2]))))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(hypot), xs::Tuple{Real,Real}, dxs::Tuple) where {B}
    h, px, py = _scalar_hypot_partials(xs[1], xs[2])
    return (h, _btas_type(h, _btadd(_btscale(px, dxs[1]), _btscale(py, dxs[2]))))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(max), xs::Tuple{Real,Real}, dxs::Tuple) where {B}
    a, b = xs
    y = max(a, b)
    da = _btas_type(y, _btz(Val(B), dxs[1], y))
    db = _btas_type(y, _btz(Val(B), dxs[2], y))
    gt = a > b
    lt = a < b
    dy = TangentBatch(ntuple(Val(B)) do i
        dai = @inbounds da.vals[i]
        dbi = @inbounds db.vals[i]
        ifelse(gt, dai, ifelse(lt, dbi, dai / 2 + dbi / 2))
    end)
    return (y, dy)
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(min), xs::Tuple{Real,Real}, dxs::Tuple) where {B}
    a, b = xs
    y = min(a, b)
    da = _btas_type(y, _btz(Val(B), dxs[1], y))
    db = _btas_type(y, _btz(Val(B), dxs[2], y))
    lt = a < b
    gt = a > b
    dy = TangentBatch(ntuple(Val(B)) do i
        dai = @inbounds da.vals[i]
        dbi = @inbounds db.vals[i]
        ifelse(lt, dai, ifelse(gt, dbi, dai / 2 + dbi / 2))
    end)
    return (y, dy)
end
for f in (copysign, flipsign)
    @eval @inline function jvp_batch(
            ::Val{B}, ::typeof($f), xs::Tuple{Real,Real}, dxs::Tuple) where {B}
        y = $f(xs[1], xs[2])
        s = ifelse(signbit(y) == signbit(xs[1]), one(y), -one(y))
        return (y, _btscale(s, dxs[1]))
    end
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(complex), xs::Tuple{Real,Real}, dxs::Tuple) where {B}
    y = complex(xs[1], xs[2])
    da = _btz(Val(B), dxs[1], xs[1])
    db = _btz(Val(B), dxs[2], xs[2])
    dy = TangentBatch(ntuple(
        i -> oftype(y, complex(@inbounds(da.vals[i]), @inbounds(db.vals[i]))), Val(B)))
    return (y, dy)
end
@inline function jvp_batch(::Val{B}, ::typeof(rem),
        xs::Tuple{AbstractFloat,AbstractFloat,RoundingMode}, dxs::Tuple) where {B}
    x, y, r = xs
    z = rem(x, y, r)
    dy = dxs[2] === nothing ? nothing : _btscale(-_scalar_rem_quot(x, y, z), dxs[2])
    return (z, _btas_type(z, _btadd(dxs[1], dy)))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(rem), xs::Tuple{Real,Real}, dxs::Tuple) where {B}
    x, y = xs
    z = rem(x, y)
    dy = dxs[2] === nothing ? nothing : _btscale(-_scalar_rem_quot(x, y, z), dxs[2])
    return (z, _btas_type(z, _btadd(dxs[1], dy)))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(mod), xs::Tuple{Real,Real}, dxs::Tuple) where {B}
    x, y = xs
    z = mod(x, y)
    dy = dxs[2] === nothing ? nothing : _btscale(-_scalar_mod_quot(x, y, z), dxs[2])
    return (z, _btas_type(z, _btadd(dxs[1], dy)))
end
@inline jvp_batch(::Val{B}, ::typeof(mod2pi), xs::Tuple{Real}, dxs::Tuple) where {B} = (
    mod2pi(xs[1]), dxs[1])
@inline jvp_batch(
::Val{B}, ::typeof(rem2pi), xs::Tuple{Real,RoundingMode}, dxs::Tuple) where {B} = (
    rem2pi(xs...), dxs[1])
@inline function jvp_batch(
        ::Val{B}, ::typeof(ldexp), xs::Tuple{AbstractFloat,Integer}, dxs::Tuple) where {B}
    y = ldexp(xs...)
    dx = dxs[1]
    dx === nothing && return (y, nothing)
    return (y, TangentBatch(ntuple(i -> ldexp(@inbounds(dx.vals[i]), xs[2]), Val(B))))
end

# Ternary & n-ary scalar ops
for f in (muladd, fma)
    @eval @inline function jvp_batch(
            ::Val{B}, ::typeof($f), xs::Tuple{Number,Number,Number}, dxs::Tuple) where {B}
        a, b, c = xs
        dab = _btadd(_btscale(b, dxs[1]), _btscale(a, dxs[2]))
        return ($f(a, b, c), _btadd(dab, dxs[3]))
    end
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(clamp), xs::Tuple{Real,Real,Real}, dxs::Tuple) where {B}
    x, lo, hi = xs
    y = clamp(x, lo, hi)
    d1 = _btas_type(y, _btz(Val(B), dxs[1], y))
    d2 = _btas_type(y, _btz(Val(B), dxs[2], y))
    d3 = _btas_type(y, _btz(Val(B), dxs[3], y))
    lt = x < lo
    gt = x > hi
    dy = TangentBatch(ntuple(Val(B)) do i
        ifelse(lt, @inbounds(d2.vals[i]),
            ifelse(gt, @inbounds(d3.vals[i]), @inbounds(d1.vals[i])))
    end)
    return (y, dy)
end
for f in (+, *)
    @eval @inline function jvp_batch(
            ::Val{B}, ::typeof($f), xs::Tuple{Any,Any,Any,Vararg}, dxs::Tuple) where {B}
        y, dy = jvp_batch(Val(B), $f, (xs[1], xs[2]), (dxs[1], dxs[2]))
        return jvp_batch(Val(B), $f, (y, Base.tail(Base.tail(xs))...),
            (dy, Base.tail(Base.tail(dxs))...))
    end
end

# Float-part scalar rules (matching `src/float_parts.jl`)
for f in (nextfloat, prevfloat)
    @eval @inline function jvp_batch(::Val{B}, ::typeof($f),
            xs::Tuple{AbstractFloat,Vararg{Integer}}, dxs::Tuple) where {B}
        return ($f(xs...), _btz(Val(B), dxs[1], xs[1]))
    end
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(significand), xs::Tuple{AbstractFloat}, dxs::Tuple) where {B}
    a, b = _significand_scales(xs[1])
    d = _btz(Val(B), dxs[1], xs[1])
    return (significand(xs[1]),
        TangentBatch(ntuple(i -> @inbounds(d.vals[i]) * a * b, Val(B))))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(frexp), xs::Tuple{AbstractFloat}, dxs::Tuple) where {B}
    a, b = _significand_scales(xs[1])
    y = frexp(xs[1])
    d = _btz(Val(B), dxs[1], xs[1])
    return (y, TangentBatch(ntuple(i -> (@inbounds(d.vals[i]) * a * b / 2, y[2]), Val(B))))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(modf), xs::Tuple{AbstractFloat}, dxs::Tuple) where {B}
    y = modf(xs[1])
    d = _btz(Val(B), dxs[1], xs[1])
    return (y,
        TangentBatch(ntuple(i -> (di = @inbounds(d.vals[i]); (di, zero(di))), Val(B))))
end

#=============================================================================
 4. Arrays: indexing, mutation, and structural functions
=============================================================================#

Base.@propagate_inbounds function jvp_batch(
        ::Val{B}, ::typeof(getindex), xs::Tuple{AbstractArray,Vararg}, dxs::Tuple) where {B}
    idx = Base.tail(xs)
    y = getindex(xs[1], idx...)
    return _index_pair(Val(B), y, dxs[1], idx...)
end
# Specialize on the element read from an array of unions so inference
# keeps the pair (value, tangent) for each element type.
@inline function _index_pair(w, y::Y, d, idx...) where {Y}
    return (y, _tangent_getindex_batch(w, y, d, idx...))
end
@inline _tangent_getindex_batch(::Val{B}, y, ::Nothing, idx...) where {B} = nothing
@inline function _tangent_getindex_batch(
        ::Val{B}, y::Y, dA::TangentBatch{B}, idx...) where {B,Y}
    _is_fwd_inactive(Y) && return nothing
    return TangentBatch(ntuple(
        b -> @inbounds(getindex(@inbounds(dA.vals[b]), idx...))::Y, Val(B)))
end

Base.@propagate_inbounds function jvp_batch(::Val{B}, ::typeof(setindex!),
        xs::Tuple{AbstractArray,Any,Vararg}, dxs::Tuple) where {B}
    A, v = xs[1], xs[2]
    idx = Base.tail(Base.tail(xs))
    setindex!(A, v, idx...)
    _tangent_setindex_batch!(Val(B), dxs[1], v, dxs[2], idx...)
    return (A, dxs[1])
end
@inline _tangent_setindex_batch!(
::Val{B}, ::Nothing, v, ::Nothing, idx...) where {B} = nothing
@inline _tangent_setindex_batch!(
::Val{B}, ::Nothing, v, dv, idx...) where {B} = _check_const_write(dv)
@inline function _tangent_setindex_batch!(
        ::Val{B}, dA::TangentBatch{B}, v, dv, idx...) where {B}
    if _all_scalar_indices(idx...)
        v_el = convert(eltype(@inbounds dA.vals[1]), v)
        ntuple(Val(B)) do b
            @inbounds dA.vals[b][idx...] = _to_element(v_el, _lane(dv, b))
        end
    elseif dv === nothing
        ntuple(Val(B)) do b
            _zero_slice!(view(@inbounds(dA.vals[b]), idx...), v)
        end
    else
        ntuple(Val(B)) do b
            @inbounds dA.vals[b][idx...] = _lane(dv, b)
        end
    end
    return nothing
end

for f in (view, Base.maybeview, reshape, vec, permutedims,
    copy, transpose, adjoint, cumsum, reverse,
    repeat, circshift, diff)
    @eval @inline function jvp_batch(
            ::Val{B}, ::typeof($f), xs::Tuple{AbstractArray,Vararg}, dxs::Tuple) where {B}
        y = $f(xs...)
        dA = dxs[1]
        dA === nothing && return (y, nothing)
        rest = Base.tail(xs)
        return (y, TangentBatch(ntuple(b -> $f(@inbounds(dA.vals[b]), rest...), Val(B))))
    end
end
for f in (conj, real, imag, +, -)
    @eval @inline function jvp_batch(
            ::Val{B}, ::typeof($f), xs::Tuple{AbstractArray}, dxs::Tuple) where {B}
        y = $f(xs[1])
        dA = dxs[1]
        dA === nothing && return (y, nothing)
        return (y, TangentBatch(ntuple(b -> $f(@inbounds(dA.vals[b])), Val(B))))
    end
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(deepcopy), xs::Tuple{Any}, dxs::Tuple) where {B}
    y = deepcopy(xs[1])
    dx = dxs[1]
    dx === nothing && return (y, nothing)
    return (y, TangentBatch(ntuple(b -> deepcopy(_lane(dx, b)), Val(B))))
end
for f in (vcat, hcat)
    @eval @inline function jvp_batch(
            ::Val{B}, ::typeof($f), xs::Tuple{Any,Vararg}, dxs::Tuple) where {B}
        y = $f(xs...)
        return (y,
            TangentBatch(ntuple(
                b -> to_tangent(y, $f(map(_cat_tangent, xs, _extract_lane(dxs, b))...)),
                Val(B))))
    end
end

@inline function jvp_batch(
        ::Val{B}, ::typeof(fill!), xs::Tuple{AbstractArray,Number}, dxs::Tuple) where {B}
    fill!(xs[1], xs[2])
    dA, dv = dxs[1], dxs[2]
    if dA === nothing
        _check_const_write(dv)
    else
        v_el = convert(eltype(@inbounds dA.vals[1]), xs[2])
        ntuple(Val(B)) do b
            fill!(@inbounds(dA.vals[b]), _to_element(v_el, _lane(dv, b)))
        end
    end
    return (xs[1], dA)
end

@inline function jvp_batch(::Val{B}, ::typeof(reverse!),
        xs::_ReverseArgs, dxs::Tuple) where {B}
    y = reverse!(xs...)
    dx = dxs[1]
    dx === nothing || ntuple(b -> reverse!(_lane(dx, b), Base.tail(xs)...), Val(B))
    return (y, dx)
end

@inline function jvp_batch(::Val{B}, ::typeof(copyto!),
        xs::Tuple{AbstractArray,AbstractArray}, dxs::Tuple) where {B}
    copyto!(xs[1], xs[2])
    ddst, dsrc = dxs[1], dxs[2]
    if ddst === nothing
        _check_const_write(dsrc)
    elseif dsrc === nothing
        n = length(xs[2])
        ntuple(Val(B)) do b
            db = @inbounds ddst.vals[b]
            n == length(db) ? _zero_slice!(db, xs[2]) :
            _zero_slice!(view(db, firstindex(db):(firstindex(db) + n - 1)), xs[2])
        end
    else
        ntuple(b -> copyto!(@inbounds(ddst.vals[b]), @inbounds(dsrc.vals[b])), Val(B))
    end
    return (xs[1], ddst)
end
@inline function jvp_batch(::Val{B}, ::typeof(copyto!),
        xs::Tuple{AbstractArray,Integer,AbstractArray,Integer,Integer},
        dxs::Tuple) where {B}
    dst, d0, src, s0, n = xs
    copyto!(dst, d0, src, s0, n)
    ddst, dsrc = dxs[1], dxs[3]
    if ddst === nothing
        dsrc === nothing ||
            _check_const_write(map(v -> view(v, s0:(s0 + n - 1)), dsrc.vals)...)
    elseif dsrc === nothing
        src_v = view(src, s0:(s0 + n - 1))
        ntuple(b -> _zero_slice!(view(@inbounds(ddst.vals[b]), d0:(d0 + n - 1)), src_v),
            Val(B))
    else
        ntuple(
            b -> copyto!(@inbounds(ddst.vals[b]), d0, @inbounds(dsrc.vals[b]), s0, n),
            Val(B))
    end
    return (dst, ddst)
end

# Growable vectors: primal mutated ONCE, all `B` tangent vectors kept in sync
for f in (resize!, deleteat!, sizehint!, empty!)
    @eval @inline function jvp_batch(
            ::Val{B}, ::typeof($f), xs::Tuple{AbstractVector,Vararg}, dxs::Tuple) where {B}
        n = length(xs[1])
        $f(xs...)
        dA = dxs[1]
        if dA !== nothing
            rest = Base.tail(xs)
            ntuple(Val(B)) do b
                db = @inbounds dA.vals[b]
                $f(db, rest...)
                for i in (n + 1):length(db)
                    isassigned(xs[1], i) && (@inbounds db[i] = _zero_element(xs[1][i]))
                end
            end
        end
        return (xs[1], dA)
    end
end
for f in (pop!, popfirst!)
    @eval @inline function jvp_batch(
            ::Val{B}, ::typeof($f), xs::Tuple{AbstractVector}, dxs::Tuple) where {B}
        y = $f(xs[1])
        dA = dxs[1]
        dA === nothing && return (y, nothing)
        ys = ntuple(b -> $f(@inbounds(dA.vals[b])), Val(B))
        return (y, _is_fwd_inactive(typeof(y)) ? nothing : TangentBatch(ys))
    end
end
for f in (push!, pushfirst!)
    @eval @inline function jvp_batch(
            ::Val{B}, ::typeof($f), xs::Tuple{AbstractVector,Any}, dxs::Tuple) where {B}
        $f(xs[1], xs[2])
        dA, dv = dxs[1], dxs[2]
        if dA === nothing
            _check_const_write(dv)
        else
            v_el = convert(eltype(xs[1]), xs[2])
            ntuple(b -> $f(@inbounds(dA.vals[b]), _to_element(v_el, _lane(dv, b))), Val(B))
        end
        return (xs[1], dA)
    end
end
@inline function jvp_batch(::Val{B}, ::typeof(insert!),
        xs::Tuple{AbstractVector,Integer,Any}, dxs::Tuple) where {B}
    insert!(xs...)
    dA, dv = dxs[1], dxs[3]
    if dA === nothing
        _check_const_write(dv)
    else
        v_el = convert(eltype(xs[1]), xs[3])
        ntuple(b -> insert!(@inbounds(dA.vals[b]), xs[2], _to_element(v_el, _lane(dv, b))),
            Val(B))
    end
    return (xs[1], dA)
end
for f in (append!, prepend!)
    @eval @inline function jvp_batch(::Val{B}, ::typeof($f),
            xs::Tuple{AbstractVector,AbstractVector}, dxs::Tuple) where {B}
        dA, dv = dxs[1], dxs[2]
        # Before the change: both may be the same vector
        items = dv === nothing ? nothing :
                ntuple(b -> to_component(xs[2], _lane(dv, b)), Val(B))
        zeros = dA === nothing || dv !== nothing ? nothing : _zero_elements(xs[2])
        $f(xs[1], xs[2])
        if dA === nothing
            _check_const_write(dv)
        else
            ntuple(b -> $f(@inbounds(dA.vals[b]), items === nothing ? zeros : items[b]),
                Val(B))
        end
        return (xs[1], dA)
    end
end

for f in (cumsum, reverse, repeat, diff)
    @eval @inline function jvp_batch(::Val{B}, ::typeof(Core.kwcall),
            xs::Tuple{NamedTuple,typeof($f),_NumArray}, dxs::Tuple) where {B}
        y = $f(xs[3]; xs[1]...)
        dA = dxs[3]
        dA === nothing && return (y, nothing)
        return (y, TangentBatch(ntuple(b -> $f(@inbounds(dA.vals[b]); xs[1]...), Val(B))))
    end
end
@inline function jvp_batch(::Val{B}, ::typeof(Core.kwcall),
        xs::Tuple{NamedTuple,typeof(cat),Vararg}, dxs::Tuple) where {B}
    As = Base.tail(Base.tail(xs))
    dAs = Base.tail(Base.tail(dxs))
    y = cat(As...; xs[1]...)
    return (y,
        TangentBatch(ntuple(
            b -> to_tangent(
                y, cat(map(_cat_tangent, As, _extract_lane(dAs, b))...; xs[1]...)),
            Val(B))))
end

#=============================================================================
 5. Register-only `_BatchDual{B,T}` for single-pass fused CPU broadcast & reductions
=============================================================================#

struct _BatchDual{B,T<:Real} <: Real
    val::T
    derivs::NTuple{B,T}
end

@inline function _BatchDual(
        val::T, derivs::Tuple{S,Vararg{S,N}}) where {N,T<:Real,S<:Real}
    PT = promote_type(T, S)
    B = N + 1
    return _BatchDual{B,PT}(
        convert(PT, val), ntuple(i -> convert(PT, @inbounds(derivs[i])), Val(B)))
end

function Base.promote_rule(
        ::Type{_BatchDual{B,T}}, ::Type{S}) where {B,T<:Real,S<:Real}
    return _BatchDual{B,promote_type(T, S)}
end
function Base.promote_rule(
        ::Type{_BatchDual{B,T}}, ::Type{_BatchDual{B,S}}) where {B,T<:Real,S<:Real}
    return _BatchDual{B,promote_type(T, S)}
end
function Base.promote_rule(
        ::Type{_BatchDual{B,T}}, ::Type{_ScalarDual{S}}) where {B,T<:Real,S<:Real}
    return _BatchDual{B,promote_type(T, _ScalarDual{S})}
end
function Base.promote_rule(
        ::Type{_ScalarDual{S}}, ::Type{_BatchDual{B,T}}) where {B,T<:Real,S<:Real}
    return _BatchDual{B,promote_type(T, _ScalarDual{S})}
end

@inline Base.convert(::Type{_BatchDual{B,T}}, x::Real) where {B,T<:Real} = _BatchDual{B,T}(
    convert(T, x), ntuple(_ -> zero(T), Val(B)))
@inline Base.convert(
::Type{_BatchDual{B,T}}, d::_BatchDual{B,T}) where {B,T<:Real} = d
@inline Base.convert(
::Type{_BatchDual{B,T}}, d::_BatchDual{B,S}) where {B,T<:Real,S<:Real} = _BatchDual{B,T}(
    convert(T, d.val), ntuple(i -> convert(T, @inbounds(d.derivs[i])), Val(B)))

@inline _BatchDual{B,T}(x::Real) where {B,T<:Real} = convert(_BatchDual{B,T}, x)
@inline _BatchDual{B,T}(x::_BatchDual{B,T}) where {B,T<:Real} = x

for T in (:Float16, :Float32, :Float64)
    @eval @inline Base.$T(d::_BatchDual{B}) where {B} = _BatchDual{B,$T}(
        $T(d.val), ntuple(i -> $T(@inbounds(d.derivs[i])), Val(B)))
end

@inline Base.float(d::_BatchDual{B}) where {B} = _BatchDual(
    float(d.val), ntuple(i -> float(@inbounds(d.derivs[i])), Val(B)))
@inline Base.zero(::Type{_BatchDual{B,T}}) where {B,T<:Real} = _BatchDual{B,T}(
    zero(T), ntuple(_ -> zero(T), Val(B)))
@inline Base.one(::Type{_BatchDual{B,T}}) where {B,T<:Real} = _BatchDual{B,T}(
    one(T), ntuple(_ -> zero(T), Val(B)))
@inline Base.zero(d::_BatchDual) = zero(typeof(d))
@inline Base.one(d::_BatchDual) = one(typeof(d))
@inline Base.conj(d::_BatchDual) = d
@inline Base.real(d::_BatchDual) = d
@inline Base.imag(d::_BatchDual{B,T}) where {B,T<:Real} = zero(_BatchDual{B,T})
@inline Base.typemax(::Type{_BatchDual{B,T}}) where {B,T<:Real} = _BatchDual{B,T}(
    typemax(T), ntuple(_ -> zero(T), Val(B)))
@inline Base.typemin(::Type{_BatchDual{B,T}}) where {B,T<:Real} = _BatchDual{B,T}(
    typemin(T), ntuple(_ -> zero(T), Val(B)))

@inline _dual_primal(d::_BatchDual) = _dual_primal(d.val)
@inline _is_zero_deriv(d::_BatchDual) = _is_zero_deriv(d.val) &&
                                        all(_is_zero_deriv, d.derivs)

@noinline _throw_batch_mismatch(B1::Int, B2::Int) = throw(
    DimensionMismatch("IRDiff: mismatched `_BatchDual` batch sizes ($B1 vs $B2)"))

# Comparisons & predicates (branch on primal `.val`, zero ambiguity with `_ScalarDual` / Base)
for op in (:<, :<=, :(==), :isless)
    @eval begin
        @inline Base.$op(a::_BatchDual, b::_BatchDual) = $op(a.val, b.val)
        @inline Base.$op(a::_BatchDual, b::Real) = $op(a.val, b)
        @inline Base.$op(a::Real, b::_BatchDual) = $op(a, b.val)
        @inline Base.$op(a::_BatchDual, b::_ScalarDual) = $op(a.val, b)
        @inline Base.$op(a::_ScalarDual, b::_BatchDual) = $op(a, b.val)
    end
end
@inline Base.:(==)(a::_BatchDual, b::AbstractIrrational) = a.val == b
@inline Base.:(==)(a::AbstractIrrational, b::_BatchDual) = a == b.val
@inline Base.isequal(a::_BatchDual, b::_BatchDual) = isequal(a.val, b.val)
@inline Base.isless(a::_BatchDual, b::AbstractFloat) = isless(a.val, b)
@inline Base.isless(a::AbstractFloat, b::_BatchDual) = isless(a, b.val)
@inline Base.isfinite(d::_BatchDual) = isfinite(d.val)
@inline Base.isnan(d::_BatchDual) = isnan(d.val)
@inline Base.isinf(d::_BatchDual) = isinf(d.val)
@inline Base.signbit(d::_BatchDual) = signbit(d.val)
@inline Base.iszero(d::_BatchDual) = iszero(d.val)
@inline Base.isone(d::_BatchDual) = isone(d.val)

# Arithmetic helpers for `_BatchDual` + constant `Real` (also used to disambiguate `_ScalarDual`)
@inline _bd_add_r(a::_BatchDual{B}, b) where {B} = _BatchDual(a.val + b, a.derivs)
@inline _bd_r_add(a, b::_BatchDual{B}) where {B} = _BatchDual(a + b.val, b.derivs)
@inline _bd_sub_r(a::_BatchDual{B}, b) where {B} = _BatchDual(a.val - b, a.derivs)
@inline _bd_r_sub(a, b::_BatchDual{B}) where {B} = _BatchDual(
    a - b.val, ntuple(i -> -@inbounds(b.derivs[i]), Val(B)))
@inline _bd_mul_r(a::_BatchDual{B}, b) where {B} = _BatchDual(
    a.val * b, ntuple(i -> @inbounds(a.derivs[i]) * b, Val(B)))
@inline _bd_r_mul(a, b::_BatchDual{B}) where {B} = _BatchDual(
    a * b.val, ntuple(i -> a * @inbounds(b.derivs[i]), Val(B)))
@inline _bd_div_r(a::_BatchDual{B}, b) where {B} = _BatchDual(
    a.val / b, ntuple(i -> @inbounds(a.derivs[i]) / b, Val(B)))
@inline function _bd_r_div(a, b::_BatchDual{B}) where {B}
    q = a / b.val
    c = -q / b.val
    return _BatchDual(q, ntuple(i -> c * @inbounds(b.derivs[i]), Val(B)))
end

@inline Base.:+(d::_BatchDual) = d
@inline Base.:-(d::_BatchDual{B}) where {B} = _BatchDual(
    -d.val, ntuple(i -> -@inbounds(d.derivs[i]), Val(B)))

@inline Base.:+(a::_BatchDual{B}, b::_BatchDual{B}) where {B} = _BatchDual(
    a.val + b.val, ntuple(i -> @inbounds(a.derivs[i]) + @inbounds(b.derivs[i]), Val(B)))
@inline Base.:+(a::_BatchDual{B1}, b::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)
@inline Base.:+(a::_BatchDual, b::Real) = _bd_add_r(a, b)
@inline Base.:+(a::Real, b::_BatchDual) = _bd_r_add(a, b)
@inline Base.:+(a::_BatchDual, b::_ScalarDual) = _bd_add_r(a, b)
@inline Base.:+(a::_ScalarDual, b::_BatchDual) = _bd_r_add(a, b)

@inline Base.:-(a::_BatchDual{B}, b::_BatchDual{B}) where {B} = _BatchDual(
    a.val - b.val, ntuple(i -> @inbounds(a.derivs[i]) - @inbounds(b.derivs[i]), Val(B)))
@inline Base.:-(a::_BatchDual{B1}, b::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)
@inline Base.:-(a::_BatchDual, b::Real) = _bd_sub_r(a, b)
@inline Base.:-(a::Real, b::_BatchDual) = _bd_r_sub(a, b)
@inline Base.:-(a::_BatchDual, b::_ScalarDual) = _bd_sub_r(a, b)
@inline Base.:-(a::_ScalarDual, b::_BatchDual) = _bd_r_sub(a, b)

@inline Base.:*(a::_BatchDual{B}, b::_BatchDual{B}) where {B} = _BatchDual(
    a.val * b.val,
    ntuple(i -> @inbounds(a.derivs[i]) * b.val + a.val * @inbounds(b.derivs[i]), Val(B)))
@inline Base.:*(a::_BatchDual{B1}, b::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)
@inline Base.:*(a::_BatchDual, b::Real) = _bd_mul_r(a, b)
@inline Base.:*(a::Real, b::_BatchDual) = _bd_r_mul(a, b)
@inline Base.:*(a::_BatchDual, b::_ScalarDual) = _bd_mul_r(a, b)
@inline Base.:*(a::_ScalarDual, b::_BatchDual) = _bd_r_mul(a, b)

@inline function Base.:/(a::_BatchDual{B}, b::_BatchDual{B}) where {B}
    q = a.val / b.val
    return _BatchDual(q,
        ntuple(i -> (@inbounds(a.derivs[i]) - q * @inbounds(b.derivs[i])) / b.val, Val(B)))
end
@inline Base.:/(a::_BatchDual{B1}, b::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)
@inline Base.:/(a::_BatchDual, b::Real) = _bd_div_r(a, b)
@inline Base.:/(a::Real, b::_BatchDual) = _bd_r_div(a, b)
@inline Base.:/(a::_BatchDual, b::_ScalarDual) = _bd_div_r(a, b)
@inline Base.:/(a::_ScalarDual, b::_BatchDual) = _bd_r_div(a, b)

@inline Base.:\(a::_BatchDual{B}, b::_BatchDual{B}) where {B} = b / a
@inline Base.:\(a::_BatchDual{B1}, b::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)
@inline Base.:\(a::Real, b::_BatchDual) = b / a
@inline Base.:\(a::_BatchDual, b::Real) = b / a
@inline Base.:\(a::_ScalarDual, b::_BatchDual) = b / a
@inline Base.:\(a::_BatchDual, b::_ScalarDual) = b / a

@inline function Base.fma(
        a::_BatchDual{B}, b::_BatchDual{B}, c::_BatchDual{B}) where {B}
    v = fma(a.val, b.val, c.val)
    return _BatchDual(v,
        ntuple(
            i -> muladd(a.val, @inbounds(b.derivs[i]),
                muladd(b.val, @inbounds(a.derivs[i]), @inbounds(c.derivs[i]))),
            Val(B)))
end
@inline function Base.muladd(
        a::_BatchDual{B}, b::_BatchDual{B}, c::_BatchDual{B}) where {B}
    v = muladd(a.val, b.val, c.val)
    return _BatchDual(v,
        ntuple(
            i -> muladd(a.val, @inbounds(b.derivs[i]),
                muladd(b.val, @inbounds(a.derivs[i]), @inbounds(c.derivs[i]))),
            Val(B)))
end

@inline function _bd_rem_r(a::_BatchDual{B}, b) where {B}
    v = rem(a.val, b)
    return _BatchDual(v, ntuple(i -> oftype(v, @inbounds(a.derivs[i])), Val(B)))
end
@inline function _bd_r_rem(a, b::_BatchDual{B}) where {B}
    v = rem(a, b.val)
    q = _scalar_rem_quot(a, b.val, v)
    return _BatchDual(v, ntuple(i -> oftype(v, -q * @inbounds(b.derivs[i])), Val(B)))
end
@inline function Base.rem(a::_BatchDual{B}, b::_BatchDual{B}) where {B}
    v = rem(a.val, b.val)
    q = _scalar_rem_quot(a.val, b.val, v)
    return _BatchDual(v,
        ntuple(
            i -> oftype(v, @inbounds(a.derivs[i]) - q * @inbounds(b.derivs[i])), Val(B)))
end
@inline Base.rem(a::_BatchDual{B1}, b::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)
@inline Base.rem(a::_BatchDual, b::Real) = _bd_rem_r(a, b)
@inline Base.rem(a::Real, b::_BatchDual) = _bd_r_rem(a, b)
@inline Base.rem(a::_BatchDual, b::_ScalarDual) = _bd_rem_r(a, b)
@inline Base.rem(a::_ScalarDual, b::_BatchDual) = _bd_r_rem(a, b)

@inline function _bd_mod_r(a::_BatchDual{B}, b) where {B}
    v = mod(a.val, b)
    return _BatchDual(v, ntuple(i -> oftype(v, @inbounds(a.derivs[i])), Val(B)))
end
@inline function _bd_r_mod(a, b::_BatchDual{B}) where {B}
    v = mod(a, b.val)
    q = _scalar_mod_quot(a, b.val, v)
    return _BatchDual(v, ntuple(i -> oftype(v, -q * @inbounds(b.derivs[i])), Val(B)))
end
@inline function Base.mod(a::_BatchDual{B}, b::_BatchDual{B}) where {B}
    v = mod(a.val, b.val)
    q = _scalar_mod_quot(a.val, b.val, v)
    return _BatchDual(v,
        ntuple(
            i -> oftype(v, @inbounds(a.derivs[i]) - q * @inbounds(b.derivs[i])), Val(B)))
end
@inline Base.mod(a::_BatchDual{B1}, b::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)
@inline Base.mod(a::_BatchDual, b::Real) = _bd_mod_r(a, b)
@inline Base.mod(a::Real, b::_BatchDual) = _bd_r_mod(a, b)
@inline Base.mod(a::_BatchDual, b::_ScalarDual) = _bd_mod_r(a, b)
@inline Base.mod(a::_ScalarDual, b::_BatchDual) = _bd_r_mod(a, b)

@inline Base.floor(d::_BatchDual{B,T}) where {B,T<:Real} = _BatchDual{B,T}(
    floor(d.val), ntuple(_ -> zero(T), Val(B)))
@inline Base.ceil(d::_BatchDual{B,T}) where {B,T<:Real} = _BatchDual{B,T}(
    ceil(d.val), ntuple(_ -> zero(T), Val(B)))
@inline Base.trunc(d::_BatchDual{B,T}) where {B,T<:Real} = _BatchDual{B,T}(
    trunc(d.val), ntuple(_ -> zero(T), Val(B)))
@inline Base.round(d::_BatchDual{B,T}) where {B,T<:Real} = _BatchDual{B,T}(
    round(d.val), ntuple(_ -> zero(T), Val(B)))

for R in (RoundingMode{:ToZero}, RoundingMode{:Down}, RoundingMode{:Up},
    RoundingMode{:Nearest}, RoundingMode{:FromZero},
    RoundingMode{:NearestTiesAway}, RoundingMode{:NearestTiesUp})
    @eval begin
        @inline Base.round(d::_BatchDual{B,T}, r::$R) where {B,T<:Real} = _BatchDual{B,T}(
            round(d.val, r), ntuple(_ -> zero(T), Val(B)))
        @inline function Base.rem(a::_BatchDual{B}, b::_BatchDual{B}, r::$R) where {B}
            v = rem(a.val, b.val, r)
            q = _scalar_rem_quot(a.val, b.val, v)
            return _BatchDual(v,
                ntuple(
                    i -> oftype(v, @inbounds(a.derivs[i]) - q * @inbounds(b.derivs[i])),
                    Val(B)))
        end
        @inline Base.rem(
        a::_BatchDual{B1}, b::_BatchDual{B2}, r::$R) where {B1,B2} = _throw_batch_mismatch(
            B1, B2)
        @inline function Base.rem(a::_BatchDual{B}, b::Real, r::$R) where {B}
            v = rem(a.val, b, r)
            return _BatchDual(v, ntuple(i -> oftype(v, @inbounds(a.derivs[i])), Val(B)))
        end
        @inline function Base.rem(a::Real, b::_BatchDual{B}, r::$R) where {B}
            v = rem(a, b.val, r)
            q = _scalar_rem_quot(a, b.val, v)
            return _BatchDual(
                v, ntuple(i -> oftype(v, -q * @inbounds(b.derivs[i])), Val(B)))
        end
        @inline function Base.rem(a::_BatchDual{B}, b::_ScalarDual, r::$R) where {B}
            v = rem(a.val, b, r)
            return _BatchDual(v, ntuple(i -> oftype(v, @inbounds(a.derivs[i])), Val(B)))
        end
        @inline function Base.rem(a::_ScalarDual, b::_BatchDual{B}, r::$R) where {B}
            v = rem(a, b.val, r)
            q = _scalar_rem_quot(a, b.val, v)
            return _BatchDual(
                v, ntuple(i -> oftype(v, -q * @inbounds(b.derivs[i])), Val(B)))
        end
    end
end

# Powers
@inline _bscale_derivs(c, ds::NTuple{B,Any}) where {B} = map(Base.Fix1(*, c), ds)
@inline function Base.:^(d::_BatchDual{B,T}, n::Integer) where {B,T<:Real}
    if n == 0
        return _BatchDual{B,T}(one(T), ntuple(_ -> zero(T), Val(B)))
    elseif n == 1
        return d
    else
        v = d.val^n
        c = T(n) * (d.val^(n - 1))
        return _BatchDual(v, _bscale_derivs(c, d.derivs))
    end
end
@inline function Base.literal_pow(
        ::typeof(^), d::_BatchDual{B,T}, ::Val{N}) where {B,T<:Real,N}
    if N == 0
        return _BatchDual{B,T}(one(T), ntuple(_ -> zero(T), Val(B)))
    elseif N == 1
        return d
    elseif N == 2
        c2 = T(2) * d.val
        return _BatchDual(d.val * d.val, _bscale_derivs(c2, d.derivs))
    else
        v = Base.literal_pow(^, d.val, Val(N))
        cn = T(N) * Base.literal_pow(^, d.val, Val(N - 1))
        return _BatchDual(v, _bscale_derivs(cn, d.derivs))
    end
end
@inline function _bdual_power(d::_BatchDual{B,T}, p) where {B,T<:Real}
    v = d.val^p
    z = iszero(d.val)
    safe_x = ifelse(z, one(T), d.val)
    c = ifelse(z, isone(p) ? one(v) : zero(v), oftype(v, p * (safe_x^(p - 1))))
    return _BatchDual(v, ntuple(i -> oftype(v, c * @inbounds(d.derivs[i])), Val(B)))
end
@inline function _bdual_r_power(a, d::_BatchDual{B,T}) where {B,T<:Real}
    v = a^d.val
    fa = float(a)
    pos = fa > 0
    safe_a = ifelse(pos, fa, one(fa))
    c = ifelse(pos, v * log(safe_a), zero(v))
    return _BatchDual(v, ntuple(i -> c * @inbounds(d.derivs[i]), Val(B)))
end
@inline Base.:^(d::_BatchDual, p::Real) = _bdual_power(d, p)
@inline Base.:^(d::_BatchDual, p::Rational) = _bdual_power(d, p)
@inline Base.:^(d::_BatchDual, p::_ScalarDual) = _bdual_power(d, p)
@inline Base.:^(::Irrational{:ℯ}, d::_BatchDual) = exp(d)
@inline Base.:^(a::Real, d::_BatchDual) = _bdual_r_power(a, d)
@inline Base.:^(a::_ScalarDual, d::_BatchDual) = _bdual_r_power(a, d)
@inline function Base.:^(a::_BatchDual{B,T}, b::_BatchDual{B,S}) where {B,T<:Real,S<:Real}
    v = a.val^b.val
    PT = promote_type(T, S)
    za = iszero(a.val)
    posa = a.val > 0
    safe_a_pow = ifelse(za, one(PT), PT(a.val))
    safe_a_log = ifelse(posa, PT(a.val), one(PT))
    c1 = ifelse(za, zero(v), oftype(v, b.val * (safe_a_pow^(b.val - 1))))
    c2 = ifelse(posa, oftype(v, v * log(safe_a_log)), zero(v))
    return _BatchDual(v,
        ntuple(i -> c1 * @inbounds(a.derivs[i]) + c2 * @inbounds(b.derivs[i]), Val(B)))
end
@inline Base.:^(a::_BatchDual{B1}, b::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)

# Elementary unary math (primal and scalar derivative evaluated ONCE per element)
for f in _SCALAR_UNARY_FUNCS
    fname = nameof(f)
    if f in _SCALAR_SINGULAR_UNARY_FUNCS
        @eval @inline function Base.$fname(d::_BatchDual{B}) where {B}
            v, dv = value_and_deriv($f, d.val)
            return _BatchDual(v,
                ntuple(Val(B)) do i
                    di = @inbounds d.derivs[i]
                    ifelse(_is_zero_deriv(di), zero(v), dv * di)
                end)
        end
    else
        @eval @inline function Base.$fname(d::_BatchDual{B}) where {B}
            v, dv = value_and_deriv($f, d.val)
            return _BatchDual(v, ntuple(i -> dv * @inbounds(d.derivs[i]), Val(B)))
        end
    end
end

@inline function Base.atan(y::_BatchDual{B}, x::_BatchDual{B}) where {B}
    py, px = _scalar_atan2_partials(y.val, x.val)
    return _BatchDual(atan(y.val, x.val),
        ntuple(i -> py * @inbounds(y.derivs[i]) + px * @inbounds(x.derivs[i]), Val(B)))
end
@inline Base.atan(y::_BatchDual{B1}, x::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)
@inline function _bd_atan_r(y::_BatchDual{B}, x) where {B}
    py, _ = _scalar_atan2_partials(y.val, x)
    return _BatchDual(atan(y.val, x), ntuple(i -> py * @inbounds(y.derivs[i]), Val(B)))
end
@inline function _bd_r_atan(y, x::_BatchDual{B}) where {B}
    _, px = _scalar_atan2_partials(y, x.val)
    return _BatchDual(atan(y, x.val), ntuple(i -> px * @inbounds(x.derivs[i]), Val(B)))
end
@inline Base.atan(y::_BatchDual, x::Real) = _bd_atan_r(y, x)
@inline Base.atan(y::Real, x::_BatchDual) = _bd_r_atan(y, x)
@inline Base.atan(y::_BatchDual, x::_ScalarDual) = _bd_atan_r(y, x)
@inline Base.atan(y::_ScalarDual, x::_BatchDual) = _bd_r_atan(y, x)

@inline function Base.hypot(x::_BatchDual{B}, y::_BatchDual{B}) where {B}
    h, px, py = _scalar_hypot_partials(x.val, y.val)
    return _BatchDual(h,
        ntuple(i -> px * @inbounds(x.derivs[i]) + py * @inbounds(y.derivs[i]), Val(B)))
end
@inline Base.hypot(x::_BatchDual{B1}, y::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)
@inline function _bd_hypot_r(x::_BatchDual{B}, y) where {B}
    h, px, _ = _scalar_hypot_partials(x.val, y)
    return _BatchDual(h, ntuple(i -> px * @inbounds(x.derivs[i]), Val(B)))
end
@inline function _bd_r_hypot(x, y::_BatchDual{B}) where {B}
    h, _, py = _scalar_hypot_partials(x, y.val)
    return _BatchDual(h, ntuple(i -> py * @inbounds(y.derivs[i]), Val(B)))
end
@inline Base.hypot(x::_BatchDual, y::Real) = _bd_hypot_r(x, y)
@inline Base.hypot(x::Real, y::_BatchDual) = _bd_r_hypot(x, y)
@inline Base.hypot(x::_BatchDual, y::_ScalarDual) = _bd_hypot_r(x, y)
@inline Base.hypot(x::_ScalarDual, y::_BatchDual) = _bd_r_hypot(x, y)

@inline function Base.abs(d::_BatchDual{B}) where {B}
    v = abs(d.val)
    z = iszero(d.val)
    s = sign(d.val)
    return _BatchDual(v,
        ntuple(i -> ifelse(z, zero(v), s * @inbounds(d.derivs[i])), Val(B)))
end
@inline function Base.abs2(d::_BatchDual{B}) where {B}
    c = 2 * d.val
    return _BatchDual(abs2(d.val), ntuple(i -> c * @inbounds(d.derivs[i]), Val(B)))
end
@inline Base.sign(d::_BatchDual{B,T}) where {B,T<:Real} = _BatchDual{B,T}(
    sign(d.val), ntuple(_ -> zero(T), Val(B)))

@inline function Base.max(a::_BatchDual{B}, b::_BatchDual{B}) where {B}
    y = max(a.val, b.val)
    gt = a.val > b.val
    lt = a.val < b.val
    return _BatchDual(y,
        ntuple(Val(B)) do i
            dai = oftype(y, @inbounds(a.derivs[i]))
            dbi = oftype(y, @inbounds(b.derivs[i]))
            ifelse(gt, dai, ifelse(lt, dbi, dai / 2 + dbi / 2))
        end)
end
@inline Base.max(a::_BatchDual{B1}, b::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)
@inline function _bd_max_r(a::_BatchDual{B}, b) where {B}
    y = max(a.val, b)
    gt = a.val > b
    lt = a.val < b
    return _BatchDual(y,
        ntuple(Val(B)) do i
            dai = oftype(y, @inbounds(a.derivs[i]))
            ifelse(gt, dai, ifelse(lt, zero(y), dai / 2))
        end)
end
@inline function _bd_r_max(a, b::_BatchDual{B}) where {B}
    y = max(a, b.val)
    gt = a > b.val
    lt = a < b.val
    return _BatchDual(y,
        ntuple(Val(B)) do i
            dbi = oftype(y, @inbounds(b.derivs[i]))
            ifelse(gt, zero(y), ifelse(lt, dbi, dbi / 2))
        end)
end
@inline Base.max(a::_BatchDual, b::Real) = _bd_max_r(a, b)
@inline Base.max(a::Real, b::_BatchDual) = _bd_r_max(a, b)
@inline Base.max(a::_BatchDual, b::_ScalarDual) = _bd_max_r(a, b)
@inline Base.max(a::_ScalarDual, b::_BatchDual) = _bd_r_max(a, b)

@inline function Base.min(a::_BatchDual{B}, b::_BatchDual{B}) where {B}
    y = min(a.val, b.val)
    lt = a.val < b.val
    gt = a.val > b.val
    return _BatchDual(y,
        ntuple(Val(B)) do i
            dai = oftype(y, @inbounds(a.derivs[i]))
            dbi = oftype(y, @inbounds(b.derivs[i]))
            ifelse(lt, dai, ifelse(gt, dbi, dai / 2 + dbi / 2))
        end)
end
@inline Base.min(a::_BatchDual{B1}, b::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)
@inline function _bd_min_r(a::_BatchDual{B}, b) where {B}
    y = min(a.val, b)
    lt = a.val < b
    gt = a.val > b
    return _BatchDual(y,
        ntuple(Val(B)) do i
            dai = oftype(y, @inbounds(a.derivs[i]))
            ifelse(lt, dai, ifelse(gt, zero(y), dai / 2))
        end)
end
@inline function _bd_r_min(a, b::_BatchDual{B}) where {B}
    y = min(a, b.val)
    lt = a < b.val
    gt = a > b.val
    return _BatchDual(y,
        ntuple(Val(B)) do i
            dbi = oftype(y, @inbounds(b.derivs[i]))
            ifelse(lt, zero(y), ifelse(gt, dbi, dbi / 2))
        end)
end
@inline Base.min(a::_BatchDual, b::Real) = _bd_min_r(a, b)
@inline Base.min(a::Real, b::_BatchDual) = _bd_r_min(a, b)
@inline Base.min(a::_BatchDual, b::_ScalarDual) = _bd_min_r(a, b)
@inline Base.min(a::_ScalarDual, b::_BatchDual) = _bd_r_min(a, b)

@inline function Base.clamp(x::_BatchDual{B}, lo::Real, hi::Real) where {B}
    y = clamp(x.val, lo, hi)
    oob = x.val < lo || x.val > hi
    return _BatchDual(y,
        ntuple(i -> ifelse(oob, zero(y), oftype(y, @inbounds(x.derivs[i]))), Val(B)))
end
# `_BatchDual <: Real`: without a method of its own, a dual bound would be taken for a constant
@inline Base.clamp(x::_BatchDual{B}, lo::_BatchDual{B}, hi::_BatchDual{B}) where {B} = _clamp_batch_dual(
    x, lo, hi)
@inline Base.clamp(x::_BatchDual{B}, lo::_BatchDual{B}, hi::Real) where {B} = _clamp_batch_dual(
    x, lo, hi)
@inline Base.clamp(x::_BatchDual{B}, lo::Real, hi::_BatchDual{B}) where {B} = _clamp_batch_dual(
    x, lo, hi)
@inline function _clamp_batch_dual(x::_BatchDual{B}, lo::Real, hi::Real) where {B}
    y = clamp(x.val, _dual_value(lo), _dual_value(hi))
    lt = x.val < _dual_value(lo)
    gt = x.val > _dual_value(hi)
    return _BatchDual(y,
        ntuple(Val(B)) do i
            ifelse(lt, _dual_lane(y, lo, i),
                ifelse(gt, _dual_lane(y, hi, i), oftype(y, @inbounds(x.derivs[i]))))
        end)
end
@inline _dual_value(x::_BatchDual) = x.val
@inline _dual_lane(y, ::Real, i) = zero(y)
@inline _dual_lane(y, x::_BatchDual, i) = oftype(y, @inbounds(x.derivs[i]))

@inline function Base.ifelse(c::Bool, a::_BatchDual{B}, b::_BatchDual{B}) where {B}
    return _BatchDual(ifelse(c, a.val, b.val),
        ntuple(i -> ifelse(c, @inbounds(a.derivs[i]), @inbounds(b.derivs[i])), Val(B)))
end
@inline Base.ifelse(
c::Bool, a::_BatchDual{B1}, b::_BatchDual{B2}) where {B1,B2} = _throw_batch_mismatch(
    B1, B2)
@inline function _bd_ifelse_r(c::Bool, a::_BatchDual{B}, b) where {B}
    v = ifelse(c, a.val, oftype(a.val, b))
    return _BatchDual(v,
        ntuple(i -> ifelse(c, @inbounds(a.derivs[i]), zero(a.val)), Val(B)))
end
@inline function _bd_r_ifelse(c::Bool, a, b::_BatchDual{B}) where {B}
    v = ifelse(c, oftype(b.val, a), b.val)
    return _BatchDual(v,
        ntuple(i -> ifelse(c, zero(b.val), @inbounds(b.derivs[i])), Val(B)))
end
@inline Base.ifelse(c::Bool, a::_BatchDual, b::Real) = _bd_ifelse_r(c, a, b)
@inline Base.ifelse(c::Bool, a::Real, b::_BatchDual) = _bd_r_ifelse(c, a, b)
@inline Base.ifelse(c::Bool, a::_BatchDual, b::_ScalarDual) = _bd_ifelse_r(c, a, b)
@inline Base.ifelse(c::Bool, a::_ScalarDual, b::_BatchDual) = _bd_r_ifelse(c, a, b)

@inline function Base.sincos(d::_BatchDual{B}) where {B}
    s, c = sincos(d.val)
    return (_BatchDual(s, ntuple(i -> c * @inbounds(d.derivs[i]), Val(B))),
        _BatchDual(c, ntuple(i -> -s * @inbounds(d.derivs[i]), Val(B))))
end
@inline function Base.sincospi(d::_BatchDual{B}) where {B}
    s, c = sincospi(d.val)
    k = _real_float_const(d.val, pi)
    kc = k * c
    ks = -k * s
    return (_BatchDual(s, ntuple(i -> kc * @inbounds(d.derivs[i]), Val(B))),
        _BatchDual(c, ntuple(i -> ks * @inbounds(d.derivs[i]), Val(B))))
end

#=============================================================================
 6. Fused Batched Broadcast (`materialize`, `materialize!`, `map`, `map!`)
=============================================================================#

@inline _bdual_val(r::_BatchDual) = r.val
@inline _bdual_val(r::Complex{<:_BatchDual}) = Complex(real(r).val, imag(r).val)
@inline _bdual_val(r) = r

@inline _bdual_deriv(r::_BatchDual, b::Int) = @inbounds r.derivs[b]
@inline _bdual_deriv(r::Complex{<:_BatchDual}, b::Int) = Complex(
    @inbounds(real(r).derivs[b]), @inbounds(imag(r).derivs[b]))
@inline _bdual_deriv(r, ::Int) = _zero_element(r)

# Functions of complex dual numbers. The code of Base for them needs functions that a dual number does not have
# (`isinteger`, `nextfloat`), and takes shortcuts that would lose a part of the derivative, such as that of an exponent
# which is an integer.
const _AnyDual = Union{_ScalarDual,_BatchDual}
@inline _complex_dual(y::Number, dy::Number) = Complex(
    _ScalarDual(real(y), real(dy)), _ScalarDual(imag(y), imag(dy)))
@inline _complex_dual(y::Number, dys::Tuple) = Complex(
    _BatchDual(real(y), map(real, dys)), _BatchDual(imag(y), map(imag, dys)))
@inline _dual_unary(f::F, z::Complex{<:_ScalarDual}) where {F} = _complex_dual(
    jvp(f, (_dual_val(z),), (_dual_deriv(z),))...)
@inline function _dual_unary(f::F, z::Complex{<:_BatchDual{B}}) where {F,B}
    x = _bdual_val(z)
    return _complex_dual(f(x),
        ntuple(b -> last(jvp(f, (x,), (_bdual_deriv(z, b),))), Val(B)))
end
for f in _SCALAR_UNARY_FUNCS
    f in (cbrt, rad2deg, deg2rad) && continue # real functions
    @eval @inline Base.$(nameof(f))(z::Complex{<:_AnyDual}) = _dual_unary($f, z)
end
@inline jvp(::typeof(sinc), xs::Tuple{Complex}, dxs::Tuple) = (
    sinc(xs[1]), _tscale(cosc(xs[1]), dxs[1]))
@inline Base.sinc(z::Complex{<:_AnyDual}) = _dual_unary(sinc, z)

# Value and derivatives, `nothing` for a constant
@inline _dual_parts(x::Number) = (x, nothing)
@inline _dual_parts(x::Union{_ScalarDual,Complex{<:_ScalarDual}}) = (
    _dual_val(x), _dual_deriv(x))
@inline _dual_parts(x::Union{_BatchDual{B},Complex{<:_BatchDual{B}}}) where {B} = (
    _bdual_val(x), ntuple(b -> _bdual_deriv(x, b), Val(B)))
@inline _pow_tangent(x, p, y, dx, dp) = _as_type(
    y, _tadd(_pow_dbase(x, p, dx), _pow_dexp(x, p, y, dp)))
@inline _pow_tangents(x, p, y, dx, dp) = _pow_tangent(x, p, y, dx, dp)
@inline _pow_tangents(x, p, y, dx::Tuple, ::Nothing) = map(
    d -> _pow_tangent(x, p, y, d, nothing), dx)
@inline _pow_tangents(x, p, y, ::Nothing, dp::Tuple) = map(
    d -> _pow_tangent(x, p, y, nothing, d), dp)
@inline _pow_tangents(x, p, y, dx::Tuple, dp::Tuple) = map(
    (d, e) -> _pow_tangent(x, p, y, d, e), dx, dp)
@inline function _complex_dual_pow(a, b)
    x, dx = _dual_parts(a)
    p, dp = _dual_parts(b)
    y = x^p
    return _complex_dual(y, _pow_tangents(x, p, y, dx, dp))
end
@inline Base.:^(z::Complex{<:_AnyDual}, n::Bool) = _complex_dual_pow(z, Int(n))
for P in (Integer, Rational, Real, _AnyDual, Complex{<:Real}, Complex{<:_AnyDual})
    @eval @inline Base.:^(z::Complex{<:_AnyDual}, p::$P) = _complex_dual_pow(z, p)
end
for T in (Real, _AnyDual, Complex{<:Real})
    @eval @inline Base.:^(x::$T, p::Complex{<:_AnyDual}) = _complex_dual_pow(x, p)
end
@inline Base.:^(x::_AnyDual, p::Complex{<:Real}) = _complex_dual_pow(x, p)
@inline Base.:^(z::Complex{<:Real}, p::_AnyDual) = _complex_dual_pow(z, p)
@inline Base.:^(::Irrational{:ℯ}, z::Complex{<:_AnyDual}) = exp(z)
# The same types as the methods of Base
@inline Base.:^(z::Complex{T}, p::Complex{T}) where {T<:_AnyDual} = _complex_dual_pow(z, p)
@inline Base.:^(z::Complex{T}, p::T) where {T<:_AnyDual} = _complex_dual_pow(z, p)
@inline Base.:^(z::T, p::Complex{T}) where {T<:_AnyDual} = _complex_dual_pow(z, p)

# Zero-overhead wrapper presenting `B` tangent arrays as an array of `NTuple{B,T}`
struct _BatchBroadcastArray{B,T,N,A<:AbstractArray{T,N}} <: AbstractArray{NTuple{B,T},N}
    arrays::NTuple{B,A}
    # Built with all its parameters (the default constructor leaves `T` and `N` unbound for no array)
    function _BatchBroadcastArray{B,T,N,A}(
            arrays::NTuple{B,A}) where {B,T,N,A<:AbstractArray{T,N}}
        return new{B,T,N,A}(arrays)
    end
end
Base.size(a::_BatchBroadcastArray) = size(@inbounds a.arrays[1])
Base.axes(a::_BatchBroadcastArray) = axes(@inbounds a.arrays[1])
Base.IndexStyle(::Type{<:_BatchBroadcastArray{B,T,N,A}}) where {B,T,N,A} = IndexStyle(A)
Base.@propagate_inbounds Base.getindex(a::_BatchBroadcastArray{B}, i::Int) where {B} = ntuple(
    b -> @inbounds(a.arrays[b][i]), Val(B))
Base.@propagate_inbounds Base.getindex(
a::_BatchBroadcastArray{B,T,N}, i::Vararg{Int,N}) where {B,T,N} = ntuple(
    b -> @inbounds(a.arrays[b][i...]), Val(B))
Base.@propagate_inbounds Base.getindex(
a::_BatchBroadcastArray{B,T,1}, i::Int) where {B,T} = ntuple(
    b -> @inbounds(a.arrays[b][i]), Val(B))

# Array of `_BatchDual` numbers for `getindex.(Ref(x), idx)` inside broadcast
struct _BatchDualArray{B,T,N,A<:AbstractArray,D<:AbstractArray} <: AbstractArray{T,N}
    x::A
    dxs::NTuple{B,D}
end
_bdual_eltype(::Val{B}, ::Type{T}) where {B,T<:AbstractFloat} = _BatchDual{B,T}
function _bdual_eltype(::Val{B}, ::Type{Complex{T}}) where {B,T<:AbstractFloat}
    Complex{
        _BatchDual{B,T}}
end
@inline function _BatchDualArray(::Val{B}, x::A,
        dxs::NTuple{B,AbstractArray}) where {B,V,N,A<:AbstractArray{V,N}}
    D = typeof(@inbounds dxs[1])
    return _BatchDualArray{B,_bdual_eltype(Val(B), V),N,A,D}(x, dxs)
end
Base.size(a::_BatchDualArray) = size(a.x)
Base.IndexStyle(::Type{<:_BatchDualArray{B,T,N,A}}) where {B,T,N,A} = IndexStyle(A)
Base.@propagate_inbounds Base.getindex(a::_BatchDualArray{B}, i::Int) where {B} = _mkbdual(
    Val(B), a.x[i], ntuple(b -> @inbounds(a.dxs[b][i]), Val(B)))
Base.@propagate_inbounds Base.getindex(
a::_BatchDualArray{B,T,N}, i::Vararg{Int,N}) where {B,T,N} = _mkbdual(
    Val(B), a.x[i...], ntuple(b -> @inbounds(a.dxs[b][i...]), Val(B)))
Base.@propagate_inbounds Base.getindex(
a::_BatchDualArray{B,T,1}, i::Int) where {B,T} = _mkbdual(
    Val(B), a.x[i], ntuple(b -> @inbounds(a.dxs[b][i]), Val(B)))

@inline _mkbdual(
::Val{B}, x::Real, dx::Tuple{S,Vararg{S,N}}) where {B,N,S<:Real} = _BatchDual(x, dx)
@inline _mkbdual(::Val{B}, x::Complex{<:AbstractFloat},
dx::Tuple{Complex{S},Vararg{Complex{S},N}}) where {B,N,S<:AbstractFloat} = Complex(
    _BatchDual(real(x), map(real, dx)), _BatchDual(imag(x), map(imag, dx)))
@inline _mkbdual(::Val{B}, x::Complex{<:AbstractFloat},
dx::Tuple{S,Vararg{S,N}}) where {B,N,S<:Real} = Complex(
    _BatchDual(real(x), dx), _BatchDual(imag(x), ntuple(_ -> zero(imag(x)), Val(B))))

@inline _pair_batch_duals(::Val{B}, ::Tuple{}, ::Tuple{}) where {B} = ()
@inline _pair_batch_duals(::Val{B}, xs::Tuple, ds::Tuple) where {B} = (
    _pair_batch_dual(Val(B), xs[1], ds[1]),
    _pair_batch_duals(Val(B), Base.tail(xs), Base.tail(ds))...)
@inline _pair_batch_dual(::Val{B}, x, ::Nothing) where {B} = x
@inline _pair_batch_dual(
::Val{B}, x::Real, dx::Tuple{S,Vararg{S,N}}) where {B,N,S<:Real} = _mkbdual(Val(B), x, dx)
@inline _pair_batch_dual(::Val{B}, x::Complex{<:AbstractFloat},
dx::Tuple{S,Vararg{S,N}}) where {B,N,S<:Number} = _mkbdual(Val(B), x, dx)
@inline _pair_batch_dual(::Val{B}, x::AbstractArray,
dx::TangentBatch{B,<:AbstractArray}) where {B} = _BatchDualArray(Val(B), x, dx.vals)

# Evaluate broadcast function on `_BatchDual` arguments, with native support for
# reverse-pass `_BwdSeeded` and `_BwdSeededMask` (enables single-pass fused Hessian broadcasts!)
@inline _eval_batch_op(f::F, args::Vararg{Any,N}) where {F,N} = f(args...)
@inline _eval_batch_op(::Type{T}, args::Vararg{Any,N}) where {T,N} = T(args...)
@inline @generated function _eval_batch_op(
        k::_Fused{Tree}, args::Vararg{Any,N}) where {Tree,N}
    ex(t::Int) = :(getfield(args, $t))
    function ex(t::Tuple)
        Expr(
            :call, :_eval_batch_op, :(getfield(fs, $(t[1]))), map(ex, Base.tail(t))...)
    end
    return Expr(:block, Expr(:meta, :inline), :(fs = getfield(k, :fs)), ex(Tree))
end
@inline function _eval_batch_op(
        b::_BwdSeeded{F,I}, dy_el, args::Vararg{Any,N}) where {F,I,N}
    if dy_el isa _BatchDual
        a = args[I]
        if a isa Real && _dual_base(args...) <: AbstractFloat
            T = typeof(float(a))
            res = b.f(_seed_real(Val(I), Val(1), args...)...)
            d = _extract_deriv(res, T)
            return dy_el * real(d)
        end
    end
    return _bwd_eval_arg(b.f, dy_el, Val(I), args...)
end
@inline function _eval_batch_op(
        b::_BwdSeededMask{F}, dy_el, args::Vararg{Any,N}) where {F,N}
    P = _dual_base(args...)
    if dy_el === nothing
        return P === Union{} ? nothing : zero(P)
    end
    if !(P <: AbstractFloat)
        xs = _nest_mask(P, b.mask, args)
        return dy_el * _extract_deriv(b.f(xs...), P)
    end
    res = b.f(_seed_mask(b.mask, Val(1), args...)...)
    d = _extract_deriv(res, typeof(float(_dual_primal(dy_el))))
    return convert(typeof(dy_el), dy_el * d)
end

struct _BatchDualKernel{B,F,Mask}
    f::F
end
@inline _batch_dual_kernel(::Val{B}, f::F, ::Val{Mask}) where {B,F,Mask} = _BatchDualKernel{
    B,F,Mask}(f)
@inline _batch_dual_kernel(::Val{B}, ::Type{T}, ::Val{Mask}) where {B,T,Mask} = _BatchDualKernel{
    B,Type{T},Mask}(T)

@inline function (k::_BatchDualKernel{B,F,Mask})(vals::Vararg{Any,M}) where {B,F,Mask,M}
    xs = _kernel_primals(Val(Mask), vals)
    ds = _kernel_tangents(Val(Mask), vals)
    return _eval_batch_op(k.f, _pair_batch_duals(Val(B), xs, ds)...)
end

const _BatchDualResult = Union{
    _BatchDual,Complex{<:_BatchDual},AbstractFloat,Complex{<:AbstractFloat}}

# Convert each active batched leaf tangent into a broadcastable operand yielding `NTuple{B,T}`
@inline _batch_bc_operand(
::Val{B}, d::TangentBatch{B,A}) where {B,T,N,A<:AbstractArray{T,N}} = _BatchBroadcastArray{
    B,T,N,A}(d.vals)
@inline _batch_bc_operand(::Val{B}, d::TangentBatch{B,<:Number}) where {B} = Ref(d.vals)
@inline _batch_bc_operand(
::Val{B}, d::TangentBatch{B,<:Base.RefValue{<:Number}}) where {B} = Ref(
    map(getindex, d.vals))
@inline _batch_bc_operand(
::Val{B}, d::TangentBatch{B,<:Base.RefValue{<:AbstractArray}}) where {B} = Ref(
    TangentBatch(map(getindex, d.vals)))
@inline function _batch_bc_operand(::Val{B}, d::TangentBatch{B,T}) where {B,T<:Tuple}
    return ntuple(k -> ntuple(b -> @inbounds(d.vals[b][k]), Val(B)), Val(fieldcount(T)))
end
@inline _batch_bc_operand(::Val{B}, d::TangentBatch{B}) where {B} = Ref(d)

@inline _batch_bc_operands(::Val{B}, ::Tuple{}) where {B} = ()
@inline _batch_bc_operands(::Val{B}, t::Tuple{Nothing,Vararg}) where {B} = _batch_bc_operands(
    Val(B), Base.tail(t))
@inline _batch_bc_operands(::Val{B}, t::Tuple) where {B} = (
    _batch_bc_operand(Val(B), t[1]), _batch_bc_operands(Val(B), Base.tail(t))...)

# Extract batched leaf tangents of a `Broadcasted` tree in `_flatten` order
@inline _bc_arg_tangent_batch(::Val{B}, a, ::Nothing) where {B} = nothing
@inline _bc_arg_tangent_batch(::Val{B}, ::_BC, ::Nothing) where {B} = nothing
@inline _bc_arg_tangent_batch(::Val{B}, a::_BC, d) where {B} = d
@inline _bc_arg_tangent_batch(::Val{B}, a, d) where {B} = _entry_tangent_batch(
    to_tangent_batch(Val(B), a, d))

@inline @generated function _bc_args_from_batch(
        ::Val{B}, args::A, d::TangentBatch{B,D}) where {B,A<:Tuple,D<:_BC}
    N = fieldcount(A)
    out = Any[]
    for k in 1:N
        Ak = fieldtype(A, k)
        tup = Expr(:tuple,
            (:(getfield(getfield(getfield(d.vals, $b), :args), $k)) for b in 1:B)...)
        if Ak <: _BC
            push!(out, :(TangentBatch($tup)))
        elseif _is_fwd_inactive(Ak)
            push!(out, :nothing)
        else
            push!(out,
                :(_bc_arg_tangent_batch(Val($B), getfield(args, $k), TangentBatch($tup))))
        end
    end
    return Expr(:tuple, out...)
end

@inline @generated function _bc_args_tuple_from_batch(
        ::Val{B}, args::A, d::TangentBatch{B,DT}) where {B,A<:Tuple,DT<:Tuple}
    N = fieldcount(A)
    out = Any[]
    for k in 1:N
        Ak = fieldtype(A, k)
        tup = Expr(:tuple, (:(getfield(getfield(d.vals, $b), $k)) for b in 1:B)...)
        if Ak <: _BC
            push!(out, :(TangentBatch($tup)))
        elseif _is_fwd_inactive(Ak)
            push!(out, :nothing)
        else
            push!(out,
                :(_bc_arg_tangent_batch(Val($B), getfield(args, $k), TangentBatch($tup))))
        end
    end
    return Expr(:tuple, out...)
end

@inline _bc_args_tuple_batch(::Val{B}, args::Tuple, ::Nothing) where {B} = map(
    Returns(nothing), args)
@inline _bc_args_tuple_batch(::Val{B}, args::Tuple, d::Tuple) where {B} = map(
    (a, da) -> _bc_arg_tangent_batch(Val(B), a, da), args, d)
@inline _bc_args_tuple_batch(
::Val{B}, args::Tuple, d::TangentBatch{B,<:Tuple}) where {B} = _bc_args_tuple_from_batch(
    Val(B), args, d)

@inline _bc_args_tangent_batch(::Val{B}, bc::_BC, ::Nothing) where {B} = map(
    Returns(nothing), bc.args)
@inline _bc_args_tangent_batch(::Val{B}, bc::_BC, d::StructTangent) where {B} = _bc_args_tuple_batch(
    Val(B), bc.args, getfield(d.fields, Base.fieldindex(_BC, :args)))
@inline _bc_args_tangent_batch(
::Val{B}, bc::_BC, d::TangentBatch{B,<:_BC}) where {B} = _bc_args_from_batch(
    Val(B), bc.args, d)

function _emit_flat_tangents_batch!(
        out::Vector{Any}, B::Int, @nospecialize(A), @nospecialize(D), a_ex, d_ex)
    N = fieldcount(A)
    for i in 1:N
        Ai = fieldtype(A, i)
        ai = :(getfield($a_ex, $i))
        Di = D === Nothing ? Nothing : fieldtype(D, i)
        di = D === Nothing ? :nothing : :(getfield($d_ex, $i))
        if Ai isa DataType && Ai <: _BC
            subA = fieldtype(Ai, :args)
            if Di === Nothing
                _emit_flat_tangents_batch!(
                    out, B, subA, Nothing, :(getfield($ai, :args)), :nothing)
            elseif Di isa DataType && Di <: StructTangent
                Flds = fieldtype(Di, :fields)
                args_idx = Base.fieldindex(_BC, :args)
                subD = fieldtype(Flds, args_idx)
                if subD === Nothing
                    _emit_flat_tangents_batch!(
                        out, B, subA, Nothing, :(getfield($ai, :args)), :nothing)
                elseif subD isa DataType && subD <: Tuple
                    _emit_flat_tangents_batch!(out, B, subA, subD, :(getfield($ai, :args)),
                        :(getfield(getfield($di, :fields), $args_idx)))
                elseif subD isa DataType && subD <: TangentBatch
                    # Convert TangentBatch{B, Tuple} into Tuple of TangentBatch{B}
                    subT = fieldtype(fieldtype(subD, :vals), 1)
                    if subT isa DataType && subT <: Tuple
                        sub_expr = :(_bc_args_tuple_from_batch(
                            Val($B), getfield($ai, :args),
                            getfield(getfield($di, :fields), $args_idx)))
                        sub_ds = Tuple{(_batch_slot_type(
                                            B, fieldtype(subA, k), fieldtype(subT, k))
                        for k in 1:fieldcount(subA))...}
                        _emit_flat_tangents_batch!(
                            out, B, subA, sub_ds, :(getfield($ai, :args)), sub_expr)
                    else
                        _emit_flat_tangents_batch!(
                            out, B, subA, Nothing, :(getfield($ai, :args)), :nothing)
                    end
                else
                    _emit_flat_tangents_batch!(
                        out, B, subA, Nothing, :(getfield($ai, :args)), :nothing)
                end
            elseif Di isa DataType && Di <: TangentBatch
                E = fieldtype(fieldtype(Di, :vals), 1)
                if E isa DataType && E <: _BC
                    subE = fieldtype(E, :args)
                    sub_expr = :(_bc_args_from_batch(Val($B), getfield($ai, :args), $di))
                    sub_ds = Tuple{(_batch_slot_type(
                                        B, fieldtype(subA, k), fieldtype(subE, k))
                    for k in 1:fieldcount(subA))...}
                    _emit_flat_tangents_batch!(
                        out, B, subA, sub_ds, :(getfield($ai, :args)), sub_expr)
                else
                    _emit_flat_tangents_batch!(
                        out, B, subA, Nothing, :(getfield($ai, :args)), :nothing)
                end
            else
                _emit_flat_tangents_batch!(
                    out, B, subA, Nothing, :(getfield($ai, :args)), :nothing)
            end
        else
            push!(out,
                Di === Nothing ? :nothing : :(_bc_arg_tangent_batch(Val($B), $ai, $di)))
        end
    end
    return out
end

function _batch_slot_type(B::Int, @nospecialize(Ak), @nospecialize(Dk))
    (Ak isa DataType && Ak <: _BC) && return TangentBatch{B,Dk}
    _is_fwd_inactive(Ak) && return Nothing
    return TangentBatch{B,Dk}
end

@inline @generated function _flat_tangents_batch(
        ::Val{B}, args::A, d::D) where {B,A<:Tuple,D<:Tuple}
    out = Any[]
    _emit_flat_tangents_batch!(out, B, A, D, :args, :d)
    return Expr(:tuple, out...)
end

function _any_f_tangent_batch_type(@nospecialize(T), @nospecialize(D))::Bool
    D === Nothing && return false
    (T isa DataType && T <: _BC) || return false
    if D isa DataType && D <: TangentBatch
        ValsT = fieldtype(D, :vals)
        (ValsT isa DataType && ValsT <: Tuple && fieldcount(ValsT) >= 1) || return true
        return _any_f_tangent_batch_type(T, fieldtype(ValsT, 1))
    end
    A = fieldtype(T, :args)
    if D isa DataType && D <: StructTangent
        Flds = fieldtype(D, :fields)
        (Flds isa DataType && Flds <: Tuple && Base.isconcretetype(Flds)) || return true
        fieldtype(Flds, Base.fieldindex(_BC, :f)) !== Nothing && return true
        DA = fieldtype(Flds, Base.fieldindex(_BC, :args))
        DA === Nothing && return false
        if DA isa DataType && DA <: TangentBatch
            ValsT = fieldtype(DA, :vals)
            (ValsT isa DataType && ValsT <: Tuple && fieldcount(ValsT) >= 1) || return true
            DA = fieldtype(ValsT, 1)
        end
    elseif D isa DataType && D <: _BC
        FT = fieldtype(T, :f)
        DFT = fieldtype(D, :f)
        if DFT !== Nothing && !(Base.isconcretetype(FT) ? _is_fwd_inactive(FT) : FT <: Type)
            return true
        end
        DA = fieldtype(D, :args)
    else
        return false
    end
    (A isa DataType && A <: Tuple && Base.isconcretetype(A) &&
     DA isa DataType && DA <: Tuple && Base.isconcretetype(DA)) || return true
    for i in 1:min(fieldcount(A), fieldcount(DA))
        _any_f_tangent_batch_type(fieldtype(A, i), fieldtype(DA, i)) && return true
    end
    return false
end

@inline @generated function _any_f_tangent_batch(a::T, d::D) where {T,D}
    return _any_f_tangent_batch_type(T, D)
end

@inline _has_batch_host_array() = false
@inline _has_batch_host_array(::Nothing, rest...) = _has_batch_host_array(rest...)
@inline _has_batch_host_array(d::TangentBatch{B,T}, rest...) where {B,T} = _is_host_array(
    _bc_eltype_type(T)) || _has_batch_host_array(rest...)
@inline _bc_eltype_type(::Type{T}) where {T<:AbstractArray} = eltype(T)
@inline _bc_eltype_type(::Type{Base.RefValue{T}}) where {T} = T
@inline _bc_eltype_type(::Type{T}) where {T} = T

@inline @generated function _store_batch_deriv!(dys::NTuple{B,Any}, I, r) where {B}
    return Expr(:block,
        (:(@inbounds getfield(dys, $b)[I] = _bdual_deriv(r, $b)) for b in 1:B)...,
        :nothing)
end

@inline function _broadcast_loop_batch!(
        ::Val{B}, y, dys::NTuple{B,Any}, kbc::_BC) where {B}
    p = Base.Broadcast.preprocess(y, kbc)
    @inbounds @simd for I in eachindex(p)
        r = p[I]
        y[I] = _bdual_val(r)
        _store_batch_deriv!(dys, I, r)
    end
    return nothing
end

# Check if a flattened CPU broadcast can run via single-pass `_BatchDualKernel`
@inline function _try_batch_dual_bc(
        ::Val{B}, bc::_BC{S}, d) where {B,S}
    _any_f_tangent_batch(bc, d) && return nothing
    flat = _flatten(bc)
    dargs = _flat_tangents_batch(Val(B), bc.args, _bc_args_tangent_batch(Val(B), bc, d))
    _has_batch_host_array(dargs...) && return nothing
    mask = _tangent_mask(dargs)
    k = _batch_dual_kernel(Val(B), flat.f, mask)
    bops = _batch_bc_operands(Val(B), dargs)
    T = Base.promote_op(k, map(_bc_eltype, flat.args)..., map(_bc_eltype, bops)...)
    if T <: _BatchDualResult && T !== Union{}
        return _BC{S}(k, (flat.args..., bops...), flat.axes)
    end
    return nothing
end

# Per-lane fallback for non-DefaultArrayStyle (GPU, StaticArrays, structured matrices) or non-`_BatchDual` kernels.
# Primal `bc` is materialized ONCE; derivatives run via `_ScalarDual` GPU-safe kernels (zero scalar indexing).
@inline function _jvp_materialize_lanes(::Val{B}, bc::_BC, d) where {B}
    y = Base.Broadcast.materialize(bc)
    dys = ntuple(Val(B)) do b
        kbc_b = Base.Broadcast.instantiate(_kernel_broadcast(bc, _lane(d, b)))
        to_tangent(y, _broadcast_deriv(kbc_b))
    end
    return (y, TangentBatch(dys))
end

@inline function _buffered_broadcast_const(w::Val{B}, y, ibc) where {B}
    T = eltype(y)
    dys = ntuple(_ -> similar(ibc, T), w)
    _broadcast_loop_batch!(w, y, dys, ibc)
    _check_const_write(dys...)
    return ((y, nothing), (nothing, nothing))
end

@inline function jvp_batch(w::Val{B}, ::typeof(_buffered_broadcast),
        xs::Tuple{Stack,_BC}, dxs::Tuple) where {B}
    s, bc = xs
    ds, d = dxs
    kbc = _try_batch_dual_bc(w, bc, d)
    if kbc === nothing
        y, dy = _jvp_materialize_batch(w, bc, d)
        if ds === nothing
            dy === nothing || _check_const_write(dy.vals...)
            return ((y, nothing), (nothing, nothing))
        end
        return ((y, nothing), (dy, nothing))
    end
    ibc = Base.Broadcast.instantiate(kbc)
    yb = _broadcast_buffer(s, ibc)
    ds === nothing && return _buffered_broadcast_const(w, yb, ibc)
    dys = ntuple(b -> _broadcast_buffer(_lane(ds, b), ibc), Val(B))
    _broadcast_loop_batch!(w, yb, dys, ibc)
    return ((yb, nothing), (TangentBatch(dys), nothing))
end

@inline function _jvp_materialize_batch(
        ::Val{B}, bc::_BC{Base.Broadcast.Style{Tuple}}, d) where {B}
    d === nothing && return (Base.Broadcast.materialize(bc), nothing)
    y, d1 = _jvp_materialize(bc, _lane(d, 1))
    d1 === nothing && return (y, nothing)
    rest = ntuple(i -> _jvp_materialize(bc, _lane(d, i + 1))[2], Val(B - 1))
    return (y, _pack_batch(y, d1, rest))
end

@inline function _jvp_materialize_batch(
        ::Val{B}, bc::_BC{Base.Broadcast.DefaultArrayStyle{0}}, d) where {B}
    d === nothing && return (Base.Broadcast.materialize(bc), nothing)
    R = Base.Broadcast.combine_eltypes(bc.f, bc.args)
    if isconcretetype(R) && _is_fwd_inactive(R)
        return (Base.Broadcast.materialize(bc), nothing)
    end
    kbc = _try_batch_dual_bc(Val(B), bc, d)
    if kbc !== nothing
        r = Base.Broadcast.instantiate(kbc)[CartesianIndex()]
        return (_bdual_val(r), TangentBatch(ntuple(b -> _bdual_deriv(r, b), Val(B))))
    end
    y, d1 = _jvp_materialize(bc, _lane(d, 1))
    d1 === nothing && return (y, nothing)
    rest = ntuple(i -> _jvp_materialize(bc, _lane(d, i + 1))[2], Val(B - 1))
    return (y, _pack_batch(y, d1, rest))
end

@inline function _jvp_materialize_batch(
        ::Val{B}, bc::_BC{Base.Broadcast.DefaultArrayStyle{N}}, d) where {B,N}
    d === nothing && return (Base.Broadcast.materialize(bc), nothing)
    R = Base.Broadcast.combine_eltypes(bc.f, bc.args)
    if isconcretetype(R) && _is_fwd_inactive(R)
        return (Base.Broadcast.materialize(bc), nothing)
    end
    if isconcretetype(R) && R <: Number
        kbc = _try_batch_dual_bc(Val(B), bc, d)
        if kbc !== nothing
            ikbc = Base.Broadcast.instantiate(kbc)
            y = similar(ikbc, R)
            dys = ntuple(_ -> similar(ikbc, R), Val(B))
            _broadcast_loop_batch!(Val(B), y, dys, ikbc)
            return (y, TangentBatch(dys))
        end
    end
    return _jvp_materialize_lanes(Val(B), bc, d)
end

@inline function _jvp_materialize_batch(::Val{B}, bc::_BC, d) where {B}
    d === nothing && return (Base.Broadcast.materialize(bc), nothing)
    R = Base.Broadcast.combine_eltypes(bc.f, bc.args)
    if isconcretetype(R) && _is_fwd_inactive(R)
        return (Base.Broadcast.materialize(bc), nothing)
    end
    return _jvp_materialize_lanes(Val(B), bc, d)
end

@inline jvp_batch(::Val{B}, ::typeof(Base.Broadcast.materialize),
xs::Tuple{_BC}, dxs::Tuple) where {B} = _jvp_materialize_batch(Val(B), xs[1], dxs[1])
@inline jvp_batch(::Val{B}, ::typeof(Base.Broadcast.materialize),
xs::Tuple{Any}, dxs::Tuple) where {B} = (xs[1], dxs[1])
@inline jvp_batch(::Val{B}, ::typeof(copy),
xs::Tuple{_BC}, dxs::Tuple) where {B} = _jvp_materialize_batch(Val(B), xs[1], dxs[1])

# Unalias a `_BatchBroadcastArray` against each lane's destination
@inline _unalias_batch_op(dest, ddest_vals::NTuple{B,Any}, op) where {B} = op
@inline function _unalias_batch_op(
        dest, ddest_vals::NTuple{B,Any}, op::_BatchBroadcastArray{B}) where {B}
    arrs = ntuple(
        b -> Base.Broadcast.broadcast_unalias(
            @inbounds(ddest_vals[b]), @inbounds(op.arrays[b])),
        Val(B))
    A = typeof(@inbounds arrs[1])
    return _BatchBroadcastArray{B,eltype(A),ndims(A),A}(arrs)
end
@inline _batch_kernel_nprimals(::_BatchDualKernel{B,F,Mask}) where {B,F,Mask} = Val(
    length(Mask))
@inline @generated function _unalias_batch_kbc_args(
        ::Val{B}, ::Val{M}, dest, ddest_vals::NTuple{B,Any}, args::A) where {B,M,A<:Tuple}
    N = fieldcount(A)
    return Expr(:tuple,
        (i <= M ? :(Base.Broadcast.broadcast_unalias(dest, getfield(args, $i))) :
         :(_unalias_batch_op(dest, ddest_vals, getfield(args, $i))) for i in 1:N)...)
end

@inline function jvp_batch(::Val{B}, ::typeof(Base.Broadcast.materialize!),
        xs::Tuple{AbstractArray,_BC}, dxs::Tuple) where {B}
    dest, bc = xs
    ddest, d = dxs
    if d === nothing
        Base.Broadcast.materialize!(dest, bc)
        if ddest !== nothing
            ntuple(
                b -> fill!(@inbounds(ddest.vals[b]), zero(eltype(@inbounds(ddest.vals[b])))),
                Val(B))
        end
        return (dest, ddest)
    end
    if ddest === nothing
        _is_fwd_inactive(typeof(dest)) &&
            return (Base.Broadcast.materialize!(dest, bc), nothing)
        # The derivative is computed apart, and must be zero
        dtmp = zero_tangent_batch(Val(B), dest)
        jvp_batch(Val(B), Base.Broadcast.materialize!, xs, (dtmp, d))
        _check_const_write(dtmp)
        return (dest, nothing)
    end
    style = Base.Broadcast.combine_styles(dest, bc)
    _run_broadcast_batch!(Val(B), style, dest, ddest, bc, d)
    return (dest, ddest)
end
@inline function jvp_batch(::Val{B}, ::typeof(Base.Broadcast.materialize!),
        xs::Tuple{AbstractArray,Any}, dxs::Tuple) where {B}
    return jvp_batch(Val(B), Base.Broadcast.materialize!,
        (xs[1], Base.Broadcast.broadcasted(identity, xs[2])),
        (dxs[1],
            dxs[2] === nothing ? nothing :
            StructTangent{_BC}((nothing, nothing, (dxs[2],), nothing))))
end

# CPU single-pass in-place fused broadcast
@inline function _run_broadcast_batch!(::Val{B}, ::Base.Broadcast.DefaultArrayStyle,
        dest, ddest::TangentBatch{B}, bc::_BC, d) where {B}
    kbc = _try_batch_dual_bc(Val(B), bc, d)
    if kbc !== nothing
        args = _unalias_batch_kbc_args(
            Val(B), _batch_kernel_nprimals(kbc.f), dest, ddest.vals, kbc.args)
        ikbc = Base.Broadcast.instantiate(
            _BC{Base.Broadcast.DefaultArrayStyle{ndims(dest)}}(kbc.f, args, axes(dest)))
        _broadcast_loop_batch!(Val(B), dest, ddest.vals, ikbc)
        return nothing
    end
    _run_broadcast_batch_lanes!(Val(B), dest, ddest, bc, d)
    return nothing
end

# GPU / non-DefaultArrayStyle in-place broadcast: write all `B` derivatives FIRST
# (still reading old `dest` if `dest` appears in `bc`), then mutate primal `dest` ONCE!
@inline function _run_broadcast_batch!(
        ::Val{B}, style, dest, ddest::TangentBatch{B}, bc::_BC, d) where {B}
    _run_broadcast_batch_lanes!(Val(B), dest, ddest, bc, d)
    return nothing
end
@inline function _run_broadcast_batch_lanes!(
        ::Val{B}, dest, ddest::TangentBatch{B}, bc::_BC, d) where {B}
    ntuple(Val(B)) do b
        db = @inbounds ddest.vals[b]
        kbc_b = _kernel_broadcast(bc, _lane(d, b))
        args_b = map(a -> Base.Broadcast.broadcast_unalias(db, a), kbc_b.args)
        Base.Broadcast.materialize!(
            db, Base.Broadcast.broadcasted(_KernelDeriv(kbc_b.f), args_b...))
    end
    Base.Broadcast.materialize!(dest, bc)
    return nothing
end

@inline _bc_unpack_tuple_batch(::Val{B}, ::Nothing) where {B} = nothing
@inline _bc_unpack_tuple_batch(::Val{B}, t::Tuple) where {B} = t
@inline @generated function _bc_unpack_tuple_batch(
        ::Val{B}, tb::TangentBatch{B,T}) where {B,T<:Tuple}
    N = fieldcount(T)
    elems = Any[]
    for i in 1:N
        FT = fieldtype(T, i)
        if FT === Nothing
            push!(elems, :nothing)
        else
            lanes = [:(getfield(getfield(tb.vals, $b), $i)) for b in 1:B]
            push!(elems, :(TangentBatch($(Expr(:tuple, lanes...)))))
        end
    end
    return Expr(:tuple, elems...)
end

@generated function _bc_fused_rev_batch!(
        ::Val{B}, dargs::D, ddargs::DD, dy::DY, ddy::DDY, f::F, flat_args::A,
        dflat_args::DA) where {
        B,D<:Tuple,DD,DY<:AbstractArray,DDY,F<:_Fused,A<:Tuple,DA}
    N = fieldcount(A)
    act_mask = ntuple(i -> fieldtype(D, i) !== Nothing, N)
    init_stmts = Expr[]
    elem_exprs = Any[]
    dedup_elem_exprs = Any[]
    arr_types = Type[DY]
    accum_stmts = Expr[]
    dedup_accum_stmts = Expr[]
    fin_stmts = Expr[]
    ret_elems = Any[]
    dret_elems = Any[]

    act_in_arrs = Int[]
    act_out_arrs = Int[]
    for i in 1:N
        AT = fieldtype(A, i)
        DAT = DA === Nothing ? Nothing : fieldtype(DA, i)
        if AT <: AbstractArray && eltype(AT) <: AbstractFloat && DAT <: TangentBatch &&
           fieldtype(fieldtype(DAT, :vals), 1) <: AbstractArray &&
           eltype(fieldtype(fieldtype(DAT, :vals), 1)) <: Real
            push!(act_in_arrs, i)
        end
        DT = fieldtype(D, i)
        DDT = DD === Nothing ? Nothing : fieldtype(DD, i)
        if DT <: AbstractArray && DDT <: TangentBatch &&
           fieldtype(fieldtype(DDT, :vals), 1) <: AbstractArray
            push!(act_out_arrs, i)
        end
    end
    can_dedup = length(act_in_arrs) >= 2 || length(act_out_arrs) >= 2
    first_in = isempty(act_in_arrs) ? 0 : act_in_arrs[1]
    first_out = isempty(act_out_arrs) ? 0 : act_out_arrs[1]

    dy_ex = if DDY <: TangentBatch
        DLT = fieldtype(fieldtype(DDY, :vals), 1)
        push!(arr_types, DLT)
        push!(init_stmts, :(ddy_vals = ddy.vals))
        dels = [:(@inbounds getfield(ddy_vals, $b)[idx]) for b in 1:B]
        :(_BatchDual(@inbounds(dy[idx]), $(Expr(:tuple, dels...))))
    else
        :(@inbounds dy[idx])
    end

    for i in 1:N
        AT = fieldtype(A, i)
        DAT = DA === Nothing ? Nothing : fieldtype(DA, i)
        if AT <: AbstractArray
            asym = Symbol(:a_, i)
            push!(init_stmts, :($asym = getfield(flat_args, $i)))
            push!(arr_types, AT)
            if eltype(AT) <: AbstractFloat && DAT <: TangentBatch &&
               fieldtype(fieldtype(DAT, :vals), 1) <: AbstractArray &&
               eltype(fieldtype(fieldtype(DAT, :vals), 1)) <: Real
                LT = fieldtype(fieldtype(DAT, :vals), 1)
                push!(arr_types, LT)
                dasym = Symbol(:da_src_, i)
                push!(init_stmts, :($dasym = getfield(dflat_args, $i).vals))
                dels = [:(@inbounds getfield($dasym, $b)[idx]) for b in 1:B]
                push!(elem_exprs,
                    :(_BatchDual(@inbounds($asym[idx]), $(Expr(:tuple, dels...)))))
                push!(dedup_elem_exprs, :x_shared)
            else
                push!(elem_exprs, :(@inbounds $asym[idx]))
                push!(dedup_elem_exprs, :(@inbounds $asym[idx]))
            end
        elseif AT <: Base.RefValue
            if eltype(AT) <: AbstractFloat && DAT <: TangentBatch &&
               fieldtype(fieldtype(DAT, :vals), 1) <: Base.RefValue &&
               eltype(fieldtype(fieldtype(DAT, :vals), 1)) <: Real
                rsym = Symbol(:r_, i)
                dels = [:(getfield(getfield(dflat_args, $i).vals, $b)[]) for b in 1:B]
                push!(init_stmts,
                    :($rsym = _BatchDual(
                        getfield(flat_args, $i)[], $(Expr(:tuple, dels...)))))
                push!(elem_exprs, rsym)
                push!(dedup_elem_exprs, rsym)
            else
                ex = :(_bc_elem(getfield(flat_args, $i), idx))
                push!(elem_exprs, ex)
                push!(dedup_elem_exprs, ex)
            end
        elseif AT <: AbstractFloat && DAT <: TangentBatch &&
               fieldtype(fieldtype(DAT, :vals), 1) <: Real
            ssym = Symbol(:s_, i)
            push!(init_stmts,
                :($ssym = _BatchDual(
                    getfield(flat_args, $i), getfield(dflat_args, $i).vals)))
            push!(elem_exprs, ssym)
            push!(dedup_elem_exprs, ssym)
        else
            ex = :(_bc_elem(getfield(flat_args, $i), idx))
            push!(elem_exprs, ex)
            push!(dedup_elem_exprs, ex)
        end

        DT = fieldtype(D, i)
        DDT = DD === Nothing ? Nothing : fieldtype(DD, i)
        if DT === Nothing
            push!(ret_elems, :nothing)
            push!(dret_elems, :nothing)
        elseif DT <: AbstractArray
            dsym = Symbol(:da_, i)
            gsym = Symbol(:g_, i)
            push!(init_stmts, :($dsym = getfield(dargs, $i)))
            push!(arr_types, DT)
            push!(accum_stmts, :($gsym = getfield(gs, $i)))
            push!(accum_stmts,
                :(@inbounds $dsym[idx] += convert(eltype($dsym), _bdual_val($gsym))))
            push!(ret_elems, dsym)
            if DDT <: TangentBatch && fieldtype(fieldtype(DDT, :vals), 1) <: AbstractArray
                DLT = fieldtype(fieldtype(DDT, :vals), 1)
                DET = eltype(DLT)
                push!(arr_types, DLT)
                ddsym = Symbol(:dda_, i)
                push!(init_stmts, :($ddsym = getfield(ddargs, $i).vals))
                push!(accum_stmts,
                    :(for b in 1:($B)
                        @inbounds $ddsym[b][idx] += convert($DET, _bdual_deriv($gsym, b))
                    end))
                push!(dret_elems, :(getfield(ddargs, $i)))
            else
                cw = :(for b in 1:($B)
                    !_is_zero_deriv(_bdual_deriv($gsym, b)) && _throw_const_write()
                end)
                push!(accum_stmts, cw)
                push!(dedup_accum_stmts, :($gsym = getfield(gs, $i)))
                push!(dedup_accum_stmts,
                    :(@inbounds $dsym[idx] += convert(eltype($dsym), _bdual_val($gsym))))
                push!(dedup_accum_stmts, cw)
                push!(dret_elems, :nothing)
            end
        elseif DT <: Base.RefValue
            dsym = Symbol(:dr_, i)
            ssym = Symbol(:sr_, i)
            gsym = Symbol(:g_, i)
            ET = eltype(DT)
            push!(init_stmts, :($dsym = getfield(dargs, $i)))
            push!(init_stmts, :($ssym = zero($ET)))
            for target in (accum_stmts, dedup_accum_stmts)
                push!(target, :($gsym = getfield(gs, $i)))
                push!(target, :($ssym += convert($ET, _bdual_val($gsym))))
            end
            push!(fin_stmts, :($dsym[] += $ssym))
            push!(ret_elems, dsym)
            if DDT <: TangentBatch && fieldtype(fieldtype(DDT, :vals), 1) <: Base.RefValue
                DET = eltype(fieldtype(fieldtype(DDT, :vals), 1))
                for b in 1:B
                    ddsym = Symbol(:ddr_, i, :_, b)
                    dssym = Symbol(:dsr_, i, :_, b)
                    push!(init_stmts,
                        :($ddsym = getfield(getfield(ddargs, $i).vals, $b)))
                    push!(init_stmts, :($dssym = zero($DET)))
                    for target in (accum_stmts, dedup_accum_stmts)
                        push!(target, :($dssym += convert($DET, _bdual_deriv($gsym, $b))))
                    end
                    push!(fin_stmts, :($ddsym[] += $dssym))
                end
                push!(dret_elems, :(getfield(ddargs, $i)))
            else
                push!(dret_elems, :nothing)
            end
        else
            ssym = Symbol(:sn_, i)
            gsym = Symbol(:g_, i)
            push!(init_stmts, :($ssym = getfield(dargs, $i)))
            for target in (accum_stmts, dedup_accum_stmts)
                push!(target, :($gsym = getfield(gs, $i)))
                push!(target, :($ssym += convert($DT, _bdual_val($gsym))))
            end
            push!(ret_elems, ssym)
            dsyms = Symbol[]
            if DDT <: TangentBatch
                DET = fieldtype(fieldtype(DDT, :vals), 1)
                for b in 1:B
                    dssym = Symbol(:dsn_, i, :_, b)
                    push!(init_stmts,
                        :($dssym = getfield(getfield(ddargs, $i).vals, $b)))
                    for target in (accum_stmts, dedup_accum_stmts)
                        push!(target, :($dssym += convert($DET, _bdual_deriv($gsym, $b))))
                    end
                    push!(dsyms, dssym)
                end
            else
                for b in 1:B
                    dssym = Symbol(:dsn_, i, :_, b)
                    push!(init_stmts, :($dssym = zero($DT)))
                    for target in (accum_stmts, dedup_accum_stmts)
                        push!(target, :($dssym += convert($DT, _bdual_deriv($gsym, $b))))
                    end
                    push!(dsyms, dssym)
                end
            end
            push!(dret_elems, :(TangentBatch($(Expr(:tuple, dsyms...)))))
        end
    end

    use_linear = all(T -> IndexStyle(T) === IndexLinear(), arr_types)
    iter_ex = use_linear ? :(eachindex(IndexLinear(), dy)) : :(CartesianIndices(axes(dy)))
    call_ex = Expr(
        :call, :_fused_pullback_kernel, :f, :(Val{$act_mask}()), dy_ex, elem_exprs...)
    gen_loop = quote
        @inbounds for idx in $iter_ex
            gs = $call_ex
            $(accum_stmts...)
        end
    end
    loop_ex = if can_dedup
        conds = Expr[]
        for k in act_in_arrs[2:end]
            push!(conds, :($(Symbol(:a_, k)) === $(Symbol(:a_, first_in))))
            push!(conds, :($(Symbol(:da_src_, k)) === $(Symbol(:da_src_, first_in))))
        end
        for k in act_out_arrs[2:end]
            push!(conds, :($(Symbol(:da_, k)) === $(Symbol(:da_, first_out))))
            push!(conds, :($(Symbol(:dda_, k)) === $(Symbol(:dda_, first_out))))
        end
        cond_ex = foldl((a, b) -> :($a && $b), conds)
        dedup_in_stmt = if first_in == 0
            :nothing
        else
            dels = [:(@inbounds getfield($(Symbol(:da_src_, first_in)), $b)[idx])
                    for b in 1:B]
            :(x_shared = _BatchDual(
                @inbounds($(Symbol(:a_, first_in))[idx]), $(Expr(:tuple, dels...))))
        end
        dedup_call = Expr(:call, :_fused_pullback_kernel, :f, :(Val{$act_mask}()), dy_ex,
            dedup_elem_exprs...)
        dedup_out_stmts = Expr[]
        if first_out != 0
            gsum = foldl((a, b) -> :($a + $b), (:(getfield(gs, $k)) for k in act_out_arrs))
            dsym0 = Symbol(:da_, first_out)
            ddsym0 = Symbol(:dda_, first_out)
            DET0 = eltype(fieldtype(fieldtype(fieldtype(DD, first_out), :vals), 1))
            push!(dedup_out_stmts, :(g_tot = $gsum))
            push!(dedup_out_stmts,
                :(@inbounds $dsym0[idx] += convert(eltype($dsym0), _bdual_val(g_tot))))
            push!(dedup_out_stmts,
                :(for b in 1:($B)
                    @inbounds $ddsym0[b][idx] += convert($DET0, _bdual_deriv(g_tot, b))
                end))
        end
        quote
            if $cond_ex
                @inbounds for idx in $iter_ex
                    $dedup_in_stmt
                    gs = $dedup_call
                    $(dedup_out_stmts...)
                    $(dedup_accum_stmts...)
                end
            else
                $gen_loop
            end
        end
    else
        gen_loop
    end
    return Expr(:block,
        init_stmts...,
        loop_ex,
        fin_stmts...,
        :(($(Expr(:tuple, ret_elems...)), $(Expr(:tuple, dret_elems...)))))
end

@inline function jvp_batch(::Val{B}, ::typeof(_bc_fused_rev_prim!),
        xs::Tuple{Tuple,AbstractArray,_Fused,Tuple}, dxs::Tuple) where {B}
    dargs, dy, f, flat_args = xs
    ddargs_raw, ddy, _, dflat_args_raw = dxs
    if ddargs_raw === nothing && ddy === nothing && dflat_args_raw === nothing
        return (_bc_fused_rev!(dargs, dy, f, flat_args), nothing)
    end
    ddargs = _bc_unpack_tuple_batch(Val(B), ddargs_raw)
    dflat_args = _bc_unpack_tuple_batch(Val(B), dflat_args_raw)
    return _bc_fused_rev_batch!(Val(B), dargs, ddargs, dy, ddy, f, flat_args, dflat_args)
end

@inline function jvp_batch(
        ::Val{B}, ::typeof(map), xs::Tuple{Any,AbstractArray}, dxs::Tuple) where {B}
    bc = Base.Broadcast.broadcasted(xs[1], xs[2])
    return _jvp_materialize_batch(
        Val(B), bc, StructTangent{_BC}((nothing, dxs[1], (dxs[2],), nothing)))
end
@inline function jvp_batch(::Val{B}, ::typeof(map!),
        xs::Tuple{Any,AbstractArray,AbstractArray,Vararg{AbstractArray}},
        dxs::Tuple) where {B}
    f, dest = xs
    df, ddest = dxs
    srcs, dsrcs = Base.tail(Base.tail(xs)), Base.tail(Base.tail(dxs))
    all(a -> axes(a) == axes(dest), srcs) ||
        _throw_unsupported_forward("`map!` over arrays of different axes")
    d = df === nothing && all(isnothing, dsrcs) ? nothing :
        StructTangent{_BC}((nothing, df, dsrcs, nothing))
    return jvp_batch(Val(B), Base.Broadcast.materialize!,
        (dest, Base.Broadcast.broadcasted(f, srcs...)), (ddest, d))
end

#=============================================================================
 7. Reductions (`sum`, `prod`, `maximum`, `minimum`, `mapreduce`, `extrema`)
=============================================================================#

@inline function _reduce_batch_duals(::Val{B}, op, bc, nt::NamedTuple) where {B}
    if haskey(nt, :dims) && !(nt.dims isa Colon)
        rs = mapreduce(identity, op, Base.Broadcast.materialize(bc); nt...)
        y = map(_bdual_val, rs)
        dys = ntuple(b -> map(e -> _bdual_deriv(e, b), rs), Val(B))
        return (y, TangentBatch(dys))
    end
    r = mapreduce(identity, op, bc; nt...)
    return (_bdual_val(r), TangentBatch(ntuple(b -> _bdual_deriv(r, b), Val(B))))
end

@inline function _batch_dual_init(::Val{B}, nt::NamedTuple) where {B}
    (haskey(nt, :init) && nt.init isa AbstractFloat) || return nt
    z = zero(nt.init)
    return merge(nt, (init = _BatchDual{B,typeof(z)}(nt.init, ntuple(_ -> z, Val(B))),))
end

@inline function _jvp_mapreduce_batch(
        ::Val{B}, f, df, op, x, dx, nt::NamedTuple) where {B}
    if df === nothing && !is_gpu_array(x) && !_has_batch_host_array(dx)
        mask = _tangent_mask((dx,))
        k = _batch_dual_kernel(Val(B), f, mask)
        bops = _batch_bc_operands(Val(B), (dx,))
        T = Base.promote_op(k, _bc_eltype(x), map(_bc_eltype, bops)...)
        if T <: _BatchDualResult && T !== Union{}
            bc = Base.Broadcast.instantiate(Base.Broadcast.broadcasted(k, x, bops...))
            # Base types the result of a reduction after `init`, and `FastMath` operators have no dual method. New
            # names in another function: reassigning `op` or `nt` here would make them unstable
            return _reduce_batch_duals(
                Val(B), _plain_op(op), bc, _batch_dual_init(Val(B), nt))
        end
    end
    y, d1 = _jvp_mapreduce(f, _lane(df, 1), op, x, _lane(dx, 1), nt)
    d1 === nothing && return (y, nothing)
    rest = ntuple(
        i -> _jvp_mapreduce(f, _lane(df, i + 1), op, x, _lane(dx, i + 1), nt)[2],
        Val(B - 1))
    return (y, _pack_batch(y, d1, rest))
end

@inline function _jvp_mapreduce_batch(::Val{B}, f::Base.ExtremaMap, df,
        ::typeof(Base._extrema_rf), x, dx, nt::NamedTuple) where {B}
    return _jvp_extrema_batch(
        Val(B), f.f, tangent_getfield_batch(Val(B), f.f, df, :f), x, dx, nt)
end

@inline _bextrema_val(t::Tuple{Any,Any}) = (_bdual_val(t[1]), _bdual_val(t[2]))
@inline _bextrema_deriv(t::Tuple{Any,Any}, b::Int) = (
    _bdual_deriv(t[1], b), _bdual_deriv(t[2], b))

@inline function _jvp_extrema_batch(::Val{B}, f, df, x, dx, nt::NamedTuple) where {B}
    if df === nothing && !is_gpu_array(x) && !_has_batch_host_array(dx)
        mask = _tangent_mask((dx,))
        k = _batch_dual_kernel(Val(B), f, mask)
        bops = _batch_bc_operands(Val(B), (dx,))
        T = Base.promote_op(k, _bc_eltype(x), map(_bc_eltype, bops)...)
        if T <: _BatchDualResult && T !== Union{}
            bc = Base.Broadcast.instantiate(Base.Broadcast.broadcasted(k, x, bops...))
            if haskey(nt, :dims) && !(nt.dims isa Colon)
                rs = extrema(Base.Broadcast.materialize(bc); nt...)
                y = map(_bextrema_val, rs)
                dys = ntuple(b -> map(e -> _bextrema_deriv(e, b), rs), Val(B))
                return (y, TangentBatch(dys))
            end
            r = extrema(bc; nt...)
            return (_bextrema_val(r),
                TangentBatch(ntuple(b -> _bextrema_deriv(r, b), Val(B))))
        end
    end
    y, d1 = _jvp_extrema(f, _lane(df, 1), x, _lane(dx, 1), nt)
    d1 === nothing && return (y, nothing)
    rest = ntuple(
        i -> _jvp_extrema(f, _lane(df, i + 1), x, _lane(dx, i + 1), nt)[2], Val(B - 1))
    return (y, _pack_batch(y, d1, rest))
end

@inline function jvp_batch(
        ::Val{B}, ::typeof(sum), xs::Tuple{_NumArray}, dxs::Tuple) where {B}
    y = sum(xs[1])
    dx = dxs[1]
    dx === nothing && return (y, nothing)
    return (y, TangentBatch(ntuple(b -> sum(@inbounds(dx.vals[b])), Val(B))))
end
@inline jvp_batch(
::Val{B}, ::typeof(sum), xs::Tuple{Any,_NumArray}, dxs::Tuple) where {B} = _jvp_mapreduce_batch(
    Val(B), xs[1], dxs[1], Base.add_sum, xs[2], dxs[2], (;))
@inline function jvp_batch(::Val{B}, ::typeof(Core.kwcall),
        xs::Tuple{NamedTuple,typeof(sum),_NumArray}, dxs::Tuple) where {B}
    y = sum(xs[3]; xs[1]...)
    dx = dxs[3]
    dx === nothing && return (y, nothing)
    dnt = _drop_init(xs[1])
    return (y, TangentBatch(ntuple(b -> sum(@inbounds(dx.vals[b]); dnt...), Val(B))))
end
@inline jvp_batch(::Val{B}, ::typeof(Core.kwcall),
xs::Tuple{NamedTuple,typeof(sum),Any,_NumArray}, dxs::Tuple) where {B} = _jvp_mapreduce_batch(
    Val(B), xs[3], dxs[3], Base.add_sum, xs[4], dxs[4], xs[1])

for (r, op) in ((prod, Base.mul_prod), (maximum, max), (minimum, min))
    @eval begin
        @inline jvp_batch(
        ::Val{B}, ::typeof($r), xs::Tuple{_NumArray}, dxs::Tuple) where {B} = _jvp_mapreduce_batch(
            Val(B), identity, nothing, $op, xs[1], dxs[1], (;))
        @inline jvp_batch(
        ::Val{B}, ::typeof($r), xs::Tuple{Any,_NumArray}, dxs::Tuple) where {B} = _jvp_mapreduce_batch(
            Val(B), xs[1], dxs[1], $op, xs[2], dxs[2], (;))
        @inline jvp_batch(::Val{B}, ::typeof(Core.kwcall),
        xs::Tuple{NamedTuple,typeof($r),_NumArray}, dxs::Tuple) where {B} = _jvp_mapreduce_batch(
            Val(B), identity, nothing, $op, xs[3], dxs[3], xs[1])
        @inline jvp_batch(::Val{B}, ::typeof(Core.kwcall),
        xs::Tuple{NamedTuple,typeof($r),Any,_NumArray}, dxs::Tuple) where {B} = _jvp_mapreduce_batch(
            Val(B), xs[3], dxs[3], $op, xs[4], dxs[4], xs[1])
    end
end

@inline jvp_batch(::Val{B}, ::typeof(mapreduce),
xs::Tuple{Any,Any,_NumArray}, dxs::Tuple) where {B} = _jvp_mapreduce_batch(
    Val(B), xs[1], dxs[1], xs[2], xs[3], dxs[3], (;))
@inline jvp_batch(::Val{B}, ::typeof(Core.kwcall),
xs::Tuple{NamedTuple,typeof(mapreduce),Any,Any,_NumArray}, dxs::Tuple) where {B} = _jvp_mapreduce_batch(
    Val(B), xs[3], dxs[3], xs[4], xs[5], dxs[5], xs[1])

@inline jvp_batch(
::Val{B}, ::typeof(extrema), xs::Tuple{_NumArray}, dxs::Tuple) where {B} = _jvp_extrema_batch(
    Val(B), identity, nothing, xs[1], dxs[1], (;))
@inline jvp_batch(
::Val{B}, ::typeof(extrema), xs::Tuple{Any,_NumArray}, dxs::Tuple) where {B} = _jvp_extrema_batch(
    Val(B), xs[1], dxs[1], xs[2], dxs[2], (;))
@inline jvp_batch(::Val{B}, ::typeof(Core.kwcall),
xs::Tuple{NamedTuple,typeof(extrema),_NumArray}, dxs::Tuple) where {B} = _jvp_extrema_batch(
    Val(B), identity, nothing, xs[3], dxs[3], xs[1])
@inline jvp_batch(::Val{B}, ::typeof(Core.kwcall),
xs::Tuple{NamedTuple,typeof(extrema),Any,_NumArray}, dxs::Tuple) where {B} = _jvp_extrema_batch(
    Val(B), xs[3], dxs[3], xs[4], dxs[4], xs[1])

#=============================================================================
 8. Linear algebra (BLAS-3 batched GEMM + single-pass factorizations + mutating ops)
=============================================================================#

const _BlasMat{T<:LinearAlgebra.BlasFloat} = Union{
    StridedMatrix{T},
    Adjoint{T,<:StridedMatrix{T}},
    Transpose{T,<:StridedMatrix{T}}
}

# Local type aliases (distinct names from `factorization_rules.jl` to avoid redefinition)
const _BatchUnitTri = Union{
    UnitLowerTriangular{<:Number},
    UnitUpperTriangular{<:Number},
    Adjoint{<:Number,<:UnitLowerTriangular{<:Number}},
    Transpose{<:Number,<:UnitLowerTriangular{<:Number}},
    Adjoint{<:Number,<:UnitUpperTriangular{<:Number}},
    Transpose{<:Number,<:UnitUpperTriangular{<:Number}}
}
const _BatchTriMat = Union{
    LinearAlgebra.AbstractTriangular{<:Number},
    Adjoint{<:Number,<:LinearAlgebra.AbstractTriangular{<:Number}},
    Transpose{<:Number,<:LinearAlgebra.AbstractTriangular{<:Number}}
}
const _BatchAdjTransFact = Union{
    LinearAlgebra.AdjointFactorization{<:Number,<:_LU},
    LinearAlgebra.TransposeFactorization{<:Number,<:_LU},
    LinearAlgebra.AdjointFactorization{<:Number,<:_Cholesky},
    LinearAlgebra.TransposeFactorization{<:Number,<:_Cholesky}
}

@inline function _pack_cols(::Type{T}, vecs::NTuple{B,Any}, n::Int) where {T,B}
    M = Matrix{T}(undef, n, B)
    @inbounds for b in 1:B
        copyto!(view(M, :, b), vecs[b])
    end
    return M
end

@inline function jvp_batch(
        ::Val{B}, ::typeof(+), xs::Tuple{_Arr,_Arr}, dxs::Tuple) where {B}
    y = xs[1] + xs[2]
    d1, d2 = dxs[1], dxs[2]
    (d1 === nothing && d2 === nothing) && return (y, nothing)
    return (y,
        TangentBatch(ntuple(
            b -> to_tangent(y, _tadd(_lane(d1, b), _lane(d2, b))), Val(B))))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(-), xs::Tuple{_Arr,_Arr}, dxs::Tuple) where {B}
    y = xs[1] - xs[2]
    d1, d2 = dxs[1], dxs[2]
    (d1 === nothing && d2 === nothing) && return (y, nothing)
    return (y,
        TangentBatch(ntuple(
            b -> to_tangent(y, _tadd(_lane(d1, b), _tneg(_lane(d2, b)))), Val(B))))
end

# Matrix-vector `*` with BLAS-3 GEMM batching for `A * [dx_1 ... dx_B]`
@inline function _mul_tangent_batch(
        ::Val{B}, y, A, x, dA, dx) where {B}
    (dA === nothing && dx === nothing) && return nothing
    return TangentBatch(ntuple(
        b -> _mul_tangent(y, A, x, _lane(dA, b), _lane(dx, b)), Val(B)))
end
@inline function _mul_tangent_batch(::Val{B}, y::Vector{T}, A::_BlasMat{T},
        x::AbstractVector{T}, ::Nothing,
        dx::TangentBatch{B,<:AbstractVector{T}}) where {B,T<:LinearAlgebra.BlasFloat}
    n = length(x)
    if B >= 4 && n >= 16 && length(y) >= 8
        dX = _pack_cols(T, dx.vals, n)
        dY = A * dX
        return TangentBatch(ntuple(b -> dY[:, b], Val(B)))
    end
    return TangentBatch(ntuple(b -> to_tangent(y, A * @inbounds(dx.vals[b])), Val(B)))
end
@inline function _mul_tangent_batch(::Val{B}, y::Vector{T}, A::_BlasMat{T},
        x::AbstractVector{T}, dA::TangentBatch{B,<:AbstractMatrix},
        dx::TangentBatch{B,<:AbstractVector{T}}) where {B,T<:LinearAlgebra.BlasFloat}
    n = length(x)
    if B >= 4 && n >= 16 && length(y) >= 8
        dX = _pack_cols(T, dx.vals, n)
        dY = A * dX
        return TangentBatch(ntuple(Val(B)) do b
            yb = dY[:, b]
            mul!(yb, @inbounds(dA.vals[b]), x, true, true)
            yb
        end)
    end
    return TangentBatch(ntuple(
        b -> _mul_tangent(y, A, x, @inbounds(dA.vals[b]), @inbounds(dx.vals[b])), Val(B)))
end

@inline function jvp_batch(::Val{B}, ::typeof(*),
        xs::Tuple{Union{_Arr,Number},Union{_Arr,Number}}, dxs::Tuple) where {B}
    A, X = xs
    y = A * X
    return (y, _mul_tangent_batch(Val(B), y, A, X, dxs[1], dxs[2]))
end

@inline function jvp_batch(::Val{B}, ::typeof(*),
        xs::Tuple{_BatchUnitTri,Union{_Arr,Number}}, dxs::Tuple) where {B}
    A, X = xs
    y = A * X
    dA, dX = dxs
    (dA === nothing && dX === nothing) && return (y, nothing)
    return (y,
        TangentBatch(ntuple(Val(B)) do b
            dAb = dA === nothing ? nothing : _tri_tangent_mat(A, @inbounds(dA.vals[b]))
            _tri_wrap_tangent(y, _tadd(_linop(*, dAb, X), _linop(*, A, _lane(dX, b))))
        end))
end
@inline function jvp_batch(::Val{B}, ::typeof(*),
        xs::Tuple{Union{_Arr,Number},_BatchUnitTri}, dxs::Tuple) where {B}
    A, X = xs
    y = A * X
    dA, dX = dxs
    (dA === nothing && dX === nothing) && return (y, nothing)
    return (y,
        TangentBatch(ntuple(Val(B)) do b
            dXb = dX === nothing ? nothing : _tri_tangent_mat(X, @inbounds(dX.vals[b]))
            _tri_wrap_tangent(y, _tadd(_linop(*, _lane(dA, b), X), _linop(*, A, dXb)))
        end))
end
@inline function jvp_batch(::Val{B}, ::typeof(*),
        xs::Tuple{_BatchUnitTri,_BatchUnitTri}, dxs::Tuple) where {B}
    A, X = xs
    y = A * X
    dA, dX = dxs
    (dA === nothing && dX === nothing) && return (y, nothing)
    return (y,
        TangentBatch(ntuple(Val(B)) do b
            dAb = dA === nothing ? nothing : _tri_tangent_mat(A, @inbounds(dA.vals[b]))
            dXb = dX === nothing ? nothing : _tri_tangent_mat(X, @inbounds(dX.vals[b]))
            _tri_wrap_tangent(y, _tadd(_linop(*, dAb, X), _linop(*, A, dXb)))
        end))
end

@inline function jvp_batch(
        ::Val{B}, ::typeof(/), xs::Tuple{_Arr,Number}, dxs::Tuple) where {B}
    y = xs[1] / xs[2]
    dA, ds = dxs
    (dA === nothing && ds === nothing) && return (y, nothing)
    return (y,
        TangentBatch(ntuple(
            b -> to_tangent(
                y, _tdiv(_tadd(_lane(dA, b), _tneg(_tscale(y, _lane(ds, b)))), xs[2])),
            Val(B))))
end
@inline function jvp_batch(::Val{B}, ::typeof(/),
        xs::Tuple{AbstractMatrix{<:Number},_BatchTriMat}, dxs::Tuple) where {B}
    X, U = xs
    Y = X / U
    dX, dU = dxs
    (dX === nothing && dU === nothing) && return (Y, nothing)
    return (Y,
        TangentBatch(ntuple(Val(B)) do b
            dUb = dU === nothing ? nothing : _tri_tangent_mat(U, @inbounds(dU.vals[b]))
            rhs = _tadd(_lane(dX, b), _tneg(_linop(*, Y, dUb)))
            _tri_wrap_tangent(Y, rhs / U)
        end))
end

# Mutating `mul!` (3-arg and 5-arg): primal runs ONCE!
@inline function jvp_batch(::Val{B}, ::typeof(LinearAlgebra.mul!),
        xs::Tuple{_Arr,Any,Any}, dxs::Tuple) where {B}
    C, A, X = xs
    dC, dA, dX = dxs
    if dC === nothing
        (dA === nothing && dX === nothing) || _throw_const_write()
    elseif dA === nothing && dX === nothing
        ntuple(b -> fill!(@inbounds(dC.vals[b]), zero(eltype(@inbounds(dC.vals[b])))),
            Val(B))
    elseif dA === nothing
        if B >= 4 && dX isa TangentBatch{B,<:AbstractVector} && A isa _BlasMat &&
           X isa AbstractVector && C isa StridedVector &&
           eltype(A) === eltype(X) === eltype(C) && eltype(C) <: LinearAlgebra.BlasFloat &&
           length(X) >= 16 && length(C) >= 8
            T = eltype(C)
            dXm = _pack_cols(T, dX.vals, length(X))
            dY = A * dXm
            ntuple(b -> copyto!(@inbounds(dC.vals[b]), view(dY, :, b)), Val(B))
        else
            ntuple(b -> mul!(@inbounds(dC.vals[b]), A, _lane(dX, b)), Val(B))
        end
    else
        ntuple(Val(B)) do b
            dCb = @inbounds dC.vals[b]
            mul!(dCb, _lane(dA, b), X)
            dX === nothing || mul!(dCb, A, _lane(dX, b), true, true)
        end
    end
    mul!(C, A, X)
    return (C, dC)
end

@inline function jvp_batch(::Val{B}, ::typeof(LinearAlgebra.mul!),
        xs::Tuple{_Arr,Any,Any,Number,Number}, dxs::Tuple) where {B}
    C, A, X, α, β = xs
    dC, dA, dX, dα, dβ = dxs
    if dC === nothing
        all(isnothing, dxs) || _throw_const_write()
    else
        use_gemm = B >= 4 && dA === nothing && dX isa TangentBatch{B,<:AbstractVector} &&
                   dα === nothing && A isa _BlasMat && X isa AbstractVector &&
                   C isa StridedVector && eltype(A) === eltype(X) === eltype(C) &&
                   eltype(C) <: LinearAlgebra.BlasFloat &&
                   length(X) >= 16 && length(C) >= 8
        if use_gemm
            T = eltype(C)
            αT = convert(T, α)
            dXm = _pack_cols(T, dX.vals, length(X))
            dY = A * dXm
            ntuple(Val(B)) do b
                dCb = @inbounds dC.vals[b]
                iszero(β) ? fill!(dCb, zero(eltype(dCb))) : rmul!(dCb, β)
                dβ === nothing || (dCb .+= _lane(dβ, b) .* C)
                LinearAlgebra.axpy!(αT, view(dY, :, b), dCb)
            end
        else
            ntuple(Val(B)) do b
                dCb = @inbounds dC.vals[b]
                iszero(β) ? fill!(dCb, zero(eltype(dCb))) : rmul!(dCb, β)
                dβ === nothing || (dCb .+= _lane(dβ, b) .* C)
                dA === nothing || mul!(dCb, _lane(dA, b), X, α, true)
                dX === nothing || mul!(dCb, A, _lane(dX, b), α, true)
                dα === nothing || mul!(dCb, A, X, _lane(dα, b), true)
            end
        end
    end
    mul!(C, A, X, α, β)
    return (C, dC)
end

# Mutating `axpy!` and `axpby!`: primal runs ONCE!
@inline function jvp_batch(::Val{B}, ::typeof(LinearAlgebra.axpy!),
        xs::Tuple{Number,AbstractArray,AbstractArray}, dxs::Tuple) where {B}
    α, X, Y = xs
    dα, dX, dY = dxs
    if dY === nothing
        (dα === nothing && dX === nothing) || _throw_const_write()
        LinearAlgebra.axpy!(α, X, Y)
        return (Y, nothing)
    end
    if dα !== nothing && Base.mightalias(X, Y)
        if Y isa AbstractGPUArray
            X0 = copy(X)
            ntuple(Val(B)) do b
                dYb = @inbounds dY.vals[b]
                if dX !== nothing
                    dXb = @inbounds dX.vals[b]
                    LinearAlgebra.axpy!(α, Base.mightalias(dXb, dYb) ? copy(dXb) : dXb, dYb)
                end
                LinearAlgebra.axpy!(@inbounds(dα.vals[b]), X0, dYb)
            end
            LinearAlgebra.axpy!(α, X, Y)
        else
            _axpy_aliased_batch!(Val(B), α, dα, X, dX, Y, dY)
        end
    else
        ntuple(Val(B)) do b
            dYb = @inbounds dY.vals[b]
            dX === nothing || LinearAlgebra.axpy!(α, @inbounds(dX.vals[b]), dYb)
            dα === nothing || LinearAlgebra.axpy!(@inbounds(dα.vals[b]), X, dYb)
        end
        LinearAlgebra.axpy!(α, X, Y)
    end
    return (Y, dY)
end
@inline function jvp_batch(::Val{B}, ::typeof(LinearAlgebra.axpy!),
        xs::Tuple{Number,AbstractArray,AbstractArray{<:Integer},AbstractArray,
            AbstractArray{<:Integer}}, dxs::Tuple) where {B}
    α, X, rx, Y, ry = xs
    dα, dX, _, dY, _ = dxs
    jvp_batch(Val(B), LinearAlgebra.axpy!, (α, view(X, rx), view(Y, ry)),
        (dα,
            dX === nothing ? nothing :
            TangentBatch(ntuple(b -> view(@inbounds(dX.vals[b]), rx), Val(B))),
            dY === nothing ? nothing :
            TangentBatch(ntuple(b -> view(@inbounds(dY.vals[b]), ry), Val(B)))))
    return (Y, dY)
end
function _axpy_aliased_batch!(::Val{B}, α, dα, X, dX, Y, dY::TangentBatch{B}) where {B}
    length(X) == length(Y) ||
        throw(DimensionMismatch("X has length $(length(X)), Y has length $(length(Y))"))
    @inbounds for (ix, iy) in zip(eachindex(X), eachindex(Y))
        xi = X[ix]
        ntuple(Val(B)) do b
            dYb = @inbounds dY.vals[b]
            dxi = dX === nothing ? nothing : @inbounds(dX.vals[b][ix])
            dYb[iy] = _tadd(dYb[iy], _tadd(_tscale(α, dxi), @inbounds(dα.vals[b]) * xi))
        end
        Y[iy] = muladd(α, xi, Y[iy])
    end
    return nothing
end

@inline function jvp_batch(::Val{B}, ::typeof(LinearAlgebra.axpby!),
        xs::Tuple{Number,AbstractArray,Number,AbstractArray}, dxs::Tuple) where {B}
    α, X, β, Y = xs
    dα, dX, dβ, dY = dxs
    if dY === nothing
        (dα === nothing && dX === nothing && dβ === nothing) || _throw_const_write()
        LinearAlgebra.axpby!(α, X, β, Y)
        return (Y, nothing)
    end
    if Base.mightalias(X, Y)
        if Y isa AbstractGPUArray
            X0 = dα === nothing ? nothing : copy(X)
            Y0 = dβ === nothing ? nothing : copy(Y)
            ntuple(Val(B)) do b
                dYb = @inbounds dY.vals[b]
                if dX !== nothing
                    dX0 = copy(@inbounds dX.vals[b])
                    LinearAlgebra.axpby!(α, dX0, β, dYb)
                else
                    iszero(β) ? fill!(dYb, zero(eltype(dYb))) : rmul!(dYb, β)
                end
                dα === nothing || LinearAlgebra.axpy!(@inbounds(dα.vals[b]), X0, dYb)
                dβ === nothing || LinearAlgebra.axpy!(@inbounds(dβ.vals[b]), Y0, dYb)
            end
            LinearAlgebra.axpby!(α, X, β, Y)
        else
            _axpby_aliased_batch!(Val(B), α, dα, X, dX, β, dβ, Y, dY)
        end
    else
        ntuple(Val(B)) do b
            dYb = @inbounds dY.vals[b]
            if dX !== nothing
                LinearAlgebra.axpby!(α, @inbounds(dX.vals[b]), β, dYb)
            else
                iszero(β) ? fill!(dYb, zero(eltype(dYb))) : rmul!(dYb, β)
            end
            dα === nothing || LinearAlgebra.axpy!(@inbounds(dα.vals[b]), X, dYb)
            dβ === nothing || LinearAlgebra.axpy!(@inbounds(dβ.vals[b]), Y, dYb)
        end
        LinearAlgebra.axpby!(α, X, β, Y)
    end
    return (Y, dY)
end
function _axpby_aliased_batch!(
        ::Val{B}, α, dα, X, dX, β, dβ, Y, dY::TangentBatch{B}) where {B}
    length(X) == length(Y) ||
        throw(DimensionMismatch("X has length $(length(X)), Y has length $(length(Y))"))
    @inbounds for (ix, iy) in zip(eachindex(X), eachindex(Y))
        xi = X[ix]
        yi = Y[iy]
        ntuple(Val(B)) do b
            dYb = @inbounds dY.vals[b]
            dyi = dYb[iy]
            dxi = dX === nothing ? nothing : @inbounds(dX.vals[b][ix])
            d = iszero(β) ? zero(dyi) : β * dyi
            dβ === nothing || (d += @inbounds(dβ.vals[b]) * yi)
            dxi === nothing || (d += α * dxi)
            dα === nothing || (d += @inbounds(dα.vals[b]) * xi)
            dYb[iy] = d
        end
        Y[iy] = iszero(β) ? α * xi : muladd(α, xi, β * yi)
    end
    return nothing
end

# Dot, trace, norm
@inline function jvp_batch(::Val{B}, ::typeof(LinearAlgebra.dot),
        xs::Tuple{Union{_Arr,Number},Union{_Arr,Number}}, dxs::Tuple) where {B}
    y = dot(xs[1], xs[2])
    d1, d2 = dxs
    (d1 === nothing && d2 === nothing) && return (y, nothing)
    return (y,
        TangentBatch(ntuple(
            b -> _tadd(_linop(dot, _lane(d1, b), xs[2]), _linop(dot, xs[1], _lane(d2, b))),
            Val(B))))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(LinearAlgebra.tr), xs::Tuple{AbstractMatrix}, dxs::Tuple) where {B}
    y = tr(xs[1])
    dA = dxs[1]
    dA === nothing && return (y, nothing)
    return (y, TangentBatch(ntuple(b -> tr(@inbounds(dA.vals[b])), Val(B))))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(LinearAlgebra.norm), xs::Tuple{_NumArray}, dxs::Tuple) where {B}
    y = norm(xs[1])
    dx = dxs[1]
    dx === nothing && return (y, nothing)
    z = iszero(y)
    sy = ifelse(z, one(y), y)
    return (y,
        TangentBatch(ntuple(
            b -> ifelse(z, zero(y), real(dot(xs[1], @inbounds(dx.vals[b]))) / sy), Val(B))))
end
@inline function jvp_batch(::Val{B}, ::typeof(LinearAlgebra.norm),
        xs::Tuple{_NumArray,Real}, dxs::Tuple) where {B}
    x, p = xs
    dxs[2] === nothing || _throw_unsupported_forward("`norm(x, p)` with respect to `p`")
    dx = dxs[1]
    p == 2 && return jvp_batch(Val(B), norm, (x,), (dx,))
    y = norm(x, p)
    dx === nothing && return (y, nothing)
    if isinf(p)
        _, da = _jvp_mapreduce_batch(Val(B), abs, nothing, p > 0 ? max : min, x, dx, (;))
        return (y, _btas_type(y, da))
    end
    z = iszero(y)
    scale = z ? zero(y) : y^(1 - p)
    nt = _NormTerm(p)
    dy = TangentBatch(ntuple(Val(B)) do b
        s = sum(Base.Broadcast.instantiate(
            Base.Broadcast.broadcasted(nt, x, @inbounds(dx.vals[b]))))
        z ? zero(y) : convert(typeof(y), scale * s)
    end)
    return (y, dy)
end

# Solves, inverses, det, logdet (factorize ONCE for dense CPU BlasFloat matrices!)
@inline jvp_batch(::Val{B}, ::typeof(\),
xs::Tuple{AbstractMatrix,AbstractVecOrMat}, dxs::Tuple) where {B} = _solve_jvp_batch(
    Val(B), xs..., dxs...)
# For the matrices that have no rule in `solve_rules.jl`
@inline function _solve_jvp_batch(::Val{B}, A, X_rhs, dA, dX) where {B}
    size(A, 1) == size(A, 2) ||
        _throw_unsupported_forward("a least-squares solve `A \\ b`")
    X = A \ X_rhs
    (dA === nothing && dX === nothing) && return (X, nothing)
    return (
        X, TangentBatch(ntuple(Val(B)) do b
            rhs = _tadd(_lane(dX, b), _tneg(_linop(*, _lane(dA, b), X)))
            to_tangent(X, A \ rhs)
        end))
end

@inline function jvp_batch(
        ::Val{B}, ::typeof(inv), xs::Tuple{AbstractMatrix}, dxs::Tuple) where {B}
    Y = inv(xs[1])
    dA = dxs[1]
    dA === nothing && return (Y, nothing)
    return (Y,
        TangentBatch(ntuple(
            b -> to_tangent(Y, -(Y * @inbounds(dA.vals[b]) * Y)), Val(B))))
end

function _det_singular_jvp_batch(
        ::Val{B}, A::AbstractMatrix, dA::TangentBatch{B}) where {B}
    n = size(A, 1)
    T = promote_type(float(eltype(A)), float(eltype(@inbounds dA.vals[1])))
    if n == 0
        z = zero(T)
        return TangentBatch(ntuple(_ -> z, Val(B)))
    end
    if n == 1
        return TangentBatch(ntuple(b -> convert(T, sum(@inbounds(dA.vals[b]))), Val(B)))
    end
    if T <: LinearAlgebra.BlasFloat
        Am = A isa Matrix{T} ? A : Matrix{T}(A)
        F = svd(Am)
        U, S, V = F.U, F.S, F.V
        p = similar(S)
        acc = one(eltype(S))
        @inbounds for k in 1:n
            p[k] = acc
            acc *= S[k]
        end
        acc = one(eltype(S))
        @inbounds for k in n:-1:1
            p[k] *= acc
            acc *= S[k]
        end
        s_det = det(U * F.Vt)
        VP = V * Diagonal(p)
        return TangentBatch(ntuple(Val(B)) do b
            dAb = @inbounds dA.vals[b]
            dAm = dAb isa Matrix{T} ? dAb : Matrix{T}(dAb)
            s_det * dot(U, dAm * VP)
        end)
    end
    return TangentBatch(ntuple(b -> _det_singular_jvp(A, @inbounds(dA.vals[b])), Val(B)))
end

@inline function jvp_batch(
        ::Val{B}, ::typeof(LinearAlgebra.det), xs::Tuple{AbstractMatrix}, dxs::Tuple) where {B}
    A = xs[1]
    dA = dxs[1]
    if A isa Matrix{<:LinearAlgebra.BlasFloat} && size(A, 1) >= 4
        F = lu(A; check = false)
        y0 = det(F)
        dA === nothing && return (y0, nothing)
        if iszero(y0)
            return (y0, _btas_type(y0, _det_singular_jvp_batch(Val(B), A, dA)))
        end
        return (y0,
            TangentBatch(ntuple(
                b -> convert(typeof(y0), y0 * tr(F \ @inbounds(dA.vals[b]))), Val(B))))
    end
    y = det(A)
    dA === nothing && return (y, nothing)
    if iszero(y)
        return (y, _btas_type(y, _det_singular_jvp_batch(Val(B), A, dA)))
    end
    return (y,
        TangentBatch(ntuple(
            b -> convert(typeof(y), y * tr(A \ @inbounds(dA.vals[b]))), Val(B))))
end

@inline function jvp_batch(::Val{B}, ::typeof(LinearAlgebra.logdet),
        xs::Tuple{AbstractMatrix}, dxs::Tuple) where {B}
    A = xs[1]
    dA = dxs[1]
    if A isa Matrix{<:LinearAlgebra.BlasFloat} && size(A, 1) >= 4
        F = lu(A; check = false)
        y0 = logdet(F)
        dA === nothing && return (y0, nothing)
        return (y0,
            TangentBatch(ntuple(
                b -> convert(typeof(y0), tr(F \ @inbounds(dA.vals[b]))), Val(B))))
    end
    y = logdet(A)
    dA === nothing && return (y, nothing)
    return (y,
        TangentBatch(ntuple(
            b -> convert(typeof(y), tr(A \ @inbounds(dA.vals[b]))), Val(B))))
end
function jvp_batch(::Val{B}, ::typeof(_det_grad_matrix),
        xs::Tuple{AbstractMatrix,Number}, dxs::Tuple) where {B}
    A, yv = xs
    dA, dyv = dxs
    if is_gpu_array(A) || iszero(yv)
        _throw_unsupported_forward("second derivative of `det` on GPU or at a singular matrix")
    end
    F = LinearAlgebra.lu(A isa Matrix ? A : Matrix(A); check = false)
    LinearAlgebra.issuccess(F) ||
        _throw_unsupported_forward("second derivative of `det` at a singular matrix")
    invA_adj = adjoint(inv(F))
    G = conj(yv) .* invA_adj
    dG = TangentBatch(ntuple(Val(B)) do b
        dg = _det_grad_tangent(invA_adj, G, _lane(dA, b), _lane(dyv, b))
        dg === nothing ? zero_tangent(G) : to_tangent(G, dg)
    end)
    return (G, dG)
end

# Factorizations: compute factorization ONCE, pushforward all `B` lanes!
@inline function jvp_batch(::Val{B}, ::typeof(LinearAlgebra.lu),
        xs::Tuple{StridedMatrix,Vararg}, dxs::Tuple) where {B}
    F = lu(xs...)
    dA = dxs[1]
    return (F, TangentBatch(ntuple(b -> _lu_tangent(F, _lane(dA, b)), Val(B))))
end
@inline function jvp_batch(::Val{B}, ::typeof(Core.kwcall),
        xs::Tuple{NamedTuple,typeof(LinearAlgebra.lu),StridedMatrix,Vararg},
        dxs::Tuple) where {B}
    F = Core.kwcall(xs...)
    dA = dxs[3]
    return (F, TangentBatch(ntuple(b -> _lu_tangent(F, _lane(dA, b)), Val(B))))
end

@inline function jvp_batch(::Val{B}, ::typeof(LinearAlgebra.cholesky),
        xs::Tuple{_CholeskyArg,Vararg}, dxs::Tuple) where {B}
    F = cholesky(xs...)
    dA = dxs[1]
    return (F, TangentBatch(ntuple(b -> _cholesky_tangent(F, _lane(dA, b)), Val(B))))
end
@inline function jvp_batch(::Val{B}, ::typeof(Core.kwcall),
        xs::Tuple{NamedTuple,typeof(LinearAlgebra.cholesky),_CholeskyArg,Vararg},
        dxs::Tuple) where {B}
    F = Core.kwcall(xs...)
    dA = dxs[3]
    return (F, TangentBatch(ntuple(b -> _cholesky_tangent(F, _lane(dA, b)), Val(B))))
end

@inline function jvp_batch(::Val{B}, ::typeof(LinearAlgebra.eigvals),
        xs::Tuple{_RealSymmetric}, dxs::Tuple) where {B}
    F = eigen(xs[1])
    dA = dxs[1]
    dA === nothing && return (F.values, nothing)
    V = F.vectors
    return (
        F.values, TangentBatch(ntuple(b -> diag(V' * @inbounds(dA.vals[b]) * V), Val(B))))
end
@inline function jvp_batch(::Val{B}, ::typeof(LinearAlgebra.eigen),
        xs::Tuple{_RealSymmetric}, dxs::Tuple) where {B}
    F = eigen(xs[1])
    dA = dxs[1]
    dA === nothing && return (F, nothing)
    λ, V = F.values, F.vectors
    return (F,
        TangentBatch(ntuple(Val(B)) do b
            W = V' * @inbounds(dA.vals[b]) * V
            dλ = diag(W)
            for j in axes(W, 2), i in axes(W, 1)
                W[i, j] = i == j ? zero(eltype(W)) : W[i, j] / (λ[j] - λ[i])
            end
            typeof(F)(dλ, V * W)
        end))
end
@inline function jvp_batch(::Val{B}, ::typeof(LinearAlgebra.svdvals),
        xs::Tuple{StridedMatrix{<:LinearAlgebra.BlasReal}}, dxs::Tuple) where {B}
    F = svd(xs[1])
    dA = dxs[1]
    dA === nothing && return (F.S, nothing)
    U, V = F.U, F.V
    return (F.S, TangentBatch(ntuple(b -> diag(U' * @inbounds(dA.vals[b]) * V), Val(B))))
end

# Triangular & factorization solves and in-place `ldiv!`/`rdiv!`/`lmul!`/`rmul!`
@inline function jvp_batch(::Val{B}, ::typeof(\),
        xs::Tuple{Union{_LU,_Cholesky},AbstractVecOrMat}, dxs::Tuple) where {B}
    F, X_rhs = xs
    X = F \ X_rhs
    dF, dX = dxs
    (dF === nothing && dX === nothing) && return (X, nothing)
    return (X,
        TangentBatch(ntuple(
            b -> to_tangent(X, F \ _factor_rhs_tangent(F, _lane(dF, b), _lane(dX, b), X)),
            Val(B))))
end
@inline function jvp_batch(::Val{B}, ::typeof(\),
        xs::Tuple{_BatchAdjTransFact,AbstractVecOrMat}, dxs::Tuple) where {B}
    F, X_rhs = xs
    X = F \ X_rhs
    dF, dX = dxs
    (dF === nothing && dX === nothing) && return (X, nothing)
    return (X,
        TangentBatch(ntuple(
            b -> to_tangent(X, F \ _factor_rhs_tangent(F, _lane(dF, b), _lane(dX, b), X)),
            Val(B))))
end
@inline function jvp_batch(::Val{B}, ::typeof(\),
        xs::Tuple{_BatchUnitTri,AbstractVecOrMat}, dxs::Tuple) where {B}
    L, X_rhs = xs
    X = L \ X_rhs
    dL, dX = dxs
    (dL === nothing && dX === nothing) && return (X, nothing)
    return (X,
        TangentBatch(ntuple(Val(B)) do b
            dLb = dL === nothing ? nothing : _tri_tangent_mat(L, @inbounds(dL.vals[b]))
            rhs = _tadd(_lane(dX, b), _tneg(_linop(*, dLb, X)))
            _tri_wrap_tangent(X, L \ rhs)
        end))
end

@inline function jvp_batch(::Val{B}, ::typeof(LinearAlgebra.ldiv!),
        xs::Tuple{Union{_LU,_Cholesky},AbstractVecOrMat}, dxs::Tuple) where {B}
    F, X = xs
    dF, dX = dxs
    if dX === nothing
        dF === nothing || _throw_const_write()
        ldiv!(F, X)
        return (X, nothing)
    end
    ldiv!(F, X)
    ntuple(Val(B)) do b
        dXb = @inbounds dX.vals[b]
        dF === nothing || (dXb .-= _factor_tangent_mul(F, @inbounds(dF.vals[b]), X))
        ldiv!(F, dXb)
    end
    return (X, dX)
end
@inline function jvp_batch(::Val{B}, ::typeof(LinearAlgebra.ldiv!),
        xs::Tuple{_BatchAdjTransFact,AbstractVecOrMat}, dxs::Tuple) where {B}
    F, X = xs
    dF, dX = dxs
    if dX === nothing
        dF === nothing || _throw_const_write()
        ldiv!(F, X)
        return (X, nothing)
    end
    ldiv!(F, X)
    ntuple(Val(B)) do b
        dXb = @inbounds dX.vals[b]
        dF === nothing || (dXb .-= _factor_tangent_mul(F, @inbounds(dF.vals[b]), X))
        ldiv!(F, dXb)
    end
    return (X, dX)
end
@inline function jvp_batch(::Val{B}, ::typeof(LinearAlgebra.ldiv!),
        xs::Tuple{_BatchTriMat,AbstractVecOrMat}, dxs::Tuple) where {B}
    L, X = xs
    dL, dX = dxs
    if dX === nothing
        dL === nothing || _throw_const_write()
        ldiv!(L, X)
        return (X, nothing)
    end
    ldiv!(L, X)
    ntuple(Val(B)) do b
        dXb = @inbounds dX.vals[b]
        dL === nothing || (dXb .-= _tri_tangent_mat(L, @inbounds(dL.vals[b])) * X)
        ldiv!(L, dXb)
    end
    return (X, dX)
end
@inline function jvp_batch(::Val{B}, ::typeof(LinearAlgebra.rdiv!),
        xs::Tuple{AbstractMatrix,_BatchTriMat}, dxs::Tuple) where {B}
    X, U = xs
    dX, dU = dxs
    if dX === nothing
        dU === nothing || _throw_const_write()
        rdiv!(X, U)
        return (X, nothing)
    end
    rdiv!(X, U)
    ntuple(Val(B)) do b
        dXb = @inbounds dX.vals[b]
        dU === nothing || (dXb .-= X * _tri_tangent_mat(U, @inbounds(dU.vals[b])))
        rdiv!(dXb, U)
    end
    return (X, dX)
end
@inline function jvp_batch(::Val{B}, ::typeof(LinearAlgebra.lmul!),
        xs::Tuple{_BatchTriMat,AbstractVecOrMat}, dxs::Tuple) where {B}
    L, X = xs
    dL, dX = dxs
    if dX === nothing
        dL === nothing || _throw_const_write()
        lmul!(L, X)
        return (X, nothing)
    end
    dL_terms = dL === nothing ? nothing :
               ntuple(b -> _tri_tangent_mat(L, @inbounds(dL.vals[b])) * X, Val(B))
    lmul!(L, X)
    ntuple(Val(B)) do b
        dXb = @inbounds dX.vals[b]
        lmul!(L, dXb)
        dL_terms === nothing || (dXb .+= @inbounds(dL_terms[b]))
    end
    return (X, dX)
end
@inline function jvp_batch(::Val{B}, ::typeof(LinearAlgebra.rmul!),
        xs::Tuple{AbstractMatrix,_BatchTriMat}, dxs::Tuple) where {B}
    X, U = xs
    dX, dU = dxs
    if dX === nothing
        dU === nothing || _throw_const_write()
        rmul!(X, U)
        return (X, nothing)
    end
    dU_terms = dU === nothing ? nothing :
               ntuple(b -> X * _tri_tangent_mat(U, @inbounds(dU.vals[b])), Val(B))
    rmul!(X, U)
    ntuple(Val(B)) do b
        dXb = @inbounds dX.vals[b]
        rmul!(dXb, U)
        dU_terms === nothing || (dXb .+= @inbounds(dU_terms[b]))
    end
    return (X, dX)
end

# Floating-point ranges
@inline function jvp_batch(::Val{B}, ::typeof(Base.range_start_stop_length),
        xs::Tuple{T,T,Integer}, dxs::Tuple) where {B,T<:Base.IEEEFloat}
    r = Base.range_start_stop_length(xs...)
    denom = max(xs[3] - 1, 1)
    return (r, TangentBatch(ntuple(Val(B)) do b
        da = _tangent_or_zero(xs[1], _lane(dxs[1], b))
        db = _tangent_or_zero(xs[2], _lane(dxs[2], b))
        _range_tangent(r, da, (db - da) / denom)
    end))
end
@inline function jvp_batch(::Val{B}, ::typeof(Base.range_start_step_length),
        xs::Tuple{T,T,Integer}, dxs::Tuple) where {B,T<:Base.IEEEFloat}
    r = Base.range_start_step_length(xs...)
    return (r,
        TangentBatch(ntuple(
            b -> _range_tangent(r, _lane(dxs[1], b), _lane(dxs[2], b)), Val(B))))
end
@inline function jvp_batch(::Val{B}, ::Colon,
        xs::Tuple{T,T,T}, dxs::Tuple) where {B,T<:Base.IEEEFloat}
    r = (:)(xs...)
    return (r,
        TangentBatch(ntuple(
            b -> _range_tangent(r, _lane(dxs[1], b), _lane(dxs[2], b)), Val(B))))
end

#=============================================================================
 9. Reverse-pass runtime primitives, Stack/Tape, Dict/IdDict, QR & float_parts
=============================================================================#

# Forward declarations for internal functions defined in later-included files
# (`factorization_rules.jl`, `qr_rules.jl`, `dict_rules.jl`, `float_parts.jl`).
function _logdet end
function _qr end
function _qmul end
function _qtmul end
function _dict_new end
function _dict_value end
function _dict_set! end
function _dict_delete! end
function _dict_empty! end
function _add_copy! end
function _clear_copy! end
function _deepcopy end

@inline jvp_batch(::Val{B}, ::typeof(_logdet),
xs::Tuple{AbstractMatrix}, dxs::Tuple) where {B} = jvp_batch(Val(B), logdet, xs, dxs)

const _BatchRealQ = Union{
    LinearAlgebra.QRCompactWYQ{<:AbstractFloat,<:Matrix},
    LinearAlgebra.QRPackedQ{<:AbstractFloat,<:Matrix}
}
@inline function jvp_batch(
        ::Val{B}, ::typeof(_qr), xs::Tuple{StridedMatrix}, dxs::Tuple) where {B}
    F = _qr(xs[1])
    dA = dxs[1]
    dA === nothing && return (F, nothing)
    return (F, TangentBatch(ntuple(b -> _qr_tangent(F, @inbounds(dA.vals[b])), Val(B))))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(_qmul), xs::Tuple{_BatchRealQ,Any}, dxs::Tuple) where {B}
    Q, X = xs
    Y = _qmul(Q, X)
    dQ, dX = dxs
    (dQ === nothing && dX === nothing) && return (Y, nothing)
    return (Y,
        TangentBatch(ntuple(Val(B)) do b
            dQb = _lane(dQ, b)
            dY = _tadd(_lane(dX, b),
                dQb === nothing ? nothing : _skew_mul(tril(_qr_factors(dQb), -1), X))
            _qmul(Q, dY)
        end))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(_qtmul), xs::Tuple{_BatchRealQ,Any}, dxs::Tuple) where {B}
    Q, X = xs
    Y = _qtmul(Q, X)
    dQ, dX = dxs
    (dQ === nothing && dX === nothing) && return (Y, nothing)
    return (Y,
        TangentBatch(ntuple(Val(B)) do b
            dQb = _lane(dQ, b)
            dXb = _lane(dX, b)
            turn = dQb === nothing ? nothing : -_skew_mul(tril(_qr_factors(dQb), -1), Y)
            _tadd(dXb === nothing ? nothing : _qtmul(Q, dXb), turn)
        end))
end

@inline function jvp_batch(
        w::Val, ::typeof(similar), xs::Tuple{Array{<:Base.IEEEFloat}}, dxs::Tuple)
    y = similar(xs[1])
    return (y, zero_tangent_batch(w, y))
end

@inline function jvp_batch(::Val{B}, ::typeof(prim_getindex_rev!),
        xs::_ScalarIndexUpdate, dxs::Tuple) where {B}
    prim_getindex_rev!(xs...)
    idx = Base.tail(Base.tail(xs))
    ntuple(b -> _add_index_tangent!(_lane(dxs[1], b), _lane(dxs[2], b), idx...), Val(B))
    return (nothing, nothing)
end

@inline function jvp_batch(::Val{B}, ::typeof(prim_setindex_rev!),
        xs::_ScalarIndexTake, dxs::Tuple) where {B}
    y = prim_setindex_rev!(xs...)
    dxs[2] === nothing && return (y, nothing)
    return (y, TangentBatch(ntuple(b -> _take_index_tangent(xs, _lane(dxs[2], b)), Val(B))))
end

@inline function jvp_batch(
        ::Val{B}, ::typeof(_sum_abs2_rev!), xs::Tuple, dxs::Tuple) where {B}
    _sum_abs2_rev!(xs...)
    ntuple(
        b -> _sum_abs2_tangent!(xs, _lane(dxs[1], b), _lane(dxs[2], b),
            _lane(dxs[3], b)),
        Val(B))
    return (nothing, nothing)
end

@inline function jvp_batch(::Val{B}, ::typeof(prim_sum_rev!),
        xs::_ScalarSumUpdate, dxs::Tuple) where {B}
    prim_sum_rev!(xs...)
    ntuple(b -> _add_sum_tangent!(_lane(dxs[1], b), _lane(dxs[3], b)), Val(B))
    return (nothing, nothing)
end

@inline function jvp_batch(::Val{B}, ::typeof(_acquire_shadow!),
        xs::Tuple{Stack,_ScratchArray}, dxs::Tuple) where {B}
    y = _acquire_shadow!(xs...)
    dxs[1] === nothing && return (y, nothing)
    return (y, TangentBatch(ntuple(b -> _acquire_shadow!(_lane(dxs[1], b), xs[2]), Val(B))))
end

# Stack & Tape operations (SecondOrder: AutoIRDiffForward over AutoIRDiff!)
for read in (get_stack, _return_shadow)
    @eval @inline function jvp_batch(
            ::Val{B}, ::typeof($read), xs::Tuple{Tape,Val}, dxs::Tuple) where {B}
        y = $read(xs...)
        dxs[1] === nothing && return (y, nothing)
        return (y,
            TangentBatch(ntuple(
                b -> to_tangent(y, $read(_lane(dxs[1], b), xs[2])), Val(B))))
    end
end

@inline function jvp_batch(
        w::Val{B}, ::Type{_BCShadow}, xs::Tuple{Tuple}, dxs::Tuple) where {B}
    y = _BCShadow(xs[1])
    dxs[1] === nothing && return (y, nothing)
    d = to_tangent_batch(w, xs[1], dxs[1])
    return (y, d === nothing ? nothing : TangentBatch(map(_BCShadow, d.vals)))
end

@inline function jvp_batch(
        ::Val{B}, ::typeof(zero_shadow!), xs::Tuple{_ScratchArray}, dxs::Tuple) where {B}
    y = zero_shadow!(xs[1])
    dxs[1] === nothing || ntuple(b -> zero_shadow!(_lane(dxs[1], b)), Val(B))
    return (y, dxs[1])
end

@inline function jvp_batch(
        ::Val{B}, ::typeof(push_tape!), xs::Tuple{Stack,Any}, dxs::Tuple) where {B}
    push_tape!(xs[1], xs[2])
    ds, dv = dxs[1], dxs[2]
    if ds === nothing
        dv === nothing || _throw_const_write()
    else
        for b in 1:B
            push_tape!(@inbounds(ds.vals[b]), to_component(xs[2], _lane(dv, b)))
        end
    end
    return (nothing, nothing)
end
@inline function jvp_batch(w::Val{B}, ::typeof(_getindex_inbounds),
        xs::Tuple{AbstractArray,Vararg}, dxs::Tuple) where {B}
    return @inbounds jvp_batch(w, getindex, xs, dxs)
end
for f in (pop_tape!, peek_tape)
    @eval @inline function jvp_batch(
            ::Val{B}, ::typeof($f), xs::Tuple{Stack}, dxs::Tuple) where {B}
        x = $f(xs[1])
        ds = dxs[1]
        ds === nothing && return (x, nothing)
        xs_b = ntuple(b -> $f(@inbounds(ds.vals[b])), Val(B))
        return (x, _is_fwd_inactive(typeof(x)) ? nothing : TangentBatch(xs_b))
    end
end
# A dynamic push reserves a full record at once. Keep geometric growth
# when the trip count is unknown, just as in push_tape!.
@inline function jvp_batch(::Val{B}, ::typeof(push_tape!),
        xs::Tuple{Stack,Any,_Interleaved}, ds::Tuple) where {B}
    s, x = xs
    if ds[1] === nothing
        ds[2] === nothing || _throw_const_write()
        return (push_tape!(s, x), nothing)
    end
    i = s.ptr + 1
    a = s.data
    if i + B > length(a)
        resize!(a, max(i + B, 8, 2 * length(a)))
    end
    s.ptr = i + B
    @inbounds a[i] = x
    @inbounds for b in 1:B
        a[i + b] = to_component(x, _lane(ds[2], b))
    end
    return (nothing, nothing)
end

@inline function jvp_batch(w::Val{B}, ::typeof(pop_tape!),
        xs::Tuple{Stack,_Interleaved}, ds::Tuple) where {B}
    s = xs[1]
    ds[1] === nothing && return (pop_tape!(s), nothing)
    i = s.ptr - B
    s.ptr = i - 1
    a = s.data
    return (@inbounds(a[i]), TangentBatch(ntuple(b -> @inbounds(a[i + b]), w)))
end

# The stack cursor counts physical elements. Return a logical record index
# so offsets of nested blocks are independent of the batch width.
for f in (_advance_tape!, _retreat_tape!)
    @eval @inline function jvp_batch(::Val{B}, ::typeof($f),
            xs::Tuple{Stack,Int,_Interleaved}, ds::Tuple) where {B}
        width = ds[1] === nothing ? 1 : B + 1
        return (div($f(xs[1], xs[2] * width), width), nothing)
    end
end

@inline function jvp_batch(::Val{B}, ::typeof(_store_entry!),
        xs::Tuple{Vector,Int,Int,Int,Int,Any,_Interleaved}, ds::Tuple) where {B}
    if ds[1] === nothing
        ds[6] === nothing || _throw_const_write()
        _store_entry!(xs...)
    else
        a, base, lo, iv, st, x = xs
        i = 1 + (base + div(iv - lo, st)) * (B + 1)
        @inbounds a[i] = x
        @inbounds for b in 1:B
            a[i + b] = to_component(x, _lane(ds[6], b))
        end
    end
    return (nothing, nothing)
end

@inline function jvp_batch(w::Val{B}, ::typeof(_load_entry),
        xs::Tuple{Vector,Int,Int,Int,_Interleaved}, ds::Tuple) where {B}
    ds[1] === nothing && return (_load_entry(xs...), nothing)
    a, base, n, k = xs
    i = 1 + (base + n - k - 1) * (B + 1)
    return (@inbounds(a[i]), TangentBatch(ntuple(b -> @inbounds(a[i + b]), w)))
end

for (f, args) in ((push_tape!, Tuple{Stack,Any,_Interleaved}),
    (pop_tape!, Tuple{Stack,_Interleaved}),
    (_advance_tape!, Tuple{Stack,Int,_Interleaved}),
    (_retreat_tape!, Tuple{Stack,Int,_Interleaved}),
    (_store_entry!, Tuple{Vector,Int,Int,Int,Int,Any,_Interleaved}),
    (_load_entry, Tuple{Vector,Int,Int,Int,_Interleaved}))
    @eval @inline function jvp(::typeof($f), xs::$args, ds::Tuple)
        y, d = jvp_batch(Val(1), $f, xs, ds)
        return (y, _lane(d, 1))
    end
end

for f in (_advance_tape!, _retreat_tape!)
    @eval @inline function jvp_batch(
            ::Val{B}, ::typeof($f), xs::Tuple{Stack,Int}, dxs::Tuple) where {B}
        ds = dxs[1]
        ds === nothing || ntuple(b -> $f(@inbounds(ds.vals[b]), xs[2]), Val(B))
        return ($f(xs...), nothing)
    end
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(_tape_data), xs::Tuple{Stack}, dxs::Tuple) where {B}
    y = _tape_data(xs[1])
    ds = dxs[1]
    ds === nothing && return (y, nothing)
    return (y, TangentBatch(ntuple(b -> _tape_data(@inbounds(ds.vals[b])), Val(B))))
end
@inline function jvp_batch(::Val{B}, ::typeof(_store_entry!),
        xs::Tuple{Vector,Int,Int,Int,Int,Any}, dxs::Tuple) where {B}
    _store_entry!(xs...)
    dv, dx = dxs[1], dxs[6]
    if dv === nothing
        dx === nothing || _throw_const_write()
    else
        for b in 1:B
            _store_entry!(@inbounds(dv.vals[b]), xs[2], xs[3], xs[4], xs[5],
                to_component(xs[6], _lane(dx, b)))
        end
    end
    return (nothing, nothing)
end
@inline function jvp_batch(::Val{B}, ::typeof(_load_entry),
        xs::Tuple{Vector,Int,Int,Int}, dxs::Tuple) where {B}
    x = _load_entry(xs...)
    dv = dxs[1]
    (dv === nothing || _is_fwd_inactive(typeof(x))) && return (x, nothing)
    return (x,
        TangentBatch(ntuple(
            b -> _load_entry(@inbounds(dv.vals[b]), xs[2], xs[3], xs[4]), Val(B))))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(sizehint_tape!), xs::Tuple{Stack,Int}, dxs::Tuple) where {B}
    sizehint_tape!(xs...)
    ds = dxs[1]
    ds === nothing || ntuple(b -> sizehint_tape!(@inbounds(ds.vals[b]), xs[2]), Val(B))
    return (xs[1], ds)
end
@inline function jvp_batch(::Val{B}, ::typeof(_acquire_subtape!),
        xs::Tuple{Stack,TapeLayout}, dxs::Tuple) where {B}
    t = _acquire_subtape!(xs...)
    ds = dxs[1]
    ds === nothing && return (t, nothing)
    ts = ntuple(b -> _acquire_subtape!(@inbounds(ds.vals[b]), xs[2]), Val(B))
    return (t, _is_fwd_inactive(typeof(t)) ? nothing : TangentBatch(ts))
end

# Memory / shadow / deepcopy runtime primitives
@inline function jvp_batch(
        ::Val{B}, ::typeof(_arbitrary_value), xs::Tuple{Type}, dxs::Tuple) where {B}
    y = _arbitrary_value(xs[1])
    forward_tangent_type(typeof(y)) === Nothing && return (y, nothing)
    return (y, TangentBatch(ntuple(_ -> _arbitrary_value(xs[1]), Val(B))))
end
for f in _UNSETINDEX_FUNCTIONS
    @eval @inline function jvp_batch(
            ::Val{B}, ::typeof($f), xs::Tuple, dxs::Tuple) where {B}
        y = _unsetindex!(xs...)
        dA = dxs[1]
        if dA !== nothing
            rest = Base.tail(xs)
            ntuple(b -> _unsetindex!(@inbounds(dA.vals[b]), rest...), Val(B))
        end
        return (y, dA)
    end
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(_save_memory), xs::Tuple, dxs::Tuple) where {B}
    lanes = ntuple(b -> map((x, dx) -> _save_tangent(x, _lane(dx, b)), xs, dxs), Val(B))
    return (_save_memory(xs...), TangentBatch(lanes))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(_restore_memory!), xs::Tuple{Tuple}, dxs::Tuple) where {B}
    _restore_memory!(xs[1])
    d = dxs[1]
    d === nothing || ntuple(b -> _restore_tangents!(_lane(d, b)), Val(B))
    return (nothing, nothing)
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(make_shadow), xs::Tuple{Any}, dxs::Tuple) where {B}
    y = make_shadow(xs[1])
    return (y, zero_tangent_batch(Val(B), y))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(_add_copy!), xs::Tuple{Any,Any}, dxs::Tuple) where {B}
    _add_copy!(xs...)
    dxs[2] === nothing && return (nothing, nothing)
    dxs[1] === nothing && _throw_const_write()
    ntuple(b -> _add_copy!(@inbounds(dxs[1].vals[b]), @inbounds(dxs[2].vals[b])), Val(B))
    return (nothing, nothing)
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(_clear_copy!), xs::Tuple{Any}, dxs::Tuple) where {B}
    _clear_copy!(xs[1])
    dxs[1] === nothing || ntuple(b -> _clear_copy!(@inbounds(dxs[1].vals[b])), Val(B))
    return (nothing, nothing)
end
@inline jvp_batch(
::Val{B}, ::typeof(_deepcopy), xs::Tuple{Any}, dxs::Tuple) where {B} = jvp_batch(
    Val(B), deepcopy, xs, dxs)

# Dict & IdDict operations (primal mutated ONCE, all `B` tangent dicts kept in sync!)
@inline function jvp_batch(
        ::Val{B}, ::typeof(_dict_new), xs::Tuple{Type}, ::Tuple) where {B}
    y = _dict_new(xs[1])
    return (y, TangentBatch(ntuple(_ -> _dict_new(xs[1]), Val(B))))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(_dict_value), xs::Tuple{Dict,Int}, dxs::Tuple) where {B}
    d, i = xs
    v = _dict_value(d, i)
    dd = dxs[1]
    dd === nothing && return (v, nothing)
    ntuple(b -> _check_layout(d, @inbounds(dd.vals[b])), Val(B))
    _is_fwd_inactive(typeof(v)) && return (v, nothing)
    return (v, TangentBatch(ntuple(b -> _dict_value(@inbounds(dd.vals[b]), i), Val(B))))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(_dict_value), xs::Tuple{IdDict,Any}, dxs::Tuple) where {B}
    v = _dict_value(xs...)
    dd = dxs[1]
    (dd === nothing || _is_fwd_inactive(typeof(v))) && return (v, nothing)
    return (v, TangentBatch(ntuple(b -> _dict_value(@inbounds(dd.vals[b]), xs[2]), Val(B))))
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(_dict_set!), xs::Tuple{Dict{K,V},Any,Any}, dxs::Tuple) where {
        B,K,V}
    d, v, key = xs
    dd, dv, dkey = dxs
    dkey === nothing ||
        throw(ArgumentError("IRDiff forward mode cannot differentiate the keys of a `Dict`"))
    if dd === nothing
        dv === nothing || _throw_const_write()
        _dict_set!(d, v, key)
    else
        ntuple(b -> _check_layout(d, @inbounds(dd.vals[b])), Val(B))
        _dict_set!(d, v, key)
        ntuple(b -> _dict_set!(@inbounds(dd.vals[b]), to_component(v, _lane(dv, b)), key),
            Val(B))
    end
    return (nothing, nothing)
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(_dict_set!), xs::Tuple{IdDict,Any,Any}, dxs::Tuple) where {B}
    d, v, key = xs
    dd, dv, _ = dxs
    _dict_set!(d, v, key)
    if dd !== nothing
        ntuple(b -> _dict_set!(@inbounds(dd.vals[b]), to_component(v, _lane(dv, b)), key),
            Val(B))
    elseif dv !== nothing
        _throw_const_write()
    end
    return (nothing, nothing)
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(_dict_delete!), xs::Tuple{Dict,Int}, dxs::Tuple) where {B}
    d, i = xs
    dd = dxs[1]
    if dd !== nothing
        ntuple(Val(B)) do b
            ddb = @inbounds dd.vals[b]
            _check_layout(d, ddb)
            _dict_delete!(ddb, i)
        end
    end
    _dict_delete!(d, i)
    return (nothing, nothing)
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(_dict_delete!), xs::Tuple{IdDict,Any}, dxs::Tuple) where {B}
    _dict_delete!(xs...)
    dd = dxs[1]
    dd === nothing || ntuple(b -> _dict_delete!(@inbounds(dd.vals[b]), xs[2]), Val(B))
    return (nothing, nothing)
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(_dict_empty!), xs::Tuple{Dict}, dxs::Tuple) where {B}
    _dict_empty!(xs[1])
    dd = dxs[1]
    dd === nothing || ntuple(b -> _dict_empty!(@inbounds(dd.vals[b])), Val(B))
    return (nothing, nothing)
end
@inline function jvp_batch(
        ::Val{B}, ::typeof(_dict_empty!), xs::Tuple{IdDict}, dxs::Tuple) where {B}
    _dict_empty!(xs[1])
    dd = dxs[1]
    dd === nothing || ntuple(b -> _dict_empty!(@inbounds(dd.vals[b])), Val(B))
    return (nothing, nothing)
end

#=============================================================================
 10. Bridges (`_entry_jvp_batch`, `enzyme_forward_batch`, `chainrule_forward_batch`)
     & Generic pure fallback
=============================================================================#

@inline _entry_tangent_batch(d) = d
@inline _entry_tangent_batch(d::TangentBatch{B,T}) where {B,T<:_UnitTriangular} = TangentBatch(
    map(_natural, d.vals))
@inline _entry_tangents_batch(f, dxs::Tuple) = map(_entry_tangent_batch, dxs)
for F in (typeof(copyto!), typeof(LinearAlgebra.lmul!), typeof(LinearAlgebra.rmul!),
    typeof(LinearAlgebra.ldiv!), typeof(LinearAlgebra.rdiv!))
    @eval @inline _entry_tangents_batch(::$F, dxs::Tuple) = dxs
end

@inline _entry_jvp_batch(::Val{B}, f::F, xs::Tuple, dxs::Tuple) where {B,F} = jvp_batch(
    Val(B), f, xs, _entry_tangents_batch(f, dxs))

const _BatchFwdRuleConfig{NP,NS,B} = EnzymeCore.EnzymeRules.FwdConfig{NP,NS,B,false,false}
@inline _enzyme_batch_ann(::Val{B}, x, ::Nothing) where {B} = EnzymeCore.Const(x)
@inline _enzyme_batch_ann(::Val{B}, x, dx) where {B} = EnzymeCore.BatchDuplicated(
    x, to_tangent_batch(Val(B), x, dx).vals)

"""
    enzyme_forward_batch(::Val{B}, f, df, ::Type{R}, xs::Tuple, dxs::Tuple) -> (y, dy)

Call `EnzymeRules.forward` using `BatchDuplicated` when the rule supports width `B`,
or fall back to per-lane width-1 `enzyme_forward` otherwise.
"""
@inline function enzyme_forward_batch(
        ::Val{B}, f::F, df, ::Type{R}, xs::Tuple, dxs::Tuple) where {B,F,R}
    if f === Core.kwcall
        kw = xs[1]
        f_ann = EnzymeCore.Const(xs[2])
        args, dargs = Base.tail(Base.tail(xs)), Base.tail(Base.tail(dxs))
    else
        kw = (;)
        f_ann = _enzyme_batch_ann(Val(B), f, df)
        args, dargs = xs, dxs
    end
    anns = map((x, dx) -> _enzyme_batch_ann(Val(B), x, dx), args, dargs)
    if _is_fwd_inactive(R)
        cfg = _BatchFwdRuleConfig{R !== Nothing,false,B}()
        if applicable(EnzymeCore.EnzymeRules.forward, cfg, f_ann, EnzymeCore.Const{R},
            anns...)
            y = EnzymeCore.EnzymeRules.forward(
                cfg, f_ann, EnzymeCore.Const{R}, anns...; kw...)
            return (y, nothing)
        end
        return enzyme_forward(f, _lane(df, 1), R, xs, _extract_lane(dxs, 1))
    end
    cfg = _BatchFwdRuleConfig{true,true,B}()
    RT = EnzymeCore.BatchDuplicated{R,B}
    if applicable(EnzymeCore.EnzymeRules.forward, cfg, f_ann, RT, anns...)
        r = EnzymeCore.EnzymeRules.forward(cfg, f_ann, RT, anns...; kw...)
        return (r.val, TangentBatch(r.dval))
    end
    return _enzyme_forward_lanes(Val(B), f, df, R, xs, dxs)
end

@inline function _enzyme_forward_lanes(
        ::Val{B}, f::F, df, ::Type{R}, xs::Tuple, dxs::Tuple) where {B,F,R}
    y, d1 = enzyme_forward(f, _lane(df, 1), R, xs, _extract_lane(dxs, 1))
    d1 === nothing && return (y, nothing)
    rest = ntuple(
        i -> enzyme_forward(f, _lane(df, i + 1), R, xs, _extract_lane(dxs, i + 1))[2],
        Val(B - 1))
    return (y, _pack_batch(y, d1, rest))
end

"""
    chainrule_forward_batch(::Val{B}, rcfg, f, df, xs::Tuple, dxs::Tuple) -> (y, dy)

Call `ChainRulesCore.frule` per lane for `f(xs...)` and pack the `B` tangents into `TangentBatch{B}`.
"""
@inline function chainrule_forward_batch(
        ::Val{B}, rcfg::IRDiffForwardRuleConfig, f::F, df, xs::Tuple, dxs::Tuple) where {
        B,F}
    y, d1 = chainrule_forward(rcfg, f, _lane(df, 1), xs, _extract_lane(dxs, 1))
    d1 === nothing && return (y, nothing)
    rest = ntuple(
        i -> chainrule_forward(rcfg, f, _lane(df, i + 1), xs, _extract_lane(dxs, i + 1))[2],
        Val(B - 1))
    return (y, _pack_batch(y, d1, rest))
end

# Generic pure fallback (every mutating `jvp` in IRDiff has a dedicated single-primal `jvp_batch` above)
@inline function jvp_batch(::Val{B}, f::F, xs::Tuple, dxs::Tuple) where {B,F}
    r1 = jvp(f, xs, _extract_lane(dxs, 1))
    y = r1[1]
    d1 = r1[2]
    d1 === nothing && return (y, nothing)
    rest = ntuple(i -> jvp(f, xs, _extract_lane(dxs, i + 1))[2], Val(B - 1))
    return (y, _pack_batch(y, d1, rest))
end
@inline function jvp_batch(::Val{B}, ::Type{T}, xs::Tuple, dxs::Tuple) where {B,T}
    r1 = jvp(T, xs, _extract_lane(dxs, 1))
    y = r1[1]
    d1 = r1[2]
    d1 === nothing && return (y, nothing)
    rest = ntuple(i -> jvp(T, xs, _extract_lane(dxs, i + 1))[2], Val(B - 1))
    return (y, _pack_batch(y, d1, rest))
end
