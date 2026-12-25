#=============================================================================
 Broadcast
=============================================================================#

const _BC = Base.Broadcast.Broadcasted

# Tangents of the leaves of a `Broadcasted` tree, in the order of `Base.Broadcast.flatten`
@inline _bc_args_tangent(bc::_BC, ::Nothing) = map(Returns(nothing), bc.args)
@inline _bc_args_tangent(bc::_BC, d::StructTangent) = _bc_args_tuple(
    bc.args, getfield(d.fields, Base.fieldindex(_BC, :args)))
@inline _bc_args_tangent(bc::_BC, d::_BC) = _bc_args_tuple(bc.args, d.args)
@inline _bc_args_tuple(args::Tuple, ::Nothing) = map(Returns(nothing), args)
@inline _bc_args_tuple(args::Tuple, d::Tuple) = map(_bc_arg_tangent, args, d)
@inline _bc_arg_tangent(a, ::Nothing) = nothing
@inline _bc_arg_tangent(::_BC, ::Nothing) = nothing
@inline _bc_arg_tangent(a::_BC, d) = d
@inline _bc_arg_tangent(a, d) = _entry_tangent(to_tangent(a, d))

@inline _bc_f_tangent(bc::_BC, ::Nothing) = nothing
@inline _bc_f_tangent(bc::_BC, d::StructTangent) = getfield(
    d.fields, Base.fieldindex(_BC, :f))
@inline _bc_f_tangent(bc::_BC, d::_BC) = _component_tangent(bc.f, d.f)

function _emit_flat_tangents!(
        out::Vector{Any}, @nospecialize(A), @nospecialize(D), a_ex, d_ex)
    N = fieldcount(A)
    for i in 1:N
        Ai = fieldtype(A, i)
        ai = :(getfield($a_ex, $i))
        Di = D === Nothing ? Nothing : fieldtype(D, i)
        di = D === Nothing ? :nothing : :(getfield($d_ex, $i))
        if Ai isa DataType && Ai <: _BC
            subA = fieldtype(Ai, :args)
            if Di === Nothing
                _emit_flat_tangents!(out, subA, Nothing, :(getfield($ai, :args)), :nothing)
            elseif Di isa DataType && Di <: StructTangent
                Flds = fieldtype(Di, :fields)
                args_idx = Base.fieldindex(_BC, :args)
                subD = fieldtype(Flds, args_idx)
                _emit_flat_tangents!(out, subA, subD, :(getfield($ai, :args)),
                    subD === Nothing ? :nothing :
                    :(getfield(getfield($di, :fields), $args_idx)))
            elseif Di isa DataType && Di <: _BC
                subD = fieldtype(Di, :args)
                _emit_flat_tangents!(out, subA, subD, :(getfield($ai, :args)),
                    :(getfield($di, :args)))
            else
                _emit_flat_tangents!(out, subA, Nothing, :(getfield($ai, :args)), :nothing)
            end
        else
            push!(out, Di === Nothing ? :nothing : :(_bc_arg_tangent($ai, $di)))
        end
    end
    return out
end

@inline @generated function _flat_tangents(args::A, d::D) where {A<:Tuple,D<:Tuple}
    out = Any[]
    _emit_flat_tangents!(out, A, D, :args, :d)
    return Expr(:tuple, out...)
end

function _any_f_tangent_type(@nospecialize(T), @nospecialize(D))::Bool
    D === Nothing && return false
    (T isa DataType && T <: _BC) || return false
    A = fieldtype(T, :args)
    if D isa DataType && D <: StructTangent
        Flds = fieldtype(D, :fields)
        (Flds isa DataType && Flds <: Tuple && Base.isconcretetype(Flds)) || return true
        fieldtype(Flds, Base.fieldindex(_BC, :f)) !== Nothing && return true
        DA = fieldtype(Flds, Base.fieldindex(_BC, :args))
        DA === Nothing && return false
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
        _any_f_tangent_type(fieldtype(A, i), fieldtype(DA, i)) && return true
    end
    return false
end

@inline @generated function _any_f_tangent(a::T, d::D) where {T,D}
    return _any_f_tangent_type(T, D)
end

# A broadcast function that captures differentiated values has a tangent of its own, which a fused
# kernel has no place for: evaluate the nested broadcasts one by one instead.
@inline function _unfuse(bc::_BC{S}, d) where {S}
    vals = map(_unfuse_arg, bc.args, _bc_args_tangent(bc, d))
    return (_BC{S}(bc.f, map(first, vals), bc.axes), _bc_f_tangent(bc, d), map(last, vals))
end
@inline _unfuse_arg(a, d) = (a, d)
@inline _unfuse_arg(a::_BC, d) = _jvp_materialize(a, d)

# Julia does not infer the elements of a broadcast with more than 32 arguments: each element is then computed by a call
# at run time, hundreds of times slower. A fused kernel takes the arrays and their tangents, so it reaches the limit with
# 17 active arrays, when the broadcast of the user is still fast. Beyond, the nested broadcasts are evaluated first, each
# in arrays of its own.
const _MAX_KERNEL_ARGS = 32
function _fits_kernel(@nospecialize(A), flat_tangents::Vector{Any})::Bool
    any(T -> T <: _BC, fieldtypes(A)) || return true       # no nested broadcast to evaluate first
    return length(flat_tangents) + count(!=(:nothing), flat_tangents) <= _MAX_KERNEL_ARGS
end
@inline @generated function _fits_kernel(args::A, dargs::D) where {A<:Tuple,D<:Tuple}
    return _fits_kernel(A, _emit_flat_tangents!(Any[], A, D, :args, :dargs))
end

# Whether the value of a nested broadcast can be stored in an array without changing the type of the result
@inline _stores_numbers(a) = true
@inline function _stores_numbers(a::_BC)
    R = Base.Broadcast.combine_eltypes(a.f, a.args)
    return isconcretetype(R) && R <: Number
end
@inline _store_numbers(::Tuple{}) = true
@inline _store_numbers(args::Tuple) = _stores_numbers(args[1]) &&
                                      _store_numbers(Base.tail(args))

# The same broadcast and its tangent, with few enough arguments. The caller must not write in an array that repeats an
# element: a nested broadcast would then read the values from before the first write.
@inline function _limit_args(bc::_BC, d)
    d === nothing && return (bc, d)
    _any_f_tangent(bc, d) && return (bc, d)                # already evaluated one by one
    _fits_kernel(bc.args, _bc_args_tangent(bc, d)) && return (bc, d)
    _store_numbers(bc.args) || return (bc, d)
    node, _, dargs = _unfuse(bc, d)
    return (node, StructTangent{_BC}((nothing, nothing, dargs, nothing)))
end

@inline function _kernel_broadcast(bc::_BC{S}, d) where {S}
    if _any_f_tangent(bc, d)
        node, df, dargs = _unfuse(bc, d)
        return _kernel_broadcasted(node, df, dargs)
    end
    return _kernel_broadcasted(_flatten(bc), nothing,
        _flat_tangents(
            bc.args, _bc_args_tangent(bc, d)))
end
@inline function _kernel_broadcasted(bc::_BC{S}, df, dargs::Tuple) where {S}
    k = elementwise_kernel(bc.f, df, bc.args, dargs)
    return _BC{S}(k, (bc.args..., _drop_nothing(dargs)...), bc.axes)
end

@inline forward_rule(::typeof(Base.Broadcast.materialize), xs::Tuple{_BC}, dxs::Tuple) = _jvp_materialize(
    xs[1], dxs[1])
@inline forward_rule(::typeof(Base.Broadcast.materialize), xs::Tuple{Any}, dxs::Tuple) = (
    xs[1], dxs[1])
@inline forward_rule(::typeof(copy), xs::Tuple{_BC}, dxs::Tuple) = _jvp_materialize(
    xs[1], dxs[1])

@inline function forward_rule(
        ::typeof(_buffered_broadcast), xs::Tuple{Stack,_BC}, dxs::Tuple)
    s, bc = xs
    ds, d = dxs
    kbc = Base.Broadcast.instantiate(_kernel_broadcast(_limit_args(bc, d)...))
    y = _broadcast_buffer(s, kbc)
    if ds === nothing
        dy = similar(kbc, eltype(y))
        _broadcast_loop!(y, dy, kbc)
        _check_const_write(dy)
        return ((y, nothing), (nothing, nothing))
    end
    dy = _broadcast_buffer(ds, kbc)
    _broadcast_loop!(y, dy, kbc)
    return ((y, nothing), (dy, nothing))
end

# Whether the functions of a broadcast may write derivatives into memory: that which they capture, or that which they
# receive as an element. Their result alone does not tell that they have none.
@inline function _may_write_tangents(bc::_BC, d)
    d === nothing && return false
    return _bc_f_tangent(bc, d) !== nothing ||
           _any_memory_element(bc.args, _bc_args_tangent(bc, d))
end
@inline _any_memory_element(::Tuple{}, ::Tuple{}) = false
@inline _any_memory_element(args::Tuple, ds::Tuple) = _is_memory_element(args[1], ds[1]) ||
                                                      _any_memory_element(
    Base.tail(args), Base.tail(ds))
@inline _is_memory_element(a, ::Nothing) = false
@inline _is_memory_element(a, d) = !isbitstype(_bc_eltype(a))
@inline _is_memory_element(a::_BC, d) = _may_write_tangents(a, d)
@inline _is_memory_element(a::_BC, ::Nothing) = false

# The values of a broadcast whose results have no derivative. The kernel runs once per element.
@inline _kernel_values(kbc::_BC{Base.Broadcast.DefaultArrayStyle{0}}, value::V) where {V} = value(
    Base.Broadcast.instantiate(kbc)[CartesianIndex()])
@inline _kernel_values(kbc::_BC, value::V) where {V} = value.(Base.Broadcast.materialize(kbc))
@inline _inactive_values(bc::_BC, d) = _may_write_tangents(bc, d) ?
                                       _kernel_values(_kernel_broadcast(bc, d), _dual_val) :
                                       Base.Broadcast.materialize(_plain(bc))

@inline function _jvp_materialize(bc::_BC, d)
    R = Base.Broadcast.combine_eltypes(bc.f, bc.args)
    if isconcretetype(R) && _is_fwd_inactive(R)
        return (_inactive_values(bc, d), nothing)
    end
    lbc, ld = _limit_args(bc, d)
    kbc = _kernel_broadcast(lbc, ld)
    return _run_broadcast(lbc, Base.Broadcast.instantiate(kbc), R)
end

# Tuple broadcasts may mix element types (e.g. `(Float64, Int)`): evaluate each slot
# independently at compile-time index `Val(I)` so every slot stays concretely typed.
@inline _all_nothing(::Tuple{}) = true
@inline _all_nothing(t::Tuple{Nothing,Vararg}) = _all_nothing(Base.tail(t))
@inline _all_nothing(::Tuple) = false

@inline _any_host_array_val() = false
@inline _any_host_array_val(::Nothing, rest...) = _any_host_array_val(rest...)
@inline _any_host_array_val(d, rest...) = _is_host_array(typeof(d)) ||
                                          _any_host_array_val(rest...)

function _tuple_bc_len_type(@nospecialize(T))
    if T isa DataType && T <: _BC && length(T.parameters) == 4
        A = T.parameters[4]
        A isa DataType && A <: Tuple || return nothing
        n = nothing
        for p in A.parameters
            m = _tuple_bc_len_type(p)
            m === :bad && return :bad
            m === nothing && continue
            if n === nothing || n == 1
                n = m
            elseif m != 1 && m != n
                return :bad
            end
        end
        return n
    elseif T isa DataType && T <: Tuple && Base.isconcretetype(T)
        return fieldcount(T)
    end
    return nothing
end

@inline @generated function _tuple_bc_val_len(bc::BC) where {BC<:_BC}
    n = _tuple_bc_len_type(BC)
    return n isa Int ? :(Val($n)) :
           :(Val(length((bc.axes === nothing ? Base.Broadcast.combine_axes(bc.args...) :
                         bc.axes)[1])))
end

@inline _tuple_bc_eval(::_BC, d, ::Val{0}) = ()
@inline _tuple_bc_eval(bc::_BC, d, ::Val{N}) where {N} = (
    _tuple_bc_eval(bc, d, Val(N - 1))..., _jvp_tuple_bc_at(bc, d, Val(N)))

@inline function _jvp_materialize(bc::_BC{Base.Broadcast.Style{Tuple}}, d)
    d === nothing && return (Base.Broadcast.materialize(_plain(bc)), nothing)
    return _jvp_materialize_tuple(bc, d, _tuple_bc_val_len(bc))
end
@inline _jvp_materialize_tuple(::_BC, d, ::Val{0}) = ((), nothing)
@inline function _jvp_materialize_tuple(bc::_BC, d, v::Val{N}) where {N}
    res = _tuple_bc_eval(bc, d, v)
    y = map(first, res)
    dy = map(last, res)
    return (y, _all_nothing(dy) ? nothing : to_tangent(y, dy))
end

@inline function _jvp_tuple_bc_at(bc::_BC, d, i::Val)
    df = _bc_f_tangent(bc, d)
    dargs = _bc_args_tangent(bc, d)
    pairs = _jvp_tuple_args_at(bc.args, dargs, i)
    vals = map(first, pairs)
    dvals = map(last, pairs)
    if df === nothing && _all_nothing(dvals)
        return (bc.f(vals...), nothing)
    end
    return _jvp_tuple_call(bc.f, df, vals, dvals)
end

@inline _jvp_tuple_args_at(::Tuple{}, ::Tuple{}, ::Val) = ()
@inline _jvp_tuple_args_at(args::Tuple, dargs::Tuple, i::Val) = (
    _jvp_tuple_arg_at(args[1], dargs[1], i),
    _jvp_tuple_args_at(Base.tail(args), Base.tail(dargs), i)...)

@inline _jvp_tuple_arg_at(a::_BC, da, i::Val) = _jvp_tuple_bc_at(a, da, i)
@inline function _jvp_tuple_arg_at(a::Tuple{Any}, da, ::Val)
    v = a[1]
    return (v, da === nothing ? nothing : _component_tangent(v, da[1]))
end
@inline function _jvp_tuple_arg_at(a::Tuple, da, ::Val{I}) where {I}
    v = a[I]
    return (v, da === nothing ? nothing : _component_tangent(v, da[I]))
end
@inline function _jvp_tuple_arg_at(a::Union{Ref,AbstractArray{<:Any,0}}, da, ::Val)
    v = a[]
    return (v, da === nothing ? nothing : _component_tangent(v, da[]))
end
@inline _jvp_tuple_arg_at(a, da, ::Val) = (
    a, da === nothing ? nothing : _component_tangent(a, da))

@inline function _jvp_tuple_call(f::F, df::DF, vals::Tuple, dvals::Tuple) where {F,DF}
    k = _as_fused(f, Val(length(vals)))
    df === nothing && _all_derived(k) && _takes(f, vals) &&
        _all_numbers(k, map(Ref, vals)) ||
        return _jvp_tuple_plan_call(_plain_function(f), df, vals, dvals)
    r = _tangent_kernel(_tangent_mask(dvals), k)(vals..., _drop_nothing(dvals)...)
    return (_dual_val(r), r.deriv)
end

@inline _takes(f, vals::Tuple) = true
@inline _takes(::_Derived{T}, vals::Tuple) where {T} = vals isa T
@inline @generated function _tuple_call_tt(::F, ::V) where {F,V<:Tuple}
    return Tuple{F,V.parameters...}
end
@inline @generated function _tuple_call_tt(::Type{T}, ::V) where {T,V<:Tuple}
    return Tuple{Type{T},V.parameters...}
end
@inline @generated function _tuple_active_mask(::D) where {D<:Tuple}
    return Tuple(fieldtype(D, i) !== Nothing for i in 1:fieldcount(D))
end

@inline function _jvp_tuple_plan_call(f::F, df, vals::Tuple, dvals::Tuple) where {F}
    dfm = to_tangent_or_nothing(f, df)
    dm = map(to_tangent_or_nothing, vals, dvals)
    plan = _forward_plan(
        _tuple_call_tt(f, vals), _tuple_active_mask((dfm, dm...)),
        IRDiffConfig(forward = true))
    return plan.closure(f, vals..., dfm, dm...)
end
@inline function _jvp_tuple_plan_call(::Type{T}, df, vals::Tuple, dvals::Tuple) where {T}
    dm = map(to_tangent_or_nothing, vals, dvals)
    plan = _forward_plan(
        _tuple_call_tt(T, vals), _tuple_active_mask((nothing, dm...)),
        IRDiffConfig(forward = true))
    return plan.closure(T, vals..., nothing, dm...)
end

# Runs `f` with a setting of the task, restored by a `finally`: used by `@allowscalar`
@inline function forward_rule(
        ::typeof(task_local_storage), xs::Tuple{Any,Any,Any}, dxs::Tuple)
    # The function would read the value of the setting without its derivative
    dxs[3] === nothing || _throw_unsupported_forward(
        "`task_local_storage(f, key, value)` with a value that depends on the differentiated arguments")
    return task_local_storage(
        () -> _jvp_tuple_plan_call(xs[1], dxs[1], (), ()), xs[2], xs[3])
end

# Generic styles: two fused broadcasts for GPU arrays and structured matrices, one for the arrays stored in line, such as
# `SVector`
@inline function _run_broadcast(bc::_BC, kbc::_BC, ::Type{R}) where {R}
    if isbitstype(Base.promote_op(Base.Broadcast.materialize, typeof(bc)))
        pairs = Base.Broadcast.materialize(kbc)
        y = map(_dual_val, pairs)
        return (y, to_tangent(y, map(_dual_deriv, pairs)))
    end
    y = Base.Broadcast.materialize(_plain(bc))
    return (y, to_tangent(y, _broadcast_deriv(kbc)))
end
@inline _broadcast_deriv(kbc::_BC{S}) where {S} = Base.Broadcast.materialize(
    _BC{S}(_KernelDeriv(kbc.f), kbc.args, kbc.axes))

@inline function _run_broadcast(
        bc::_BC, kbc::_BC{Base.Broadcast.DefaultArrayStyle{0}}, ::Type{R}) where {R}
    r = kbc[CartesianIndex()]
    return (_dual_val(r), _dual_deriv(r))
end

# CPU arrays: one call of the function computes the value and the derivative of an element. A second call would repeat
# its effects.
@inline function _run_broadcast(
        bc::_BC, kbc::_BC{Base.Broadcast.DefaultArrayStyle{N}}, ::Type{R}) where {N,R}
    if !isconcretetype(R)
        # The elements decide the type of the array
        pairs = Base.Broadcast.materialize(kbc)
        y = isempty(pairs) ? Base.Broadcast.materialize(_plain(bc)) : _dual_val.(pairs)
        return (y, to_tangent(y, _dual_deriv.(pairs)))
    end
    y = similar(kbc, R)
    dy = similar(kbc, R)
    _broadcast_loop!(y, dy, kbc)
    return (y, dy)
end

# A single index for arrays of the same size: Base chooses the index of each array for each element, which may hide from the compiler
# that the loop can be vectorized. Written out for each argument: `map` loses the types of more than 32.
@generated function _whole_arrays(args::A) where {A<:Tuple}
    return Expr(:tuple, (:(_whole(getfield(args, $i))) for i in 1:fieldcount(A))...)
end
# `@inline` does not reach the code of a generated function: without this mark, the tangents of 16 directions go through the memory
@generated function _elements(args::A, i) where {A<:Tuple}
    return Expr(:block, Expr(:meta, :inline),
        Expr(:tuple, (:(_bc_elem(getfield(args, $k), i)) for k in 1:fieldcount(A))...))
end
@inline _whole(a) = a
@inline _whole(a::Base.Broadcast.Extruded) = a.x
@inline _same_shape(y, dy, args::Tuple) = _is_linear(y) && _is_linear(dy) &&
                                          _all_same_shape(axes(y), args)
@inline _is_linear(a::AbstractArray) = IndexStyle(a) === IndexLinear()
@inline _all_same_shape(ax, ::Tuple{}) = true
@inline _all_same_shape(ax, args::Tuple) = _has_shape(ax, _whole(args[1])) &&
                                           _all_same_shape(ax, Base.tail(args))
@inline _has_shape(ax, a) = false
@inline _has_shape(ax, a::Union{Number,Base.RefValue}) = true
@inline _has_shape(ax, a::AbstractArray) = _is_linear(a) && axes(a) == ax
@inline function _broadcast_loop!(y, dy, kbc::_BC)
    p = Base.Broadcast.preprocess(y, kbc)
    if _same_shape(y, dy, p.args)
        f, args = p.f, _whole_arrays(p.args)
        @inbounds @simd for i in eachindex(IndexLinear(), y)
            r = f(_elements(args, i)...)
            y[i] = _dual_val(r)
            dy[i] = _dual_deriv(r)
        end
        return nothing
    end
    @inbounds @simd for I in eachindex(p)
        r = p[I]
        y[I] = _dual_val(r)
        dy[I] = _dual_deriv(r)
    end
    return nothing
end

@inline function forward_rule(
        ::typeof(Base.Broadcast.materialize!), xs::Tuple{AbstractArray,_BC}, dxs::Tuple)
    dest, bc = xs
    ddest, d = dxs
    if d === nothing
        Base.Broadcast.materialize!(dest, _plain(bc))
        ddest === nothing || fill!(ddest, zero(eltype(ddest)))
        return (dest, ddest)
    end
    if ddest === nothing
        _is_fwd_inactive(typeof(dest)) && return (
            Base.Broadcast.materialize!(
                dest, _may_write_tangents(bc, d) ? _inactive_values(bc, d) : bc), nothing)
        # The derivative is computed apart, and must be zero
        dtmp = zero_component(dest)
        forward_rule(Base.Broadcast.materialize!, xs, (dtmp, d))
        _check_const_write(dtmp)
        return (dest, nothing)
    end
    if dest isa Array
        bc, d = _limit_args(bc, d)
    end
    kbc = _kernel_broadcast(bc, d)
    args = map(a -> Base.Broadcast.broadcast_unalias(ddest, a), kbc.args)
    _run_broadcast!(Base.Broadcast.combine_styles(dest, bc), dest, ddest, bc, kbc.f, args)
    return (dest, ddest)
end
@inline forward_rule(::typeof(Base.Broadcast.materialize!), xs::Tuple{AbstractArray,Any}, dxs::Tuple) = forward_rule(
    Base.Broadcast.materialize!, (xs[1], Base.Broadcast.broadcasted(identity, xs[2])),
    (dxs[1],
        dxs[2] === nothing ? nothing :
        StructTangent{_BC}((nothing, nothing, (dxs[2],), nothing))))

# The derivative is written first: it still reads the old primal when `dest` appears in `bc`
@inline function _run_broadcast!(style, dest, ddest, bc, k, args)
    Base.Broadcast.materialize!(ddest, Base.Broadcast.broadcasted(_KernelDeriv(k), args...))
    Base.Broadcast.materialize!(dest, _plain(bc))
    return nothing
end
@inline function _run_broadcast!(
        ::Base.Broadcast.DefaultArrayStyle, dest, ddest, bc, k, args)
    kbc = Base.Broadcast.instantiate(
        _BC{Base.Broadcast.DefaultArrayStyle{ndims(dest)}}(k, args, axes(dest)))
    _broadcast_loop!(dest, ddest, kbc)
    return nothing
end

@inline forward_rule(::typeof(map), xs::Tuple{Any,AbstractArray}, dxs::Tuple) = _jvp_map(
    xs, dxs)
@inline function _jvp_map(xs::Tuple, dxs::Tuple)
    bc = Base.Broadcast.broadcasted(xs[1], xs[2])
    return _jvp_materialize(bc, StructTangent{_BC}((nothing, dxs[1], (dxs[2],), nothing)))
end

@inline function forward_rule(
        ::typeof(map!), xs::Tuple{Any,AbstractArray,AbstractArray,Vararg{AbstractArray}}, dxs::Tuple)
    f, dest = xs
    df, ddest = dxs
    srcs, dsrcs = Base.tail(Base.tail(xs)), Base.tail(Base.tail(dxs))
    all(a -> axes(a) == axes(dest), srcs) ||
        _throw_unsupported_forward("`map!` over arrays of different axes")
    d = df === nothing && all(isnothing, dsrcs) ? nothing :
        StructTangent{_BC}((nothing, df, dsrcs, nothing))
    return forward_rule(Base.Broadcast.materialize!,
        (dest, Base.Broadcast.broadcasted(f, srcs...)), (ddest, d))
end
