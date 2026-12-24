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
                                       Base.Broadcast.materialize(bc)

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
    d === nothing && return (Base.Broadcast.materialize(bc), nothing)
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
    mask = _tangent_mask(dvals)
    k = _dual_kernel(f, mask)
    _any_host_array_val(dvals...) && return _jvp_tuple_plan_call(f, df, vals, dvals)
    T = Base.promote_op(
        k, map(Core.Typeof, vals)..., map(Core.Typeof, _drop_nothing(dvals))...)
    return _select_tuple_call(T, k, f, df, vals, dvals)
end
@inline function _jvp_tuple_call(::Type{T}, df::DF, vals::Tuple, dvals::Tuple) where {T,DF}
    mask = _tangent_mask(dvals)
    k = _dual_kernel(T, mask)
    _any_host_array_val(dvals...) && return _jvp_tuple_plan_call(T, df, vals, dvals)
    R = Base.promote_op(
        k, map(Core.Typeof, vals)..., map(Core.Typeof, _drop_nothing(dvals))...)
    return _select_tuple_call(R, k, T, df, vals, dvals)
end

@inline function _select_tuple_call(
        ::Type{T}, k, f, ::Nothing, vals, dvals) where {T<:_DualResult}
    r = _apply_kernel(k, vals, dvals)
    return (_dual_val(r), _dual_deriv(r))
end
@inline _select_tuple_call(::Type{Union{}}, k, f, ::Nothing, vals, dvals) = _jvp_tuple_plan_call(
    f, nothing, vals, dvals)
@inline _select_tuple_call(::Type{T}, k, f, df, vals, dvals) where {T} = _jvp_tuple_plan_call(
    f, df, vals, dvals)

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
    y = Base.Broadcast.materialize(bc)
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
        y = isempty(pairs) ? Base.Broadcast.materialize(bc) : _dual_val.(pairs)
        return (y, to_tangent(y, _dual_deriv.(pairs)))
    end
    y = similar(kbc, R)
    dy = similar(kbc, R)
    _broadcast_loop!(y, dy, kbc)
    return (y, dy)
end

@inline function _broadcast_loop!(y, dy, kbc::_BC)
    p = Base.Broadcast.preprocess(y, kbc)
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
        Base.Broadcast.materialize!(dest, bc)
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
    Base.Broadcast.materialize!(dest, bc)
    return nothing
end
@inline function _run_broadcast!(
        ::Base.Broadcast.DefaultArrayStyle, dest, ddest, bc, k, args)
    kbc = Base.Broadcast.instantiate(
        _BC{Base.Broadcast.DefaultArrayStyle{ndims(dest)}}(k, args, axes(dest)))
    _broadcast_loop!(dest, ddest, kbc)
    return nothing
end

@inline _bc_dual_el(x::T, ::Nothing) where {T} = x
@inline _bc_dual_el(x::T, dx::T) where {T<:AbstractFloat} = _ScalarDual{T}(x, dx)
@inline _bc_dual_el(x::Real, dx::Real) = _ScalarDual(x, dx)

@generated function _bc_fused_rev_dual!(
        dargs::D, ddargs::DD, dy::DY, ddy::DDY, f::F, flat_args::A,
        dflat_args::DA) where {
        D<:Tuple,DD,DY<:AbstractArray,DDY,F<:_Fused,A<:Tuple,DA}
    N = fieldcount(A)
    act_mask = ntuple(i -> fieldtype(D, i) !== Nothing, N)
    init_stmts = Expr[]
    elem_exprs = Any[]
    dedup_elem_exprs = Any[]
    arr_types = Type[DY]
    DDY !== Nothing && push!(arr_types, DDY)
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
        if AT <: AbstractArray && eltype(AT) <: AbstractFloat && DAT !== Nothing &&
           DAT <: AbstractArray && eltype(DAT) <: Real
            push!(act_in_arrs, i)
        end
        DT = fieldtype(D, i)
        DDT = DD === Nothing ? Nothing : fieldtype(DD, i)
        if DT <: AbstractArray && DDT !== Nothing && DDT <: AbstractArray
            push!(act_out_arrs, i)
        end
    end
    can_dedup = length(act_in_arrs) >= 2 || length(act_out_arrs) >= 2
    first_in = isempty(act_in_arrs) ? 0 : act_in_arrs[1]
    first_out = isempty(act_out_arrs) ? 0 : act_out_arrs[1]

    for i in 1:N
        AT = fieldtype(A, i)
        DAT = DA === Nothing ? Nothing : fieldtype(DA, i)
        if AT <: AbstractArray
            asym = Symbol(:a_, i)
            push!(init_stmts, :($asym = getfield(flat_args, $i)))
            push!(arr_types, AT)
            if eltype(AT) <: AbstractFloat && DAT !== Nothing && DAT <: AbstractArray &&
               eltype(DAT) <: Real
                dasym = Symbol(:da_src_, i)
                push!(init_stmts, :($dasym = getfield(dflat_args, $i)))
                push!(arr_types, DAT)
                push!(elem_exprs,
                    :(_bc_dual_el(@inbounds($asym[idx]), @inbounds($dasym[idx]))))
                push!(dedup_elem_exprs, :x_shared)
            else
                push!(elem_exprs, :(@inbounds $asym[idx]))
                push!(dedup_elem_exprs, :(@inbounds $asym[idx]))
            end
        elseif AT <: Base.RefValue
            if eltype(AT) <: AbstractFloat && DAT !== Nothing && DAT <: Base.RefValue &&
               eltype(DAT) <: Real
                rsym = Symbol(:r_, i)
                push!(init_stmts,
                    :($rsym = _bc_dual_el(
                        getfield(flat_args, $i)[], getfield(dflat_args, $i)[])))
                push!(elem_exprs, rsym)
                push!(dedup_elem_exprs, rsym)
            else
                ex = :(_bc_elem(getfield(flat_args, $i), idx))
                push!(elem_exprs, ex)
                push!(dedup_elem_exprs, ex)
            end
        elseif AT <: AbstractFloat && DAT !== Nothing
            ssym = Symbol(:s_, i)
            push!(init_stmts,
                :($ssym = _bc_dual_el(getfield(flat_args, $i), getfield(dflat_args, $i))))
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
                :(@inbounds $dsym[idx] += convert(eltype($dsym), _dual_val($gsym))))
            push!(ret_elems, dsym)
            if DDT !== Nothing && DDT <: AbstractArray
                ddsym = Symbol(:dda_, i)
                push!(init_stmts, :($ddsym = getfield(ddargs, $i)))
                push!(arr_types, DDT)
                push!(accum_stmts,
                    :(@inbounds $ddsym[idx] += convert(eltype($ddsym), _dual_deriv($gsym))))
                push!(dret_elems, ddsym)
            else
                st = :(!_is_zero_deriv(_dual_deriv($gsym)) && _throw_const_write())
                push!(accum_stmts, st)
                push!(dedup_accum_stmts, :($gsym = getfield(gs, $i)))
                push!(dedup_accum_stmts,
                    :(@inbounds $dsym[idx] += convert(eltype($dsym), _dual_val($gsym))))
                push!(dedup_accum_stmts, st)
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
                push!(target, :($ssym += convert($ET, _dual_val($gsym))))
            end
            push!(fin_stmts, :($dsym[] += $ssym))
            push!(ret_elems, dsym)
            if DDT !== Nothing && DDT <: Base.RefValue
                ddsym = Symbol(:ddr_, i)
                dssym = Symbol(:dsr_, i)
                DET = eltype(DDT)
                push!(init_stmts, :($ddsym = getfield(ddargs, $i)))
                push!(init_stmts, :($dssym = zero($DET)))
                for target in (accum_stmts, dedup_accum_stmts)
                    push!(target, :($dssym += convert($DET, _dual_deriv($gsym))))
                end
                push!(fin_stmts, :($ddsym[] += $dssym))
                push!(dret_elems, ddsym)
            else
                push!(dret_elems, :nothing)
            end
        else
            ssym = Symbol(:sn_, i)
            gsym = Symbol(:g_, i)
            push!(init_stmts, :($ssym = getfield(dargs, $i)))
            for target in (accum_stmts, dedup_accum_stmts)
                push!(target, :($gsym = getfield(gs, $i)))
                push!(target, :($ssym += convert($DT, _dual_val($gsym))))
            end
            push!(ret_elems, ssym)
            if DDT !== Nothing
                dssym = Symbol(:dsn_, i)
                push!(init_stmts, :($dssym = getfield(ddargs, $i)))
                for target in (accum_stmts, dedup_accum_stmts)
                    push!(target, :($dssym += convert($DDT, _dual_deriv($gsym))))
                end
                push!(dret_elems, dssym)
            else
                dssym = Symbol(:dsn_, i)
                push!(init_stmts, :($dssym = zero($DT)))
                for target in (accum_stmts, dedup_accum_stmts)
                    push!(target, :($dssym += convert($DT, _dual_deriv($gsym))))
                end
                push!(dret_elems, dssym)
            end
        end
    end
    use_linear = all(T -> IndexStyle(T) === IndexLinear(), arr_types)
    iter_ex = use_linear ? :(eachindex(IndexLinear(), dy)) : :(CartesianIndices(axes(dy)))
    dy_ex = DDY === Nothing ? :(@inbounds dy[idx]) :
            :(_bc_dual_el(@inbounds(dy[idx]), @inbounds(ddy[idx])))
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
        dedup_in_stmt = first_in == 0 ? :nothing :
                        :(x_shared = _bc_dual_el(
            @inbounds($(Symbol(:a_, first_in))[idx]),
            @inbounds($(Symbol(:da_src_, first_in))[idx])))
        dedup_call = Expr(:call, :_fused_pullback_kernel, :f, :(Val{$act_mask}()), dy_ex,
            dedup_elem_exprs...)
        dedup_out_stmts = Expr[]
        if first_out != 0
            gsum = foldl((a, b) -> :($a + $b), (:(getfield(gs, $k)) for k in act_out_arrs))
            dsym0 = Symbol(:da_, first_out)
            ddsym0 = Symbol(:dda_, first_out)
            push!(dedup_out_stmts, :(g_tot = $gsum))
            push!(dedup_out_stmts,
                :(@inbounds $dsym0[idx] += convert(eltype($dsym0), _dual_val(g_tot))))
            push!(dedup_out_stmts,
                :(@inbounds $ddsym0[idx] += convert(eltype($ddsym0), _dual_deriv(g_tot))))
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

@inline function forward_rule(::typeof(_bc_fused_rev_prim!),
        xs::Tuple{Tuple,AbstractArray,_Fused,Tuple}, dxs::Tuple)
    dargs, dy, f, flat_args = xs
    ddargs, ddy, _, dflat_args = dxs
    if ddargs === nothing && ddy === nothing && dflat_args === nothing
        return (_bc_fused_rev!(dargs, dy, f, flat_args), nothing)
    end
    return _bc_fused_rev_dual!(dargs, ddargs, dy, ddy, f, flat_args, dflat_args)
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
