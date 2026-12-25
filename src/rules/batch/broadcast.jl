#=============================================================================
 Fused Batched Broadcast (`materialize`, `materialize!`, `map`, `map!`)
=============================================================================#

@inline _bdual_val(r) = r
@inline _bdual_deriv(r, ::Int) = _zero_element(r)

# Zero-overhead wrapper presenting `B` tangent arrays as an array of `NTuple{B,T}`
struct _BatchBroadcastArray{B,T,N,A<:AbstractArray{T,N}} <: AbstractArray{NTuple{B,T},N}
    arrays::NTuple{B,A}
    # Built with all its parameters (the default constructor leaves `T` and `N` unbound for no array)
    function _BatchBroadcastArray{B,T,N,A}(
            arrays::NTuple{B,A}) where {B,T,N,A<:AbstractArray{T,N}}
        return new{B,T,N,A}(arrays)
    end
end
function Adapt.adapt_structure(to, a::_BatchBroadcastArray{B,T,N}) where {B,T,N}
    arrays = map(x -> Adapt.adapt(to, x), a.arrays)
    return _BatchBroadcastArray{B,T,N,typeof(first(arrays))}(arrays)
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

# No memory to report: a destination that may share memory with a lane is compared with it before the lanes are wrapped
# (`_unalias_batch_op`), the others are new. A second copy here would be wrong for `v .+= x` when the view `v` repeats
# an index: each addition reads the result of the previous one. The generic method hashes the wrapper, which never
# matches either but costs more than the broadcast of a small array.
Base.dataids(::_BatchBroadcastArray) = ()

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
    if _same_shape(y, first(dys), p.args)
        f, args = p.f, _whole_arrays(p.args)
        @inbounds @simd for i in eachindex(IndexLinear(), y)
            r = f(_elements(args, i)...)
            y[i] = _bdual_val(r)
            _store_batch_deriv!(dys, i, r)
        end
        return nothing
    end
    @inbounds @simd for I in eachindex(p)
        r = p[I]
        y[I] = _bdual_val(r)
        _store_batch_deriv!(dys, I, r)
    end
    return nothing
end

@inline @generated function _fits_kernel_batch(
        ::Val{B}, args::A, dargs::D) where {B,A<:Tuple,D<:Tuple}
    return _fits_kernel(A, _emit_flat_tangents_batch!(Any[], B, A, D, :args, :dargs))
end
@inline _unfuse_arg_batch(::Val{B}, a, d) where {B} = (a, d)
@inline _unfuse_arg_batch(::Val{B}, a::_BC, d) where {B} = _jvp_materialize_batch(
    Val(B), a, d)

# Same as `_limit_args`, for a batch
@inline function _limit_args_batch(::Val{B}, bc::_BC{S}, d) where {B,S}
    d === nothing && return (bc, d)
    _any_f_tangent_batch(bc, d) && return (bc, d)
    dargs = _bc_args_tangent_batch(Val(B), bc, d)
    _fits_kernel_batch(Val(B), bc.args, dargs) && return (bc, d)
    _store_numbers(bc.args) || return (bc, d)
    vals = map((a, da) -> _unfuse_arg_batch(Val(B), a, da), bc.args, dargs)
    return (_BC{S}(bc.f, map(first, vals), bc.axes),
        StructTangent{_BC}((nothing, nothing, map(last, vals), nothing)))
end

# The products with the partial derivatives, for all the directions at once. `nothing` when the elements are not all numbers.
@inline function _try_products(
        w::Val, bc::_BC{S}, d, operands::O = _batch_bc_operands) where {S,O}
    _any_f_tangent_batch(bc, d) && return nothing
    flat = _flatten(bc)
    dargs = _flat_tangents_batch(w, bc.args, _bc_args_tangent_batch(w, bc, d))
    k = _as_fused(flat.f, Val(length(flat.args)))
    _all_derived(k) && _all_numbers(k, flat.args) || return nothing
    return _BC{S}(_tangent_kernel(_tangent_mask(dargs), k),
        (flat.args..., operands(w, dargs)...), flat.axes)
end

"""
    _BatchPlanKernel{B,Mask}

`f` evaluated by its own forward plan, for elements that are not all numbers: one call computes the
value and the `B` derivatives. A call for each direction would repeat the effects of `f` (a counter, a sum kept in a
`Ref`), and its value would hold other objects than its derivatives.
"""
struct _BatchPlanKernel{B,Mask,F,DF,C}
    f::F
    df::DF
    closure::C
end
@inline function (k::_BatchPlanKernel{B,Mask})(vals::Vararg{Any,M}) where {B,Mask,M}
    ds = map(_element_tangent_batch, _kernel_tangents(Val(Mask), vals))
    y, dy = k.closure(k.f, _kernel_primals(Val(Mask), vals)..., k.df, ds...)
    return _join_batch_dual(Val(B), y, dy)
end
@inline _join_batch_dual(::Val, y, ::Nothing) = y
@inline _join_batch_dual(::Val, y, dy) = _ValueAndTangent(y, dy)
@inline _split_batch_dual(::Val, r) = (r, nothing)
@inline _split_batch_dual(::Val, r::_ValueAndTangent) = (r.val, r.deriv)
@inline _element_tangent_batch(::Nothing) = nothing
@inline _element_tangent_batch(d::TangentBatch) = d
@inline _element_tangent_batch(d::Tuple) = TangentBatch(d)
@inline _bdual_val(r::_ValueAndTangent) = r.val
@inline _bdual_deriv(r::_ValueAndTangent, b::Int) = to_component(r.val, _lane(r.deriv, b))

Base.@constprop :aggressive @noinline function _batch_plan_kernel(::Val{B}, f::F, df::DF,
        ::Val{Mask}, args::Tuple) where {B,F,DF,Mask}
    tt = Tuple{Core.Typeof(f),map(_bc_eltype, args)...}
    c = _forward_plan(
        tt, (df !== nothing, Mask...), IRDiffConfig(forward = true, width = B)).closure
    return _BatchPlanKernel{B,Mask,F,DF,typeof(c)}(f, df, c)
end

# The operands of a `_BatchPlanKernel`: those of a dual kernel, except that a `Ref` may hold anything
@inline _batch_plan_operand(w::Val, d) = _batch_bc_operand(w, d)
# Lazy: an `Adjoint` of tuples cannot be read
@inline function _batch_plan_operand(
        w::Val{B}, d::TangentBatch{B,T}) where {B,T<:AbstractArray}
    isbitstype(T) || return _batch_bc_operand(w, d)
    return Base.Broadcast.instantiate(Base.Broadcast.broadcasted(tuple, d.vals...))
end
@inline _batch_plan_operand(::Val{B}, d::TangentBatch{B,<:Base.RefValue}) where {B} = Ref(
    TangentBatch(map(getindex, d.vals)))
@inline _batch_plan_operands(::Val, ::Tuple{}) = ()
@inline _batch_plan_operands(w::Val, t::Tuple{Nothing,Vararg}) = _batch_plan_operands(
    w, Base.tail(t))
@inline _batch_plan_operands(w::Val, t::Tuple) = (
    _batch_plan_operand(w, t[1]), _batch_plan_operands(w, Base.tail(t))...)

@inline _bc_f_tangent_batch(bc::_BC, d::StructTangent) = _bc_f_tangent(bc, d)
@inline _bc_f_tangent_batch(::_BC, ::Nothing) = nothing
@inline function _bc_f_tangent_batch(bc::_BC, d::TangentBatch)
    dfs = map(di -> _bc_f_tangent(bc, di), d.vals)
    return first(dfs) === nothing ? nothing : TangentBatch(dfs)
end

@inline function _batch_plan_bc(w::Val{B}, bc::_BC{S}, d) where {B,S}
    dargs = _bc_args_tangent_batch(w, bc, d)
    if _any_f_tangent_batch(bc, d)
        # As in `_unfuse`
        vals = map((a, da) -> _unfuse_arg_batch(w, a, da), bc.args, dargs)
        node, ds = _BC{S}(bc.f, map(first, vals), bc.axes), map(last, vals)
        df = to_tangent_or_nothing_batch(w, bc.f, _bc_f_tangent_batch(bc, d))
    else
        node, df, ds = _flatten(bc), nothing, _flat_tangents_batch(w, bc.args, dargs)
    end
    k = _batch_plan_kernel(w, node.f, df, _tangent_mask(ds), node.args)
    return _BC{S}(k, (node.args..., _batch_plan_operands(w, ds)...), node.axes)
end

# Arrays stored in line, such as `SVector`: the directions of an element are a tuple, in an array of the same kind
@inline function _jvp_materialize_inline_batch(w::Val{B}, bc::_BC{S}, d) where {B,S}
    kbc = _try_products(w, bc, d, _batch_plan_operands)
    kbc === nothing && return _materialize_inline_batch(w, _batch_plan_bc(w, bc, d))
    return _materialize_inline_batch(w, kbc)
end
@inline function _materialize_inline_batch(w::Val, kbc::_BC)
    pairs = Base.Broadcast.materialize(kbc)
    y = map(_bdual_val, pairs)
    return (
        y, TangentBatch(ntuple(b -> to_tangent(y, map(r -> _bdual_deriv(r, b), pairs)), w)))
end

# Per-lane fallback for the arrays without scalar indexing or with a structure of their own (GPU, structured matrices):
# one broadcast for the value and one for each derivative.
@inline function _jvp_materialize_lanes(::Val{B}, bc::_BC, d) where {B}
    y = Base.Broadcast.materialize(_plain(bc))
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

@inline function forward_rule(w::Val{B}, ::typeof(_buffered_broadcast),
        xs::Tuple{Stack,_BC}, dxs::Tuple) where {B}
    s, bc = xs
    ds, d = dxs
    bc, d = _limit_args_batch(w, bc, d)
    kbc = _try_products(w, bc, d)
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
    d === nothing && return (Base.Broadcast.materialize(_plain(bc)), nothing)
    res = _tuple_bc_eval_batch(Val(B), bc, d, _tuple_bc_val_len(bc))
    y, dy = map(first, res), map(last, res)
    return (y, _all_nothing(dy) ? nothing : to_tangent_batch(Val(B), y, dy))
end
# As `_tuple_bc_eval` for one direction: each element of the tuple has its own type
@inline _tuple_bc_eval_batch(::Val, ::_BC, d, ::Val{0}) = ()
@inline _tuple_bc_eval_batch(w::Val, bc::_BC, d, ::Val{N}) where {N} = (
    _tuple_bc_eval_batch(w, bc, d, Val(N - 1))..., _jvp_tuple_bc_at_batch(w, bc, d, Val(N)))
@inline function _jvp_tuple_bc_at_batch(w::Val{B}, bc::_BC, d, i::Val) where {B}
    pairs = _jvp_tuple_args_at_batch(w, bc.args, _bc_args_tangent_batch(w, bc, d), i)
    vals, dvals = map(first, pairs), map(last, pairs)
    df = _bc_f_tangent_batch(bc, d)
    df === nothing && _all_nothing(dvals) && return (bc.f(vals...), nothing)
    return _jvp_tuple_call_batch(w, bc.f, df, vals, dvals)
end
@inline _jvp_tuple_args_at_batch(::Val, ::Tuple{}, ::Tuple{}, ::Val) = ()
@inline _jvp_tuple_args_at_batch(w::Val, args::Tuple, dargs::Tuple, i::Val) = (
    _jvp_tuple_arg_at_batch(w, args[1], dargs[1], i),
    _jvp_tuple_args_at_batch(w, Base.tail(args), Base.tail(dargs), i)...)
@inline _jvp_tuple_arg_at_batch(w::Val, a::_BC, da, i::Val) = _jvp_tuple_bc_at_batch(
    w, a, da, i)
@inline function _jvp_tuple_arg_at_batch(::Val{B}, a, da, i::Val) where {B}
    v = first(_jvp_tuple_arg_at(a, nothing, i))
    (da === nothing || _is_fwd_inactive(typeof(v))) && return (v, nothing)
    return (
        v, TangentBatch(ntuple(b -> last(_jvp_tuple_arg_at(a, _lane(da, b), i)), Val(B))))
end
@inline function _jvp_tuple_call_batch(
        w::Val{B}, f::F, df, vals::Tuple, dvals::Tuple) where {B,F}
    k = _as_fused(f, Val(length(vals)))
    if df === nothing && _all_derived(k) && _takes(f, vals) &&
       _all_numbers(k, map(Ref, vals))
        ops = map(_batch_tuple_operand, _drop_nothing(dvals))
        return _split_batch_dual(
            w, _tangent_kernel(_tangent_mask(dvals), k)(vals..., ops...))
    end
    g = _plain_function(f)
    dfm = to_tangent_or_nothing_batch(w, g, df)
    plan = _forward_plan(_tuple_call_tt(g, vals), _tuple_active_mask((dfm, dvals...)),
        IRDiffConfig(forward = true, width = B))
    return plan.closure(g, vals..., dfm, dvals...)
end
@inline _batch_tuple_operand(d::TangentBatch{<:Any,<:Number}) = d.vals
@inline _batch_tuple_operand(d) = d

@inline _inactive_values_batch(w::Val, bc::_BC, d) = _may_write_tangents(bc, _lane(d, 1)) ?
                                                     _kernel_values(
    _batch_plan_bc(w, bc, d), _bdual_val) : Base.Broadcast.materialize(_plain(bc))
@inline function _jvp_materialize_batch(
        ::Val{B}, bc::_BC{Base.Broadcast.DefaultArrayStyle{0}}, d) where {B}
    d === nothing && return (Base.Broadcast.materialize(_plain(bc)), nothing)
    R = Base.Broadcast.combine_eltypes(bc.f, bc.args)
    isconcretetype(R) && _is_fwd_inactive(R) &&
        return (_inactive_values_batch(Val(B), bc, d), nothing)
    r = Base.Broadcast.instantiate(_batch_kernel_bc(Val(B), bc, d))[CartesianIndex()]
    return _split_batch_dual(Val(B), r)
end

@inline function _batch_kernel_bc(w::Val, bc::_BC, d)
    kbc = _try_products(w, bc, d)
    return kbc === nothing ? _batch_plan_bc(w, bc, d) : kbc
end
# In a function: variables assigned twice would be boxed by the closures of `ntuple`
@inline function _fill_batch(w::Val{B}, kbc::_BC, ::Type{R}) where {B,R}
    ikbc = Base.Broadcast.instantiate(kbc)
    y = similar(ikbc, R)
    dys = ntuple(_ -> similar(ikbc, R), w)
    _broadcast_loop_batch!(w, y, dys, ikbc)
    return (y, TangentBatch(dys))
end

@inline function _jvp_materialize_batch(
        ::Val{B}, bc::_BC{Base.Broadcast.DefaultArrayStyle{N}}, d) where {B,N}
    d === nothing && return (Base.Broadcast.materialize(_plain(bc)), nothing)
    R = Base.Broadcast.combine_eltypes(bc.f, bc.args)
    isconcretetype(R) && _is_fwd_inactive(R) &&
        return (_inactive_values_batch(Val(B), bc, d), nothing)
    if isconcretetype(R) && R <: Number
        bc, d = _limit_args_batch(Val(B), bc, d)
        return _fill_batch(Val(B), _batch_kernel_bc(Val(B), bc, d), R)
    end
    kbc = _batch_plan_bc(Val(B), bc, d)
    isconcretetype(R) && return _fill_batch(Val(B), kbc, R)
    # The elements decide the type of the array
    pairs = Base.Broadcast.materialize(kbc)
    y = isempty(pairs) ? Base.Broadcast.materialize(_plain(bc)) : _bdual_val.(pairs)
    return (y, TangentBatch(ntuple(b -> to_tangent(y, _bdual_deriv.(pairs, b)), Val(B))))
end

@inline function _jvp_materialize_batch(::Val{B}, bc::_BC, d) where {B}
    d === nothing && return (Base.Broadcast.materialize(_plain(bc)), nothing)
    R = Base.Broadcast.combine_eltypes(bc.f, bc.args)
    isconcretetype(R) && _is_fwd_inactive(R) &&
        return (_inactive_values_batch(Val(B), bc, d), nothing)
    isbitstype(Base.promote_op(Base.Broadcast.materialize, typeof(bc))) &&
        return _jvp_materialize_inline_batch(Val(B), bc, d)
    return _jvp_materialize_lanes(Val(B), bc, d)
end

@inline forward_rule(::Val{B}, ::typeof(Base.Broadcast.materialize),
xs::Tuple{_BC}, dxs::Tuple) where {B} = _jvp_materialize_batch(Val(B), xs[1], dxs[1])
@inline forward_rule(::Val{B}, ::typeof(Base.Broadcast.materialize),
xs::Tuple{Any}, dxs::Tuple) where {B} = (xs[1], dxs[1])
@inline forward_rule(::Val{B}, ::typeof(copy),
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
@inline _batch_kernel_nprimals(::_Tangent{Mask}) where {Mask} = Val(
    length(Mask))
@inline _batch_kernel_nprimals(::_BatchPlanKernel{B,Mask}) where {B,Mask} = Val(length(Mask))
@inline @generated function _unalias_batch_kbc_args(
        ::Val{B}, ::Val{M}, dest, ddest_vals::NTuple{B,Any}, args::A) where {B,M,A<:Tuple}
    N = fieldcount(A)
    return Expr(:tuple,
        (i <= M ? :(Base.Broadcast.broadcast_unalias(dest, getfield(args, $i))) :
         :(_unalias_batch_op(dest, ddest_vals, getfield(args, $i))) for i in 1:N)...)
end

@inline function forward_rule(::Val{B}, ::typeof(Base.Broadcast.materialize!),
        xs::Tuple{AbstractArray,_BC}, dxs::Tuple) where {B}
    dest, bc = xs
    ddest, d = dxs
    if d === nothing
        Base.Broadcast.materialize!(dest, _plain(bc))
        if ddest !== nothing
            ntuple(
                b -> fill!(@inbounds(ddest.vals[b]), zero(eltype(@inbounds(ddest.vals[b])))),
                Val(B))
        end
        return (dest, ddest)
    end
    if ddest === nothing
        _is_fwd_inactive(typeof(dest)) && return (
            Base.Broadcast.materialize!(dest,
                _may_write_tangents(bc, _lane(d, 1)) ?
                _inactive_values_batch(Val(B), bc, d) : bc), nothing)
        # The derivative is computed apart, and must be zero
        dtmp = zero_tangent_batch(Val(B), dest)
        forward_rule(Val(B), Base.Broadcast.materialize!, xs, (dtmp, d))
        _check_const_write(dtmp)
        return (dest, nothing)
    end
    style = Base.Broadcast.combine_styles(dest, bc)
    _run_broadcast_batch!(Val(B), style, dest, ddest, bc, d)
    return (dest, ddest)
end
@inline function forward_rule(::Val{B}, ::typeof(Base.Broadcast.materialize!),
        xs::Tuple{AbstractArray,Any}, dxs::Tuple) where {B}
    return forward_rule(Val(B), Base.Broadcast.materialize!,
        (xs[1], Base.Broadcast.broadcasted(identity, xs[2])),
        (dxs[1],
            dxs[2] === nothing ? nothing :
            StructTangent{_BC}((nothing, nothing, (dxs[2],), nothing))))
end

# CPU single-pass in-place fused broadcast
@inline function _run_broadcast_batch!(::Val{B}, ::Base.Broadcast.DefaultArrayStyle,
        dest, ddest::TangentBatch{B}, bc::_BC, d) where {B}
    if dest isa Array
        bc, d = _limit_args_batch(Val(B), bc, d)
    end
    kbc = _batch_kernel_bc(Val(B), bc, d)
    args = _unalias_batch_kbc_args(
        Val(B), _batch_kernel_nprimals(kbc.f), dest, ddest.vals, kbc.args)
    ikbc = Base.Broadcast.instantiate(
        _BC{Base.Broadcast.DefaultArrayStyle{ndims(dest)}}(kbc.f, args, axes(dest)))
    _broadcast_loop_batch!(Val(B), dest, ddest.vals, ikbc)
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
    Base.Broadcast.materialize!(dest, _plain(bc))
    return nothing
end

@inline function forward_rule(
        ::Val{B}, ::typeof(map), xs::Tuple{Any,AbstractArray}, dxs::Tuple) where {B}
    bc = Base.Broadcast.broadcasted(xs[1], xs[2])
    return _jvp_materialize_batch(
        Val(B), bc, StructTangent{_BC}((nothing, dxs[1], (dxs[2],), nothing)))
end
@inline function forward_rule(::Val{B}, ::typeof(map!),
        xs::Tuple{Any,AbstractArray,AbstractArray,Vararg{AbstractArray}},
        dxs::Tuple) where {B}
    f, dest = xs
    df, ddest = dxs
    srcs, dsrcs = Base.tail(Base.tail(xs)), Base.tail(Base.tail(dxs))
    all(a -> axes(a) == axes(dest), srcs) ||
        _throw_unsupported_forward("`map!` over arrays of different axes")
    d = df === nothing && all(isnothing, dsrcs) ? nothing :
        StructTangent{_BC}((nothing, df, dsrcs, nothing))
    return forward_rule(Val(B), Base.Broadcast.materialize!,
        (dest, Base.Broadcast.broadcasted(f, srcs...)), (ddest, d))
end
