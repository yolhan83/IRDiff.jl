#=============================================================================
 Unified Type-Stable High-Level Array/GPU Rule Dispatcher (gpu_fwd / gpu_rev)
=============================================================================#

"""
    _BCShadow{A<:Tuple}

Lightweight parallel shadow tree mirroring a `Base.Broadcast.Broadcasted` tree.
`_flatten_bc_shadows` flattens it in the exact same leaf order as `Base.Broadcast.flatten`.
"""
struct _BCShadow{A<:Tuple}
    args::A
end

@inline _bc_shadow_args(::Nothing) = nothing
@inline _bc_shadow_args(s::_BCShadow) = s.args
@inline _bc_shadow_args(s::Base.Broadcast.Broadcasted) = s.args
@inline _bc_shadow_args(s::NamedTuple{(:style, :f, :args, :axes)}) = s.args
@inline _bc_shadow_args(s::Tuple) = s
@inline _bc_shadow_args(s) = nothing

@inline _bc_leaf_shadow(a, ::Nothing) = nothing
@inline _bc_leaf_shadow(a::T, sh) where {T} = is_inactive_type(T) ? nothing : sh

@inline _flatten_bc_nothings(a::Base.Broadcast.Broadcasted) = _flatten_bc_guided(
    a.args, nothing)
@inline _flatten_bc_nothings(a) = (nothing,)

@inline _flatten_bc_leaf(a::Base.Broadcast.Broadcasted, sh) = _flatten_bc_guided(
    a.args, _bc_shadow_args(sh))
@inline _flatten_bc_leaf(a, sh) = (_bc_leaf_shadow(a, sh),)

@inline _flatten_bc_guided(::Tuple{}, ::Nothing) = ()
@inline _flatten_bc_guided(::Tuple{}, ::Tuple) = ()
@inline function _flatten_bc_guided(args::Tuple, ::Nothing)
    return (_flatten_bc_nothings(args[1])...,
        _flatten_bc_guided(Base.tail(args), nothing)...)
end
@inline function _flatten_bc_guided(args::Tuple, sh::Tuple)
    return (_flatten_bc_leaf(args[1], sh[1])...,
        _flatten_bc_guided(Base.tail(args), Base.tail(sh))...)
end

@inline _flatten_bc_shadows(sh, bc::Base.Broadcast.Broadcasted) = _flatten_bc_guided(
    bc.args, _bc_shadow_args(sh))

@inline _flatten_bc_shadows(::Nothing) = nothing
@inline _flatten_bc_shadows(s::_BCShadow) = _flatten_bc_tuple(s.args)
@inline _flatten_bc_shadows(s::Base.Broadcast.Broadcasted) = _flatten_bc_tuple(s.args)
@inline _flatten_bc_shadows(s::NamedTuple{(:style, :f, :args, :axes)}) = _flatten_bc_shadows(
    s.args)
@inline _flatten_bc_shadows(t::Tuple) = _flatten_bc_tuple(t)
@inline _flatten_bc_shadows(x) = (x,)

@inline _flatten_bc_tuple(::Tuple{}) = ()
@inline function _flatten_bc_tuple(t::Tuple)
    h = t[1]
    rest = _flatten_bc_tuple(Base.tail(t))
    if h isa _BCShadow || h isa Base.Broadcast.Broadcasted
        return (_flatten_bc_tuple(h.args)..., rest...)
    elseif h isa NamedTuple{(:style, :f, :args, :axes)} && h.args isa Tuple
        return (_flatten_bc_tuple(h.args)..., rest...)
    else
        return (h, rest...)
    end
end

# Unified forward dispatcher: returns (primal_result, tape_for_rev)
# The usual push records this result after the broadcast completes.
@inline function _broadcast_buffer(s::Stack{A}, bc) where {A<:Array}
    i = s.ptr + 1
    if i <= length(s.data) && isassigned(s.data, i)
        y = @inbounds s.data[i]
        axes(y) == axes(bc) && return y
    end
    return similar(bc, eltype(A))
end
@inline function _buffered_broadcast(s, bc)
    ibc = Base.Broadcast.instantiate(bc)
    return (copyto!(_broadcast_buffer(s, ibc), ibc), nothing)
end

@inline function gpu_fwd(
        ::typeof(Base.Broadcast.materialize), bc::Base.Broadcast.Broadcasted)
    return (Base.Broadcast.materialize(bc), nothing)
end
@inline function gpu_fwd(::typeof(Base.Broadcast.materialize), x)
    return (Base.Broadcast.materialize(x), nothing)
end
@inline function gpu_fwd(
        ::typeof(Base.Broadcast.materialize!), dest, bc::Base.Broadcast.Broadcasted)
    need_save = _any_alias(_flatten(bc).args, dest)
    return need_save ? gpu_materialize_inplace_fwd!(dest, bc, Val(true)) :
           gpu_materialize_inplace_fwd!(dest, bc, Val(false))
end
@inline function _gpu_materialize_inplace_fwd_checked!(
        ::Val{true}, dest, bc::Base.Broadcast.Broadcasted)
    return gpu_materialize_inplace_fwd!(dest, bc, Val(true))
end
@inline function _gpu_materialize_inplace_fwd_checked!(
        ::Val{false}, dest, bc::Base.Broadcast.Broadcasted)
    return gpu_fwd(Base.Broadcast.materialize!, dest, bc)
end
@inline function _gpu_materialize_inplace_fwd_checked!(
        ::Val{ForceSave}, dest, src) where {ForceSave}
    return gpu_fwd(Base.Broadcast.materialize!, dest, src)
end
@inline function gpu_fwd(::typeof(Base.Broadcast.materialize!), dest, src)
    saved = copy(dest)
    Base.Broadcast.materialize!(dest, src)
    return (dest, saved)
end
@inline gpu_fwd(::typeof(Base.sum), x) = (sum(x), nothing)
@inline gpu_fwd(::typeof(Base.sum), f, x) = (sum(f, x), nothing)
@inline gpu_fwd(::typeof(Base.prod), x) =
    let y = prod(x)
        (y, y)
    end
@inline gpu_fwd(::typeof(Base.maximum), x) =
    let y = maximum(x)
        (y, y)
    end
@inline gpu_fwd(::typeof(Base.minimum), x) =
    let y = minimum(x)
        (y, y)
    end
@inline gpu_fwd(::typeof(Base.mapreduce), f, op, x) =
    let y = mapreduce(f, op, x)
        (y, y)
    end
@inline gpu_fwd(::typeof(Base.:*), A, B) = (A * B, nothing)
@inline gpu_fwd(::typeof(Base.:+), A, B) = (A + B, nothing)
@inline gpu_fwd(::typeof(Base.:-), A, B) = (A - B, nothing)
@inline gpu_fwd(::typeof(Base.:-), A) = (-A, nothing)
@inline gpu_fwd(::typeof(LinearAlgebra.mul!), C, A, B) = gpu_mul_fwd!(C, A, B, Val(true))
@inline gpu_fwd(::typeof(LinearAlgebra.mul!), C, A, B, α, β) = gpu_mul5_fwd!(
    C, A, B, α, β, Val(true))
@inline gpu_fwd(::typeof(LinearAlgebra.dot), x, y) = (LinearAlgebra.dot(x, y), nothing)
@inline gpu_fwd(::typeof(LinearAlgebra.norm), x) =
    let y = LinearAlgebra.norm(x)
        (y, y)
    end
@inline gpu_fwd(::typeof(LinearAlgebra.tr), A) = (LinearAlgebra.tr(A), nothing)
@inline gpu_fwd(::typeof(Base.:\), A, B) =
    let X = A \ B
        (X, X)
    end
@inline gpu_fwd(::typeof(LinearAlgebra.det), A) =
    let y = LinearAlgebra.det(A)
        (y, y)
    end
@inline gpu_fwd(::typeof(LinearAlgebra.logdet), A) = (LinearAlgebra.logdet(A), nothing)
@inline gpu_fwd(::typeof(Base.permutedims), A, perm) = (permutedims(A, perm), nothing)
@inline gpu_fwd(::typeof(Base.permutedims), A) = (permutedims(A), nothing)
@inline gpu_fwd(::typeof(Base.copy), A) = (copy(A), nothing)
@inline gpu_fwd(::typeof(Base.copyto!), dst, src) = gpu_copyto_fwd!(dst, src, Val(true))
@inline gpu_fwd(::typeof(Base.vcat), As...) = (vcat(As...), nothing)
@inline gpu_fwd(::typeof(Base.hcat), As...) = (hcat(As...), nothing)
@inline gpu_fwd(::typeof(Base.fill!), A, v) =
    let saved = copy(A)
        fill!(A, v)
        (A, saved)
    end
@inline gpu_fwd(::typeof(Base.getindex), A, idx...) = (getindex(A, idx...), nothing)
@inline gpu_fwd(::typeof(Base.setindex!), A, v, idx...) = gpu_setindex_fwd!(
    A, v, Val(true), idx...)
@inline gpu_fwd(fn, args...) = (fn(args...), nothing)

# Unified reverse dispatcher: accumulates into shadows in-place & returns tuple of active scalar grads
function gpu_rev(f, dy, rtape, args::Tuple, shadows::Tuple)
    throw(ArgumentError("IRDiff reverse mode has no rule for `$f` over GPU arrays with arguments of types \
        $(map(typeof, args))"))
end
@inline function gpu_rev(
        ::typeof(Base.Broadcast.materialize), dy, rtape, args::Tuple, shadows::Tuple)
    dy === nothing && return (nothing,)
    bc = args[1]
    sh_bc = shadows[1]
    if bc isa Base.Broadcast.Broadcasted
        flat_dargs = _flatten_bc_shadows(sh_bc, bc)
        gpu_materialize_rev!(flat_dargs, _natural(dy), bc)
    elseif bc === nothing
        error("IRDiff internal error: the arguments of a broadcast were not recorded")
    elseif sh_bc !== nothing
        accumulate_tangent!(sh_bc, dy)
    end
    return (nothing,)
end

@inline function gpu_rev(
        ::typeof(Base.Broadcast.materialize!), dy, rtape, args::Tuple, shadows::Tuple)
    dest, bc = args[1], args[2]
    ddest, sh_bc = shadows[1], shadows[2]
    if bc isa Base.Broadcast.Broadcasted
        flat_dargs = _flatten_bc_shadows(sh_bc, bc)
        need_save = rtape !== nothing
        is_accum = (bc.f === Base.:+ && length(bc.args) == 2 && bc.args[1] === dest)
        if is_accum
            gpu_materialize_inplace_rev!(
                ddest, flat_dargs, dest, rtape, bc, Val(need_save), Val(true))
        else
            gpu_materialize_inplace_rev!(
                ddest, flat_dargs, dest, rtape, bc, Val(need_save), Val(false))
        end
    else
        gpu_copyto_rev!(ddest, sh_bc, dest, rtape, Val(rtape !== nothing))
    end
    return (nothing, nothing)
end

@inline function gpu_rev(
        ::typeof(Base.sum), dy, rtape, args::Tuple{Any}, shadows::Tuple{Any})
    dy === nothing && return (nothing,)
    gpu_sum_rev!(shadows[1], args[1], dy)
    return (nothing,)
end

@inline function gpu_rev(
        ::typeof(Base.sum), dy, rtape, args::Tuple{Any,Any}, shadows::Tuple{Any,Any})
    dy === nothing && return (nothing, nothing)
    gpu_mapreduce_rev!(shadows[2], args[1], Base.:+, args[2], rtape, dy)
    return (nothing, nothing)
end

@inline function gpu_rev(
        ::typeof(Base.prod), dy, rtape, args::Tuple{Any}, shadows::Tuple{Any})
    dy === nothing && return (nothing,)
    gpu_prod_rev!(shadows[1], args[1], rtape, dy)
    return (nothing,)
end

@inline function gpu_rev(
        ::typeof(Base.maximum), dy, rtape, args::Tuple{Any}, shadows::Tuple{Any})
    dy === nothing && return (nothing,)
    gpu_maximum_rev!(shadows[1], args[1], rtape, dy)
    return (nothing,)
end

@inline function gpu_rev(
        ::typeof(Base.minimum), dy, rtape, args::Tuple{Any}, shadows::Tuple{Any})
    dy === nothing && return (nothing,)
    gpu_minimum_rev!(shadows[1], args[1], rtape, dy)
    return (nothing,)
end

@inline function gpu_rev(::typeof(Base.mapreduce), dy, rtape,
        args::Tuple{Any,Any,Any}, shadows::Tuple{Any,Any,Any})
    dy === nothing && return (nothing, nothing, nothing)
    gpu_mapreduce_rev!(shadows[3], args[1], args[2], args[3], rtape, dy)
    return (nothing, nothing, nothing)
end

@inline function gpu_rev(
        ::typeof(Base.:*), dy, rtape, args::Tuple{Any,Any}, shadows::Tuple{Any,Any})
    dy === nothing && return (nothing, nothing)
    A, B = args[1], args[2]
    dA, dB = shadows[1], shadows[2]
    if A isa Number && B isa AbstractArray
        gA = LinearAlgebra.dot(B, dy)
        dB !== nothing && (dB .+= conj(A) .* dy)
        return (gA, nothing)
    elseif A isa AbstractArray && B isa Number
        dA !== nothing && (dA .+= conj(B) .* dy)
        gB = LinearAlgebra.dot(A, dy)
        return (nothing, gB)
    else
        gpu_matmul_rev!(dA, dB, A, B, dy)
        return (nothing, nothing)
    end
end

@inline function gpu_rev(
        ::typeof(Base.:+), dy, rtape, args::Tuple{Any,Any}, shadows::Tuple{Any,Any})
    dy === nothing && return (nothing, nothing)
    shadows[1] !== nothing && (shadows[1] .+= dy)
    shadows[2] !== nothing && (shadows[2] .+= dy)
    return (nothing, nothing)
end

@inline function gpu_rev(
        ::typeof(Base.:-), dy, rtape, args::Tuple{Any,Any}, shadows::Tuple{Any,Any})
    dy === nothing && return (nothing, nothing)
    shadows[1] !== nothing && (shadows[1] .+= dy)
    shadows[2] !== nothing && (shadows[2] .-= dy)
    return (nothing, nothing)
end

@inline function gpu_rev(
        ::typeof(Base.:-), dy, rtape, args::Tuple{Any}, shadows::Tuple{Any})
    dy === nothing && return (nothing,)
    shadows[1] !== nothing && (shadows[1] .-= dy)
    return (nothing,)
end

@inline function gpu_rev(::typeof(LinearAlgebra.mul!), dy, rtape,
        args::Tuple{Any,Any,Any}, shadows::Tuple{Any,Any,Any})
    gpu_mul_rev!(shadows[1], shadows[2], shadows[3], args[1],
        rtape, args[2], args[3], Val(rtape !== nothing))
    return (nothing, nothing, nothing)
end

@inline function gpu_rev(::typeof(LinearAlgebra.mul!), dy, rtape,
        args::Tuple{Any,Any,Any,Any,Any}, shadows::Tuple{Any,Any,Any,Any,Any})
    gα, gβ = prim_mul!_rev!(
        shadows[1], shadows[2], shadows[3], args[1],
        args[2], args[3], args[4], args[5], rtape, Val(rtape !== nothing))
    return (nothing, nothing, nothing, gα, gβ)
end

@inline function gpu_rev(::typeof(LinearAlgebra.dot), dy, rtape,
        args::Tuple{Any,Any}, shadows::Tuple{Any,Any})
    dy === nothing && return (nothing, nothing)
    gpu_dot_rev!(shadows[1], shadows[2], args[1], args[2], dy)
    return (nothing, nothing)
end

@inline function gpu_rev(
        ::typeof(LinearAlgebra.norm), dy, rtape, args::Tuple{Any}, shadows::Tuple{Any})
    dy === nothing && return (nothing,)
    gpu_norm_rev!(shadows[1], args[1], rtape, dy)
    return (nothing,)
end

@inline function gpu_rev(
        ::typeof(LinearAlgebra.tr), dy, rtape, args::Tuple{Any}, shadows::Tuple{Any})
    dy === nothing && return (nothing,)
    gpu_tr_rev!(shadows[1], args[1], dy)
    return (nothing,)
end

@inline function gpu_rev(
        ::typeof(Base.:\), dy, rtape, args::Tuple{Any,Any}, shadows::Tuple{Any,Any})
    dy === nothing && return (nothing, nothing)
    gpu_ldiv_rev!(shadows[1], shadows[2], args[1], args[2], rtape, dy)
    return (nothing, nothing)
end

@inline function gpu_rev(
        ::typeof(LinearAlgebra.det), dy, rtape, args::Tuple{Any}, shadows::Tuple{Any})
    dy === nothing && return (nothing,)
    gpu_det_rev!(shadows[1], args[1], rtape, dy)
    return (nothing,)
end

@inline function gpu_rev(
        ::typeof(LinearAlgebra.logdet), dy, rtape, args::Tuple{Any}, shadows::Tuple{Any})
    dy === nothing && return (nothing,)
    gpu_logdet_rev!(shadows[1], args[1], dy)
    return (nothing,)
end

@inline function gpu_rev(::typeof(Base.permutedims), dy, rtape,
        args::Tuple{Any,Any}, shadows::Tuple{Any,Any})
    dy === nothing && return (nothing, nothing)
    gpu_permutedims_rev!(shadows[1], dy, args[2])
    return (nothing, nothing)
end

@inline function gpu_rev(
        ::typeof(Base.permutedims), dy, rtape, args::Tuple{Any}, shadows::Tuple{Any})
    dy === nothing && return (nothing,)
    gpu_permutedims_rev!(shadows[1], dy)
    return (nothing,)
end

@inline function gpu_rev(
        ::typeof(Base.copy), dy, rtape, args::Tuple{Any}, shadows::Tuple{Any})
    dy === nothing && return (nothing,)
    gpu_copy_rev!(shadows[1], dy)
    return (nothing,)
end

@inline function gpu_rev(
        ::typeof(Base.copyto!), dy, rtape, args::Tuple{Any,Any}, shadows::Tuple{Any,Any})
    gpu_copyto_rev!(
        shadows[1], shadows[2], args[1], rtape, Val(rtape !== nothing), length(args[2]))
    return (nothing, nothing)
end

@inline function gpu_rev(::typeof(Base.vcat), dy, rtape, args::Tuple, shadows::Tuple)
    dy === nothing && return map(_ -> nothing, args)
    gpu_vcat_rev!(shadows, dy, args)
    return _cat_number_cotangents(args, dy, 1, 1)
end

@inline function gpu_rev(::typeof(Base.hcat), dy, rtape, args::Tuple, shadows::Tuple)
    dy === nothing && return map(_ -> nothing, args)
    gpu_hcat_rev!(shadows, dy, args)
    return _cat_number_cotangents(args, dy, 1, 2)
end

@inline function gpu_rev(
        ::typeof(Base.fill!), dy, rtape, args::Tuple{Any,Any}, shadows::Tuple{Any,Any})
    dv = prim_fill!_rev!(shadows[1], args[1], rtape, Val(rtape !== nothing))
    return (nothing, dv === nothing ? zero(args[2]) : dv)
end

@inline function gpu_rev(::typeof(Base.getindex), dy, rtape, args::Tuple, shadows::Tuple)
    dy === nothing && return map(_ -> nothing, args)
    gpu_getindex_gather_rev!(shadows[1], dy, Base.tail(args)...)
    return map(_ -> nothing, args)
end

@inline function gpu_rev(::typeof(Base.setindex!), dy, rtape, args::Tuple, shadows::Tuple)
    A, v = args[1], args[2]
    idxs = Base.tail(Base.tail(args))
    dA, dv_sh = shadows[1], shadows[2]
    dv = gpu_setindex_rev!(
        dA, dv_sh === nothing ? (v isa Number ? zero(v) : nothing) : dv_sh,
        A, rtape, Val(rtape !== nothing), idxs...)
    return (nothing, v isa Number ? dv : nothing, map(_ -> nothing, idxs)...)
end
