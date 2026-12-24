#=============================================================================
 Single-Pass Reverse Kernel for CPU Fused Broadcasts (O(1) kernel evals)
=============================================================================#

@inline _bc_elem(a::AbstractArray, i) = @inbounds a[i]
@inline _bc_elem(a::Base.RefValue, i) = a[]
@inline _bc_elem(a, i) = a

@inline _can_fused_rev_arg(::Type{T}) where {T} = !(T <: Complex || T <: Tuple ||
                                                    T <: AbstractArray{<:Complex} ||
                                                    T <: AbstractGPUArray ||
                                                    T <: PartialMatrix)
@inline _can_fused_rev_darg(::Type{Nothing}) = true
@inline _can_fused_rev_darg(::Type{T}) where {T<:AbstractArray{<:AbstractFloat}} = !(
    T <: AbstractGPUArray || T <: PartialMatrix)
@inline _can_fused_rev_darg(::Type{Base.RefValue{T}}) where {T<:AbstractFloat} = true
@inline _can_fused_rev_darg(::Type{T}) where {T<:AbstractFloat} = true
@inline _can_fused_rev_darg(::Type) = false

@generated function _can_use_fused_rev(
        ::Type{D}, ::Type{DY}, ::Type{F}, ::Type{A}) where {D<:Tuple,DY,F,A<:Tuple}
    (DY <: AbstractArray && !(DY <: AbstractGPUArray) && !(DY <: PartialMatrix) &&
     eltype(DY) <: AbstractFloat) || return false
    F <: _Fused || return false
    N = fieldcount(A)
    fieldcount(D) == N || return false
    for i in 1:N
        _can_fused_rev_darg(fieldtype(D, i)) || return false
        _can_fused_rev_arg(fieldtype(A, i)) || return false
    end
    return true
end

@inline _same_axes_all(ax, ::Tuple{}) = true
@inline function _same_axes_all(ax, t::Tuple)
    h = t[1]
    ok = !(h isa AbstractArray) || axes(h) == ax
    return ok && _same_axes_all(ax, Base.tail(t))
end

@generated function _bc_fused_rev!(
        dargs::D, dy::DY, f::F, flat_args::A) where {
        D<:Tuple,DY<:AbstractArray,F<:_Fused,A<:Tuple}
    N = fieldcount(A)
    act_mask = ntuple(i -> fieldtype(D, i) !== Nothing, N)
    init_stmts = Expr[]
    elem_exprs = Any[]
    arr_types = Type[DY]
    accum_stmts = Expr[]
    fin_stmts = Expr[]
    ret_elems = Any[]
    for i in 1:N
        AT = fieldtype(A, i)
        if AT <: AbstractArray
            asym = Symbol(:a_, i)
            push!(init_stmts, :($asym = getfield(flat_args, $i)))
            push!(arr_types, AT)
            push!(elem_exprs, :(@inbounds $asym[idx]))
        else
            push!(elem_exprs, :(_bc_elem(getfield(flat_args, $i), idx)))
        end
        DT = fieldtype(D, i)
        if DT === Nothing
            push!(ret_elems, :nothing)
        elseif DT <: AbstractArray
            dsym = Symbol(:da_, i)
            push!(init_stmts, :($dsym = getfield(dargs, $i)))
            push!(arr_types, DT)
            push!(accum_stmts,
                :(@inbounds $dsym[idx] += _project_number(eltype($dsym), getfield(gs, $i))))
            push!(ret_elems, dsym)
        elseif DT <: Base.RefValue
            dsym = Symbol(:dr_, i)
            ssym = Symbol(:sr_, i)
            ET = eltype(DT)
            push!(init_stmts, :($dsym = getfield(dargs, $i)))
            push!(init_stmts, :($ssym = zero($ET)))
            push!(accum_stmts, :($ssym += _project_number($ET, getfield(gs, $i))))
            push!(fin_stmts, :($dsym[] += $ssym))
            push!(ret_elems, dsym)
        else
            ssym = Symbol(:sn_, i)
            push!(init_stmts, :($ssym = getfield(dargs, $i)))
            push!(accum_stmts, :($ssym += _project_number($DT, getfield(gs, $i))))
            push!(ret_elems, ssym)
        end
    end
    # `_bc_fused_rev!` is only called after `_same_axes_all` verified every array matches `axes(dy)`.
    # Avoid multi-arg `eachindex(a1, a2, ...)` which pulls in Base's dynamic `_join_comma_and` error path.
    use_linear = all(T -> IndexStyle(T) === IndexLinear(), arr_types)
    iter_ex = use_linear ? :(eachindex(IndexLinear(), dy)) : :(CartesianIndices(axes(dy)))
    call_ex = :(_Cotangents{$act_mask}(f)(dy[idx], $(elem_exprs...)))
    loop_ex = quote
        @inbounds for idx in $iter_ex
            gs = $call_ex
            $(accum_stmts...)
        end
    end
    return Expr(:block,
        init_stmts...,
        loop_ex,
        fin_stmts...,
        Expr(:tuple, ret_elems...))
end

"""
    gpu_materialize_rev!(dargs, dy, bc)

Reverse pass for `Base.Broadcast.materialize(bc)`.
Flattens `bc` via `_flatten(bc)`. On CPU with matching array axes, executes a single
fused reverse loop (`O(1)` kernel evaluations regardless of argument count); otherwise
executes a fused GPU broadcast per active argument in `dargs` with `unbroadcast_add!`.
"""
function gpu_materialize_rev!(dargs::Tuple, dy, bc::Base.Broadcast.Broadcasted)
    flat = _flatten_derived(bc)
    if _can_use_fused_rev(typeof(dargs), typeof(dy), typeof(flat.f), typeof(flat.args)) &&
       _same_axes_all(axes(dy), flat.args) && _same_axes_all(axes(dy), dargs)
        return _bc_fused_rev!(dargs, dy, flat.f, flat.args)
    end
    return _bc_rev_steps(dargs, dy, flat.f, flat.args)
end

function gpu_materialize_rev!(::Nothing, dy, bc::Base.Broadcast.Broadcasted)
    flat = _flatten_derived(bc)
    N = length(flat.args)
    dargs = _default_bc_dargs(Val(1), Val(N), flat.args)
    if _can_use_fused_rev(typeof(dargs), typeof(dy), typeof(flat.f), typeof(flat.args)) &&
       _same_axes_all(axes(dy), flat.args) && _same_axes_all(axes(dy), dargs)
        return _bc_fused_rev!(dargs, dy, flat.f, flat.args)
    end
    return _bc_rev_steps(dargs, dy, flat.f, flat.args)
end

@inline function _any_alias(::Tuple{}, target)
    return false
end
@inline function _any_alias(t::Tuple, target)
    t1 = t[1]
    hit = (t1 !== nothing) && (_root_parent(t1) === _root_parent(target))
    return hit || _any_alias(Base.tail(t), target)
end

"""
    gpu_materialize_inplace_fwd!(dest, bc, ::Val{NeedSave})

Forward pass for in-place `Base.Broadcast.materialize!(dest, bc)`.
Saves `copy(dest)` only when `NeedSave == true`.
"""
@inline function gpu_materialize_inplace_fwd!(
        dest, bc::Base.Broadcast.Broadcasted, ::Val{NeedSave}) where {NeedSave}
    saved = NeedSave ? copy(dest) : nothing
    Base.Broadcast.materialize!(dest, _plain(bc))
    return (dest, saved)
end

"""
    gpu_materialize_inplace_rev!(ddest, dargs, dest, saved_dest, bc, ::Val{NeedSave}, ::Val{IsAccum})

Reverse pass for `Base.Broadcast.materialize!(dest, bc)`.
Restores `dest` from `saved_dest` BEFORE evaluating the reverse pass so overlapping
views read pre-write primal values.
- `IsAccum == true` (`y .+= rhs` where `rhs` does not alias `y`): propagates `ddest`
  to RHS operands without copying/zeroing `ddest`.
- Otherwise (`IsAccum == false` or `rhs` aliases `dest`): copies and zeros `ddest` when
  any RHS shadow shares memory with `ddest`, then accumulates into `dargs`.
"""
function gpu_materialize_inplace_rev!(
        ddest,
        dargs::Tuple,
        dest,
        saved_dest,
        bc::Base.Broadcast.Broadcasted,
        ::Val{NeedSave},
        ::Val{true}
) where {NeedSave}
    if NeedSave && saved_dest !== nothing
        copyto!(dest, saved_dest)
    end
    if ddest === nothing
        return dargs
    end
    # Fast accumulation path: y .+= rhs, ONLY valid when rhs does not alias y!
    if bc.f === Base.:+ && length(bc.args) == 2 && bc.args[1] === dest
        rhs = bc.args[2]
        if rhs isa Base.Broadcast.Broadcasted
            rhs_flat = _flatten(rhs)
            n_rhs = length(rhs_flat.args)
            rhs_dargs = length(dargs) == n_rhs + 1 ? Base.tail(dargs) : dargs
            if !_any_alias(rhs_dargs, ddest)
                rhs_grads = gpu_materialize_rev!(rhs_dargs, ddest, rhs)
                return length(dargs) == n_rhs + 1 ? (ddest, rhs_grads...) : rhs_grads
            end
        else
            rhs_darg = length(dargs) == 2 ? dargs[2] : dargs[1]
            if rhs_darg === nothing || _root_parent(rhs_darg) !== _root_parent(ddest)
                grad_rhs = if rhs_darg === nothing
                    nothing
                elseif rhs_darg isa AbstractArray
                    unbroadcast_add!(rhs_darg, ddest)
                elseif rhs_darg isa Base.RefValue
                    rhs_darg[] += unbroadcast_scalar(ddest)
                    rhs_darg
                elseif rhs_darg isa Number
                    rhs_darg + unbroadcast_scalar(ddest)
                else
                    nothing
                end
                return length(dargs) == 2 ? (ddest, grad_rhs) : (grad_rhs,)
            end
        end
    end
    # Fallback when RHS aliases dest (e.g., overlapping views): use exact general reverse
    return gpu_materialize_inplace_rev!(
        ddest, dargs, dest, nothing, bc, Val(false), Val(false))
end

function gpu_materialize_inplace_rev!(
        ddest,
        dargs::Tuple,
        dest,
        saved_dest,
        bc::Base.Broadcast.Broadcasted,
        ::Val{NeedSave},
        ::Val{false}
) where {NeedSave}
    # Restore primal dest FIRST so all overlapping views in `bc` see pre-write values
    if NeedSave && saved_dest !== nothing
        copyto!(dest, saved_dest)
    end
    if ddest === nothing
        return dargs
    end
    aliased = _any_alias(dargs, ddest)
    dy_prop = aliased ? copy(_natural(ddest)) : _natural(ddest)
    if aliased
        fill!(ddest, zero(eltype(ddest)))
    end
    grads = gpu_materialize_rev!(dargs, dy_prop, bc)
    if !aliased
        fill!(ddest, zero(eltype(ddest)))
    end
    return grads
end
