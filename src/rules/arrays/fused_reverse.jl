#=============================================================================
 Single-Pass Reverse Kernel for CPU Fused Broadcasts (O(1) kernel evals)
=============================================================================#

@inline function _node_pullback(
        ::typeof(Base.literal_pow), dy, ::typeof(^), x, ::Val{P}) where {P}
    return (nothing, prim_binary_rev(^, x, P, dy)[1], nothing)
end
@inline _node_pullback(f::F, dy, args::Vararg{Any,N}) where {F,N} = scalar_pullback(
    f, dy, args...)

@inline _bc_elem(a::AbstractArray, i) = @inbounds a[i]
@inline _bc_elem(a::Base.RefValue, i) = a[]
@inline _bc_elem(a, i) = a

@inline _can_fused_rev_arg(::Type{T}) where {T} = !(T <: _ScalarDual ||
                                                    T <: AbstractArray{<:_ScalarDual} ||
                                                    T <: Complex ||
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
     eltype(DY) <: AbstractFloat && !(eltype(DY) <: _ScalarDual)) || return false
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

struct _BCRef
    kind::Symbol
    index::Int
    active::Bool
    value::Union{Expr,Symbol}
end

@generated function _fused_pullback_kernel(
        k::_Fused{Tree,Fs}, ::Val{ActMask}, dy, args::Vararg{Any,N}) where {
        Tree,Fs,ActMask,N}
    fwd_stmts = Expr[]
    rev_stmts = Expr[]
    leaf_grad = Dict{Int,Symbol}()

    # Post-order walk: emit forward SSA values for non-root internal nodes, track active subtrees
    node_counter = Ref(0)
    node_info = Dict{Int,Tuple{Int,Vector{_BCRef},Bool,Symbol}}()
    node_deriv = Dict{Int,Tuple{Symbol,Bool}}() # nid => (deriv_sym, is_singular) for fused unary nodes
    node_order = Int[]

    function walk(t, is_root::Bool)::_BCRef
        if t isa Int
            return _BCRef(:leaf, t, ActMask[t], :(getfield(args, $t)))
        end
        fn_idx = t[1]::Int
        children = Base.tail(t)
        child_refs = _BCRef[]
        sub_act = false
        for c in children
            r = walk(c, false)::_BCRef
            push!(child_refs, r)
            sub_act |= r.active
        end
        node_counter[] += 1
        nid = node_counter[]
        vsym = Symbol(:v_, nid)
        if !is_root
            cvals = Union{Expr,Symbol}[r.value for r in child_refs]
            FT = fieldtype(Fs, fn_idx)
            if sub_act && length(cvals) == 1 && FT isa DataType &&
               Base.issingletontype(FT) &&
               _is_scalar_unary_func(FT.instance)
                psym = Symbol(:vd_, nid)
                dfsym = Symbol(:df_, nid)
                push!(fwd_stmts,
                    :($psym = value_and_deriv(getfield(fs, $fn_idx), $(cvals[1]))))
                push!(fwd_stmts, :($vsym = getfield($psym, 1)))
                push!(fwd_stmts, :($dfsym = getfield($psym, 2)))
                node_deriv[nid] = (dfsym, FT.instance in _SCALAR_SINGULAR_UNARY_FUNCS)
            else
                push!(fwd_stmts, :($vsym = getfield(fs, $fn_idx)($(cvals...))))
            end
        end
        node_info[nid] = (fn_idx, child_refs, sub_act, vsym)
        push!(node_order, nid)
        return _BCRef(:node, nid, sub_act, vsym)
    end

    root_ref = walk(Tree, true)
    if root_ref.kind === :leaf
        if ActMask[root_ref.index]
            leaf_grad[root_ref.index] = :dy
        end
    else
        root_nid = root_ref.index
        d_syms = Dict{Int,Symbol}(root_nid => :dy)
        for nid in reverse(node_order)
            fn_idx, child_refs, sub_act, _ = node_info[nid]
            sub_act || continue
            dsym = d_syms[nid]
            cvals = Union{Expr,Symbol}[r.value for r in child_refs]
            if haskey(node_deriv, nid)
                dfsym, is_sing = node_deriv[nid]
                r = child_refs[1]
                ck_sym = Symbol(:d_, nid, :_1)
                if is_sing
                    push!(rev_stmts,
                        :($ck_sym = ifelse(_is_zero_deriv($dsym),
                            zero(float($(cvals[1]))) * $dsym, conj($dfsym) * $dsym)))
                else
                    push!(rev_stmts, :($ck_sym = conj($dfsym) * $dsym))
                end
                if r.kind === :node
                    d_syms[r.index] = ck_sym
                else
                    leaf_grad[r.index] = ck_sym
                end
            else
                gsym = Symbol(:g_, nid)
                push!(rev_stmts,
                    :($gsym = _node_pullback(getfield(fs, $fn_idx), $dsym, $(cvals...))))
                for (k_i, r) in enumerate(child_refs)
                    r.active || continue
                    ck_sym = Symbol(:d_, nid, :_, k_i)
                    push!(rev_stmts, :($ck_sym = getfield($gsym, $k_i)))
                    if r.kind === :node
                        d_syms[r.index] = ck_sym
                    else
                        leaf_grad[r.index] = ck_sym
                    end
                end
            end
        end
    end

    ret_elems = Any[haskey(leaf_grad, j) ? leaf_grad[j] : :nothing for j in 1:N]
    return Expr(:block,
        Expr(:meta, :inline),
        :(fs = getfield(k, :fs)),
        fwd_stmts...,
        rev_stmts...,
        Expr(:tuple, ret_elems...))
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
                :(@inbounds $dsym[idx] += convert(eltype($dsym), getfield(gs, $i))))
            push!(ret_elems, dsym)
        elseif DT <: Base.RefValue
            dsym = Symbol(:dr_, i)
            ssym = Symbol(:sr_, i)
            ET = eltype(DT)
            push!(init_stmts, :($dsym = getfield(dargs, $i)))
            push!(init_stmts, :($ssym = zero($ET)))
            push!(accum_stmts, :($ssym += convert($ET, getfield(gs, $i))))
            push!(fin_stmts, :($dsym[] += $ssym))
            push!(ret_elems, dsym)
        else
            ssym = Symbol(:sn_, i)
            push!(init_stmts, :($ssym = getfield(dargs, $i)))
            push!(accum_stmts, :($ssym += convert($DT, getfield(gs, $i))))
            push!(ret_elems, ssym)
        end
    end
    # `_bc_fused_rev!` is only called after `_same_axes_all` verified every array matches `axes(dy)`.
    # Avoid multi-arg `eachindex(a1, a2, ...)` which pulls in Base's dynamic `_join_comma_and` error path.
    use_linear = all(T -> IndexStyle(T) === IndexLinear(), arr_types)
    iter_ex = use_linear ? :(eachindex(IndexLinear(), dy)) : :(CartesianIndices(axes(dy)))
    call_ex = Expr(:call, :_fused_pullback_kernel, :f, :(Val{$act_mask}()), :(dy[idx]),
        elem_exprs...)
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

@inline function _is_dual_safe_bc_fn_type(@nospecialize(F))::Bool
    F isa DataType && Base.issingletontype(F) || return false
    f = F.instance
    return _is_scalar_unary_func(f) ||
           f === Base.:+ || f === Base.:- || f === Base.:* ||
           f === Base.:/ || f === Base.:\ || f === Base.:^ ||
           f === Base.literal_pow || f === abs2 || f === conj ||
           f === atan || f === hypot
end

@inline @generated function _all_dual_safe_bc(::Type{_Fused{Tree,Fs}}) where {Tree,Fs}
    return all(i -> _is_dual_safe_bc_fn_type(fieldtype(Fs, i)), 1:fieldcount(Fs))
end
@inline _all_dual_safe_bc(::Type) = false

# Alias for primitive-only CPU fused reverse loops: inlined in 1st-order reverse mode,
# intercepted by fused `_ScalarDual`/`_BatchDual` rules in 2nd-order forward-over-reverse.
@inline _bc_fused_rev_prim!(dargs::Tuple, dy::AbstractArray, f::_Fused, flat_args::Tuple) = _bc_fused_rev!(
    dargs, dy, f, flat_args)

"""
    gpu_materialize_rev!(dargs, dy, bc)

Reverse pass for `Base.Broadcast.materialize(bc)`.
Flattens `bc` via `_flatten(bc)`. On CPU with matching array axes, executes a single
fused reverse loop (`O(1)` kernel evaluations regardless of argument count); otherwise
executes a fused GPU broadcast per active argument in `dargs` with `unbroadcast_add!`.
"""
function gpu_materialize_rev!(dargs::Tuple, dy, bc::Base.Broadcast.Broadcasted)
    flat = _flatten(bc)
    if _can_use_fused_rev(typeof(dargs), typeof(dy), typeof(flat.f), typeof(flat.args)) &&
       _same_axes_all(axes(dy), flat.args) && _same_axes_all(axes(dy), dargs)
        return eltype(dy) <: Base.IEEEFloat && _all_dual_safe_bc(typeof(flat.f)) ?
               _bc_fused_rev_prim!(dargs, dy, flat.f, flat.args) :
               _bc_fused_rev!(dargs, dy, flat.f, flat.args)
    end
    return _bc_rev_steps(dargs, dy, flat.f, flat.args)
end

function gpu_materialize_rev!(::Nothing, dy, bc::Base.Broadcast.Broadcasted)
    flat = _flatten(bc)
    N = length(flat.args)
    dargs = _default_bc_dargs(Val(1), Val(N), flat.args)
    if _can_use_fused_rev(typeof(dargs), typeof(dy), typeof(flat.f), typeof(flat.args)) &&
       _same_axes_all(axes(dy), flat.args) && _same_axes_all(axes(dy), dargs)
        return eltype(dy) <: Base.IEEEFloat && _all_dual_safe_bc(typeof(flat.f)) ?
               _bc_fused_rev_prim!(dargs, dy, flat.f, flat.args) :
               _bc_fused_rev!(dargs, dy, flat.f, flat.args)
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
    Base.Broadcast.materialize!(dest, bc)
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
