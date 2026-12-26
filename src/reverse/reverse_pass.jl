#=============================================================================
 Reverse pass: runs the statements backwards, from the cotangent of each result to those of its arguments
=============================================================================#

function _differentiate_block_rev!(r::_RevRegion, source::Block)
    (; ctx, b, am, block) = r
    insts = collect(instructions(source))
    projections = ctx.index.regions[source].projections
    reads, _ = _compute_block_primal_needs(ctx, source, r.needed)
    loads = _RematLoads()

    # Needed by the terminator
    _pop_needed!(ctx, b, block, am, reads, length(insts) + 1, loads)
    for pos in length(insts):-1:1
        # Now that the statement after this one is reversed
        pos == length(insts) || _restore_constants!(ctx, b, block, insts[pos + 1].ssa_idx)
        _pop_needed!(ctx, b, block, am, reads, pos, loads)
        inst = insts[pos]
        idx = inst.ssa_idx
        idx in ctx.analysis.dead_throw_ssas && continue
        stmt = _statement(inst)
        typ = _result_type(inst)
        if stmt isa IfOp
            _reverse_control_flow!(r, idx, stmt, typ, projections)
        elseif stmt isa ForOp
            _reverse_control_flow!(r, idx, stmt, typ, projections)
        elseif stmt isa WhileOp
            _reverse_control_flow!(r, idx, stmt, typ, projections)
        elseif stmt isa LoopOp
            _reverse_control_flow!(r, idx, stmt, typ, projections)
        else
            res = Operand(SSAValue(idx))
            s = _RevStmt(ctx, b, am, block, idx, typ, _orig_activity(res, ctx.analysis),
                get_adj(am, res))
            if stmt isa PiNode
                x = Operand(stmt.val)
                _raw(s.dy) !== nothing && _orig_activity(s, x) != ACT_CONST &&
                    accum_adj!(s, x, s.dy)
            else
                _reverse_statement!(s, stmt, projections)
            end
        end
        _clean_shadow!(ctx, b, block, am, idx)
    end
    isempty(insts) || _restore_constants!(ctx, b, block, first(insts).ssa_idx)
    return nothing
end

# Reads back, or computes again, the values that the reverse of the statement at `pos` needs
function _pop_needed!(ctx::DiffContext, b::SCIBuilder, block::Block, am::AdjointMap,
        needs::Dict{Int,Vector{Int}}, pos::Int, loads::_RematLoads)
    haskey(needs, pos) || return nothing
    # What was recorded first: the values computed again may read it
    for id in needs[pos]
        haskey(ctx.remat_getfield, id) || haskey(ctx.remat_getindex, id) ||
            haskey(ctx.remat_ops, id) || !haskey(ctx.tbr_slots, id) ||
            haskey(am.val_map, SSAValue(id)) ||
            (am.val_map[SSAValue(id)] = Operand(emit_pop!(
                b, block, ctx.tbr_slots[id]...)))
    end
    for id in reverse(needs[pos])
        val = SSAValue(id)
        if haskey(ctx.remat_getfield, id)
            _remat_getfield!(ctx, b, block, am, id)
        elseif haskey(ctx.remat_getindex, id) || haskey(ctx.remat_ops, id)
            _remat_val!(ctx, b, block, am, Operand(val), loads)
        end
        if haskey(ctx.shadow_tbr_slots, id) && !haskey(am.shadows, val)
            am.shadows[val] = Operand(emit_pop!(b, block, ctx.shadow_tbr_slots[id]...))
        elseif haskey(ctx.remat_shadows, id)
            _remat_shadow!(ctx, b, block, am, Operand(val), loads)
        end
    end
    return nothing
end

# Zero any freshly-allocated intermediate shadow AFTER reversing its defining instruction,
# so downstream aliases (e.g., _BCShadow, views) accumulate into it first, while keeping
# the shadow clean for multi-tangent reverse passes sharing the same forward tape.
function _clean_shadow!(
        ctx::DiffContext, b::SCIBuilder, block::Block, am::AdjointMap, idx::Int)
    haskey(ctx.shadow_tbr_slots, idx) || return nothing
    slot, T = ctx.shadow_tbr_slots[idx]
    kind = b.tape_layout.slots[slot].kind
    # `:shadow_struct`: the memory referenced by the fields belongs to other values
    clean! = kind === :shadow_alloc ? zero_shadow! :
             kind === :shadow_struct ? zero_shadow_numbers! : nothing
    sh = get_shadow(am, Operand(SSAValue(idx)))
    clean! !== nothing && _raw(sh) !== nothing &&
        emit!(b, block, Expr(:call, clean!, _raw(sh)), T)
    return nothing
end

#=
 Tools of the reverse of a statement
=#

function accum_adj!(s::_RevStmt, a::Operand, d::Operand)
    accum_adj!(
        s.b, s.block, s.am, a, d, _orig_type(s, a))
end
_cotangent_type(s::_RevStmt, a::Operand)::TypeRef = TypeRef(cotangent_type(_orig_type(
    s, a).type))
_is_active(s::_RevStmt, a::Operand)::Bool = _orig_activity(s, a) == ACT_ACTIVE
# `ds[k]` is the cotangent of `a`
function _accum_part!(s::_RevStmt, a::Operand, ds::Operand, k::Int)
    accum_adj!(s, a, Operand(emit_getfield!(s, ds, k, _cotangent_type(s, a))))
    return nothing
end
function _run!(s::_RevStmt, call::Expr)
    emit!(s, call, TypeRef(Nothing))
    return nothing
end
# Adds an array or a struct to the shadow of `a`
function _accum_shadow!(s::_RevStmt, a::Operand, d::SSAValue)
    sh = get_shadow(s, a)
    _raw(sh) === nothing ||
        _run!(s, Expr(:call, GlobalRef(IRDiff, :accumulate_tangent!), _raw(sh), d))
    return nothing
end

# The cotangent of the result, or its shadow
function _result_cotangent(s::_RevStmt)::Operand
    return _raw(s.dy) !== nothing ? s.dy : get_shadow(s, _result(s))
end

# The content that the statement overwrote, `nothing` when the forward pass did not record it
_has_overwritten(s::_RevStmt) = haskey(s.ctx.ow_slots, s.idx)
function _pop_overwritten!(s::_RevStmt)
    return _has_overwritten(s) ? emit_pop!(s, s.ctx.ow_slots[s.idx]...) : nothing
end

# Puts back the memory that the statement replaced in its destination `x` and in the shadow `dx`: `restore!(o, saved)`
function _restore_stored!(restore!::R, s::_RevStmt, x::Operand, dx::Operand) where {R}
    haskey(s.ctx.ow_shadow_slots, s.idx) &&
        restore!(dx, emit_pop!(s, s.ctx.ow_shadow_slots[s.idx]...))
    haskey(s.ctx.ow_slots, s.idx) && restore!(x, emit_pop!(s, s.ctx.ow_slots[s.idx]...))
    return nothing
end

#=
 Statements
=#

function _reverse_statement!(s::_RevStmt, @nospecialize(stmt::Statement),
        projections::Dict{Int,Vector{Tuple{Int,Int}}})
    call = _extract_call(stmt)
    is_new = stmt isa Expr && stmt.head === :new
    call.fn.f === nothing && !is_new && return nothing
    # Those of the results of an `if` or of a loop are read by its own reverse
    is_new || _is_region_output(call, projections) && return nothing
    if is_new
        _reverse_new!(s, _operands((stmt::Expr).args[2:end]))
    elseif _with_function(_reverse_field!, call.fn, _FIELD_ACCESSES, false, s, call)
        nothing
    else
        _check_shadows(s.ctx, s.am, s.idx, call.fn, call.args, s.act, s.dy)
        _with_function(_reverse_call!, call.fn, _REVERSED, false, s, call) ||
            _is_shadow_view(s.ctx, call.fn, call.args) ||
            _reverse_float!(s, call.fn, call.args) ||
            _reverse_general!(s, call)
    end
    return nothing
end
function _is_region_output(
        call::CallParts, projections::Dict{Int,Vector{Tuple{Int,Int}}})::Bool
    call.fn.f === Core.getfield && length(call.args) >= 2 || return false
    obj, fld = call.args
    return _raw(obj) isa SSAValue && haskey(projections, _id(obj)) && _raw(fld) isa Int
end

# The parts of a tuple or of a struct
function _reverse_new!(s::_RevStmt, parts::Vector{Operand})
    if s.idx in s.ctx.bc_arg_tuples
        ds = get_shadow(s, _result(s))
        for (k, a) in enumerate(parts)
            _is_active_scalar(s.ctx, a) || continue
            C = _cotangent_type(s, a)
            r = emit_getfield!(s, ds, k, TypeRef(Base.RefValue{C.type}))
            d = emit!(s, Expr(:call, GlobalRef(IRDiff, :_take_accumulated!), r), C)
            accum_adj!(s, a, Operand(d))
        end
    end
    if _raw(s.dy) !== nothing && (s.act == ACT_ACTIVE || s.act == ACT_MIXED)
        for (k, a) in enumerate(parts)
            _has_cotangent(s, a) && _accum_part!(s, a, s.dy, k)
        end
    elseif s.act == ACT_DUPLICATED
        ds = get_shadow(s, _result(s))
        _raw(ds) === nothing && !any(a -> _is_active(s, a), parts) && return nothing
        _raw(ds) === nothing && _throw_lost_shadow(s.typ, "its creation")
        for (k, a) in enumerate(parts)
            _is_active(s, a) && _accum_part!(s, a, ds, k)
        end
    end
    return nothing
end

#=
 Functions with a reverse of their own. A method returns `false` for the calls that it leaves to the general case.
=#

const _FIELD_ACCESSES = (Core.getfield, Core.setfield!)

function _reverse_field!(::typeof(Core.getfield), s::_RevStmt, call::CallParts)::Bool
    length(call.args) >= 2 || return false
    _raw(s.dy) === nothing && return true
    obj, fld = call.args
    act = _orig_activity(s, obj)
    T = _orig_type(s, obj)
    if act == ACT_ACTIVE || act == ACT_MIXED
        accum = if _is_dynamic_field(fld)
            cur, _ = _materialize_zero_adj!(s.b, s.block, s.am, s.ctx, obj)
            Expr(:call, GlobalRef(IRDiff, :accum_index_tangent), _raw(cur),
                _raw(resolve_val(s, fld)), _raw(s.dy))
        else
            Expr(:call, GlobalRef(IRDiff, :accum_field_tangent), _raw(get_adj(s.am, obj)),
                Val(_raw(fld) isa QuoteNode ? _quote_value(fld) : _raw(fld)), _raw(s.dy), T.type)
        end
        s.am.adj[obj] = Operand(emit!(s, accum, _cotangent_type(s, obj)))
    elseif act == ACT_DUPLICATED && s.act == ACT_MIXED
        throw(ArgumentError("IRDiff reverse mode does not support the field `$(_raw(fld))` of a \
            `$(T.type)`: it holds both numbers and arrays, in a mutable struct"))
    elseif act == ACT_DUPLICATED && s.act == ACT_ACTIVE
        fld, sh = resolve_val(s, fld), get_shadow(s, obj)
        if _raw(sh) === nothing
            shadow_type_for_arg(T, act) === Nothing && return true
            _throw_lost_shadow(T, "the read of its field `$(_raw(call.args[2]))`")
        end
        # With the order of the read, in an atomic field
        is_atomic = length(call.args) >= 3 && _raw(call.args[3]) isa QuoteNode
        read, write = is_atomic ?
                      (GlobalRef(IRDiff, :_read_field), GlobalRef(IRDiff, :_write_field!)) :
                      (Core.getfield, Core.setfield!)
        cur = emit!(s, Expr(:call, read, _raw(sh), _raw(fld)), s.typ)
        new = emit!(s,
            Expr(:call, GlobalRef(IRDiff, :accumulate_tangent), cur, _raw(s.dy)), s.typ)
        _run!(s, Expr(:call, write, _raw(sh), _raw(fld), new))
    end
    return true
end

function _reverse_field!(::typeof(Core.setfield!), s::_RevStmt, call::CallParts)::Bool
    length(call.args) in (3, 4) || return false
    obj, fld, v = call.args
    length(call.args) == 4 && _is_memory_field(_orig_type(s, obj), _orig_type(s, v)) &&
        return false
    x, dx = resolve_val(s, obj), get_shadow(s, obj)
    V = _orig_type(s, v)
    name = _is_dynamic_field(fld) ? resolve_val(s, fld) :
           _raw(fld) isa QuoteNode ? fld : Operand(QuoteNode(_raw(fld)))
    if _is_memory_field(_orig_type(s, obj), V)
        # What was read from the field has accumulated in the shadow of `v` itself. Only the numbers next
        # to the memory have a cotangent of their own.
        if _raw(dx) !== nothing && _orig_activity(s, v) == ACT_MIXED
            elem = emit!(s, Expr(:call, Core.getfield, _raw(dx), _raw(name)), V)
            accum_adj!(
                s, v, Operand(_emit_element_cotangent!(s.b, s.block, elem, dx, V)))
        end
        _restore_stored!(s, x, dx) do o, saved
            _run!(s,
                Expr(
                    :call, GlobalRef(IRDiff, :_restore_field!), _raw(o), _raw(name), saved))
        end
        return true
    end
    if length(call.args) == 3 && _is_open_field(_orig_type(s, obj), name) &&
       _raw(dx) !== nothing
        dv = emit!(s,
            Expr(:call, GlobalRef(IRDiff, :_take_field!), _raw(dx), _raw(name)), V)
        _restore_stored!(s, x, dx) do o, saved
            _run!(s,
                Expr(
                    :call, GlobalRef(IRDiff, :_restore_field!), _raw(o), _raw(name), saved))
        end
        act = _orig_activity(s, v)
        act == ACT_ACTIVE && accum_adj!(s, v, Operand(dv))
        act == ACT_DUPLICATED && _accum_shadow!(s, v, dv)
        return true
    end
    saved = _pop_overwritten!(s)
    dv = emit!(s,
        Expr(:call, GlobalRef(IRDiff, :_ir_setfield_rev!),
            _raw(x), _raw(dx), _raw(name), saved, Val(_has_overwritten(s))),
        _raw(dx) === nothing ? TypeRef(Nothing) : V)
    if _raw(dx) !== nothing
        act = _orig_activity(s, v)
        act == ACT_ACTIVE && accum_adj!(s, v, Operand(dv))
        act == ACT_DUPLICATED && _accum_shadow!(s, v, dv)
    end
    return true
end

const _REVERSED = (Base.getindex, Core.memoryrefget, Base.setindex!, Core.memoryrefset!,
    Core.tuple, Core.typeassert, kernel_barrier)

# What an item read after the barrier, another one wrote before it: its reverse waits for that of the reader
function _reverse_call!(::typeof(kernel_barrier), s::_RevStmt, call::CallParts)::Bool
    _run!(s, Expr(:call, _raw(call.callee), _raws(_resolve_all(s, call.args))...))
    return true
end

function _reverse_call!(::typeof(Base.getindex), s::_RevStmt, call::CallParts)::Bool
    args = call.args
    # What is read from the element accumulates in its own shadow
    s.act == ACT_DUPLICATED &&
        _is_memory_element_access(s.ctx, call.fn, args, s.typ, s.act) && return true
    !isempty(args) && _is_primitive_getindex(s, args[1]) || return false
    dA, d = get_shadow(s, args[1]), _result_cotangent(s)
    _raw(dA) !== nothing && _raw(d) !== nothing || return true
    idxs = _resolve_all(s, args[2:end])
    if is_gpu_array_type(_orig_type(s, args[1]))
        emit!(s, Expr(:call, gpu_getindex_gather_rev!, _raw(dA), _raw(d), _raws(idxs)...),
            TypeRef(Any))
    else
        idxs = _linear_reshape_index!(s, args[1], args[2:end], idxs)
        _run!(s, Expr(:call, prim_getindex_rev!, _raw(dA), _raw(d), _raws(idxs)...))
    end
    return true
end
# Recover the strides of a dense reshape from its dimensions. The primal
# getindex has already checked the Cartesian index against this shape.
function _linear_reshape_index!(s::_RevStmt, array::Operand, indices::Vector{Operand},
        resolved::Vector{Operand})::Vector{Operand}
    _raw(array) isa SSAValue && length(indices) > 1 || return resolved
    A = _orig_type(s, array)
    A.type isa DataType && isconcretetype(A.type) && A.type <: Array &&
        _params(A.type)[2] === length(indices) || return resolved
    inst = IRStructurizer.def(s.ctx.index.defs, SSAValue(_id(array)))::Instruction
    call = _extract_call(_statement(inst))
    call.fn.f === Base.reshape && length(call.args) == length(indices) + 1 ||
        return resolved
    _orig_type(s, call.args[1]).type <: Array || return resolved
    all(i -> _orig_type(s, i).type === Int, indices) || return resolved
    dims = call.args[2:end]
    all(
        d -> _raw(d) isa Int ||
            _raw(d) isa Argument && s.ctx.arg_types[_id(d)].type === Int,
        dims) ||
        return resolved
    offset = last(resolved)
    for k in (length(indices) - 1):-1:1
        z = emit!(s, Expr(:call, Base.sub_int, _raw(offset), 1), TypeRef(Int))
        stride = resolve_val(s, dims[k])
        p = emit!(s, Expr(:call, Base.mul_int, z, _raw(stride)), TypeRef(Int))
        offset = Operand(emit!(
            s, Expr(:call, Base.add_int, p, _raw(resolved[k])), TypeRef(Int)))
    end
    return Operand[offset]
end

function _reverse_call!(::typeof(Core.memoryrefget), s::_RevStmt, call::CallParts)::Bool
    args = call.args
    s.act == ACT_DUPLICATED &&
        _is_memory_element_access(s.ctx, call.fn, args, s.typ, s.act) && return true
    isempty(args) && return false
    dref = get_shadow(s, args[1])
    _raw(dref) !== nothing && _raw(s.dy) !== nothing &&
        _run!(s,
            Expr(:call, GlobalRef(IRDiff, :prim_memoryrefget_rev!), _raw(dref), _raw(s.dy)))
    return true
end

# The array stores references: the reverse puts back the old ones, `read` reads the current one
function _reverse_memory_store!(
        s::_RevStmt, args::Vector{Operand}, @nospecialize(read::Function))::Bool
    idxs = _resolve_all(s, args[3:end])
    A, v = args[1], args[2]
    dA = get_shadow(s, A)
    if _raw(dA) !== nothing && _orig_activity(s, v) == ACT_MIXED
        V = _orig_type(s, v)
        elem = emit!(s, Expr(:call, read, _raw(dA), _raws(idxs)...), V)
        accum_adj!(s, v, Operand(_emit_element_cotangent!(s.b, s.block, elem, dA, V)))
    end
    _restore_stored!(s, resolve_val(s, A), dA) do o, saved
        _run!(s,
            Expr(:call, GlobalRef(IRDiff, :_restore_element!),
                _raw(o), saved, _raws(idxs)...))
    end
    return true
end

function _reverse_call!(::typeof(Base.setindex!), s::_RevStmt, call::CallParts)::Bool
    args = call.args
    length(args) >= 3 || return false
    _stores_memory_element(s, args) &&
        return _reverse_memory_store!(s, args, Base.getindex)
    _is_array(s, args[1]) || return false
    A, v = args[1], args[2]
    dA = get_shadow(s, A)
    idxs = _resolve_all(s, args[3:end])
    saved = _pop_overwritten!(s)
    T = _overwritten_type(s.ctx, args)
    is_slice = _has_nonscalar_index(s.ctx, args[3:end])
    dv = emit!(s,
        Expr(:call, GlobalRef(IRDiff, :prim_setindex_rev!), _raw(resolve_val(s, A)),
            _raw(dA), saved, Val(_has_overwritten(s)), _raws(idxs)...),
        _raw(dA) === nothing ? TypeRef(Nothing) : is_slice ? T : _element_type(T))
    is_slice || (dv = _stored_cotangent!(s, dv, dA, T, v))
    if _raw(dA) !== nothing
        act = _orig_activity(s, v)
        act == ACT_ACTIVE && accum_adj!(s, v, Operand(dv))
        _has_shadow(act) && _accum_shadow!(s, v, dv)
    end
    return true
end
function _reverse_call!(::typeof(Core.memoryrefset!), s::_RevStmt, call::CallParts)::Bool
    args = call.args
    length(args) >= 2 || return false
    _stores_memory_element(s, args) &&
        return _reverse_memory_store!(s, args, Core.memoryrefget)
    ref, v = args[1], args[2]
    dref = get_shadow(s, ref)
    saved = _pop_overwritten!(s)
    T = _overwritten_type(s.ctx, args)
    dv = emit!(s,
        Expr(:call, GlobalRef(IRDiff, :_ir_memoryrefset_rev!),
            _raw(resolve_val(s, ref)), _raw(dref), saved, Val(_has_overwritten(s))),
        _raw(dref) === nothing ? TypeRef(Nothing) : _element_type(T))
    dv = _stored_cotangent!(s, dv, dref, T, v)
    _raw(dref) !== nothing && _is_active(s, v) && accum_adj!(s, v, Operand(dv))
    return true
end
# From the cotangent of an element of type `T` to that of the value `v` stored there
function _stored_cotangent!(s::_RevStmt, dv, dA::Operand, T::TypeRef, v::Operand)
    V = _orig_type(s, v)
    dv = _emit_element_cotangent!(s.b, s.block, dv, dA, V)
    return _emit_stored_cotangent!(s.b, s.block, dv, dA, T, V)
end

function _reverse_call!(::typeof(Core.tuple), s::_RevStmt, call::CallParts)::Bool
    _reverse_new!(s, call.args)
    return true
end

# The identity on its first argument. Only immutable active values use this
# direct path, while mutable shadows keep the general case.
function _reverse_call!(::typeof(Core.typeassert), s::_RevStmt, call::CallParts)::Bool
    length(call.args) == 2 && _is_active(s, call.args[1]) || return false
    d = _result_cotangent(s)
    _raw(d) === nothing || accum_adj!(s, call.args[1], d)
    return true
end

#=
 Operations on floating point numbers, with the code of their derivative in place of a call. The intrinsics share a
 single type: they are told apart by comparisons, not by dispatch.
=#

# `op(xs...)`, in the type of the argument `a`
function _float!(s::_RevStmt, a::Operand, op::Core.IntrinsicFunction,
        xs::Vararg{Operand,N}) where {N}
    return Operand(emit!(s, Expr(:call, op, map(_raw, xs)...), _orig_type(s, a)))
end
function _reverse_float!(s::_RevStmt, fn::FuncRef, args::Vector{Operand})::Bool
    _raw(s.dy) === nothing && return false
    dy, n = s.dy, length(args)
    active(k) = _orig_activity(s, args[k]) != ACT_CONST
    val(k) = resolve_val(s, args[k])
    if fn.f === Base.add_float && n == 2
        active(1) && accum_adj!(s, args[1], s.dy)
        active(2) && accum_adj!(s, args[2], s.dy)
    elseif fn.f === Base.sub_float && n == 2
        active(1) && accum_adj!(s, args[1], s.dy)
        active(2) && accum_adj!(s, args[2], _float!(s, args[2], Base.neg_float, dy))
    elseif fn.f === Base.neg_float && n == 1
        active(1) && accum_adj!(s, args[1], _float!(s, args[1], Base.neg_float, dy))
    elseif fn.f === Base.mul_float && n == 2 ||
           (fn.f === Base.fma_float || fn.f === Base.muladd_float) && n == 3
        active(1) && accum_adj!(s, args[1], _float!(s, args[1], Base.mul_float, dy, val(2)))
        active(2) && accum_adj!(s, args[2], _float!(s, args[2], Base.mul_float, dy, val(1)))
        n == 3 && active(3) && accum_adj!(s, args[3], s.dy)
    elseif fn.f === Base.div_float && n == 2
        active(1) && accum_adj!(s, args[1], _float!(s, args[1], Base.div_float, dy, val(2)))
        if active(2)
            q = _float!(s, args[2], Base.div_float, val(1), val(2))
            q = _float!(s, args[2], Base.div_float, q, val(2))
            q = _float!(s, args[2], Base.mul_float, q, dy)
            accum_adj!(s, args[2], _float!(s, args[2], Base.neg_float, q))
        end
    elseif (fn.f === Base.fptrunc || fn.f === Base.fpext) && n == 2
        back = fn.f === Base.fptrunc ? Base.fpext : Base.fptrunc
        active(2) &&
            accum_adj!(s, args[2],
                _float!(s, args[2], back, Operand(_orig_type(s, args[2]).type), dy))
    else
        return false
    end
    return true
end

#=
 Every other call: with what the forward pass recorded for its rule, or by a primitive
=#

function _reverse_general!(s::_RevStmt, call::CallParts)
    ctx, args = s.ctx, call.args
    if haskey(ctx.sub_plan_cache, s.idx)
        call.fn.f === _run_loop ? _reverse_threads!(s, call, ctx.sub_plan_cache[s.idx]) :
        _reverse_child!(s, call, ctx.sub_plan_cache[s.idx])
        return nothing
    end
    fn, d = call.fn, _result_cotangent(s)
    if haskey(ctx.rule_tape_slots, s.idx)
        kind = _safe_resolve_call_rule(fn, _call_types(s, args), ctx.config)
        slot, T = ctx.rule_tape_slots[s.idx]
        tape = slot == 0 ? nothing : emit_pop!(s, slot, T)
        if kind === :chainrule
            _raw(d) === nothing || _reverse_chainrule!(s, args, tape, d)
            _has_overwritten(s) &&
                _restore_rule_arrays!(ctx, s.b, s.block, s.am, s.idx, args)
        elseif kind === :enzyme
            _reverse_enzyme!(s, call, tape, d)
        elseif kind === :rule
            _reverse_rule!(s, call, tape, d)
        end
    elseif fn.f !== nothing &&
           (_raw(d) !== nothing || _among(fn.f, _MUTATING_PRIMITIVES))
        types = _call_types(s, args)
        kind = _safe_resolve_call_rule(fn, types, ctx.config)
        if kind === :primitive
            _with_function(
                _reverse_primitive!, fn, _REVERSED_PRIMITIVES, false, s, args, d) ||
                _reverse_number_primitive!(s, fn, args, d)
        elseif fn.f === Base.fill && length(args) >= 2 && _is_active(s, args[1])
            ds = get_shadow(s, _result(s))
            _raw(ds) === nothing || accum_adj!(s, args[1],
                Operand(emit!(
                    s, Expr(:call, Base.sum, _raw(ds)), _cotangent_type(s, args[1]))))
        elseif kind !== :inactive && _raw(s.dy) !== nothing && s.act != ACT_CONST &&
               any(a -> _orig_activity(s, a) != ACT_CONST, args)
            # Never lose a derivative silently
            throw(ArgumentError("IRDiff reverse mode cannot differentiate the call \
                `$(fn.f)` with arguments $(types.type). Define an `EnzymeRules.reverse` or \
                `ChainRulesCore.rrule` rule for it."))
        end
    end
    return nothing
end

# By the plan of the function called
function _reverse_child!(
        s::_RevStmt, call::CallParts, @nospecialize(plan::CompiledADPlan))
    fn = call.fn
    slot, T = s.ctx.rule_tape_slots[s.idx]
    tape = emit_pop!(s, slot, T)
    callees = _called_values(fn, call.callee, call.args)
    seed = _child_seed!(
        s, plan.ret_activity, TypeRef(plan.ret_type.type), plan.tape_layout, tape)
    grad_types = TypeList()
    for k in eachindex(callees)
        act = plan.activities[k]::ActivityKind
        push!(grad_types,
            act == ACT_ACTIVE || act == ACT_MIXED ? _cotangent_type(s, callees[k]).type :
            Nothing)
    end
    grads = emit!(s,
        _child_call(
            fn.f, fn.f === _with_precision ? _raw(resolve_val(s, call.args[1])) : 0,
            _closure(plan.rev_mc), tape, _raw(seed),
            _raws(_resolve_all(s, callees))..., _raws(_shadows_of(s, callees))...),
        TypeRef(Tuple{_raw_types(grad_types)...}))
    for (k, a) in enumerate(callees)
        grad_types[k].type === Nothing && continue
        accum_adj!(s, a, Operand(emit_getfield!(s, Operand(grads), k, grad_types[k])))
    end
    return nothing
end
# The cotangent of a result that holds both numbers and memory, whose shadow is `sh`
function _mixed_seed!(s::_RevStmt, sh::Operand)::Operand
    R = TypeRef(widen_type(s.typ.type))
    C, F = TypeRef(cotangent_type(R.type)), TypeRef(_mixed_fshadow_type(R))
    dy = _raw(s.dy) === nothing ?
         Operand(_materialize_zero_val!(s.b, s.block, R, C)) : s.dy
    M = TypeRef(MixedCotangent{C.type,F.type})
    # With elements of several possible types, the function called expects the type that covers them all
    call = isconcretetype(C.type) && isconcretetype(F.type) ?
           Expr(:call, MixedCotangent, _raw(dy), _raw(sh)) :
           Expr(
        :call, GlobalRef(IRDiff, :_open_mixed_cotangent), M.type, _raw(dy), _raw(sh))
    return Operand(emit!(s, call, M))
end
# The cotangent of the result, as the reverse of the function called expects it
function _child_seed!(s::_RevStmt, act::ActivityKind, R::TypeRef, layout::TapeLayout,
        tape::SSAValue)::Operand
    act == ACT_CONST && return Operand(nothing)
    R = TypeRef(widen_type(R.type))
    C = TypeRef(cotangent_type(R.type))
    d = _result_cotangent(s)
    # Without a use of the result here, its own shadow holds its cotangent
    function own_shadow(slot, T)
        Operand(emit!(
            s, Expr(:call, GlobalRef(IRDiff, :_return_shadow), tape, Val(slot)), T))
    end
    if act == ACT_MIXED
        F = TypeRef(_mixed_fshadow_type(R))
        sh = get_shadow(s, _result(s))
        slot = _return_shadow_slot(layout)
        _raw(sh) === nothing && slot !== nothing && (sh = own_shadow(slot, F))
        return _mixed_seed!(s, sh)
    elseif _raw(d) === nothing && act == ACT_DUPLICATED
        return own_shadow(
            _return_shadow_slot(layout), TypeRef(shadow_type_for_arg(R, act)))
    elseif _raw(d) === nothing
        return Operand(_materialize_zero_val!(s.b, s.block, R, C))
    elseif act == ACT_ACTIVE && !Base.isconcretetype(R.type)
        return Operand(emit!(
            s, Expr(:call, GlobalRef(IRDiff, :_union_cotangent), C.type, _raw(d)), C))
    end
    return d
end

# The values and the shadows of the arguments, as two tuples
function _argument_tuples!(s::_RevStmt, args::Vector{Operand})::Tuple{SSAValue,SSAValue}
    tuple!(xs) = emit!(s, Expr(:call, Core.tuple, _raws(xs)...), _builder_tuple_type(s, xs))
    return tuple!(_resolve_all(s, args)), tuple!(_shadows_of(s, args))
end

function _reverse_chainrule!(s::_RevStmt, args::Vector{Operand}, tape, d::Operand)
    acts = Operand(Val(Tuple(_orig_activity(s, a) for a in args)))
    xs, dxs = _argument_tuples!(s, args)
    grads = emit!(
        s, Expr(:call, chainrule_rev, tape, _raw(d), _raw(acts), xs, dxs), TypeRef(Tuple))
    for (k, a) in enumerate(args)
        _has_cotangent(s, a) && _accum_part!(s, a, Operand(grads), k)
    end
    return nothing
end

function _reverse_enzyme!(s::_RevStmt, call::CallParts, tape, d::Operand)
    fn, args = call.fn, call.args
    # A function that modifies its arguments has a reverse even if its result has no derivative
    if _raw(d) === nothing && s.act == ACT_ACTIVE
        d = Operand(_materialize_zero_val!(
            s.b, s.block, s.typ, TypeRef(cotangent_type(s.typ.type))))
    end
    given = _Annotated[_annotated_argument!(_annotation_type, s, a) for a in args]
    R = TypeRef(_return_annotation(s.ctx, s.act, fn, args, s.typ))
    f = emit!(s, Expr(:call, EnzymeCore.Const, _raw(resolve_val(s, call.callee))),
        _annotation_type(EnzymeCore.Const, TypeRef(Core.Typeof(fn.f))))
    res = Operand(emit!(s,
        Expr(
            :call, enzyme_reverse, _rule_config(length(args), R), R.type, f, _raw(d), tape,
            _raws(Operand[x.value for x in given])...),
        TypeRef(Tuple)))
    for (k, a) in enumerate(args)
        if _is_active(s, a)
            C = _cotangent_type(s, a)
            # The rule gives a value of the type of the argument
            convert_it = _has_inactive_parts(_orig_type(s, a))
            g = emit_getfield!(s, res, k, convert_it ? TypeRef(Any) : C)
            convert_it &&
                (g = emit!(
                    s, Expr(:call, GlobalRef(IRDiff, :_to_cotangent), C.type, g), C))
            accum_adj!(s, a, Operand(g))
        elseif _raw(given[k].ref) !== nothing
            ret = emit_getfield!(s, res, k, TypeRef(Any))
            g = emit!(s,
                Expr(:call, GlobalRef(IRDiff, :_mixed_enzyme_cotangent),
                    _orig_type(s, a).type, _raw(given[k].ref), ret),
                _cotangent_type(s, a))
            accum_adj!(s, a, Operand(g))
        end
    end
    _has_overwritten(s) &&
        _restore_rule_arrays!(s.ctx, s.b, s.block, s.am, s.idx, args)
    return nothing
end

function _reverse_rule!(s::_RevStmt, call::CallParts, tape, d::Operand)
    fn, args = call.fn, call.args
    if _raw(d) === nothing
        # Nothing to propagate, unless the reverse undoes a write
        types = _call_types(s, args)
        _has_augmented_rule(fn, types) || return nothing
        s.act == ACT_ACTIVE && (d = Operand(_materialize_zero_val!(
            s.b, s.block, s.typ, TypeRef(cotangent_type(s.typ.type)))))
    end
    if !_has_reverse_method(fn, _call_types(s, args))
        xs, _, _ = _rule_arguments!(s, args)
        _run!(
            s, Expr(
                :call, _throw_no_gpu_rule, _raw(resolve_val(s, call.callee)), _raw(xs)))
        return nothing
    end
    if s.act == ACT_MIXED
        sh = get_shadow(s, _result(s))
        _raw(sh) === nothing || (d = _mixed_seed!(s, sh))
    end
    config = _rule_config(s, call)
    xs, dxs, refs = _rule_arguments!(s, args)
    tape_type = _builder_val_type(s, Operand(tape))
    inferred = _rule_return_type(FuncRef(reverse_rule),
        TypeRef(Tuple{_constant_type(config).type,Core.Typeof(fn.f),
            _builder_val_type(s, d).type,tape_type.type,
            _builder_val_type(s, xs).type,_builder_val_type(s, dxs).type}),
        s.ctx.config, s.ctx.world)
    grads = Operand(emit!(s,
        Expr(:call, reverse_rule, _raw(config),
            _raw(resolve_val(s, call.callee)), _raw(d), tape,
            _raw(xs), _raw(dxs)),
        inferred.type isa DataType && isconcretetype(inferred.type) ? inferred :
        TypeRef(Tuple)))
    for (k, a) in enumerate(args)
        G = TypeRef(_tuple_element_type(inferred, k))
        if _is_active(s, a)
            # The gradients of a broadcast are accumulated in its `_BCShadow`
            (G.type === Nothing || _orig_type(s, a).type <: Base.Broadcast.Broadcasted) &&
                continue
            C = _cotangent_type(s, a)
            g = emit_getfield!(s, grads, k, G)
            # The rule gives a value of the type of the argument
            _has_inactive_parts(_orig_type(s, a)) &&
                (g = emit!(
                    s, Expr(:call, GlobalRef(IRDiff, :_to_cotangent), C.type, g), C))
            accum_adj!(s, a, Operand(g))
        elseif _raw(refs[k]) !== nothing
            ret = emit_getfield!(s, grads, k, G)
            g = emit!(s,
                Expr(:call, GlobalRef(IRDiff, :_mixed_enzyme_cotangent),
                    _orig_type(s, a).type, _raw(refs[k]), ret),
                _cotangent_type(s, a))
            accum_adj!(s, a, Operand(g))
        end
    end
    return nothing
end

#=
 Primitives on arrays. `d` is the cotangent of the result, or its shadow. A method returns `false` for the calls on
 numbers, differentiated by `_reverse_number_primitive!`.
=#

const _REVERSED_PRIMITIVES = (Base.sum, Base.maximum, Base.minimum, LinearAlgebra.det,
    Base.copy, LinearAlgebra.dot, Base.:*, _MUTATING_PRIMITIVES..., Base.ifelse, Core.ifelse)

function _reverse_primitive!(
        ::typeof(Base.sum), s::_RevStmt, args::Vector{Operand}, d::Operand)::Bool
    _raw(d) === nothing && return false
    if length(args) == 1
        _run!(s,
            Expr(:call, prim_sum_rev!, _raw(get_shadow(s, args[1])),
                _raw(resolve_val(s, args[1])), _raw(d)))
    elseif _call_types(s, args).type <: Tuple{typeof(abs2),_NormSource}
        dx = get_shadow(s, args[2])
        _raw(dx) === nothing || _run!(s,
            Expr(:call, _sum_abs2_rev!, _raw(dx), _raw(resolve_val(s, args[2])), _raw(d)))
    else
        return false
    end
    return true
end
function _reverse_primitive!(::Union{typeof(Base.maximum),typeof(Base.minimum)},
        s::_RevStmt, args::Vector{Operand}, d::Operand)::Bool
    return _reverse_of_array!(s, prim_extrema_rev!, args, d)
end
function _reverse_primitive!(
        ::typeof(LinearAlgebra.det), s::_RevStmt, args::Vector{Operand}, d::Operand)::Bool
    return _reverse_of_array!(s, prim_det_rev!, args, d)
end
# The reverse of a number computed from an array reads both
function _reverse_of_array!(
        s::_RevStmt, rule!::R, args::Vector{Operand}, d::Operand)::Bool where {R}
    length(args) == 1 && _raw(d) !== nothing || return false
    _run!(s,
        Expr(:call, rule!, _raw(get_shadow(s, args[1])),
            _raw(resolve_val(s, args[1])), _raw(resolve_val(s, _result(s))), _raw(d)))
    return true
end
function _reverse_primitive!(
        ::typeof(Base.copy), s::_RevStmt, args::Vector{Operand}, d::Operand)::Bool
    length(args) == 1 && _raw(d) !== nothing || return false
    dx = get_shadow(s, args[1])
    _raw(dx) === nothing ||
        _run!(s, Expr(:call, accumulate_tangent!, _raw(dx), _raw(d)))
    return true
end
function _reverse_primitive!(
        ::typeof(LinearAlgebra.dot), s::_RevStmt, args::Vector{Operand}, d::Operand)::Bool
    return _reverse_product!(s, prim_dot_rev!, args, d)
end
function _reverse_primitive!(
        ::typeof(Base.:*), s::_RevStmt, args::Vector{Operand}, d::Operand)::Bool
    return any(a -> _orig_type(s, a).type <: AbstractArray, args) &&
           _reverse_product!(s, prim_matmul_rev!, args, d)
end
function _reverse_product!(
        s::_RevStmt, rule!::R, args::Vector{Operand}, d::Operand)::Bool where {R}
    length(args) == 2 && _raw(d) !== nothing || return false
    _run!(s,
        Expr(:call, rule!, _raws(_shadows_of(s, args))...,
            _raws(_resolve_all(s, args))..., _raw(d)))
    return true
end

# The array that the primitive modified: its old content comes from the tape, for a rule that ends with
# `saved, Val(is_saved)`
function _overwritten_arguments!(s::_RevStmt)::Vector{Operand}
    return Operand[Operand(_pop_overwritten!(s)), Operand(Val(_has_overwritten(s)))]
end
function _reverse_primitive!(
        ::typeof(LinearAlgebra.mul!), s::_RevStmt, args::Vector{Operand}, ::Operand)::Bool
    length(args) in (3, 5) || return false
    rule_call = Expr(:call, prim_mul!_rev!, _raws(_shadows_of(s, args[1:3]))...,
        _raws(_resolve_all(s, args))..., _raws(_overwritten_arguments!(s))...)
    if length(args) == 3
        _run!(s, rule_call)
    else
        dαβ = Operand(emit!(s, rule_call, TypeRef(Tuple{Any,Any})))
        _is_active(s, args[4]) && _accum_part!(s, args[4], dαβ, 1)
        _is_active(s, args[5]) && _accum_part!(s, args[5], dαβ, 2)
    end
    return true
end
function _reverse_primitive!(
        ::typeof(Base.copyto!), s::_RevStmt, args::Vector{Operand}, ::Operand)::Bool
    dst, ddst = resolve_val(s, args[1]), get_shadow(s, args[1])
    if length(args) == 2
        old = _overwritten_arguments!(s)
        n_copied = emit_pop!(s, s.ctx.copy_slots[s.idx], TypeRef(Int))
        _run!(s,
            Expr(:call, prim_copyto!_rev!, _raw(ddst), _raw(get_shadow(s, args[2])),
                _raw(dst), _raws(old)..., n_copied))
    elseif length(args) == 5
        positions = _resolve_all(s, args[[2, 4, 5]])
        _run!(s,
            Expr(:call, prim_copyto5!_rev!, _raw(ddst), _raw(get_shadow(s, args[3])),
                _raw(dst), _raws(positions)..., _raws(_overwritten_arguments!(s))...))
    else
        return false
    end
    return true
end
function _reverse_primitive!(::typeof(LinearAlgebra.axpy!), s::_RevStmt,
        args::Vector{Operand}, ::Operand)::Bool
    length(args) == 3 || return false
    α, x, y = args
    dα = emit!(s,
        Expr(:call, prim_axpy!_rev!, _raw(get_shadow(s, y)), _raw(get_shadow(s, x)),
            _raw(resolve_val(s, y)), _raw(resolve_val(s, α)), _raw(resolve_val(s, x)),
            _raws(_overwritten_arguments!(s))...),
        _is_nothing(get_shadow(s, y)) ? TypeRef(Any) : _orig_type(s, α))
    _is_active(s, α) && !_is_nothing(get_shadow(s, y)) && accum_adj!(s, α, Operand(dα))
    return true
end
function _reverse_primitive!(::typeof(LinearAlgebra.axpby!), s::_RevStmt,
        args::Vector{Operand}, ::Operand)::Bool
    length(args) == 4 || return false
    α, x, β, y = args
    dαβ = Operand(emit!(s,
        Expr(:call, prim_axpby!_rev!, _raw(get_shadow(s, y)), _raw(get_shadow(s, x)),
            _raw(resolve_val(s, y)), _raw(resolve_val(s, α)), _raw(resolve_val(s, x)),
            _raw(resolve_val(s, β)), _raws(_overwritten_arguments!(s))...),
        TypeRef(Tuple{Any,Any})))
    _is_active(s, α) && _accum_part!(s, α, dαβ, 1)
    _is_active(s, β) && _accum_part!(s, β, dαβ, 2)
    return true
end
function _reverse_primitive!(::typeof(LinearAlgebra.lmul!), s::_RevStmt,
        args::Vector{Operand}, ::Operand)::Bool
    return length(args) == 2 && _reverse_scaling!(s, prim_lmul!_rev!, args[2], args[1])
end
function _reverse_primitive!(::typeof(LinearAlgebra.rmul!), s::_RevStmt,
        args::Vector{Operand}, ::Operand)::Bool
    return length(args) == 2 && _reverse_scaling!(s, prim_rmul!_rev!, args[1], args[2])
end
function _reverse_scaling!(s::_RevStmt, rule!::R, A::Operand, α::Operand)::Bool where {R}
    dα = emit!(s,
        Expr(:call, rule!, _raw(get_shadow(s, A)), _raw(resolve_val(s, A)),
            _raw(resolve_val(s, α)), _raws(_overwritten_arguments!(s))...),
        _is_nothing(get_shadow(s, A)) ? TypeRef(Any) : _orig_type(s, α))
    # Nothing comes back from a matrix without derivative
    _is_active(s, α) && !_is_nothing(get_shadow(s, A)) && accum_adj!(s, α, Operand(dα))
    return true
end
function _reverse_primitive!(
        ::typeof(Base.fill!), s::_RevStmt, args::Vector{Operand}, ::Operand)::Bool
    length(args) == 2 || return false
    dv = emit!(s,
        Expr(:call, prim_fill!_rev!, _raw(get_shadow(s, args[1])),
            _raw(resolve_val(s, args[1])), _raws(_overwritten_arguments!(s))...),
        TypeRef(Any))
    _is_active(s, args[2]) && accum_adj!(s, args[2], Operand(dv))
    return true
end

# Only the value taken receives the cotangent
function _reverse_primitive!(::Union{typeof(Base.ifelse),typeof(Core.ifelse)},
        s::_RevStmt, args::Vector{Operand}, d::Operand)::Bool
    length(args) == 3 && _raw(d) !== nothing || return false
    _raw(s.dy) === nothing && return true
    for k in 2:3
        C = _cotangent_type(s, args[k])
        _has_cotangent(s, args[k]) && C.type !== Nothing || continue
        taken = resolve_val(s, args[1])
        k == 3 && (taken = Operand(emit!(
            s, Expr(:call, Base.:!, _raw(taken)), TypeRef(Bool))))
        dx = emit!(s,
            Expr(:call, GlobalRef(IRDiff, :_ifelse_cotangent),
                _raw(taken), C.type, _raw(s.dy)),
            C)
        accum_adj!(s, args[k], Operand(dx))
    end
    return true
end

# Functions of one, two or three numbers, by the rules of `scalar_rules.jl`
function _reverse_number_primitive!(
        s::_RevStmt, fn::FuncRef, args::Vector{Operand}, d::Operand)
    n = length(args)
    _raw(d) !== nothing && (n == 2 || n == 3 || n == 1 && _is_active(s, args[1])) ||
        return nothing
    xs, y = _resolve_all(s, args), resolve_val(s, _result(s))
    types = _map_types(a -> _orig_type(s, a).type, args)
    if n == 1
        accum_adj!(s, args[1],
            Operand(_emit_prim_unary_rev!(s.b, s.block, fn, xs[1], y, d, types[1])))
        return nothing
    end
    ds = n == 2 ?
         _emit_prim_binary_rev!(
        s.b, s.block, fn, xs[1], xs[2], y, d, types[1], types[2]) :
         _emit_prim_ternary_rev!(s, fn, xs, d, types)
    for (k, a) in enumerate(args)
        _is_active(s, a) && _accum_part!(s, a, Operand(ds), k)
    end
    return nothing
end
function _emit_prim_ternary_rev!(
        s::_RevStmt, fn::FuncRef, xs::Vector{Operand}, d::Operand, types::TypeList)
    ds = emit!(
        s, Expr(:call, prim_ternary_rev, fn.f, _raws(xs)..., _raw(d)),
        TypeRef(Tuple{
            Any,Any,Any}))
    any(_is_boxed_number, types) || return ds
    T = TypeRef(Tuple{_raw_types(_map_types(T -> cotangent_type(T.type), types))...})
    return emit!(s, Expr(:call, GlobalRef(IRDiff, :_project_numbers), T.type, ds), T)
end
