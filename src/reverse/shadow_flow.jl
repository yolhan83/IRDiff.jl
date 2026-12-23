#=============================================================================
 Shadows through control flow

 Arrays (and structs that contain some) are differentiated through their shadow. A region that passes such a
 value on must pass its shadow too: each control-flow operation gets additional outputs and loop variables,
 placed after the original ones.
=============================================================================#

# (position, shadow type) of the outputs of a region that have a shadow
const ShadowOuts = Vector{TypedIndex}

# What the terminators of the blocks being emitted must append. A `break` may carry more values than the loop
# has results (`n_brk`): the shadows directly follow the results.
struct RegionOuts
    yield::ShadowOuts
    cont::ShadowOuts
    brk::ShadowOuts
    n_brk::Int
end
RegionOuts() = RegionOuts(ShadowOuts(), ShadowOuts(), ShadowOuts(), typemax(Int))

function _shadow_outs(
        ctx::DiffContext, types::TypeList, lists::Vector{Vector{Operand}})::ShadowOuts
    outs = ShadowOuts()
    for k in eachindex(types)
        act = ACT_CONST
        for vals in lists
            k <= length(vals) && !_is_undef(vals[k]) || continue
            act = join_activity(act, _orig_activity(vals[k], ctx.analysis))
        end
        (act == ACT_DUPLICATED || act == ACT_MIXED) || continue
        T = TypeRef(shadow_type_for_arg(types[k], act))
        T.type === Nothing || push!(outs, TypedIndex(k, T.type))
    end
    return outs
end

# Shadow of `v`; values that do not depend on the differentiated arguments get a fresh one
function _shadow_value!(
        fwd_b::SCIBuilder, block::Block, am::AdjointMap, v::Operand, T::TypeRef)
    _raw(v) isa Undef && return Operand(_undef_output!(fwd_b, block, T))
    sh = get_shadow(am, v)
    _raw(sh) === nothing || return sh
    # A number has no shadow when the other branch gives an array
    fn = _activity(T.type) == ACT_MIXED || T.type isa Union && Nothing <: T.type ?
         :extract_fshadow : :make_shadow
    return Operand(emit!(
        fwd_b, block, Expr(:call, GlobalRef(IRDiff, fn), _raw(resolve_val(am, v))), T))
end

# A variable that is not assigned yet. The tape records loop variables, and reading an undefined value is
# undefined behavior: use an arbitrary one instead (an empty array for arrays).
function _undef_output!(fwd_b::SCIBuilder, block::Block, T::TypeRef)
    _has_placeholder(T.type) ?
    emit!(fwd_b, block,
        Expr(:call, GlobalRef(IRDiff, :_arbitrary_value), T.type), T) : Undef(T.type)
end

_operand_lists(lists...)::Vector{Vector{Operand}} = Vector{Operand}[_operands(l)
                                                                    for l in lists]

# Whether the loop variable `k` may be undefined, in which case it cannot be recorded
function _maybe_undef(T::TypeRef, k::Int, lists::Vector{Vector{Operand}})
    T = TypeRef(widen_type(T.type))
    _has_placeholder(T.type) && return false
    return any(vals -> k <= length(vals) && _is_undef(vals[k]), lists)
end

function _with_shadows!(
        fwd_b::SCIBuilder, block::Block, am::AdjointMap, vals::Vector{Operand}, outs::ShadowOuts)
    out = Operand[]
    for v in vals
        push!(out,
            _raw(v) isa Undef ?
            Operand(_undef_output!(fwd_b, block, TypeRef(widen_type(_barg_type(v).type)))) :
            resolve_val(am, v))
    end
    for (k, T) in outs
        push!(out, _shadow_value!(fwd_b, block, am, vals[k], T))
    end
    return out
end

function _with_shadow_types(typ::TypeRef, outs::ShadowOuts)
    isempty(outs) ? typ.type :
    Tuple{_params(typ.type)...,
        (T.type for (_, T) in outs)...}
end

function _bind_shadow_results!(fwd_b::SCIBuilder, block::Block, am::AdjointMap, idx::Int,
        res::Operand, n::Int, outs::ShadowOuts)
    isempty(outs) && return nothing
    d = Dict{Int,Operand}()
    for (j, (k, T)) in enumerate(outs)
        d[k] = Operand(emit_getfield!(fwd_b, block, res, n + j, T))
    end
    am.cf_shadows[idx] = d
    return nothing
end

# Loop variables holding the shadows of `args`, recorded at the start of each iteration
function _bind_shadow_args!(
        ctx::DiffContext, fwd_b::SCIBuilder, block::Block, am::AdjointMap,
        args::Vector{BlockArgument}, outs::ShadowOuts, record::Bool,
        lists::Vector{Vector{Operand}})
    new = BlockArgument[]
    for (k, T) in outs
        ba = next_barg!(fwd_b, T)
        push!(new, ba)
        am.shadows[args[k]] = Operand(ba)
        (record && !_maybe_undef(T, k, lists)) || continue
        id = args[k].id
        haskey(ctx.barg_shadow_slots, id) || (ctx.barg_shadow_slots[id] = TypedIndex(
            add_slot!(fwd_b.tape_layout, T, :shadow_alias), T.type))
        slot = ctx.barg_shadow_slots[id].index
        emit_push!(fwd_b, block, slot, T, Operand(ba))
    end
    return new
end

# Read back the loop variables of one iteration and their shadows
function _pop_block_args!(
        ctx::DiffContext, rev_b::SCIBuilder, block::Block, am::AdjointMap, args)
    for ba in reverse(args)
        if haskey(ctx.barg_tbr_slots, ba.id)
            slot, et = ctx.barg_tbr_slots[ba.id]
            am.val_map[ba] = Operand(emit_pop!(rev_b, block, slot, et))
        end
        if haskey(ctx.barg_shadow_slots, ba.id)
            slot, et = ctx.barg_shadow_slots[ba.id]
            am.shadows[ba] = Operand(emit_pop!(rev_b, block, slot, et))
        end
    end
    return nothing
end

function _ensure_tbr_slot!(
        ctx::DiffContext, fwd_b::SCIBuilder, ssa_idx::Int, eltype::TypeRef)
    eltype = TypeRef(widen_type(eltype.type))
    if haskey(ctx.tbr_slots, ssa_idx)
        return ctx.tbr_slots[ssa_idx]
    end
    slot = add_slot!(fwd_b.tape_layout, eltype, :value)
    entry = TypedIndex(slot, eltype.type)
    ctx.tbr_slots[ssa_idx] = entry
    return entry
end

function _ensure_shadow_tbr_slot!(ctx::DiffContext, fwd_b::SCIBuilder, ssa_idx::Int,
        sh_type::TypeRef; kind::Symbol = :shadow_alloc)
    sh_type = TypeRef(widen_type(sh_type.type))
    if haskey(ctx.shadow_tbr_slots, ssa_idx)
        return ctx.shadow_tbr_slots[ssa_idx]
    end
    slot = add_slot!(fwd_b.tape_layout, sh_type, kind)
    entry = TypedIndex(slot, sh_type.type)
    ctx.shadow_tbr_slots[ssa_idx] = entry
    return entry
end

# Only an unaliased scratch array can be reused across prepared executions.
# Count every use, including region terminators. A used setindex! result would
# introduce an alias that we do not track here.
function _local_result_buffer(block::Block, idx::Int)::Bool
    key = _ssa_key(idx)
    uses = 0
    reduced = false
    for region in IRStructurizer.eachblock(block)
        body = region.body
        for j in eachindex(body.stmts)
            stmt = _statement(body.stmts[j])
            call = _extract_call(stmt)
            if _array_reduction(call, key)
                uses += 1
                reduced = true
                continue
            end
            isempty(call.args) && continue
            _ir_key(call.args[1]) === key || continue
            if call.fn.f === Core.getfield && length(call.args) == 2 &&
               _raw(call.args[2]) isa QuoteNode && _quote_value(call.args[2]) === :size
                uses += 1
            elseif _is_entry_call(stmt, true)
                _count_uses(block, _ssa_key(body.ssa_idxes[j])) == 0 || return false
                uses += 1
            else
                return false
            end
        end
    end
    return reduced && uses == _count_uses(block, key)
end

# Only reuse a broadcast destination if the array cannot escape to the caller.
function _reduced_broadcast(block::Block, idx::Int, tt::TypeRef, typ::TypeRef)::Bool
    typ.type <: Array{<:Base.IEEEFloat} && Base.isconcretetype(typ.type) || return false
    tt.type <: Tuple{Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle}} ||
        return false
    key = _ssa_key(idx)
    for inst in instructions(block)
        call = _extract_call(_statement(inst))
        call.fn.f === sum && length(call.args) == 1 && _ir_key(call.args[1]) === key ||
            continue
        return _count_uses(block, key) == 1
    end
    return false
end

function _emit_alloc_shadow!(ctx::DiffContext, b::SCIBuilder, block::Block,
        idx::Int, x::SSAValue, typ::TypeRef, sh_t::TypeRef, act::ActivityKind, record::Bool)
    slot = record ? _ensure_shadow_tbr_slot!(ctx, b, idx, sh_t).index : 0
    if record && act == ACT_DUPLICATED && typ.type === sh_t.type &&
       Base.isconcretetype(sh_t.type) && sh_t.type <: _ScratchArray
        stk = emit_get_stack!(b, block, slot, sh_t)
        return emit!(b, block, Expr(:call, _acquire_shadow!, stk, x), sh_t)
    end
    f = act == ACT_DUPLICATED ? make_shadow : extract_fshadow
    sh = emit!(b, block, Expr(:call, f, x), sh_t)
    record && emit_push!(b, block, slot, sh_t, Operand(sh))
    return sh
end

function _ensure_barg_tbr_slot!(
        ctx::DiffContext, fwd_b::SCIBuilder, barg_id::Int, eltype::TypeRef)
    eltype = TypeRef(widen_type(eltype.type))
    if haskey(ctx.barg_tbr_slots, barg_id)
        return ctx.barg_tbr_slots[barg_id]
    end
    slot = add_slot!(fwd_b.tape_layout, eltype, :value)
    entry = TypedIndex(slot, eltype.type)
    ctx.barg_tbr_slots[barg_id] = entry
    return entry
end
