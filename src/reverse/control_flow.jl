#=============================================================================
 Branches and loops. The forward pass runs the same regions and records the branch taken or the number of iterations;
 the reverse pass runs them backwards.
=============================================================================#

# A block being filled by the forward pass, with the values known there
struct _FwdRegion
    ctx::DiffContext
    b::SCIBuilder
    am::AdjointMap
    block::Block
    extra_tbr::Set{Int}       # values that the code around asks to record
    record::Bool              # whether the reverse pass runs through this block
    tag_slot::Int             # slot where a loop with exits records how each iteration ends, or 0
    outs::RegionOuts
end
# The same for the reverse pass
struct _RevRegion
    ctx::DiffContext
    b::SCIBuilder
    am::AdjointMap
    block::Block
    needed::Set{Int}          # values that the code around needs
    adjoints::Union{Nothing,_LoopAdjoints}   # of what `continue` and `break` pass on, in a loop with exits
end

function _nested(r::_FwdRegion, am::AdjointMap, block::Block, outs::RegionOuts;
        record::Bool = r.record, tag_slot::Int = 0)::_FwdRegion
    return _FwdRegion(r.ctx, r.b, am, block, r.extra_tbr, record, tag_slot, outs)
end
function _nested(r::_RevRegion, am::AdjointMap, block::Block,
        adjoints::Union{Nothing,_LoopAdjoints} = nothing)::_RevRegion
    return _RevRegion(r.ctx, r.b, am, block, r.needed, adjoints)
end

function _new_block(parent::Block, args::Vector{BlockArgument} = BlockArgument[])
    Block(
        args, IRStructurizer.SSAMap(), nothing, parent)
end
# The types of the results of a branch or of a loop
_result_types(typ::TypeRef)::TypeList = typ.type <: Tuple ? _params_from(typ.type, 1) :
                                        TypeList()

#=
 Forward pass
=#

# The result of the operation `idx` and the shadows placed after it
function _set_results!(r::_FwdRegion, idx::Int, res::SSAValue, n::Int, outs::ShadowOuts)
    _bind_shadow_results!(r.b, r.block, r.am, idx, Operand(res), n, outs)
    r.am.val_map[SSAValue(idx)] = Operand(res)
    return nothing
end

function _augment_control_flow!(r::_FwdRegion, idx::Int, op::IfOp, typ::TypeRef)
    (; ctx, b, am, block) = r
    cond = resolve_val(am, Operand(op.condition))
    record = r.record && !_is_inactive_if(ctx, idx, op)
    if record && !(_raw(cond) isa Bool) && !_is_known!(ctx, Operand(op.condition)) &&
       !(op.condition isa SSAValue && haskey(ctx.remat_ops, _id(Operand(op.condition))))
        slot = add_slot!(b.tape_layout, TypeRef(Bool), :cond)
        ctx.cond_slots[idx] = slot
        emit_push!(b, block, slot, TypeRef(Bool), cond)
    end
    yields = Vector{Operand}[]
    for region in _child_blocks(op)
        t = terminator(region)
        t isa YieldOp && push!(yields, _operands(t.values))
    end
    types = _result_types(typ)
    shadows = _shadow_outs(ctx, types, yields)
    outs = RegionOuts(shadows, r.outs.cont, r.outs.brk, r.outs.n_brk)
    then_block, else_block = _new_block(block), _new_block(block)
    for (source, branch) in ((op.then_region, then_block), (op.else_region, else_block))
        _differentiate_block_fwd!(
            _nested(r, _copy_map(am), branch, outs; record, r.tag_slot), source)
    end
    res = emit!(b, block, IfOp(_raw(cond), then_block, else_block),
        TypeRef(_with_shadow_types(typ, shadows)))
    _set_results!(r, idx, res, length(types), shadows)
    return nothing
end

# Whether the reverse of the loop reads this loop variable
function _records_variable(::ForOp, ctx::DiffContext, arg::BlockArgument)::Bool
    return arg.id in ctx.analysis.tbr_blockargs ||
           _has_shadow(_orig_activity(Operand(arg), ctx.analysis))
end
_records_variable(::WhileOp, ::DiffContext, ::BlockArgument)::Bool = true
# As for counted loops, scalar carries only need a tape slot
# when the reverse computation actually needs their primal.
function _records_variable(::LoopOp, ctx::DiffContext, arg::BlockArgument)::Bool
    return arg.id in ctx.analysis.tbr_blockargs ||
           !(widen_type(arg.type) <: Union{Int,Base.IEEEFloat})
end

function _loop_shadows(
        ctx::DiffContext, args::Vector{BlockArgument}, passed::Vector{Vector{Operand}})
    return _shadow_outs(ctx, _map_types(a -> widen_type(a.type), args),
        vcat(_operand_lists(args), passed))
end

# Region of the new loop for the one whose variables are `args`: they are recorded at the start of each iteration.
# `passed` are the lists of values that they receive.
function _enter_loop!(r::_FwdRegion, op::Union{ForOp,WhileOp,LoopOp},
        args::Vector{BlockArgument}, passed::Vector{Vector{Operand}}, shadows::ShadowOuts,
        outs::RegionOuts; record::Bool = r.record, tag_slot::Int = 0)::_FwdRegion
    (; ctx, b) = r
    new_args = BlockArgument[next_barg!(b, TypeRef(a.type)) for a in args]
    body = _new_block(r.block, new_args)
    am = _copy_map(r.am)
    for (k, (arg, new_arg)) in enumerate(zip(args, new_args))
        am.val_map[arg] = Operand(new_arg)
        T = TypeRef(widen_type(arg.type))
        record && !_maybe_undef(TypeRef(arg.type), k, passed) &&
            _records_variable(op, ctx, arg) && !_is_empty_value(T) || continue
        slot, et = _ensure_barg_tbr_slot!(ctx, b, arg.id, T)
        emit_push!(b, body, slot, et, Operand(new_arg))
    end
    append!(new_args, _bind_shadow_args!(ctx, b, body, am, args, shadows, record, passed))
    return _nested(r, am, body, outs; record, tag_slot)
end

function _augment_control_flow!(r::_FwdRegion, idx::Int, op::ForOp, typ::TypeRef)
    (; ctx, b, am, block) = r
    lo, hi = resolve_val(am, Operand(op.lower)), resolve_val(am, Operand(op.upper))
    st = resolve_val(am, Operand(op.step))
    n_iter = emit!(b, block,
        Expr(:call, GlobalRef(IRDiff, :_for_n_iter), _raw(lo), _raw(hi), _raw(st)),
        TypeRef(Int))
    # A bound or a step known from the arguments is not recorded. The compiler then knows the step of the reverse loop: without it, the
    # entries that two iterations share go through memory.
    lo_known, hi_known, st_known = _is_known!(ctx, Operand(op.lower)),
    _is_known!(ctx, Operand(op.upper)), _is_known!(ctx, Operand(op.step))
    counter!(known) = known ? 0 : add_slot!(b.tape_layout, TypeRef(Int), :counter)
    lo_slot = counter!(lo_known)
    n_slot = counter!(lo_known && hi_known && st_known)
    st_slot = counter!(st_known)
    ctx.for_slots[idx] = (lo_slot, n_slot, st_slot)
    if r.record
        for (slot, v) in ((lo_slot, lo), (n_slot, Operand(n_iter)), (st_slot, st))
            slot == 0 || emit_push!(b, block, slot, TypeRef(Int), v)
        end
    end
    # The iterations of a loop that is replayed are recorded by the reverse pass
    replay = _can_replay(ctx, op)
    record = r.record && !replay
    if replay
        S = TypeRef(_tuple_type(_map_types(a -> widen_type(a.type), op.body.args)))
        ctx.revolve_ckpt_slots[idx] = TypedIndex(
            add_slot!(b.tape_layout, S, :checkpoint), S.type)
    end

    inits = _carry_inits(ctx.index.loops[idx])
    passed = _operand_lists(inits, (terminator(op.body)::ContinueOp).values)
    shadows = _loop_shadows(ctx, op.body.args, passed)
    iv = next_barg!(b, TypeRef(op.iv_arg.type))
    body = _enter_loop!(r, op, op.body.args, passed, shadows,
        RegionOuts(ShadowOuts(), shadows, ShadowOuts(), typemax(Int)); record)
    body.am.val_map[op.iv_arg] = Operand(iv)
    slots_before = length(b.tape_layout.slots)
    _differentiate_block_fwd!(body, op.body)
    if record
        for slot in b.tape_layout.slots[(slots_before + 1):end]
            emit_sizehint!(b, block, slot.id, TypeRef(slot.eltype.type), n_iter)
        end
        _raw(st) isa Int && _index_tape!(b, block, body.block, :push_tape!, n_iter,
            :_store_entry!, Operand[lo, Operand(iv), st])
    end
    inits = _with_shadows!(b, block, am, inits, shadows)
    res = emit!(
        b, block, ForOp(_raw(lo), _raw(hi), _raw(st), iv, body.block, _raws(inits)),
        TypeRef(_with_shadow_types(typ, shadows)))
    _set_results!(r, idx, res, length(op.body.args), shadows)
    return nothing
end

function _augment_control_flow!(r::_FwdRegion, idx::Int, op::WhileOp, typ::TypeRef)
    (; ctx, b, am, block) = r
    counter_slot = add_slot!(b.tape_layout, TypeRef(Int), :counter)
    ctx.while_slots[idx] = counter_slot
    cond = terminator(op.before)::ConditionOp
    next = terminator(op.after)::Union{YieldOp,ContinueOp}
    inits = _carry_inits(ctx.index.loops[idx])
    to_before = _operand_lists(inits, next.values)
    to_after = _operand_lists(cond.args)
    before_shadows = _loop_shadows(ctx, op.before.args, to_before)
    after_shadows = _loop_shadows(ctx, op.after.args, to_after)

    # The new loop also counts its iterations, in a last variable
    before = _enter_loop!(r, op, op.before.args, to_before, before_shadows,
        RegionOuts(after_shadows, ShadowOuts(), ShadowOuts(), typemax(Int)))
    count = next_barg!(b, TypeRef(Int))
    push!(before.block.args, count)
    _differentiate_block_fwd!(before, op.before)
    push!((before.block.terminator::ConditionOp).args, count)

    after = _enter_loop!(r, op, op.after.args, to_after, after_shadows,
        RegionOuts(before_shadows, before_shadows, ShadowOuts(), typemax(Int)))
    count = next_barg!(b, TypeRef(Int))
    push!(after.block.args, count)
    _differentiate_block_fwd!(after, op.after)
    count = emit!(b, after.block, Expr(:call, Base.add_int, count, 1), TypeRef(Int))
    push!((after.block.terminator::Union{YieldOp,ContinueOp}).values, count)

    inits = _with_shadows!(b, block, am, inits, before_shadows)
    push!(inits, Operand(0))
    types = _params_from(typ.type, 1)
    n = length(types)
    all_types = vcat(types, _map_types(o -> o.type, after_shadows), TypeList((Int,)))
    res = Operand(emit!(b, block, WhileOp(before.block, after.block, _raws(inits)),
        TypeRef(_tuple_type(all_types))))
    count = emit_getfield!(b, block, res, length(all_types), TypeRef(Int))
    r.record && emit_push!(b, block, counter_slot, TypeRef(Int), Operand(count))
    if typ.type === Nothing
        am.val_map[SSAValue(idx)] = Operand(nothing)
    else
        # The original results, without what was added
        fields = SSAValue[emit_getfield!(
                              b, block, res, k, TypeRef(widen_type(types[k].type)))
                          for k in 1:n]
        am.val_map[SSAValue(idx)] = Operand(emit!(
            b, block, Expr(:call, Core.tuple, fields...), typ))
        _bind_shadow_results!(b, block, am, idx, res, n, after_shadows)
    end
    return nothing
end

function _augment_control_flow!(r::_FwdRegion, idx::Int, op::LoopOp, typ::TypeRef)
    (; ctx, b, am, block) = r
    counter_slot = add_slot!(b.tape_layout, TypeRef(Int), :counter)
    tag_slot = add_slot!(b.tape_layout, TypeRef(UInt8), :tag)
    ctx.loop_slots[idx] = (counter_slot, tag_slot)
    # Each iteration records one tag: their number is that of the iterations
    tags = emit_get_stack!(b, block, tag_slot, TypeRef(UInt8))
    function n_tags!()
        emit!(
            b, block, Expr(:call, GlobalRef(IRDiff, :_stack_ptr), tags), TypeRef(Int))
    end
    before = n_tags!()

    loop = ctx.index.loops[idx]
    inits = _carry_inits(loop)
    passed = _operand_lists(inits)
    exits = Vector{Operand}[]
    for t in loop.terminators
        t isa ContinueOp && push!(passed, _operands(t.values))
        t isa BreakOp && push!(exits, _operands(t.values))
    end
    shadows = _loop_shadows(ctx, op.body.args, passed)
    types = _result_types(typ)
    exit_shadows = _shadow_outs(ctx, types, exits)
    body = _enter_loop!(r, op, op.body.args, passed, shadows,
        RegionOuts(ShadowOuts(), shadows, exit_shadows, length(types)); tag_slot)
    _differentiate_block_fwd!(body, op.body)

    inits = _with_shadows!(b, block, am, inits, shadows)
    res = emit!(b, block, LoopOp(body.block, _raws(inits)),
        TypeRef(_with_shadow_types(typ, exit_shadows)))
    _set_results!(r, idx, res, length(types), exit_shadows)
    n_iter = emit!(b, block, Expr(:call, Base.sub_int, n_tags!(), before), TypeRef(Int))
    r.record && emit_push!(b, block, counter_slot, TypeRef(Int), Operand(n_iter))
    return nothing
end

#=
 Reverse pass: what the regions pass on
=#

function accum_adj!(r::_RevRegion, v::Operand, d::Operand, T::TypeRef)
    accum_adj!(
        r.b, r.block, r.am, v, d, T)
end
_orig_type(r::_RevRegion, v::Operand)::TypeRef = _orig_type(
    v, r.ctx.arg_types, r.ctx.ssa_types)
_orig_activity(r::_RevRegion, v::Operand)::ActivityKind = _orig_activity(v, r.ctx.analysis)
# Whether the value has a cotangent. What is only memory accumulates in its shadow.
function _has_cotangent(r::Union{_RevRegion,_RevStmt}, v::Operand)::Bool
    act = _orig_activity(r, v)
    return act == ACT_ACTIVE || act == ACT_MIXED
end
function _pop_block_args!(r::_RevRegion, args::Vector{BlockArgument})
    _pop_block_args!(r.ctx, r.b, r.block, r.am, args)
end
_pop_int!(r::_RevRegion, slot::Int) = emit_pop!(r.b, r.block, slot, TypeRef(Int))

# A value that is not defined, or has no derivative, receives nothing
function _seed_values!(r::_RevRegion, values::Vector{Operand}, adjs::Vector{Operand})
    for (v, d) in zip(values, adjs)
        _raw(d) === nothing || _is_undef(v) || _orig_activity(r, v) == ACT_CONST ||
            accum_adj!(r, v, d, _orig_type(r, v))
    end
    return nothing
end

# The cotangents of the `n` results of the branch or of the loop `idx`
function _output_adjoints(r::_RevRegion, idx::Int, n::Int,
        projections::Dict{Int,Vector{Tuple{Int,Int}}})::Vector{Operand}
    adjs = _absent(n)
    for (id, k) in get(projections, idx, Tuple{Int,Int}[])
        d = get_adj(r.am, Operand(SSAValue(id)))
        1 <= k <= n && _raw(d) !== nothing && (adjs[k] = d)
    end
    return adjs
end

function _materialize_zero_val!(
        rev_b::SCIBuilder, block::Block, vt::TypeRef, ct::TypeRef)
    ct.type === Float64 && return 0.0
    ct.type === Float32 && return 0.0f0
    ct.type === Float16 && return Float16(0.0)
    return emit!(rev_b, block, Expr(:call, GlobalRef(IRDiff, :zero_rgrad), vt.type), ct)
end
# The cotangent of `v` and its type; a zero becomes the cotangent if there is none yet
function _materialize_zero_adj!(b::SCIBuilder, block::Block, am::AdjointMap,
        ctx::DiffContext, v::Operand)::Tuple{Operand,TypeRef}
    T = _orig_type(v, ctx.arg_types, ctx.ssa_types)
    C = TypeRef(cotangent_type(T.type))
    d = get_adj(am, v)
    if _raw(d) === nothing
        d = Operand(_materialize_zero_val!(b, block, T, C))
        am.adj[v] = d
    end
    return d, C
end

#=
 Reverse of a branch
=#

function _reverse_control_flow!(r::_RevRegion, idx::Int, op::IfOp, ::TypeRef,
        projections::Dict{Int,Vector{Tuple{Int,Int}}})
    (; ctx, b, am, block) = r
    _is_inactive_if(ctx, idx, op) && return nothing
    cond = if haskey(ctx.cond_slots, idx)
        Operand(emit_pop!(b, block, ctx.cond_slots[idx], TypeRef(Bool)))
    else
        _remat_val!(ctx, b, block, am, Operand(op.condition), _RematLoads())
    end
    sources = (op.then_region, op.else_region)
    n_out = maximum(sources) do source
        t = terminator(source)
        t isa YieldOp ? length(t.values) : 0
    end
    adjs = _output_adjoints(r, idx, n_out, projections)
    outer = _outer_active_values(ctx.analysis, sources...)

    # Materialize zero cotangents before IfOp so both branches have identical YieldOp types.
    # A zero materialized here is only a PLACEHOLDER for the yield types — it
    # records "no contribution yet", not a real +0.0 contribution. Accumulating into it
    # would compute `(+0.0) + (-0.0) == +0.0` (RNE) and lose the sign of a -0.0
    # contribution. The branch maps therefore start WITHOUT the placeholder (the first
    # accumulation inside a branch replaces it, exactly as outside any branch), and a
    # branch that never touches the value yields the placeholder zero.
    types = TypeList()
    placeholders = Dict{IRKey,Operand}()
    for v in outer
        is_new = _raw(get_adj(am, Operand(v))) === nothing
        d, C = _materialize_zero_adj!(b, block, am, ctx, Operand(v))
        push!(types, C.type)
        is_new && (placeholders[_ir_key(v)] = d)
    end

    then_block, else_block = _new_block(block), _new_block(block)
    for (source, branch) in ((op.then_region, then_block), (op.else_region, else_block))
        inner = _nested(r, _copy_map(am), branch, r.adjoints)
        for v in outer
            haskey(placeholders, _ir_key(v)) && delete!(inner.am.adj, Operand(v))
        end
        term = terminator(source)
        # A branch that ends by an error has no reverse
        if !(term isa ReturnNode && !isdefined(term, :val))
            _seed_terminator!(inner, term, adjs)
            _differentiate_block_rev!(inner, source)
        end
        branch.terminator = YieldOp(Any[_raw(_if_yield_adj(inner.am, v, placeholders))
                                        for v in outer])
    end
    res = emit!(b, block, IfOp(_raw(cond), then_block, else_block),
        isempty(outer) ? TypeRef(Nothing) : TypeRef(_tuple_type(types)))
    for (k, v) in enumerate(outer)
        am.adj[v] = Operand(emit_getfield!(b, block, Operand(res), k, types[k]))
    end
    return nothing
end
# The cotangent a reverse branch yields for an outer active value: the branch's accumulated
# adjoint, or the placeholder zero materialized before the IfOp when the branch never
# touched the value (the placeholder stands for "no contribution yet").
function _if_yield_adj(am::AdjointMap, v::IRRef, placeholders::Dict{IRKey,Operand})::Operand
    d = get_adj(am, Operand(v))
    return _raw(d) === nothing ? get(placeholders, _ir_key(v), d) : d
end

# Cotangents of what the end of a block passes on; `results` are those of the branch that contains it
function _seed_terminator!(r::_RevRegion, @nospecialize(term), results::Vector{Operand})
    if term isa YieldOp
        _seed_values!(r, _operands(term.values), results)
    elseif term isa ReturnNode
        isdefined(term, :val) &&
            _seed_return!(r.ctx, r.b, r.block, r.am, Operand(term.val))
    elseif r.adjoints !== nothing
        adjoints = r.adjoints::_LoopAdjoints
        term isa ContinueOp && _seed_values!(r, _operands(term.values), adjoints.backedge)
        term isa BreakOp && _seed_values!(r, _operands(term.values), adjoints.exits)
    end
    return nothing
end

#=
 Reverse of a loop: a counted loop that carries cotangents
=#

# Those of the active variables of the original loop, then those of the active values defined outside of it
struct _CarriedAdjoints
    loop::IRStructurizer.LoopCarries
    active::Vector{Int}
    outer::Vector{IRRef}
    types::TypeList
    inits::Vector{Operand}
end
_variable(c::_CarriedAdjoints, k::Int)::BlockArgument = body_arg(c.loop[c.active[k]])
_variable_type(c::_CarriedAdjoints, k::Int)::TypeRef = TypeRef(widen_type(_variable(
    c, k).type))

# `seeds`: the cotangents of the variables after the last iteration
function _carried_adjoints!(r::_RevRegion, idx::Int, seeds::Vector{Operand},
        bodies::Block...)::_CarriedAdjoints
    (; ctx, b, am, block) = r
    loop = ctx.index.loops[idx]
    active = Int[k
                 for k in 1:length(loop)
                 if _has_cotangent(r, Operand(body_arg(loop[k])))]
    c = _CarriedAdjoints(loop, active, _outer_active_values(ctx.analysis, bodies...),
        TypeList(), Operand[])
    for (k, i) in enumerate(active)
        T = _variable_type(c, k)
        C = TypeRef(cotangent_type(T.type))
        push!(c.types, C.type)
        push!(c.inits,
            _raw(seeds[i]) === nothing ?
            Operand(_materialize_zero_val!(b, block, T, C)) : seeds[i])
    end
    for v in c.outer
        d, C = _materialize_zero_adj!(b, block, am, ctx, Operand(v))
        push!(c.types, C.type)
        push!(c.inits, d)
    end
    return c
end

function _loop_variables!(b::SCIBuilder, types::TypeList)
    BlockArgument[next_barg!(b, T) for T in types]
end

# At the start of an iteration of the reverse loop, whose variables are `args`. The outer values come first: the original
# iteration may pass one on.
function _seed_outer!(
        r::_RevRegion, c::_CarriedAdjoints, args::AbstractVector{BlockArgument})
    for (k, v) in enumerate(c.outer)
        r.am.adj[v] = Operand(args[length(c.active) + k])
    end
    return nothing
end
# `values`: what the original iteration passes on to the variables
function _seed_variables!(r::_RevRegion, c::_CarriedAdjoints, values::Vector{Operand},
        args::AbstractVector{BlockArgument})
    for (k, i) in enumerate(c.active)
        accum_adj!(r, values[i], Operand(args[k]), _variable_type(c, k))
    end
    return nothing
end
# At the end of the iteration
function _next_adjoints!(r::_RevRegion, c::_CarriedAdjoints)::Vector{Operand}
    vals = Operand[]
    for k in eachindex(c.active)
        d = get_adj(r.am, Operand(_variable(c, k)))
        push!(vals,
            _raw(d) === nothing ?
            Operand(_materialize_zero_val!(
                r.b, r.block, _variable_type(c, k), c.types[k])) : d)
    end
    for v in c.outer
        push!(vals, get_adj(r.am, Operand(v)))
    end
    return vals
end
# After the reverse loop, whose results have `skipped` others before the cotangents
function _accumulate_results!(
        r::_RevRegion, c::_CarriedAdjoints, res::SSAValue, skipped::Int = 0)
    n = length(c.active)
    field!(k) = Operand(emit_getfield!(r.b, r.block, Operand(res), skipped + k, c.types[k]))
    # The initial value of a carry may also be an outer value: accumulate after the update
    for (k, v) in enumerate(c.outer)
        r.am.adj[v] = field!(n + k)
    end
    for (k, i) in enumerate(c.active)
        init = Operand(init_value(c.loop[i]))
        _orig_activity(r, init) == ACT_CONST ||
            accum_adj!(r, init, field!(k), _orig_type(r, init))
    end
    return nothing
end

# Ends `body`, the reverse of an iteration, and runs it `n_iter` times
function _emit_reverse_loop!(r::_RevRegion, c::_CarriedAdjoints, body::_RevRegion,
        n_iter::SSAValue, k::BlockArgument)
    _index_pops!(r.b, r.block, body.block, n_iter, k)
    body.block.terminator = ContinueOp(_raws(_next_adjoints!(body, c)))
    res = emit!(r.b, r.block, ForOp(0, n_iter, 1, k, body.block, _raws(c.inits)),
        isempty(c.types) ? TypeRef(Nothing) : TypeRef(_tuple_type(c.types)))
    _accumulate_results!(r, c, res)
    return nothing
end

# See `_is_known!`
function _known_bound!(r::_RevRegion, v::Operand)::Union{Int,SSAValue,Argument}
    return _raw(_remat_val!(r.ctx, r.b, r.block, r.am, v, _RematLoads()))
end

function _reverse_control_flow!(r::_RevRegion, idx::Int, op::ForOp, ::TypeRef,
        projections::Dict{Int,Vector{Tuple{Int,Int}}})
    (; ctx, b, block) = r
    lo_slot, n_slot, st_slot = ctx.for_slots[idx]
    st = st_slot == 0 ? _known_bound!(r, Operand(op.step)) : _pop_int!(r, st_slot)
    n_iter = n_slot == 0 ?
             emit!(b, block,
        Expr(:call, GlobalRef(IRDiff, :_for_n_iter), _known_bound!(r, Operand(op.lower)),
            _known_bound!(r, Operand(op.upper)), st),
        TypeRef(Int)) : _pop_int!(r, n_slot)
    lo = lo_slot == 0 ? _known_bound!(r, Operand(op.lower)) : _pop_int!(r, lo_slot)

    seeds = _output_adjoints(r, idx, length(ctx.index.loops[idx]), projections)
    c = _carried_adjoints!(r, idx, seeds, op.body)
    if _can_replay(ctx, op)
        _reverse_replayed_loop!(r, idx, op, c, Operand(lo), n_iter, Operand(st))
        return nothing
    end
    args = _loop_variables!(b, c.types)
    k = next_barg!(b, TypeRef(Int))
    body = _nested(r, _copy_map(r.am, IRMap{Operand}()), _new_block(block, args))
    # The index of the original loop is computed, not recorded
    body.am.val_map[op.iv_arg] = Operand(emit!(b, body.block,
        Expr(:call, GlobalRef(IRDiff, :_rev_iv), lo, n_iter, st, k), TypeRef(Int)))
    _pop_block_args!(body, op.body.args)
    _seed_outer!(body, c, args)
    _seed_variables!(body, c, _operands((terminator(op.body)::ContinueOp).values), args)
    _differentiate_block_rev!(body, op.body)
    _emit_reverse_loop!(r, c, body, n_iter, k)
    return nothing
end

function _reverse_control_flow!(r::_RevRegion, idx::Int, op::WhileOp, ::TypeRef,
        projections::Dict{Int,Vector{Tuple{Int,Int}}})
    (; ctx, b, block) = r
    n_iter = _pop_int!(r, ctx.while_slots[idx])
    cond = terminator(op.before)::ConditionOp
    next = terminator(op.after)::Union{YieldOp,ContinueOp}
    loop = ctx.index.loops[idx]

    # The last evaluation of the condition, which ended the loop
    adjs = _output_adjoints(r, idx, length(cond.args), projections)
    last_test = _nested(r, _copy_map(r.am), block)
    _pop_block_args!(last_test, op.before.args)
    _seed_values!(last_test, _operands(cond.args), adjs)
    _differentiate_block_rev!(last_test, op.before)
    r.am.adj = last_test.am.adj

    seeds = Operand[get_adj(r.am, Operand(body_arg(loop[k]))) for k in 1:length(loop)]
    c = _carried_adjoints!(r, idx, seeds, op.before, op.after)
    args = _loop_variables!(b, c.types)
    k = next_barg!(b, TypeRef(Int))
    body = _nested(r, _copy_map(r.am, IRMap{Operand}()), _new_block(block, args))
    _seed_outer!(body, c, args)
    _pop_block_args!(body, op.after.args)
    _seed_variables!(body, c, _operands(next.values), args)
    _differentiate_block_rev!(body, op.after)
    # Each variable of `after` receives an argument of the condition
    _pop_block_args!(body, op.before.args)
    for (arg, v) in zip(op.after.args, _operands(cond.args))
        d = get_adj(body.am, Operand(arg))
        _raw(d) === nothing || _orig_activity(r, v) == ACT_CONST ||
            accum_adj!(body, v, d, TypeRef(widen_type(arg.type)))
    end
    _differentiate_block_rev!(body, op.before)
    _emit_reverse_loop!(r, c, body, n_iter, k)
    return nothing
end

function _reverse_control_flow!(r::_RevRegion, idx::Int, op::LoopOp, typ::TypeRef,
        projections::Dict{Int,Vector{Tuple{Int,Int}}})
    (; ctx, b, block) = r
    counter_slot, tag_slot = ctx.loop_slots[idx]
    n_iter = _pop_int!(r, counter_slot)
    n = length(ctx.index.loops[idx])
    exits = _output_adjoints(r, idx, length(_output_types(typ)), projections)
    c = _carried_adjoints!(r, idx, _absent(n), op.body)
    args = _loop_variables!(b, c.types)
    k = next_barg!(b, TypeRef(Int))
    backedge = _absent(n)
    for (j, i) in enumerate(c.active)
        backedge[i] = Operand(args[j])
    end
    body = _nested(r, _copy_map(r.am, IRMap{Operand}()), _new_block(block, args),
        _LoopAdjoints(backedge, exits))
    emit_pop!(b, body.block, tag_slot, TypeRef(UInt8))
    _pop_block_args!(body, op.body.args)
    _seed_outer!(body, c, args)
    _seed_terminator!(body, terminator(op.body), _absent(0))
    _differentiate_block_rev!(body, op.body)
    _emit_reverse_loop!(r, c, body, n_iter, k)
    return nothing
end
