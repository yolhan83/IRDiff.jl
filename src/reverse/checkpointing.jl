#=============================================================================
 Binomial Checkpointing (Griewank & Walther Algorithm 799): a counted loop keeps a few states, and the reverse pass runs
 it again from them
=============================================================================#

"""
    revolve_schedule(n_steps::Int, n_checkpoints::Int)::Vector{Tuple{Symbol, Int, Int}}

Compute a Griewank & Walther binomial checkpointing schedule for `n_steps` loop iterations
using `n_checkpoints` checkpoint slots (0-indexed steps `0 .. n_steps-1`, 1-indexed slots).

Returns a sequence of actions:
- `(:store, slot, step)`: save loop state at `step` into checkpoint `slot`
- `(:advance, from_step, to_step)`: run forward primal without recording from `from_step` to `to_step`
- `(:reverse, step, slot)`: run 1 forward-record + 1 reverse step at `step` (`slot == -1` if no restore)
- `(:restore, slot, step)`: restore loop state from checkpoint `slot` (at `step`)
"""
function revolve_schedule(n_steps::Int, n_checkpoints::Int)::Vector{Tuple{Symbol,Int,Int}}
    sched = Tuple{Symbol,Int,Int}[]
    n_steps <= 0 && return sched
    c = n_checkpoints <= 0 ? max(1, isqrt(n_steps)) : n_checkpoints
    _revolve_rec!(sched, 0, n_steps, 1, c)
    return sched
end

const _REV_ACT_STORE = UInt8(1)
const _REV_ACT_RESTORE = UInt8(2)
const _REV_ACT_ADVANCE = UInt8(3)
const _REV_ACT_REVERSE = UInt8(4)
const _REVOLVE_SCHED_LOCK = ReentrantLock()
const _REVOLVE_SCHED_CACHE = Dict{Tuple{Int,Int},Vector{Tuple{UInt8,Int,Int}}}()
# A schedule takes a memory proportional to the number of steps, which may change at each execution. An execution
# keeps its own reference to the schedule that it follows.
const _REVOLVE_SCHED_CACHE_SIZE = 32

function _cached_revolve_schedule(
        n_steps::Int, n_checkpoints::Int)::Vector{Tuple{
        UInt8,Int,Int}}
    key = (n_steps, n_checkpoints)
    return lock(_REVOLVE_SCHED_LOCK) do
        cached = get(_REVOLVE_SCHED_CACHE, key, nothing)
        cached !== nothing && return cached
        sym_sched = revolve_schedule(n_steps, n_checkpoints)
        u8_sched = Vector{Tuple{UInt8,Int,Int}}(undef, length(sym_sched))
        @inbounds for i in eachindex(sym_sched)
            sym, a, b = sym_sched[i]
            tag = sym === :store ? _REV_ACT_STORE :
                  sym === :restore ? _REV_ACT_RESTORE :
                  sym === :advance ? _REV_ACT_ADVANCE : _REV_ACT_REVERSE
            u8_sched[i] = (tag, a, b)
        end
        length(_REVOLVE_SCHED_CACHE) >= _REVOLVE_SCHED_CACHE_SIZE &&
            empty!(_REVOLVE_SCHED_CACHE)
        _REVOLVE_SCHED_CACHE[key] = u8_sched
        return u8_sched
    end
end

@inline function _revolve_ckpt_buf!(
        s::Stack{S}, n_iter::Int, n_ckpts::Int)::Vector{S} where {S}
    c = n_ckpts <= 0 ? max(1, isqrt(max(1, n_iter))) : n_ckpts
    needed = c + 1
    if length(s.data) < needed
        resize!(s.data, needed)
    end
    return s.data
end

function _revolve_beta(c::Int, t::Int)::Int
    c <= 0 && return 1
    t <= 0 && return 1
    # binomial(c + t, c) clamped against overflow
    res = 1
    for i in 1:c
        res = div(res * (t + i), i)
        res > 10^12 && return 10^12
    end
    return res
end

function _revolve_split(len::Int, c::Int)::Int
    c <= 1 && return 1
    t = 1
    while _revolve_beta(c, t) < len
        t += 1
    end
    # Lower chunk gets binomial(c + t - 1, c) when t > 1
    mid = t <= 1 ? 1 : _revolve_beta(c, t - 1)
    return clamp(mid, 1, len - 1)
end

function _revolve_rec!(
        sched::Vector{Tuple{Symbol,Int,Int}},
        first::Int,
        last::Int,
        slot_base::Int,
        c_avail::Int
)
    len = last - first
    if len <= 0
        return
    elseif len == 1
        push!(sched, (:reverse, first, -1))
        return
    elseif c_avail <= 1
        # Only 1 checkpoint available: store at `first`, re-advance from `first` for each step
        push!(sched, (:store, slot_base, first))
        for s in (last - 1):-1:(first + 1)
            if s > first
                push!(sched, (:advance, first, s))
            end
            push!(sched, (:reverse, s, -1))
            push!(sched, (:restore, slot_base, first))
        end
        push!(sched, (:reverse, first, slot_base))
        return
    else
        split = _revolve_split(len, c_avail)
        mid = first + split
        push!(sched, (:store, slot_base, first))
        push!(sched, (:advance, first, mid))
        _revolve_rec!(sched, mid, last, slot_base + 1, c_avail - 1)
        push!(sched, (:restore, slot_base, first))
        _revolve_rec!(sched, first, mid, slot_base, c_avail)
        return
    end
end

#=
 Reverse of a counted loop that is replayed: a loop over the actions of the schedule, which carries the state of the
 original loop and the cotangents. The checkpoints are in a buffer of the tape (O(sqrt(N)) of them).
=#

struct _Replay
    r::_RevRegion
    op::ForOp
    carried::_CarriedAdjoints
    lo::Union{Int,SSAValue}
    step::Union{Int,SSAValue}
    state::TypeRef            # tuple of the variables of the original loop
    variables::TypeList
end

function _reverse_replayed_loop!(r::_RevRegion, idx::Int, op::ForOp, c::_CarriedAdjoints,
        lo::Union{Int,SSAValue}, n_iter::SSAValue, step::Union{Int,SSAValue})
    (; ctx, b, block) = r
    n_checkpoints = (ctx.config.checkpointing::Revolve).n_checkpoints
    schedule = emit!(b, block,
        Expr(:call, GlobalRef(IRDiff, :_cached_revolve_schedule), n_iter, n_checkpoints),
        TypeRef(Vector{Tuple{UInt8,Int,Int}}))
    n_actions = emit!(
        b, block, Expr(:call, GlobalRef(Base, :length), schedule), TypeRef(Int))

    variables = _map_types(a -> widen_type(a.type), op.body.args)
    p = _Replay(r, op, c, lo, step, TypeRef(_tuple_type(variables)), variables)
    S = p.state
    inits = Operand[]
    for (v, T) in zip(_carry_inits(c.loop), variables)
        push!(inits,
            _raw(v) isa Undef ?
            Operand(emit!(
                b, block, Expr(:call, GlobalRef(IRDiff, :_arbitrary_value), T.type), T)) :
            resolve_val(r.am, v))
    end
    state = emit!(b, block, Expr(:call, Core.tuple, _raws(inits)...), S)
    buffer = emit_get_stack!(b, block, ctx.revolve_ckpt_slots[idx].index, S)
    checkpoints = emit!(b, block,
        Expr(:call, GlobalRef(IRDiff, :_revolve_ckpt_buf!), buffer, n_iter, n_checkpoints),
        TypeRef(Vector{S.type}))

    types = vcat(TypeList((S.type,)), c.types)
    args = _loop_variables!(b, types)
    k = next_barg!(b, TypeRef(Int))
    body = _new_block(block, args)
    pos = emit!(b, body, Expr(:call, Base.add_int, k, 1), TypeRef(Int))
    action = Operand(emit!(b, body, Expr(:call, GlobalRef(Base, :getindex), schedule, pos),
        TypeRef(Tuple{UInt8,Int,Int})))
    tag = emit_getfield!(b, body, action, 1, TypeRef(UInt8))
    from = emit_getfield!(b, body, action, 2, TypeRef(Int))
    to = emit_getfield!(b, body, action, 3, TypeRef(Int))

    # What each action leaves in the variables: only the reverse of a step changes the cotangents
    with_state(x::SSAValue) = Any[x, args[2:end]...]
    store = function (block::Block)
        emit!(b, block,
            Expr(:call, GlobalRef(Base, :setindex!), checkpoints, args[1], from),
            TypeRef(Vector{S.type}))
        return Any[args...]
    end
    function restore(block::Block)
        with_state(emit!(
            b, block, Expr(:call, GlobalRef(Base, :getindex), checkpoints, from), S))
    end
    advance(block::Block) = with_state(_advance_replay!(p, block, args[1], from, to))
    reverse_step(block::Block) = _reverse_replayed_step!(p, block, args, from)

    function is_not_restore(block::Block)
        _emit_choice!(
            b, block, tag, _REV_ACT_ADVANCE, types, advance, reverse_step)
    end
    function is_not_store(block::Block)
        _emit_choice!(
            b, block, tag, _REV_ACT_RESTORE, types, restore, is_not_restore)
    end
    body.terminator = ContinueOp(_emit_choice!(
        b, body, tag, _REV_ACT_STORE, types, store, is_not_store))
    res = emit!(b, block,
        ForOp(0, n_actions, 1, k, body, Any[state, _raws(c.inits)...]), TypeRef(_tuple_type(types)))
    _accumulate_results!(r, c, res, 1)
    return nothing
end

# The values that the code emitted by `yes` gives if the action is `tag`, or those of `no`
function _emit_choice!(b::SCIBuilder, block::Block, action::SSAValue, tag::UInt8,
        types::TypeList, yes::Y, no::N)::Vector{Any} where {Y,N}
    cond = emit!(b, block, Expr(:call, Base.:(===), action, tag), TypeRef(Bool))
    then_block, else_block = _new_block(block), _new_block(block)
    then_block.terminator = YieldOp(yes(then_block))
    else_block.terminator = YieldOp(no(else_block))
    res = Operand(emit!(
        b, block, IfOp(cond, then_block, else_block), TypeRef(_tuple_type(types))))
    return Any[emit_getfield!(b, block, res, k, types[k]) for k in eachindex(types)]
end

# The index of the original loop at the step `k`
function _replay_index!(p::_Replay, block::Block, k::IRRef)::SSAValue
    b = p.r.b
    offset = emit!(b, block, Expr(:call, Base.mul_int, k, p.step), TypeRef(Int))
    return emit!(b, block, Expr(:call, Base.add_int, p.lo, offset), TypeRef(Int))
end
# The original loop at the step `k`, with the values `variables`
function _replay_region(p::_Replay, block::Block, k::SSAValue, variables::Vector{Operand},
        extra_tbr::Set{Int}, record::Bool)::_FwdRegion
    am = _copy_map(p.r.am, IRMap{Operand}())
    am.val_map[p.op.iv_arg] = Operand(k)
    for (i, v) in enumerate(variables)
        am.val_map[body_arg(p.carried.loop[i])] = v
    end
    return _FwdRegion(p.r.ctx, p.r.b, am, block, extra_tbr, record, 0, RegionOuts())
end
function _state_fields!(p::_Replay, block::Block, state::Operand)::Vector{Operand}
    return Operand[Operand(emit_getfield!(p.r.b, block, state, k, T))
                   for (k, T) in enumerate(p.variables)]
end

# Runs the steps from `from` to `to` without a record
function _advance_replay!(p::_Replay, block::Block, state::BlockArgument, from::SSAValue,
        to::SSAValue)::SSAValue
    b = p.r.b
    inits = _state_fields!(p, block, Operand(state))
    k = next_barg!(b, TypeRef(Int))
    args = _loop_variables!(b, p.variables)
    body = _new_block(block, args)
    _differentiate_block_fwd!(
        _replay_region(
            p, body, _replay_index!(p, body, k), _operands(args), Set{Int}(), false),
        p.op.body)
    res = emit!(b, block, ForOp(from, to, 1, k, body, _raws(inits)), p.state)
    fields = _state_fields!(p, block, Operand(res))
    return emit!(b, block, Expr(:call, Core.tuple, _raws(fields)...), p.state)
end

# Runs the step `k` with a record, then its reverse. `args` are the state and the cotangents.
function _reverse_replayed_step!(p::_Replay, block::Block, args::Vector{BlockArgument},
        k::SSAValue)::Vector{Any}
    (; r, op) = p
    (; ctx, b) = r
    ptrs = emit!(b, block, Expr(:call, GlobalRef(IRDiff, :checkpoint_ptrs), b.tape_arg),
        TypeRef(Any))
    index = _replay_index!(p, block, k)
    _, recorded = _compute_block_primal_needs(ctx, op.body, r.needed)
    fwd = _replay_region(p, block, index,
        _state_fields!(p, block, Operand(args[1])), recorded, true)
    _differentiate_block_fwd!(fwd, op.body)
    # The reverse of the step follows in the same block
    block.terminator = nothing
    # It reuses the values and the shadows that the step has just computed
    rev = _nested(r, _copy_map(fwd.am, IRMap{Operand}()), block)
    cotangents = args[2:end]
    _seed_outer!(rev, p.carried, cotangents)
    _seed_variables!(rev, p.carried,
        _operands((terminator(op.body)::ContinueOp).values), cotangents)
    _differentiate_block_rev!(rev, op.body)
    emit!(b, block, Expr(:call, restore_ptrs!, b.tape_arg, ptrs), TypeRef(Nothing))
    return Any[args[1], _raws(_next_adjoints!(rev, p.carried))...]
end
