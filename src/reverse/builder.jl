#=============================================================================
 SCIBuilder & AdjointMap
=============================================================================#

mutable struct SCIBuilder
    next_ssa::Int
    next_barg::Int
    tape_layout::TapeLayout
    tape_arg::Argument
    stack_cache::Dict{Tuple{Block,Int},SSAValue}
    arg_offset::Int
    n_orig_args::Int
    has_overwrites::Bool
    ssa_types::TypeMap
end

function SCIBuilder(tape_layout::TapeLayout, arg_offset::Int,
        n_orig_args::Int; next_ssa::Int = 0, next_barg::Int = 0)
    return SCIBuilder(
        next_ssa,
        next_barg,
        tape_layout,
        Argument(2),
        Dict{Tuple{Block,Int},SSAValue}(),
        arg_offset,
        n_orig_args,
        false,
        TypeMap()
    )
end

@inline function next_ssa!(b::SCIBuilder)::Int
    b.next_ssa += 1
    return b.next_ssa
end

@inline function next_barg!(b::SCIBuilder, typ::TypeRef)::BlockArgument
    b.next_barg += 1
    return BlockArgument(b.next_barg, typ.type)
end

@inline function emit!(
        b::SCIBuilder, block::Block, @nospecialize(stmt::Statement), typ::TypeRef,
        flag::UInt32 = UInt32(0))::SSAValue
    idx = next_ssa!(b)
    push!(block, idx, _raw_statement(stmt), typ.type, flag)
    b.ssa_types[idx] = typ.type
    return SSAValue(idx)
end

@inline function _builder_val_type(b::SCIBuilder, ctx, v::Operand)
    if _raw(v) === nothing
        return TypeRef(Nothing)
    elseif _raw(v) isa SSAValue
        return TypeRef(widen_type(get(b.ssa_types, _id(v), Any)))
    elseif _raw(v) isa BlockArgument
        return TypeRef(widen_type(_barg_type(v).type))
    elseif _raw(v) isa Argument
        idx_orig = _id(v) - b.arg_offset
        if 1 <= idx_orig <= b.n_orig_args
            return TypeRef(widen_type(ctx.arg_types[idx_orig].type))
        end
        idx_sh = idx_orig - b.n_orig_args
        if 1 <= idx_sh <= b.n_orig_args
            return TypeRef(widen_type(ctx.shadow_types[idx_sh].type))
        end
        return TypeRef(Any)
    elseif _raw(v) isa QuoteNode
        return TypeRef(Core.Typeof(_quote_value(v)))
    elseif _raw(v) isa GlobalRef
        g = _raw(v)::GlobalRef
        return TypeRef(isdefined(g.mod, g.name) && isconst(g) ?
                       Core.Typeof(getglobal(g.mod, g.name)) :
                       Core.get_binding_type(g.mod, g.name))
    else
        return TypeRef(Core.Typeof(_raw(v)))
    end
end

function _builder_tuple_type(b::SCIBuilder, ctx, vs::Vector{Operand})::TypeRef
    ts = TypeList()
    for v in vs
        push!(ts, _builder_val_type(b, ctx, v))
    end
    return TypeRef(_tuple_type(ts))
end

@inline function emit_getfield!(b::SCIBuilder, block::Block, tup_val::Operand,
        field::Int, typ::TypeRef)::SSAValue
    return emit!(b, block, Expr(:call, Core.getfield, _raw(tup_val), field), typ)
end

function emit_get_stack!(
        b::SCIBuilder, block::Block, slot_id::Int, eltype::TypeRef)::SSAValue
    key = (block, slot_id)
    cached = get(b.stack_cache, key, nothing)
    cached !== nothing && return cached
    stk = emit!(
        b,
        block,
        Expr(:call, GlobalRef(IRDiff, :get_stack), b.tape_arg, Val(slot_id)),
        TypeRef(Stack{eltype.type})
    )
    b.stack_cache[key] = stk
    return stk
end

# Mark internal scalar records on both passes. A loop with early exits
# can push dynamically and read by index, so these must agree on layout.
function _mark_record!(call::Expr, t::TypeRef)
    t.type <: Base.IEEEFloat && isconcretetype(t.type) &&
        push!(call.args, Val(:interleaved))
    return call
end

function emit_push!(b::SCIBuilder, block::Block, slot_id::Int,
        eltype::TypeRef, val::Operand)::SSAValue
    stk = emit_get_stack!(b, block, slot_id, eltype)
    call = Expr(:call, GlobalRef(IRDiff, :push_tape!), stk, _raw(val))
    _mark_record!(call, eltype)
    return emit!(b, block, call, TypeRef(Nothing))
end

function emit_pop!(
        b::SCIBuilder, block::Block, slot_id::Int, eltype::TypeRef)::SSAValue
    stk = emit_get_stack!(b, block, slot_id, eltype)
    call = Expr(:call, GlobalRef(IRDiff, :pop_tape!), stk)
    _mark_record!(call, eltype)
    return emit!(b, block, call, eltype)
end

function emit_sizehint!(
        b::SCIBuilder, block::Block, slot_id::Int, eltype::TypeRef, n_iter)::SSAValue
    stk = emit_get_stack!(b, block, slot_id, eltype)
    return emit!(
        b, block, Expr(:call, GlobalRef(IRDiff, :sizehint_tape!), stk, n_iter),
        TypeRef(Nothing))
end

function _is_own_call(call::Expr, name::Symbol)::Bool
    g = call.args[1]
    return g isa GlobalRef && g.mod === IRDiff && g.name === name
end
# Slot of `get_stack(tape, Val(slot))`
_slot_of(call::Expr)::Int = _params(typeof(call.args[3]))[1]::Int

# Slots of the tape used in `block` and the regions nested in it, with the number of `get_stack` for each
function _count_slots!(counts::Dict{Int,Int}, block::Block)
    for inst in instructions(block)
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            _walk_child_blocks(b -> _count_slots!(counts, b), stmt)
        elseif stmt isa Expr && stmt.head === :call &&
               _is_own_call(stmt, :get_stack)
            slot = _slot_of(stmt)
            counts[slot] = get(counts, slot, 0) + 1
        end
    end
    return counts
end

# A reservation made by an inner counted loop can be lifted one level
# when its width is constant. Only inspect counts emitted by this builder.
function _fixed_width(block::Block, val::Operand)::Int
    _raw(val) isa Int && return _int(val)
    st = _loop_stmt(block, val)
    st isa Expr && st.head === :call || return 0
    if _is_own_call(st, :_for_n_iter) &&
       all(x -> _raw(x) isa Int, _operands(st.args[2:end]))
        lo, hi, step = st.args[2]::Int, st.args[3]::Int, st.args[4]::Int
        step > 0 && return _for_n_iter(lo, hi, step)
    end
    return 0
end

@inline _forward_base(base, width, lo, iv, step) = base + width * div(iv - lo, step)
@inline _reverse_base(base, width, n, k) = base + width * (n - 1 - k)

function _lift_tape_block!(b::SCIBuilder, block::Block, body::Block, slot::Int,
        ids::Vector{Int}, op::Symbol, n::SSAValue, extra::Vector{Operand})
    forward = op === :push_tape!
    length(ids) == (forward ? 3 : 2) || return false
    forward &&
        !_is_own_call(_statement(body.body[first(ids)].stmt)::Expr,
            :sizehint_tape!) && return false
    move = forward ? :_advance_tape! : :_retreat_tape!
    cursor = _statement(body.body[ids[end - 1]].stmt)::Expr
    _is_own_call(cursor, move) || return false
    _is_own_call(_statement(body.body[last(ids)].stmt)::Expr, :_tape_data) || return false
    width = _fixed_width(body, Operand(cursor.args[3]))
    width > 0 || return false
    et = TypeRef(b.tape_layout.slots[slot].eltype.type)
    stk = emit_get_stack!(b, block, slot, et)
    count = _fixed_width(block, Operand(n))
    total = count > 0 ? Base.Checked.checked_mul(count, width) :
            emit!(b, block, Expr(:call, Base.checked_mul, n, width), TypeRef(Int))
    reserve = _mark_record!(Expr(:call, GlobalRef(IRDiff, move), stk, total), et)
    base = emit!(b, block, reserve, TypeRef(Int))
    data = emit!(b, block, Expr(:call, GlobalRef(IRDiff, :_tape_data), stk),
        TypeRef(Vector{et.type}))
    offset = forward ? :_forward_base : :_reverse_base
    body.body[ids[end - 1]] = (;
        stmt = Expr(:call, GlobalRef(IRDiff, offset),
            base, width, _raws(extra)...))
    body.body[last(ids)] = (; stmt = data)
    forward && delete!(body.body, first(ids))
    return true
end

"""
    _index_tape!(b, block, body, op, n_iter, access)

Replace the calls of `op` (`push_tape!` or `pop_tape!`) that run exactly once per iteration of the counted loop of body
`body` by `access(data, base, extra..., args...)`, where `args` are the other arguments of the call; `block` holds the loop.
"""
function _index_tape!(
        b::SCIBuilder, block::Block, body::Block, op::Symbol,
        n_iter::SSAValue, access::Symbol, extra::Vector{Operand})
    counts = _count_slots!(Dict{Int,Int}(), body)
    stacks, uses = Dict{Int,Int}(), Dict{Int,Vector{Int}}()
    for inst in instructions(body)
        stmt = _statement(inst)
        stmt isa Expr && stmt.head === :call || continue
        if _is_own_call(stmt, :get_stack)
            slot = _slot_of(stmt)
            counts[slot] == 1 && (stacks[inst.ssa_idx] = slot; uses[inst.ssa_idx] = Int[])
        else
            for a in _operands(stmt.args)
                _raw(a) isa SSAValue && haskey(uses, _id(a)) &&
                    push!(uses[_id(a)], inst.ssa_idx)
            end
        end
    end
    for id in sort!(collect(keys(stacks)))
        if length(uses[id]) != 1
            _lift_tape_block!(b, block, body, stacks[id], uses[id], op, n_iter,
                extra) || continue
            delete!(body.body, id)
            delete!(b.stack_cache, (body, stacks[id]))
            continue
        end
        call = _statement(body.body[uses[id][1]].stmt)::Expr
        _is_own_call(call, op) || continue
        et = TypeRef(b.tape_layout.slots[stacks[id]].eltype.type)
        stk = emit_get_stack!(b, block, stacks[id], et)
        move = op === :push_tape! ? :_advance_tape! : :_retreat_tape!
        cursor = _mark_record!(Expr(:call, GlobalRef(IRDiff, move), stk, n_iter), et)
        base = emit!(b, block, cursor, TypeRef(Int))
        data = emit!(b, block, Expr(:call, GlobalRef(IRDiff, :_tape_data), stk),
            TypeRef(Vector{et.type}))
        body.body[uses[id][1]] = (;
            stmt = Expr(:call, GlobalRef(IRDiff, access),
                data, base, _raws(extra)..., call.args[3:end]...))
        delete!(body.body, id)
        delete!(b.stack_cache, (body, stacks[id]))
    end
    return nothing
end
function _index_pops!(
        b::SCIBuilder, block::Block, body::Block, n_iter::SSAValue, k::BlockArgument)
    _index_tape!(b, block, body, :pop_tape!, n_iter, :_load_entry,
        Operand[Operand(n_iter), Operand(k)])
end

mutable struct AdjointMap
    adj::IRMap{Operand}          # orig value -> current cotangent value in rev IR
    shadows::IRMap{Operand}      # orig value -> shadow value (in fwd or rev IR)
    val_map::IRMap{Operand}      # orig value -> primal value (in fwd or rev IR)
    cf_shadows::Dict{Int,Dict{Int,Operand}} # orig control-flow operation -> shadow of each of its results (fwd)
end

function AdjointMap()
    AdjointMap(IRMap{Operand}(), IRMap{Operand}(), IRMap{Operand}(),
        Dict{Int,Dict{Int,Operand}}())
end
_copy_map(am::AdjointMap, adj::IRMap{Operand} = copy(am.adj))::AdjointMap = AdjointMap(
    adj, copy(am.shadows), copy(am.val_map), copy(am.cf_shadows))

@inline function get_adj(am::AdjointMap, key::Operand)
    return Operand(get(am.adj, key, nothing))
end

@inline function get_shadow(am::AdjointMap, key::Operand)
    return Operand(get(am.shadows, key, nothing))
end

function resolve_val(am::AdjointMap, v::Operand)
    if _raw(v) isa Argument
        return Operand(get(am.val_map, v, _raw(v)))
    elseif _raw(v) isa SSAValue || _raw(v) isa BlockArgument
        # `nothing` when the value is not available here (e.g. not recorded on the tape because no rule needs
        # it). Never return `v` itself: in the generated code its number designates an unrelated value.
        return Operand(get(am.val_map, v, nothing))
    elseif _raw(v) isa PiNode
        return Operand(PiNode(_raw(resolve_val(am, _pi_val(v))), _pi_typ(v)))
    else
        return v
    end
end

function accum_adj!(
        rev_b::SCIBuilder,
        rev_block::Block,
        am::AdjointMap,
        target::Operand,
        contrib::Operand,
        typ::TypeRef
)
    _raw(contrib) === nothing && return nothing
    # Values differentiated through their shadow have no cotangent
    ct = TypeRef(cotangent_type(widen_type(typ.type)))
    ct.type === Nothing && return nothing
    if _raw(target) isa SSAValue || _raw(target) isa BlockArgument ||
       _raw(target) isa Argument
        # The result of a branch has a more precise type than the value that the branches give
        C = _raw(contrib) isa SSAValue ? TypeRef(get(rev_b.ssa_types, _id(contrib), Any)) :
            _raw(contrib) isa BlockArgument ? TypeRef(_barg_type(contrib).type) :
            TypeRef(Nothing)
        if C.type isa Union && Nothing <: C.type && !(C.type <: ct.type)
            contrib = Operand(emit!(rev_b, rev_block,
                Expr(:call, GlobalRef(IRDiff, :_union_cotangent), ct.type, _raw(contrib)), ct))
        end
        cur = get_adj(am, target)
        if _raw(cur) === nothing
            am.adj[target] = contrib
            return _raw(contrib)
        end
        wt = TypeRef(widen_type(typ.type))
        if wt.type === Float64 || wt.type === Float32 || wt.type === Float16
            res = emit!(
                rev_b, rev_block, Expr(:call, Base.add_float, _raw(cur), _raw(contrib)), wt)
        else
            res = emit!(
                rev_b,
                rev_block,
                Expr(:call, GlobalRef(IRDiff, :accumulate_tangent),
                    _raw(cur), _raw(contrib)),
                TypeRef(cotangent_type(wt.type))
            )
        end
        am.adj[target] = Operand(res)
        return res
    end
    return nothing
end

# The shadow of a tuple has `nothing` for what carries no derivative. Memory and rules want the type of the value.
function _full_shadow!(b::SCIBuilder, block::Block, x::Operand, sh::Operand, T::TypeRef)
    T = TypeRef(widen_type(T.type))
    # Mixed shadows omit scalar fields, which start at zero in storage.
    _activity(T.type) != ACT_MIXED && _duplicated_shadow_type(T) === T.type && return sh
    return Operand(emit!(b, block,
        Expr(:call, GlobalRef(IRDiff, :_shadow_like), _raw(x), _raw(sh)), T))
end
# The other way
function _partial_shadow!(b::SCIBuilder, block::Block, sh::Operand, T::TypeRef)
    T = TypeRef(widen_type(T.type))
    S = TypeRef(_duplicated_shadow_type(T))
    S.type === T.type && return sh
    return Operand(emit!(b, block,
        Expr(:call, GlobalRef(IRDiff, :_as_shadow), _raw(sh), Val(ACT_DUPLICATED)), S))
end
