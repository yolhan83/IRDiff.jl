# A `return` inside an `if` that other code follows. The reverse pass reverses the code that follows the `if` in all
# cases, even when the forward pass has returned before it, and reads the tape out of step; the forward mode lost the
# derivatives of such code too. Before the code is differentiated, each such `return` becomes a `yield` of a flag and of
# the returned value, and the code that follows the `if` goes into an `if` on that flag. Loops are not entered.

_val_return(@nospecialize(t)) = t isa ReturnNode && isdefined(t, :val)

# Whether an `if` of `block` returns from one of its regions
function _nested_return(block::Block)::Bool
    for st in block.body.stmts
        st isa IfOp || continue
        (_region_returns(st.then_region) || _region_returns(st.else_region)) && return true
    end
    return false
end
_region_returns(b::Block)::Bool = _val_return(b.terminator) || _nested_return(b)

# The code is left as it is when its only returns end it: the last `if` of the body, and in each of its regions the last
# `if` again when nothing but an empty `yield` follows it, may return
function _needs_return_lift(sci::StructuredIRCode)::Bool
    return _tail_needs_lift(sci.entry)
end
function _tail_needs_lift(block::Block)::Bool
    ids = block.body.ssa_idxes
    t = block.terminator
    tail = t === nothing || t isa YieldOp && isempty(t.values)
    for k in eachindex(ids)
        st = block.body.stmts[k]
        st isa IfOp || continue
        if k == length(ids) && tail
            (_tail_needs_lift(st.then_region) || _tail_needs_lift(st.else_region)) &&
                return true
        else
            (_region_returns(st.then_region) || _region_returns(st.else_region)) &&
                return true
        end
    end
    return false
end

function _if_slots(@nospecialize(T))::Vector{Any}
    T isa DataType && T <: Tuple || return Any[]
    return Any[fieldtype(T, i) for i in 1:fieldcount(T)]
end

# The terminator of `r`, which yields without returning, also yields `false` and no returned value. A region that never
# ends there (it returns or throws before) may yield fewer values than `slots`: the others are undefined too.
function _prefix_yield!(
        r::Block, slots::Vector{Any}, @nospecialize(RT), pre::Base.IdSet{YieldOp})
    t = r.terminator
    t isa YieldOp || return nothing
    vals = Any[
        t.values..., (Undef(slots[i]) for i in (length(t.values) + 1):length(slots))...]
    r.terminator = YieldOp(Any[false, Undef(RT), vals...])
    push!(pre, r.terminator)
    return nothing
end

_is_getfield_callee(@nospecialize(f))::Bool = f === Core.getfield ||
                                              f isa GlobalRef && f.mod === Core &&
                                              f.name === :getfield

# `getfield(%idx, i)` becomes `getfield(%idx, i + n)` everywhere
function _shift_getfields!(block::Block, idx::Int, n::Int)
    m = block.body
    for j in eachindex(m.stmts)
        st = m.stmts[j]
        if st isa ControlFlowOp
            _walk_child_blocks(b -> _shift_getfields!(b, idx, n), st)
        elseif st isa Expr && st.head === :call && length(st.args) == 3 &&
               _is_getfield_callee(st.args[1]) &&
               st.args[2] == SSAValue(idx) && st.args[3] isa Int
            m.stmts[j] = Expr(:call, st.args[1], st.args[2], (st.args[3]::Int) + n)
        end
    end
    return nothing
end

# Removes the instructions after `%idx` from `block`, and returns them
function _take_after!(block::Block, idx::Int)
    m = block.body
    p = m.pos_by_idx[idx]
    # Keep result projections in the producer's region. Reverse mode collects
    # their adjoints there, before seeding the two branches.
    while p < length(m.stmts)
        field = _field_of(_statement(m.stmts[p + 1]))
        (field === nothing || first(field) != idx) && break
        p += 1
    end
    tail = Tuple{Int,Any,Any,UInt32}[(m.ssa_idxes[j], m.stmts[j], m.types[j], m.flags[j])
                                     for j in (p + 1):length(m.ssa_idxes)]
    for t in tail
        delete!(m.pos_by_idx, t[1])
    end
    resize!(m.ssa_idxes, p)
    resize!(m.stmts, p)
    resize!(m.types, p)
    resize!(m.flags, p)
    return tail
end

# `block` yields values of the types `slots`. Returns whether its terminator now starts with the flag and the returned
# value (the yields in `pre` do).
function _lift_block!(
        block::Block, slots::Vector{Any}, @nospecialize(RT), pre::Base.IdSet{YieldOp})::Bool
    t = block.terminator
    if _val_return(t)
        block.terminator = YieldOp(Any[true, t.val, (Undef(T) for T in slots)...])
        push!(pre, block.terminator)
    end
    for idx in copy(block.body.ssa_idxes)
        st = block.body[idx].stmt
        st isa IfOp || continue
        inner = _if_slots(block.body[idx].type)
        e1 = _lift_block!(st.then_region, inner, RT, pre)
        e2 = _lift_block!(st.else_region, inner, RT, pre)
        (e1 || e2) || continue
        e1 || _prefix_yield!(st.then_region, inner, RT, pre)
        e2 || _prefix_yield!(st.else_region, inner, RT, pre)
        # A continuation is still detached from the root while we lift it.
        _shift_getfields!(block, idx, 2)
        block.body[idx] = (type = Tuple{Bool,RT,inner...},)
        # The code that follows runs when the `if` has not returned
        tail = _take_after!(block, idx)
        f = push!(block, Expr(:call, Core.getfield, SSAValue(idx), 1), Bool).ssa_idx
        r = push!(block, Expr(:call, Core.getfield, SSAValue(idx), 2), RT).ssa_idx
        returned = Block(BlockArgument[], IRStructurizer.SSAMap(),
            YieldOp(Any[true, SSAValue(r), (Undef(T) for T in slots)...]), block)
        push!(pre, returned.terminator)
        rest = Block(BlockArgument[], IRStructurizer.SSAMap(), block.terminator, block)
        m = rest.body
        for (i, s, T, fl) in tail
            push!(m.ssa_idxes, i)
            push!(m.stmts, s)
            push!(m.types, T)
            push!(m.flags, fl)
            m.pos_by_idx[i] = length(m.ssa_idxes)
            s isa ControlFlowOp && _set_parents!(s, rest)
        end
        _lift_block!(rest, slots, RT, pre) || _prefix_yield!(rest, slots, RT, pre)
        G = Tuple{Bool,RT,slots...}
        g = push!(block, IfOp(SSAValue(f), returned, rest), G).ssa_idx
        block.terminator = YieldOp(Any[SSAValue(push!(block,
                                           Expr(:call, Core.getfield, SSAValue(g), i), fieldtype(
                                               G, i)).ssa_idx)
                                       for i in 1:fieldcount(G)])
        push!(pre, block.terminator)
        return true
    end
    t = block.terminator
    return t isa YieldOp && t in pre
end

function _set_parents!(op::ControlFlowOp, parent::Block)
    _walk_child_blocks(b -> (b.parent = parent; nothing), op)
    return nothing
end

function _push_if!(block::Block, @nospecialize(cond), @nospecialize(a),
        @nospecialize(b), @nospecialize(RT))
    then_r = Block(BlockArgument[], IRStructurizer.SSAMap(), YieldOp(Any[a]), block)
    else_r = Block(BlockArgument[], IRStructurizer.SSAMap(), YieldOp(Any[b]), block)
    h = push!(block, IfOp(cond, then_r, else_r), Tuple{RT}).ssa_idx
    return push!(block, Expr(:call, Core.getfield, SSAValue(h), 1), RT).ssa_idx
end

"""
    _lift_nested_returns!(sci, RT) -> sci

Rewrite the returns of `sci` from inside an `if` that other code follows (see the top of `early_returns.jl`). `RT` is
the type of the returned value.
"""
function _lift_nested_returns!(
        sci::StructuredIRCode, @nospecialize(RT), verify::Bool = true)::StructuredIRCode
    _needs_return_lift(sci) || return sci
    entry = sci.entry
    # The body yields what the function returns, and returns it at the end
    if entry.terminator === nothing
        x_idx = last(entry.body.ssa_idxes)
        x = entry.body[x_idx].stmt::IfOp
        for r in (x.then_region, x.else_region)
            _val_return(r.terminator) && (r.terminator = YieldOp(Any[r.terminator.val]))
        end
        entry.body[x_idx] = (type = Tuple{RT},)
        g = push!(entry, Expr(:call, Core.getfield, SSAValue(x_idx), 1), RT).ssa_idx
        entry.terminator = YieldOp(Any[SSAValue(g)])
    elseif _val_return(entry.terminator)
        entry.terminator = YieldOp(Any[entry.terminator.val])
    end
    # Otherwise the body ends without returning (it throws): the code that follows a lifted `if` keeps that end
    pre = Base.IdSet{YieldOp}()
    _lift_block!(entry, Any[RT], RT, pre)
    t = entry.terminator
    if t isa YieldOp
        entry.terminator = if t in pre
            ReturnNode(SSAValue(_push_if!(
                entry, t.values[1], t.values[2], t.values[3], RT)))
        else
            ReturnNode(t.values[1])
        end
    end
    verify && _verify_structured_ir(sci)
    return sci
end
