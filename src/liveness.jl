# Liveness of emitted AD code. A use of a region result normally names one
# field, whereas a use of the tuple itself needs every field. Keep all control
# flow and every operation whose effects or ability to throw are unknown.
struct _ADLive
    defs::IRStructurizer.DefIndex
    loops::Dict{Int,IRStructurizer.LoopCarries}
    owners::Dict{Int,Tuple{Int,Int}}
    projections::Dict{Int,Tuple{Int,Int}}
    live::Set{_FlowKey}
    pending::Vector{_FlowKey}
end

function _demand!(d::_ADLive, key::_FlowKey)
    if !(key in d.live)
        push!(d.live, key)
        push!(d.pending, key)
    end
    return nothing
end
function _demand!(d::_ADLive, v::Operand)
    _raw(v) isa PiNode && return _demand!(d, _pi_val(v))
    key = _ir_key(v)
    key === nothing || _demand!(d, _FlowKey(key, 0))
    return nothing
end

# Only literal, in-bounds tuple projections are removable. Neither an
# arbitrary getfield nor an effect-free call is necessarily non-throwing.
function _discardable_ad!(d::_ADLive, inst::Instruction, @nospecialize(stmt::Statement))
    stmt isa PiNode && return true
    if stmt isa Operand
        return _raw(stmt) isa Union{IRRef,Undef,Nothing,QuoteNode,Number}
    end
    stmt isa Expr && (stmt.head === :call || stmt.head === :invoke) &&
        !isempty(stmt.args) || return false
    # Inferred flags must prove termination as well as absence of effects
    # and exceptions. Synthesized statements normally have no such proof.
    removable = CC.IR_FLAG_EFFECT_FREE | CC.IR_FLAG_NOTHROW | CC.IR_FLAG_TERMINATES
    proven = (inst[:flag]::UInt32 & removable) == removable
    stmt.head === :invoke && return proven
    f = Operand(stmt.args[1])
    if _raw(f) === Core.tuple
        return !any(v -> _raw(v) isa GlobalRef, _operands(stmt.args))
    end
    _raw(f) === Core.getfield && length(stmt.args) == 3 || return proven
    obj, field = Operand(stmt.args[2]), Operand(stmt.args[3])
    _raw(obj) isa SSAValue && _raw(field) isa Int || return false
    producer = IRStructurizer.def(d.defs, SSAValue(_id(obj)))
    producer === nothing && return false
    T = _result_type(producer)
    k = _int(field)
    T.type isa DataType && T.type <: Tuple && isconcretetype(T.type) &&
        1 <= k <= fieldcount(T.type) || return false
    if _statement(producer) isa ControlFlowOp
        d.projections[inst.ssa_idx] = (_id(obj), k)
    end
    return true
end

function _seed_ad_live!(d::_ADLive, inst::Instruction)
    id, op = inst.ssa_idx, _statement(inst)
    if op isa IfOp
        _demand!(d, Operand(op.condition))
    elseif op isa Union{ForOp,WhileOp,LoopOp}
        cs = carries(op)
        d.loops[id] = cs
        if op isa ForOp
            _demand!(d, Operand(op.lower))
            _demand!(d, Operand(op.upper))
            _demand!(d, Operand(op.step))
        elseif op isa WhileOp
            cond = terminator(op.before)::ConditionOp
            _demand!(d, Operand(cond.condition))
            # Do not let pruning hide a reordered condition from lower_to_ir.
            (length(op.before.args) == length(cond.args) == length(op.after.args) &&
             all(i -> cond.args[i] === op.before.args[i], eachindex(cond.args))) ||
                return false
        end
        if !(op isa LoopOp)
            n = length(_output_types(_result_type(inst)))
            (n == 0 || n == length(cs)) || return false
        end
        for (k, c) in enumerate(cs)
            d.owners[body_arg(c).id] = (id, k)
            op isa WhileOp && (d.owners[after_arg(c).id] = (id, k))
        end
    elseif !_discardable_ad!(d, inst, op)
        # Includes all tape operations, mutations, checks and foreign calls.
        _demand!(d, _FlowKey(_ssa_key(id), 0))
    end
    return true
end

function _demand_carry!(d::_ADLive, id::Int, k::Int)
    cs = d.loops[id]
    c = cs[k]
    _demand!(d, Operand(init_value(c)))
    _demand!(d, Operand(body_arg(c)))
    for t in cs.terminators
        if t isa ContinueOp || (cs.op isa WhileOp && t isa YieldOp)
            _demand!(d, Operand(term_value(c, t)))
        end
    end
    return nothing
end

function _trace_ad!(d::_ADLive, node::_FlowKey)
    key, k = node.value, node.field
    if _is_barg_key(key)
        owner = get(d.owners, key.id, nothing)
        owner === nothing || _demand_carry!(d, owner...)
        return nothing
    end
    _is_ssa_key(key) || return nothing
    inst = IRStructurizer.def(d.defs, SSAValue(key.id))::Instruction
    stmt = _statement(inst)
    projection = get(d.projections, key.id, nothing)
    if projection !== nothing
        _demand!(d, _FlowKey(_ssa_key(projection[1]), projection[2]))
    elseif stmt isa ControlFlowOp
        if k == 0
            for i in eachindex(_output_types(_result_type(inst)))
                _demand!(d, _FlowKey(key, i))
            end
        elseif stmt isa IfOp
            for b in _child_blocks(stmt)
                t = terminator(b)
                t isa YieldOp && _demand!(d, Operand(t.values[k]))
            end
        elseif stmt isa LoopOp
            for t in d.loops[key.id].terminators
                t isa BreakOp && _demand!(d, Operand(t.values[k]))
            end
        else
            _demand_carry!(d, key.id, k)
        end
    elseif stmt isa Expr
        for a in _operands(stmt.args)
            _demand!(d, a)
        end
    elseif stmt isa PiNode
        _demand!(d, Operand(stmt.val))
    else
        _demand!(d, stmt)
    end
    return nothing
end

function _compact_ad_region!(d::_ADLive, inst::Instruction, renumber::Dict{Int,Vector{Int}})
    id, op = inst.ssa_idx, _statement(inst)
    types = _output_types(_result_type(inst))
    keep = Int[k for k in eachindex(types) if _FlowKey(_ssa_key(id), k) in d.live]
    if op isa IfOp
        for b in _child_blocks(op)
            t = terminator(b)
            t isa YieldOp && length(keep) != length(types) &&
                (b.terminator = YieldOp(t.values[keep]))
        end
    elseif op isa Union{ForOp,LoopOp,WhileOp}
        cs = d.loops[id]
        kept = Bool[_FlowKey(_barg_key(body_arg(c).id), 0) in d.live for c in cs]
        if op isa LoopOp
            # Break values are outputs, not backedges. Never apply the carry
            # mask to them, even when both lists happen to have equal length.
            for t in cs.terminators
                if t isa BreakOp && length(keep) != length(types)
                    deleteat!(t.values, setdiff(eachindex(t.values), keep))
                end
            end
            cs = IRStructurizer.LoopCarries(
                op, filter(t -> t isa ContinueOp, cs.terminators))
        elseif !isempty(types)
            keep = findall(kept)
        end
        all(kept) || filter!(c -> kept[c.index], cs)
    end
    if length(keep) != length(types)
        positions = zeros(Int, length(types))
        for (new, old) in enumerate(keep)
            positions[old] = new
        end
        renumber[id] = positions
        inst.block.body[id] = (; type = _tuple_type(types[keep]))
    end
    return nothing
end

function _prune_ad!(sci::StructuredIRCode)
    d = _ADLive(IRStructurizer.defs(sci), Dict{Int,IRStructurizer.LoopCarries}(),
        Dict{Int,Tuple{Int,Int}}(), Dict{Int,Tuple{Int,Int}}(), Set{_FlowKey}(), _FlowKey[])
    for block in IRStructurizer.eachblock(sci.entry)
        t = terminator(block)
        t isa ReturnNode && isdefined(t, :val) && _demand!(d, Operand(t.val))
        for inst in instructions(block)
            _seed_ad_live!(d, inst) || return sci
        end
    end
    while !isempty(d.pending)
        _trace_ad!(d, pop!(d.pending))
    end
    renumber = Dict{Int,Vector{Int}}()
    IRStructurizer.walk(sci) do inst, _
        _statement(inst) isa ControlFlowOp && _compact_ad_region!(d, inst, renumber)
    end
    for block in IRStructurizer.eachblock(sci.entry)
        m = block.body
        # Rebuild a changed map once. Repeated delete! shifts every later
        # position on each deletion, which is quadratic on wide tuples.
        compact = nothing
        for j in eachindex(m.stmts)
            id = m.ssa_idxes[j]
            if !(_statement(m.stmts[j]) isa ControlFlowOp) &&
               !(_FlowKey(_ssa_key(id), 0) in d.live)
                if compact === nothing
                    compact = IRStructurizer.SSAMap()
                    for i in 1:(j - 1)
                        _copy_statement!(compact, m, i)
                    end
                end
                continue
            end
            if haskey(d.projections, id)
                src, k = d.projections[id]
                if haskey(renumber, src)
                    new = renumber[src][k]
                    new == k || _replace_statement!(
                        block, id, Expr(:call, Core.getfield, SSAValue(src), new))
                end
            end
            compact === nothing || _copy_statement!(compact, m, j)
        end
        compact === nothing || (block.body = compact)
    end
    return sci
end
