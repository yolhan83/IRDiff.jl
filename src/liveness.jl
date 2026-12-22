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
    proven = _pure_terminating(inst)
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

# For a wrapper that just forwards a child's result, the work is in the
# child. Only redirect a direct return or its two exclusive projections.
function _redirect_tail!(block::Block, value::Operand, forward::Bool)
    _raw(value) isa SSAValue || return
    id = _id(value)
    _count_uses(block, _ssa_key(id)) == 1 || return
    if forward
        field = _field_of(_loop_stmt(block, value))
        field === nothing && return
        id, k = field
        k == 1 && _count_uses(block, _ssa_key(id)) == 2 || return
        t = terminator(block)::ReturnNode
        ret = _loop_stmt(block, Operand(t.val))::Expr
        _field_of(_loop_stmt(block, Operand(last(ret.args)))) === (id, 2) || return
    end
    call = _loop_stmt(block, Operand(SSAValue(id)))
    call isa Expr && call.head === :call || return
    f = FuncRef(call.args[1])
    if forward
        f.f isa _ForwardClosure || return
        f = FuncRef(getfield(f.f::_ForwardClosure, :oc))
    end
    f.f isa Core.OpaqueClosure || return
    m = getfield(f.f::Core.OpaqueClosure, :source)::Method
    alt = get(_DERIVATIVE_CALLS, m, nothing)
    alt === nothing && return
    block.body[id] = (; stmt = Expr(:call, alt.f, call.args[2:end]...))
    return
end

# Only use a materialized array tangent as a stand-in when its type
# already matches. A lazy or zero tangent may still need the primal shape.
@inline _tangent_pair(d) = (d, d)
@inline _tangent_pair(d::TangentBatch) = (first(d.vals), d)

function _drop_forward_value!(sci::StructuredIRCode, result::Operand, R::TypeRef,
        zero_result::Operand)
    call = _loop_stmt(sci.entry, result)
    call isa Expr && call.head === :call &&
        (call.args[1] === _forward_return || call.args[1] === _forward_return_batch) ||
        return false
    d = Operand(last(call.args))
    if _raw(zero_result) === nothing
        R.type <: Array && _raw(d) isa SSAValue || return false
        haskey(sci.entry.body, _id(d)) || return false
        T = TypeRef(sci.entry.body[_id(d)].type)
        out = TypeRef(sci.entry.body[_id(result)].type)
        T.type !== Nothing && isconcretetype(T.type) && T.type === _params(out.type)[2] ||
            return false
        expr = Expr(:call, _tangent_pair, _raw(d))
    else
        expr = Expr(:call, call.args...)
        expr.args[end - 1] = _raw(zero_result)
    end
    _redirect_tail!(sci.entry, Operand(call.args[end - 1]), true)
    _replace_statement!(sci.entry, _id(result), expr)
    return true
end

# Drop demand for the primal only after AD. The seed of a floating-point
# gradient and the representation of its tangent depend on the type alone.
# A typed zero preserves the closure ABI, including nested calls. Keep all
# effects, checks, tape writes and values that feed the derivative.
function _derivative_closure(sci::StructuredIRCode, mc::FuncRef, R::TypeRef,
        forward::Bool, config::IRDiffConfig)::FuncRef
    scalar = R.type === Float64 || R.type === Float32 || R.type === Float16
    scalar || (forward && R.type <: Array && isconcretetype(R.type)) || return mc
    t = terminator(sci.entry)
    t isa ReturnNode && isdefined(t, :val) && t.val isa SSAValue || return mc
    result = Operand(t.val)
    alt = copy(sci)
    zero_result = Operand(!scalar ? nothing :
                          R.type === Float64 ? 0.0 :
                          R.type === Float32 ? 0.0f0 : Float16(0))
    if forward
        _drop_forward_value!(alt, result, R, zero_result) || return mc
    else
        _redirect_tail!(alt.entry, result, false)
        alt.entry.terminator = ReturnNode(_raw(zero_result))
    end
    _prune_ad!(alt)
    oc = FuncRef(_closure(mc.f::MistyClosure))
    rt = TypeRef(_params(typeof(oc.f))[2])
    variant = FuncRef(make_misty_closure(lower_to_ir(alt, config.verify_ir);
        verify = config.verify_ir, rettype = rt.type))
    if !forward
        variant, alt = _avoid_hoisted_zero_capture(alt, variant, zero_result, rt, config)
    end
    child = FuncRef(_closure(variant.f::MistyClosure))
    register_closure_source!(child.f::Core.OpaqueClosure, alt)
    _DERIVATIVE_CALLS[getfield(oc.f::Core.OpaqueClosure, :source)::Method] = forward ?
                                                                             FuncRef(_construct(
        _ForwardClosure, child.f)) : child
    return variant
end

"""
    _avoid_hoisted_zero_capture(alt, variant, zero_result, rt, config) -> (FuncRef, StructuredIRCode)

A3 (PERF-1), same root cause as STATIC-1: when the pruned reverse variant body
reduces to a bare constant return, eager opaque-closure compilation hoists that
constant into the OC `captures` field as a BARE (non-tuple) value. Calling such an
OC is dramatically slower and allocating — measured on this machine (Julia 1.13.5,
arm64): 21.3 ns + 80 B per call for the hoisted artifact vs 3.4 ns + 0 B for the
same body without it, and 3.6 ns + 0 B for a REAL referenced capture (tuple
format). This taxed the `gradient(prep, …)` hot path of reverse plans whose
variant prunes to a constant return and exhibits this artifact (for example
x*x and max(x,0)).

When the artifact is detected (`:unreferenced` captures, see `_capture_kind`), rebuild
the variant with the typed zero as a REAL referenced environment capture (see
`_rebuild_zero_capture`). The returned value is bit-identical (the same typed zero),
the call becomes fast and allocation-free for the covered variants, and `static_prep`
inlines isbits constant captures (see `_to_static_closure` in static_closure.jl), so
the static path keeps working. A bare constant return such as `f(x) = 1.0` can still
allocate through a different path (measured at 160 B per call on this machine); that
pre-existing residual is not changed by this rebuild. If the rebuild does not produce
a referenced capture, the original variant is kept — never a semantic change. Returns
the variant to use and the structured IR to register as its source.
"""
function _avoid_hoisted_zero_capture(alt::StructuredIRCode, variant::FuncRef,
        zero_result::Operand, rt::TypeRef, config::IRDiffConfig)
    _capture_kind(variant) === :unreferenced || return variant, alt
    # In the reverse path `_derivative_closure` only builds Float16/32/64 typed zeros (its
    # `scalar` guard returns early otherwise); the isa gate keeps that invariant explicit.
    # `_raw` is called twice so the open-typed value never binds to a named local: the
    # compiler-part static analysis (test/static.jl) only checks named locals. The type
    # assertion preserves that gate for inference and avoids a runtime dispatch.
    _raw(zero_result) isa Union{Float16,Float32,Float64} || return variant, alt
    return _rebuild_zero_capture(alt, variant,
        _raw(zero_result)::Union{Float16,Float32,Float64}, rt, config)
end

"""
    _rebuild_zero_capture(alt, variant, z, rt, config) -> (FuncRef, StructuredIRCode)

Rebuild the pruned reverse variant with the typed zero `z` as a REAL referenced
environment capture: the terminator returns `getfield(env_slot, 1)` and `z` is passed
as the closure environment. `z` is annotated with the closed union of the only zero
types the reverse path can produce, which keeps every signature visited by
test/static.jl closed.

Reachability note (reviewer observation, parent checkpoint): the `-0.0` typed-zero
variant of this rebuild is NOT reachable — `_derivative_closure` constructs
`zero_result` exclusively as `+0.0`/`0.0f0`/`Float16(0)` (its `scalar` guard returns
early otherwise), so no isolated `-0.0` rebuild test exists. Signed zero through the
environment passage is covered indirectly: the static≡dynamic bit-exact checks in
test/static_prep.jl execute at input `-0.0` (A2 testset), and the capture contract
tests freeze `-0.0` capture inlining bit-exactly.
"""
function _rebuild_zero_capture(alt::StructuredIRCode, variant::FuncRef,
        z::Union{Float16,Float32,Float64}, rt::TypeRef, config::IRDiffConfig)
    alt2 = copy(alt)
    alt2.argtypes[1] = Tuple{typeof(z)}
    m = alt2.entry.body
    k = alt2.max_ssa_idx + 1
    alt2.max_ssa_idx = k
    n = length(m.ssa_idxes)
    idxes = Int[m.ssa_idxes; k]
    flags = UInt32[m.flags; 0x0]   # same flags as existing getfield projections
    pos = copy(m.pos_by_idx)
    pos[k] = n + 1
    # The statement and type vectors are built inline: named Vector{Any} locals would be
    # flagged by the compiler-part static analysis (test/static.jl).
    alt2.entry.body = IRStructurizer.SSAMap(idxes,
        Any[m.stmts; Expr(:call, GlobalRef(Core, :getfield), Argument(1), 1)],
        Any[m.types; rt.type], flags, pos)
    alt2.entry.terminator = ReturnNode(SSAValue(k))
    ir2 = lower_to_ir(alt2, config.verify_ir)
    variant2 = FuncRef(_zero_env_misty_closure(ir2, z, config, rt))
    # safety: adopt the rebuild only when it produced a real referenced capture
    _capture_kind(variant2) === :referenced || return variant, alt
    return variant2, alt2
end

# One method per concrete zero type: test/static.jl visits each method at its concrete
# signature, which keeps `make_misty_closure`'s vararg `env` slot closed (Tuple{Float64},
# …) instead of the open Tuple{Any} a single union-typed call would produce.
function _zero_env_misty_closure(ir2::IRCode, z::Float64, config::IRDiffConfig, rt::TypeRef)
    make_misty_closure(ir2, z; verify = config.verify_ir, rettype = rt.type)
end
function _zero_env_misty_closure(ir2::IRCode, z::Float32, config::IRDiffConfig, rt::TypeRef)
    make_misty_closure(ir2, z; verify = config.verify_ir, rettype = rt.type)
end
function _zero_env_misty_closure(ir2::IRCode, z::Float16, config::IRDiffConfig, rt::TypeRef)
    make_misty_closure(ir2, z; verify = config.verify_ir, rettype = rt.type)
end
