# A snapshot belongs to exactly one rewritten StructuredIRCode. Both AD modes
# read the same facts. Solver queues, tangent rules and call effects are local
# to a query, so reusing the snapshot cannot depend on the order of queries.
const _Consumers = Dict{IRKey,Vector{Int}}

# Field zero denotes a whole value. Region outputs keep their field identity
# until a projection selects one of them.
struct _FlowKey
    value::IRKey
    field::Int
end
struct _Transfer
    source::Union{Nothing,_FlowKey}  # nothing is an explicit Undef
    target::_FlowKey
    guard::Union{Nothing,TypeRef}   # type of a potentially inactive destination
end
struct _RegionFacts
    depth::Int
    transfers::UnitRange{Int}
    expressions::UnitRange{Int}
    projections::Dict{Int,Vector{Tuple{Int,Int}}}
end

struct _MemoryUses
    unsafe::Set{Int}
    parents::Dict{Int,Vector{Int}}
    escaped::Set{Int}
end
_MemoryUses() = _MemoryUses(Set{Int}(), Dict{Int,Vector{Int}}(), Set{Int}())

struct _AnalysisIndex
    entry::Block
    defs::IRStructurizer.DefIndex
    types::TypeMap
    users::_Consumers
    owners::Dict{Int,Int}
    loops::Dict{Int,IRStructurizer.LoopCarries}
    ivs::Set{Int}
    yields::Dict{Int,Vector{YieldOp}}
    feedback::IdDict{Block,UnitRange{Int}}
    regions::IdDict{Block,_RegionFacts}
    transfers::Vector{_Transfer}
    expressions::Vector{Instruction}
    dead::Set{Int}
    memory::_MemoryUses
end

function _depend!(users::_Consumers, v::Operand, id::Int)
    _raw(v) isa PiNode && return _depend!(users, _pi_val(v), id)
    key = _ir_key(v)
    key === nothing && return nothing
    ids = get!(Vector{Int}, users, key)
    (isempty(ids) || last(ids) != id) && push!(ids, id)
    return nothing
end

function _transfer!(index::_AnalysisIndex, id::Int, v::Operand, dst::_FlowKey,
        guard::Union{Nothing,TypeRef} = nothing)
    _raw(v) isa PiNode && return _transfer!(index, id, _pi_val(v), dst, guard)
    _depend!(index.users, v, id)
    key = _ir_key(v)
    if key !== nothing
        push!(index.transfers, _Transfer(_FlowKey(key, 0), dst, guard))
    elseif _is_undef(v)
        push!(index.transfers, _Transfer(nothing, dst, guard))
    end
    return nothing
end

# The owner of a continue or break is the loop, even inside a nested if.
# Record each edge once, both as an instruction use and a field transfer.
function _index_loop!(index::_AnalysisIndex, id::Int, op::Union{ForOp,WhileOp,LoopOp},
        n::Int)
    cs = index.loops[id] = carries(op)
    # Reserve for initial values, backedges and final carries together.
    sizehint!(index.transfers, length(index.transfers) + 2 * length(cs) + n; shrink = false)
    key = _ssa_key(id)
    if op isa ForOp
        index.owners[op.iv_arg.id] = id
        push!(index.ivs, op.iv_arg.id)
        _depend!(index.users, Operand(op.lower), id)
        _depend!(index.users, Operand(op.upper), id)
        _depend!(index.users, Operand(op.step), id)
    elseif op isa WhileOp
        for a in op.after.args
            index.owners[a.id] = id
        end
    end
    for (k, c) in enumerate(cs)
        arg = body_arg(c)
        index.owners[arg.id] = id
        _transfer!(index, id, Operand(init_value(c)),
            _FlowKey(_barg_key(arg.id), 0), TypeRef(arg.type))
        if op isa ForOp
            if k <= n
                _transfer!(index, id, Operand(arg), _FlowKey(key, k), TypeRef(arg.type))
            else
                _depend!(index.users, Operand(arg), id)
            end
        end
    end
    first_exit = length(index.transfers) + 1
    for t in cs.terminators
        if t isa ContinueOp || (op isa WhileOp && t isa YieldOp)
            for k in 1:min(length(cs), length(t.values))
                arg = body_arg(cs[k])
                _transfer!(index, id, Operand(term_value(cs[k], t)),
                    _FlowKey(_barg_key(arg.id), 0), TypeRef(arg.type))
            end
        elseif op isa WhileOp && t isa ConditionOp
            _depend!(index.users, Operand(t.condition), id)
            for k in 1:min(length(op.after.args), length(t.args))
                v = Operand(t.args[k])
                _transfer!(index, id, v, _FlowKey(_barg_key(op.after.args[k].id), 0))
                k <= n && _transfer!(index, id, v, _FlowKey(key, k))
            end
        elseif op isa LoopOp && t isa BreakOp
            for k in 1:min(n, length(t.values))
                _transfer!(index, id, Operand(t.values[k]), _FlowKey(key, k))
            end
        end
    end
    # For a local loop query, only the transfers back to block arguments
    # are relevant here. WhileOp also forwards before arguments to after.
    body = op isa WhileOp ? op.after : op.body
    index.feedback[body] = first_exit:length(index.transfers)
    return nothing
end

function _index_block!(index::_AnalysisIndex, block::Block, depth::Int, unreachable::Bool)
    term = terminator(block)
    unreachable |= term isa ReturnNode && !isdefined(term, :val)
    seen_throw = unreachable
    projections = Dict{Int,Vector{Tuple{Int,Int}}}()
    first_edge = length(index.transfers) + 1
    first_expr = length(index.expressions) + 1
    mem = index.memory
    for inst in instructions(block)
        id, stmt = inst.ssa_idx, _statement(inst)
        typ = _result_type(inst)
        index.types[id] = typ.type
        if !(stmt isa ControlFlowOp)
            callee, _ = extract_call_target(stmt)
            seen_throw |= inst[:type] === Union{} ||
                          (callee.f !== nothing && _is_throw_callee(callee))
            stmt isa Expr && stmt.head === :throw_undef_if_not && push!(index.dead, id)
        end
        seen_throw && push!(index.dead, id)
        key = _ssa_key(id)
        dst = _FlowKey(key, 0)
        if stmt isa ControlFlowOp
            inner = depth
            if stmt isa IfOp
                _depend!(index.users, Operand(stmt.condition), id)
                types = _output_types(typ)
                yields = index.yields[id] = YieldOp[]
                for region in (stmt.then_region, stmt.else_region)
                    t = terminator(region)
                    t isa YieldOp || continue
                    push!(yields, t)
                    for k in eachindex(t.values)
                        v = Operand(t.values[k])
                        if k <= length(types)
                            _transfer!(index, id, v, _FlowKey(key, k), types[k])
                        else
                            _depend!(index.users, v, id)
                        end
                    end
                end
            elseif stmt isa Union{ForOp,WhileOp,LoopOp}
                inner += 1
                _index_loop!(index, id, stmt, length(_output_types(typ)))
                for a in _operands(stmt.init_values)
                    _mark_unsafe!(mem.unsafe, a)
                end
            end
            for child in _child_blocks(stmt)
                _index_block!(index, child, inner, unreachable)
            end
        elseif stmt isa Operand || stmt isa PiNode
            v = stmt isa Operand ? stmt : Operand(stmt.val)
            _transfer!(index, id, v, dst, stmt isa PiNode ? typ : nothing)
            _alias_parent!(mem, v, id)
        elseif stmt isa Expr
            push!(index.expressions, inst)
            for v in _operands(stmt.args)
                _depend!(index.users, v, id)
            end
            (; fn, args) = _extract_call(stmt)
            _memory_uses!(mem, id, stmt, typ, fn, args)
            if fn.f === Core.getfield && length(args) >= 2 && _raw(args[1]) isa SSAValue &&
               _raw(args[2]) isa Int
                obj, k = _id(args[1]), _int(args[2])
                producer = IRStructurizer.def(index.defs, SSAValue(obj))
                if k > 0 && producer !== nothing && _statement(producer) isa ControlFlowOp
                    push!(index.transfers, _Transfer(_FlowKey(_ssa_key(obj), k), dst, typ))
                    if length(args) == 2 && producer.block === block
                        push!(get!(Vector{Tuple{Int,Int}}, projections, obj), (id, k))
                    end
                end
            end
        end
    end
    if term isa ReturnNode
        isdefined(term, :val) && _mark_unsafe!(mem.unsafe, Operand(term.val))
    elseif term !== nothing
        for a in _operands(operands(term))
            _mark_unsafe!(mem.unsafe, a)
        end
    end
    index.regions[block] = _RegionFacts(depth, first_edge:length(index.transfers),
        first_expr:length(index.expressions), projections)
    return nothing
end

function _check_index(index::_AnalysisIndex, sci::StructuredIRCode)
    index.entry === sci.entry ||
        throw(ArgumentError("analysis index belongs to another IR"))
    return nothing
end

function _analysis_index(sci::StructuredIRCode)
    index = _AnalysisIndex(sci.entry, IRStructurizer.defs(sci), TypeMap(), _Consumers(),
        Dict{Int,Int}(), Dict{Int,IRStructurizer.LoopCarries}(), Set{Int}(),
        Dict{Int,Vector{YieldOp}}(), IdDict{Block,UnitRange{Int}}(), IdDict{
            Block,_RegionFacts}(), _Transfer[],
        Instruction[], Set{Int}(), _MemoryUses())
    _index_block!(index, sci.entry, 0, false)
    return index
end

_yield_width(ys::Vector{YieldOp}) = maximum(y -> length(y.values), ys; init = 0)

function _output_types(typ::TypeRef)
    typ.type isa DataType && typ.type <: Tuple ? _params_from(typ.type, 1) : TypeList()
end
# A call can retain an argument without writing it, or create a view whose
# later uses matter. Keep the two guarantees distinct.
const _READ_ONLY_CALLS = _functions([
    Base.:*, Base.:+, Base.:-, Base.:/, Base.:\, Base.inv, Base.copy, Base.sum, Base.prod,
    Base.maximum, Base.minimum, Base.Broadcast.materialize,
    LinearAlgebra.dot, LinearAlgebra.norm, LinearAlgebra.tr, LinearAlgebra.det,
    LinearAlgebra.logdet
])

const _READONLY_ARRAY_OPS = _functions([
    Base.getindex, Base.size, Base.length, Base.axes, Base.eachindex, Base.ndims,
    Base.eltype, Base.firstindex, Base.lastindex, Base.stride, Base.strides,
    Core.getfield, Core.tuple, Base.view, Base.reshape, Base.vec,
    Base.transpose, Base.adjoint, Base.permutedims,
    Base.sum, Base.prod, Base.maximum, Base.minimum, Base.mapreduce,
    Base.:*, Base.:+, Base.:-, Base.:\,
    LinearAlgebra.dot, LinearAlgebra.norm, LinearAlgebra.tr,
    LinearAlgebra.det, LinearAlgebra.logdet,
    Base.Broadcast.broadcasted, Base.Broadcast.materialize
])

function _mark_unsafe!(unsafe::Set{Int}, v::Operand)
    while _raw(v) isa PiNode
        v = _pi_val(v)
    end
    _raw(v) isa SSAValue && push!(unsafe, _id(v))
    return nothing
end

# Direct escapes constrain replay of argument loads. An unsafe use of a
# derived SSA value also prevents eliding its parent's tangent allocation.
function _alias_parent!(m::_MemoryUses, v::Operand, id::Int)
    _raw(v) isa SSAValue && push!(get!(Vector{Int}, m.parents, id), _id(v))
    return nothing
end
function _memory_uses!(
        m::_MemoryUses, id::Int, stmt::Expr, T::TypeRef, fn::FuncRef, args::Vector{Operand})
    if fn.f === nothing || !(fn in _READONLY_ARRAY_OPS)
        for a in args
            _raw(a) isa Argument && push!(m.escaped, _id(a))
        end
    end
    if stmt.head === :new
        for a in _operands(stmt.args)
            T.type isa DataType && !ismutabletype(T.type) ?
            _alias_parent!(m, a, id) : _mark_unsafe!(m.unsafe, a)
        end
    elseif fn.f === Core.tuple || fn.f === Core.getfield || fn.f === Base.getindex
        for a in args
            _alias_parent!(m, a, id)
        end
    elseif fn.f === Base.Broadcast.materialize! || fn.f === LinearAlgebra.mul! ||
           fn.f === Base.copyto!
        isempty(args) || _mark_unsafe!(m.unsafe, args[1])
    elseif !(fn in _READ_ONLY_CALLS || is_inactive_call(stmt))
        for a in _operands(stmt.args)
            _mark_unsafe!(m.unsafe, a)
        end
    end
    return nothing
end
function _read_only_allocations(index::_AnalysisIndex)
    unsafe = copy(index.memory.unsafe)
    work = collect(unsafe)
    while !isempty(work)
        parents = get(index.memory.parents, pop!(work), nothing)
        parents === nothing && continue
        for p in parents
            p in unsafe || (push!(unsafe, p); push!(work, p))
        end
    end
    return Set{Int}(i for i in keys(index.types) if !(i in unsafe))
end

function _has_any_undef(block::Block)::Bool
    for inst in instructions(block)
        stmt = _statement(inst)
        if stmt isa Operand && _is_undef(stmt)
            return true
        elseif stmt isa ControlFlowOp
            if stmt isa Union{ForOp,WhileOp,LoopOp} &&
               any(_is_undef, _operands(stmt.init_values))
                return true
            end
            for sub in _child_blocks(stmt)
                _has_any_undef(sub) && return true
            end
        end
    end
    term = terminator(block)
    if term !== nothing && !(term isa ReturnNode) && !(term isa LeaveOp)
        any(_is_undef, _operands(operands(term))) && return true
    end
    return false
end

struct _FlowQuery
    users::Dict{_FlowKey,Vector{_FlowKey}}
    seeds::Vector{_FlowKey}
end

function _flow_edge!(flow::_FlowQuery, src::Operand, dst::_FlowKey)
    if _is_undef(src)
        push!(flow.seeds, dst)
    elseif _raw(src) isa PiNode
        _flow_edge!(flow, _pi_val(src), dst)
    else
        key = _ir_key(src)
        key === nothing || push!(get!(Vector{_FlowKey}, flow.users, _FlowKey(key, 0)), dst)
    end
    return nothing
end

# A reachability query owns its queue and adjacency. All structural
# transfers come from the snapshot. Only the JVP query adds call rules.
_FlowQuery() = _FlowQuery(Dict{_FlowKey,Vector{_FlowKey}}(), _FlowKey[])
function _add_transfer!(flow::_FlowQuery, edge::_Transfer)
    src = edge.source
    if src === nothing
        push!(flow.seeds, edge.target)
    else
        push!(get!(Vector{_FlowKey}, flow.users, src), edge.target)
    end
    return nothing
end
function _maybe_undef_values(index::_AnalysisIndex)
    any(t -> t.source === nothing, index.transfers) || return Set{IRKey}()
    flow = _FlowQuery()
    for edge in index.transfers
        _add_transfer!(flow, edge)
    end
    return _reachable_values!(flow)
end
# Before a rewrite no snapshot can be reused after instructions move.
function _maybe_undef_values(sci::StructuredIRCode)
    _has_any_undef(sci.entry) || return Set{IRKey}()
    return _maybe_undef_values(_analysis_index(sci))
end
function _reachable_values!(flow::_FlowQuery)
    reached = Set{IRKey}()
    pending = flow.seeds
    seen = Set{_FlowKey}()
    while !isempty(pending)
        src = pop!(pending)
        src in seen && continue
        push!(seen, src)
        src.field == 0 && push!(reached, src.value)
        users = get(flow.users, src, nothing)
        users === nothing || append!(pending, users)
    end
    return reached
end

# The first sweep follows structured program order. Only instructions already
# visited can be stale. Removing an id on enqueue coalesces repeated changes.
struct _AnalysisWork
    index::_AnalysisIndex
    users::_Consumers
    readers::_Consumers
    writers::_Consumers
    whole::Set{Int}
    ready::Set{Int}
    pending::Vector{Int}
end
function _AnalysisWork(index::_AnalysisIndex, users::_Consumers = index.users)
    _AnalysisWork(
        index, users, _Consumers(), _Consumers(), Set{Int}(), Set{Int}(), Int[])
end

function _enqueue!(w::_AnalysisWork, id::Int)
    if id in w.ready
        delete!(w.ready, id)
        push!(w.pending, id)
    end
    return nothing
end
function _notify!(w::_AnalysisWork, users::_Consumers, k::IRKey)
    ids = get(users, k, nothing)
    ids === nothing && return nothing
    for id in ids
        _enqueue!(w, id)
    end
    return nothing
end
function _needed!(w::_AnalysisWork, k::IRKey)
    if _is_ssa_key(k)
        _enqueue!(w, k.id)
    elseif _is_barg_key(k)
        _enqueue!(w, get(w.index.owners, k.id, 0))
    end
    _notify!(w, w.writers, k)
    return nothing
end

function _solve!(transfer::F, w::_AnalysisWork, entry::Block, args...) where {F}
    transfer(w, entry, args...)
    while !isempty(w.pending)
        id = pop!(w.pending)
        inst = IRStructurizer.def(w.index.defs, SSAValue(id))::Instruction
        transfer(w, inst, args...)
    end
    empty!(w.ready)
    return nothing
end

# Alias sets are stable by the time activity starts. A store can activate
# earlier reads through any alias. Conversely a useful root needs its writers.
function _memory_dependencies!(
        w::_AnalysisWork, ssa_roots, ba_roots, mutated_args)
    for inst in w.index.expressions
        id = inst.ssa_idx
        stmt = _statement(inst)::Expr
        callee, args = extract_call_target(stmt)
        callee.f === nothing && !haskey(mutated_args, id) && continue
        mut, _, targets, _ = _mutation(callee, args, id, mutated_args)
        mut || continue
        for target in targets
            _depend!(w.writers, target, id)
            for r in _get_roots(target, ssa_roots, ba_roots)
                ids = get!(Vector{Int}, w.writers, r)
                (isempty(ids) || last(ids) != id) && push!(ids, id)
                get!(Vector{Int}, w.readers, r)
            end
        end
    end
    isempty(w.readers) && return nothing
    for (key, ids) in w.users
        roots = _is_ssa_key(key) ? get(ssa_roots, key.id, nothing) :
                _is_barg_key(key) ? get(ba_roots, key.id, nothing) : nothing
        for r in (roots === nothing ? (key,) : roots)
            readers = get(w.readers, r, nothing)
            readers === nothing || append!(readers, ids)
        end
    end
    return nothing
end

# Call effects are specific to a world and configuration. Copy only the
# consumer lists they extend, leaving the shared snapshot unchanged.
function _with_effect_users(
        index::_AnalysisIndex, returned_args::Dict{Int,Vector{Operand}},
        mutated_args::Dict{Int,Vector{Operand}})
    isempty(returned_args) && isempty(mutated_args) && return _AnalysisWork(index)
    users = copy(index.users)
    for effects in (returned_args, mutated_args), (id, values) in effects, v in values
        while _raw(v) isa PiNode
            v = _pi_val(v)
        end
        key = _ir_key(v)
        key === nothing && continue
        original = get(index.users, key, nothing)
        if original !== nothing && users[key] === original
            users[key] = copy(original)
        end
        _depend!(users, v, id)
    end
    return _AnalysisWork(index, users)
end
