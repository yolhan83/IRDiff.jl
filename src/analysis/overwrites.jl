#=============================================================================
 Overwritten memory: the statements whose old content the reverse pass must put back, because the reverse of an earlier
 statement reads it
=============================================================================#

# The traversal numbers the entire then region before the else region.
# A write in else can skip that interval of reads. Share the chain across
# all writes in a region, including those in nested control flow.
mutable struct _ExcludedReads
    const orders::UnitRange{Int}
    const parent::Union{Nothing,_ExcludedReads}
end

function _excluded_read(path::Union{Nothing,_ExcludedReads}, order::Int)
    while path !== nothing
        order in path.orders && return true
        path = path.parent
    end
    return false
end

struct _MutRecord
    idx::Int
    order::Int
    loop_ids::Vector{Int}
    roots::Vector{IRKey}
    excluded::Union{Nothing,_ExcludedReads}
    target::Operand
end

struct _ReadRecord
    idx::Int
    order::Int
    loop_ids::Vector{Int}
    roots::Vector{IRKey}
    needs_primal::Bool
end

function _is_load(f::FuncRef)
    f.f === Base.getindex || f.f === Core.memoryrefget ||
        f.f === Core.getfield || f.f === Base.getfield
end

function _is_primal_needed_read(
        idx::Int,
        callee::FuncRef,
        args::Vector{Operand},
        tbr_ssas::Set{Int}
)::Bool
    # A scalar load needs its primal if the loaded value itself is TBR
    _is_load(callee) && return idx in tbr_ssas
    # Linear array ops (sum, copy, view, reshape, transpose, adjoint) do not need primal array values
    _linear_call(callee, args) && return false
    callee in _ALIAS_CALLS && return false
    # Bilinear / division / nonlinear / mutating-source / general calls need primal
    return true
end

# The same for the memory that carries no derivative. The reverse of an operation may need the value of a constant array,
# as that of `y = x .* c` does, and the program may overwrite it afterwards.
struct _ConstantRecords
    muts::Vector{_MutRecord}
    reads::Vector{_ReadRecord}
    loads::Vector{_ReadRecord}      # of one element: its value is recorded, but a loop that is replayed reads it again
    targets::Dict{Int,Vector{Operand}}
    loops::Dict{Int,Vector{Int}}    # loops that contain each statement
    local_storage::Set{Int}
    written::Set{IRKey}             # roots of all the memory written, active or not
end
function _ConstantRecords()
    _ConstantRecords(_MutRecord[], _ReadRecord[], _ReadRecord[],
        Dict{Int,Vector{Operand}}(), Dict{Int,Vector{Int}}(), Set{Int}(), Set{IRKey}())
end

function _all_local(
        roots::Union{Vector{IRKey},Tuple{IRKey},Tuple{}}, records::_ConstantRecords)
    return all(r -> _is_ssa_key(r) && r.id in records.local_storage, roots)
end

# A scalar taken from a local loop carry is saved by value. Its pullback
# only accumulates into the shadow. Such a carry cannot be rematerialized
# by _is_remat_getindex. Keep the read for caller storage and unknown aliases.
function _saved_local_element(a::Operand, t::TypeRef, roots, records::_ConstantRecords)
    _raw(a) isa BlockArgument || return false
    t.type <: Base.IEEEFloat || return false
    _barg_type(a).type <: Array{t.type} || return false
    return !isempty(roots) && _all_local(roots, records)
end

# The reads and the writes, in the order of the code
mutable struct _MemoryTrace
    const acts::_Activities
    const recorded::Set{Int}
    const muts::Vector{_MutRecord}
    const reads::Vector{_ReadRecord}
    const constants::_ConstantRecords
    const mutated_roots::Set{IRKey}
    const loops::Vector{Int}         # those that contain the current statement
    n_loops::Int
    order::Int
end
function _MemoryTrace(acts::_Activities, recorded::Set{Int})
    return _MemoryTrace(acts, recorded, _MutRecord[], _ReadRecord[], _ConstantRecords(),
        Set{IRKey}(), Int[], 0, 0)
end
_roots(t::_MemoryTrace, v::Operand)::_RootList = _known(t.acts.roots, v)

function _visit!(
        t::_MemoryTrace, block::Block, excluded::Union{Nothing,_ExcludedReads} = nothing)
    for inst in instructions(block)
        inst.ssa_idx in t.acts.work.index.dead && continue
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            _visit_regions!(t, stmt, excluded)
        else
            t.order += 1
            isempty(t.loops) || (t.constants.loops[inst.ssa_idx] = copy(t.loops))
            _trace_statement!(t, inst, excluded)
        end
    end
    return nothing
end
function _visit_regions!(t::_MemoryTrace, @nospecialize(op::ControlFlowOp),
        excluded::Union{Nothing,_ExcludedReads})
    is_loop = op isa Union{ForOp,WhileOp,LoopOp}
    if is_loop
        t.n_loops += 1
        push!(t.loops, t.n_loops)
    end
    start = t.order + 1
    for region in _child_blocks(op)
        # Inside any loop the other arm can run on another iteration.
        # Keep exclusions inherited from outside that loop.
        is_other_arm = op isa IfOp && region === op.else_region && isempty(t.loops) &&
                       start <= t.order
        _visit!(t, region,
            is_other_arm ? _ExcludedReads(start:(t.order), excluded) : excluded)
    end
    is_loop && pop!(t.loops)
    return nothing
end

# The objects whose memory the pointer `v` gives access to, or `v` itself when it is not a pointer. A pointer that a loop
# or a branch chooses is not followed.
function _pointed_objects(acts::_Activities, v::Operand)::Vector{Operand}
    found = Operand[]
    work = Operand[v]
    while !isempty(work)
        a = pop!(work)
        _raw(a) isa PiNode && (push!(work, _pi_val(a)); continue)
        _raw(a) isa IRRef || continue
        is_pointer = _value_type(acts, a).type <: Ptr
        is_pointer || push!(found, a)
        _raw(a) isa SSAValue || continue
        inst = IRStructurizer.def(acts.work.index.defs, SSAValue(_id(a)))
        inst === nothing && continue
        stmt = _statement(inst)
        stmt isa Operand && (push!(work, stmt); continue)
        stmt isa PiNode && (push!(work, Operand(stmt.val)); continue)
        stmt isa Expr || continue
        # An object is its own memory, except the array that `unsafe_wrap` puts at an address
        is_pointer || stmt.head === :foreigncall || continue
        (; fn, args) = _extract_call(stmt)
        if stmt.head === :foreigncall
            _foreigncall_name(stmt) in _SAME_MEMORY &&
                append!(work, _operands(stmt.args[6:end]))
        elseif _among(fn.f, (Core.Intrinsics.bitcast, Base.unsafe_convert)) &&
               length(args) == 2
            push!(work, args[2])
        elseif _among(fn.f,
            (Core.getfield, Core.Intrinsics.add_ptr, Core.Intrinsics.sub_ptr,
                Base.pointer)) && !isempty(args)
            push!(work, args[1])
        end
    end
    return found
end

const _ALLOCATIONS = (Base.copy, Base.ones, Base.zeros, Base.similar, Base.fill)

function _trace_statement!(
        t::_MemoryTrace, inst::Instruction, excluded::Union{Nothing,_ExcludedReads})
    idx, stmt, T = inst.ssa_idx, _statement(inst), _result_type(inst)
    callee, args = extract_call_target(stmt)
    raw = _raw_writes(stmt, callee, args)
    for target in raw, x in _pointed_objects(t.acts, target)
        # A write into differentiated memory by a pointer or by foreign code is refused (`_lost_derivatives`)
        _known_or_memory(t.acts, x) == ACT_CONST || continue
        union!(t.constants.written, _roots(t, x))
        _trace_target!(t, idx, x, excluded)
    end
    isempty(raw) || return nothing
    # Preserve restoration of caller-visible arguments and unknown
    # origins. A lowered array allocation has both a :new wrapper and
    # a memory root. Mark the wrapper only for known local storage.
    if stmt isa Expr && stmt.head === :new && length(stmt.args) >= 2 && T.type <: Array
        storage = _roots(t, Operand(stmt.args[2]))
        !isempty(storage) && _all_local(storage, t.constants) &&
            push!(t.constants.local_storage, idx)
    end
    callee.f === nothing && return nothing
    (callee.f === Core.memorynew || _among(callee.f, _ALLOCATIONS) && T.type <: Array) &&
        push!(t.constants.local_storage, idx)
    is_inactive_call(stmt) && return nothing
    is_mut, kind, targets, sources = _mutation(callee, args, idx, t.acts.mutated_args)
    if is_mut
        targets = reduce(
            vcat, Vector{Operand}[_pointed_objects(t.acts, a) for a in targets];
            init = Operand[])
        for target in targets
            union!(t.constants.written, _roots(t, target))
        end
        _trace_sources!(t, idx, kind, args, targets, sources)
        for target in targets
            _trace_target!(t, idx, target, excluded)
        end
    else
        _trace_reads!(t, inst, callee, args)
    end
    return nothing
end

function _push_read!(reads::Vector{_ReadRecord}, t::_MemoryTrace, idx::Int,
        roots::Vector{IRKey}, needs_primal::Bool)
    isempty(roots) ||
        push!(reads, _ReadRecord(idx, t.order, copy(t.loops), roots, needs_primal))
    return nothing
end
function _trace_constant_reads!(
        reads::Vector{_ReadRecord}, t::_MemoryTrace, idx::Int, args::Vector{Operand})
    for a in args
        # An active value, such as a `Broadcasted`, may hold constant arrays
        roots = filter(r -> get(t.acts.memory, r, ACT_CONST) == ACT_CONST,
            _roots_vec(_roots(t, a)))
        _push_read!(reads, t, idx, roots, true)
    end
    return nothing
end

# Record reads of source operands (e.g. mul!(C, A, C) reads A and C!)
function _trace_sources!(t::_MemoryTrace, idx::Int, kind::Symbol, args::Vector{Operand},
        targets::Vector{Operand}, sources::Vector{Operand})
    acts = t.acts
    get(acts.ssas, idx, ACT_CONST) == ACT_CONST &&
        _any_activity(acts, targets) == ACT_CONST && return nothing
    _trace_constant_reads!(t.constants.reads, t, idx,
        haskey(acts.mutated_args, idx) ? args : Operand[args; targets])
    for s in sources
        _has_shadow(_known(acts, s)) || _memory_activity(acts, s) != ACT_CONST || continue
        _push_read!(t.reads, t, idx, _roots_vec(_roots(t, s)),
            kind !== :copyto! && kind !== :fill!)
    end
    return nothing
end

function _trace_target!(t::_MemoryTrace, idx::Int, target::Operand,
        excluded::Union{Nothing,_ExcludedReads})
    roots = _roots_vec(_roots(t, target))
    isempty(roots) && return nothing
    record = _MutRecord(idx, t.order, copy(t.loops), roots,
        _all_local(roots, t.constants) ? excluded : nothing, target)
    if _known_or_memory(t.acts, target) != ACT_CONST
        union!(t.mutated_roots, roots)
        push!(t.muts, record)
    else
        push!(t.constants.muts, record)
        push!(get!(Vector{Operand}, t.constants.targets, idx), target)
    end
    return nothing
end

function _trace_reads!(
        t::_MemoryTrace, inst::Instruction, callee::FuncRef, args::Vector{Operand})
    idx, T = inst.ssa_idx, _result_type(inst)
    is_load = _is_load(callee) && !isempty(args)
    is_load && _trace_constant_reads!(t.constants.loads, t, idx, args[1:1])
    # The positions of the elements too, as in `x[p]`
    get(t.acts.ssas, idx, ACT_CONST) == ACT_CONST ||
        _trace_constant_reads!(t.constants.reads, t, idx, is_load ? args[2:end] : args)
    _is_primal_needed_read(idx, callee, args, t.recorded) || return nothing
    for (k, a) in enumerate(args)
        _has_shadow(_known_or_memory(t.acts, a)) || continue
        roots = _roots(t, a)
        k == 1 && callee.f === Base.getindex &&
            _saved_local_element(a, T, roots, t.constants) && continue
        _push_read!(t.reads, t, idx, _roots_vec(roots), true)
    end
    return nothing
end

# Calls that receive the same memory twice, one of them being modified
function _collect_aliased_calls!(
        out::Set{Int}, block::Block, acts::_Activities, aliased::Bool)
    for inst in instructions(block)
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            _walk_child_blocks(b -> _collect_aliased_calls!(out, b, acts, aliased), stmt)
        elseif haskey(acts.mutated_args, inst.ssa_idx)
            seen = Set{IRKey}()
            seen_arg = false
            for a in extract_call_target(stmt)[2]
                roots = _known(acts.roots, a)
                # Within a function whose arguments may share memory, they all do
                arg_hit = aliased && any(_is_arg_key, roots)
                (arg_hit && seen_arg || any(r -> r in seen, roots)) &&
                    push!(out, inst.ssa_idx)
                seen_arg |= arg_hit
                union!(seen, roots)
            end
        end
    end
    return nothing
end

struct _Overwrites
    statements::Set{Int}
    constants::Dict{Int,Vector{Operand}}     # constant memory that a statement overwrites
    # For the calls whose own reverse must put back what they modified, the arguments that hold this memory
    restored_targets::Dict{Int,Vector{Operand}}
    mutated_roots::Set{IRKey}
    written_roots::Set{IRKey}
end

function _overwrites(sci::StructuredIRCode, acts::_Activities, recorded::Set{Int};
        aliased::Bool, restore_inputs::Bool)::_Overwrites
    t = _MemoryTrace(acts, recorded)
    _visit!(t, sci.entry)
    constants, mutated_roots = t.constants, t.mutated_roots

    restored_targets = Dict{Int,Vector{Operand}}()
    statements = _overwritten_before_reverse(t.muts, t.reads, aliased; restored_targets)
    # A read in the caller is invisible inside this plan. Follow argument
    # roots through views and nested calls, leaving local scratch arrays alone.
    if restore_inputs
        for m in t.muts, r in m.roots
            if _is_arg_key(r)
                push!(statements, m.idx)
                push!(get!(Vector{Operand}, restored_targets, m.idx), m.target)
            end
        end
    end
    overwritten = Dict{Int,Vector{Operand}}()
    for idx in _overwritten_before_reverse(
        constants.muts, constants.reads, aliased, constants.loops)
        overwritten[idx] = constants.targets[idx]
    end
    reloaded = _overwritten_before_reverse(
        constants.muts, constants.loads, aliased, constants.loops)
    for m in constants.muts, r in m.roots
        (_is_arg_key(r) || haskey(overwritten, m.idx) || m.idx in reloaded) &&
            push!(mutated_roots, r)
    end
    return _Overwrites(
        statements, overwritten, restored_targets, mutated_roots, constants.written)
end

function _overwritten_before_reverse(
        muts::Vector{_MutRecord}, reads::Vector{_ReadRecord}, aliased::Bool,
        loops::Dict{Int,Vector{Int}} = Dict{Int,Vector{Int}}();
        restored_targets::Union{Nothing,Dict{Int,Vector{Operand}}} = nothing)::Set{Int}
    overwritten_stmts = Set{Int}()
    for m in muts
        is_overwritten = false
        for rd in reads
            !rd.needs_primal && continue
            # Check if rd shares any root with m
            shares_root = aliased && any(_is_arg_key, m.roots) &&
                          any(_is_arg_key, rd.roots)
            for mr in m.roots
                if mr in rd.roots
                    shares_root = true
                    break
                end
            end
            shares_root || continue
            _excluded_read(m.excluded, rd.order) && continue

            # Case 1: read occurs before mutation (reverse runs read_rev after mut_rev)
            # Case 2: both read and mutation share an enclosing loop (iteration t writes, t+1 reads)
            same_loop = false
            for lid in m.loop_ids
                # An array created by the loop is another one at each iteration
                if lid in rd.loop_ids &&
                   !all(
                    r -> _is_ssa_key(r) && lid in get(loops, r.id, Int[]), m.roots)
                    same_loop = true
                    break
                end
            end
            if rd.order < m.order || same_loop
                restored_targets === nothing ||
                    push!(get!(Vector{Operand}, restored_targets, m.idx), m.target)
                is_overwritten = true
                break
            elseif rd.idx == m.idx
                # A call can read its own destination. Only an earlier read
                # requires its child plan to restore that destination.
                is_overwritten = true
                restored_targets === nothing && break
            end
        end
        if is_overwritten
            push!(overwritten_stmts, m.idx)
        end
    end
    return overwritten_stmts
end
