#=============================================================================
 `Threads.@threads` in reverse mode

 `@threads` puts its loop in a closure `body(tid)` and passes it to `Threads.threading_run`, which calls it from one
 task per thread. The forward pass keeps these tasks, each with a tape of its own. The reverse pass runs them in
 parallel too. Two tasks may read the same `x[1]`, and would then add to the same shadow at the same time: each of them
 adds to its own copy, unless `_shared_shadows` proves that no other task uses the element (`thread_sharing.jl`).

 Without this proof, the tasks run one after the other. Without data race their order changes nothing, except for
 memory that several tasks use in turn, as `buffers[threadid()]`. The tasks of a thread follow each other, so the
 reverse pass then takes them from the last started to the first. Otherwise it takes them by number: the sums are
 rounded in the same way at each execution. A lock also puts parts of the tasks in an order, which is not recorded: it
 is refused.

 The analyses see `_run_loop` as a loop over the tasks (`_serial_loop`), and the captured variables as ordinary
 arguments (test/threads.jl).
=============================================================================#

#=
 Run time. The tapes of the tasks follow each other on the stack of tapes of the call. `args` are those of
 `_loop_task` without `tid`, then all the shadows.
=#

# The order of the tasks for the reverse pass
struct _TaskOrder
    tasks::Vector{Int}
    started::Threads.Atomic{Int}
    by_start::Bool
end
function _TaskOrder(n::Int, by_start::Bool)
    _TaskOrder(collect(1:n), Threads.Atomic{Int}(0), by_start)
end
@inline function _start_task!(o::_TaskOrder, tid::Int)
    o.by_start && (o.tasks[Threads.atomic_add!(o.started, 1) + 1] = tid)
    return nothing
end

# What the forward pass leaves to the reverse pass. `Kinds`: how the tasks use the shadow of each captured value, or
# `nothing` when they run one after the other. `G`: the cotangents that a task returns.
struct _TaskRecord{Kinds,G}
    tasks::Vector{Int}
end

struct _RecordedTask{C,T,A<:Tuple}
    plan::C
    tapes::Vector{T}
    base::Int
    order::_TaskOrder
    args::A
end
@inline function (t::_RecordedTask)(tid::Int)
    _start_task!(t.order, tid)
    t.plan(t.tapes[t.base + tid], _loop_task, t.args[1], tid, Base.tail(t.args)...)
    return nothing
end
@inline function _acquire_tapes!(stack::Stack, layout::TapeLayout, n::Int)::Int
    base = stack.ptr
    for _ in 1:n
        _acquire_subtape!(stack, layout)
    end
    return base
end

function _record_tasks!(
        plan::C, stack::Stack{T}, layout::TapeLayout, ::Type{R}, by_start::Bool,
        static::Bool,
        args::Vararg{Any,N}) where {C,T<:Tape,R<:_TaskRecord,N}
    n = Threads.threadpoolsize()
    base = _acquire_tapes!(stack, layout, n)
    order = _TaskOrder(n, by_start)
    Threads.threading_run(_RecordedTask(plan, stack.data, base, order, args), static)
    return R(order.tasks)
end

# Returns the sum of the cotangents of the numbers that the loop captures
function _replay_tasks!(plan::C, stack::Stack{T}, record::_TaskRecord{Kinds,G},
        args::Vararg{Any,N}) where {C,T<:Tape,Kinds,G,N}
    order = record.tasks
    base = stack.ptr - length(order)
    if Kinds !== nothing && length(order) > 1
        # The body and the captured values, then the shadows of `_loop_task`, of the body, of `tid` and of these values
        values, shadows = _split_arguments(Val(length(Kinds)), args)
        if _may_run_together(Val(Kinds), shadows, stack.data, base)
            total = _replay_together!(
                plan, stack, base, length(order), record, values, shadows)
            stack.ptr = base
            return total
        end
    end
    function replay(tid)
        plan(stack.data[base + tid], nothing, _loop_task, args[1], tid, Base.tail(args)...)
    end
    total = replay(order[end])
    for k in (length(order) - 1):-1:1
        total = accumulate_tangent(total, replay(order[k]))::typeof(total)
    end
    stack.ptr = base
    return total
end

@inline _split_arguments(::Val{N}, args::Tuple) where {N} = (
    ntuple(i -> args[i], Val(N + 1)), ntuple(i -> args[N + 4 + i], Val(N)))

# Copies much larger than what the loop does would cost more than the loop, as for a few steps that read three entries
# of a large table. The arrays shared and the values recorded tell how much it does, whatever the speed of the computer:
# the sums are rounded in the same way at each execution.
const _SMALL_COPY = 4096
@inline _length_of(::Symbol, ::Any) = 0
@inline _length_of(::Symbol, x::Array) = length(x)
@inline _overlaps(::Any, ::Any) = false
@inline _overlaps(a::Array, b::Array) = Base.mightalias(a, b)
@inline _any_overlap(::Tuple{}) = false
@inline _any_overlap(xs::Tuple) = any(y -> _overlaps(xs[1], y), Base.tail(xs)) ||
                                  _any_overlap(Base.tail(xs))
@inline function _may_run_together(
        ::Val{Kinds}, shadows::Tuple, tapes::Vector{<:Tape}, base::Int) where {Kinds}
    # The proof is about each array by itself
    _any_overlap(shadows) && return false
    function lengths(kind)
        sum(
            ntuple(
                k -> Kinds[k] === kind ? _length_of(kind, shadows[k]) : 0, Val(length(Kinds)));
            init = 0)
    end
    copied = lengths(:private)
    copied <= max(_SMALL_COPY, lengths(:shared)) && return true
    recorded = 0
    for i in (base + 1):(base + Threads.threadpoolsize())
        recorded += sum(checkpoint_ptrs(tapes[i]); init = 0)
    end
    # Fewer values per entry are light loops, faster one task after the other (`x -> x^3`, unlike `sin(x) * exp(x)`)
    return 3copied <= recorded
end

@inline _task_shadows(::Val{Kinds}, shadows::Tuple) where {Kinds} = ntuple(
    k -> Kinds[k] === :private ? _zero_copy(shadows[k]) : shadows[k], Val(length(Kinds)))
@inline _zero_copy(x::Array) = fill!(similar(x), zero(eltype(x)))

struct _ReplayedTask{C,T,A<:Tuple,S<:Tuple,G,V}
    plan::C
    tapes::Vector{T}
    base::Int
    values::A
    shadows::S
    copies::Vector{S}
    results::Vector{G}
    kinds::V
end
@inline function (t::_ReplayedTask)(tid::Int)
    # The last task has no need for a copy
    shadows = tid == length(t.copies) ? t.shadows : _task_shadows(t.kinds, t.shadows)
    t.copies[tid] = shadows
    t.results[tid] = t.plan(t.tapes[t.base + tid], nothing, _loop_task, t.values[1], tid,
        Base.tail(t.values)..., nothing, nothing, nothing, shadows...)
    return nothing
end
# Adds the copies, always in the same order. Each thread takes a part of the array.
struct _CopySum{S,K}
    shadows::S
    copies::Vector{S}
end
@inline function (t::_CopySum{S,K})(tid::Int) where {S,K}
    n = length(t.copies)
    dx = t.shadows[K]
    part = (div((tid - 1) * length(dx), n) + 1):div(tid * length(dx), n)
    for k in (n - 1):-1:1
        copy = t.copies[k][K]
        @inbounds @simd for i in part
            dx[i] += copy[i]
        end
    end
    return nothing
end
@inline function _sum_copies!(shadows::S, copies::Vector{S}, ::Val{K}) where {S,K}
    add! = _CopySum{S,K}(shadows, copies)
    if length(shadows[K]) > _SMALL_COPY
        Threads.threading_run(add!, false)
    else
        foreach(add!, eachindex(copies))
    end
    return nothing
end

# One array after the other. The position is in the type, for programs compiled by juliac.
@inline function _sum_private!(shadows::S, copies::Vector{S}, kinds::Val{Kinds},
        ::Val{K}) where {S<:Tuple,Kinds,K}
    K === 0 && return nothing
    Kinds[K] === :private && _sum_copies!(shadows, copies, Val(K))
    return _sum_private!(shadows, copies, kinds, Val(K - 1))
end

function _replay_together!(plan::C, stack::Stack, base::Int, n::Int,
        ::_TaskRecord{Kinds,G}, values::Tuple, shadows::S) where {C,Kinds,G,S<:Tuple}
    copies, results = Vector{S}(undef, n), Vector{G}(undef, n)
    Threads.threading_run(
        _ReplayedTask(plan, stack.data, base, values, shadows, copies, results, Val(Kinds)),
        false)
    _sum_private!(shadows, copies, Val(Kinds), Val(length(Kinds)))
    total = results[n]
    for k in (n - 1):-1:1
        total = accumulate_tangent(total, results[k])::G
    end
    return total
end

#=
 Emission
=#

function _loop_callees(args::Vector{Operand})::Vector{Operand}
    # The number of the task is only known by the task
    return Operand[Operand(_loop_task), args[1], Operand(1), args[3:end]...]
end
function _loop_arguments(s::_PassStmt, callees::Vector{Operand})
    return (_raw(resolve_val(s, callees[2])), _raws(_resolve_all(s, callees[4:end]))...,
        _raws(_shadows_of(s, callees))...)
end

function _record_type(s::_PassStmt, callees::Vector{Operand},
        kinds::Union{Nothing,Vector{Symbol}})::TypeRef
    return TypeRef(_TaskRecord{kinds === nothing ? nothing : Tuple(kinds),
        _tuple_type(_task_cotangents(s, callees))})
end
function _task_cotangents(s::_PassStmt, callees::Vector{Operand})::TypeList
    return _map_types(callees) do a
        _orig_activity(s, a) in (ACT_ACTIVE, ACT_MIXED) || return Nothing
        return cotangent_type(_orig_type(s, a).type)
    end
end

# The calls that `rewrite_calls!` leaves as they are
@noinline function _throw_unknown_loop(types::TypeRef)
    _params(types.type)[1] <: _ThreadsBody && throw(ArgumentError(
        "IRDiff does not support reverse mode over forward mode for a `Threads.@threads` loop. Use \
        `SecondOrder(AutoIRDiffForward(), AutoIRDiff())`."))
    throw(ArgumentError("IRDiff reverse mode cannot differentiate a `Threads.@threads` loop whose body is only \
        known when the program runs: `threading_run` is called with $(types.type)."))
end

function _augment_threads!(s::_FwdStmt, call::CallParts)
    ctx = s.ctx
    callees = _loop_callees(call.args)
    body = TypeRef(_params(_orig_type(s, call.args[1]).type)[1])
    reused = _check_loop(body, ctx.config, ctx.world)
    plan = get_or_compile_plan_by_type(_call_types(s, callees).type,
        Tuple(_orig_activity(s, a) for a in callees),
        _child_config(ctx.config, s.idx in ctx.analysis.aliased_calls,
            reused || s.idx in ctx.analysis.restore_calls); world = ctx.world)
    _put!(ctx.sub_plan_cache, s.idx, plan)
    T = plan.tape_type
    slot = add_slot!(s.b.tape_layout, T, :sub_tape)
    ctx.rule_tape_slots[s.idx] = TypedIndex(slot, T.type)
    # Tasks that use the same memory in turn cannot run together
    kinds = reused ? nothing :
            _shared_shadows(
        plan.sci, ActivityKind[_orig_activity(s, a) for a in callees], plan.has_overwrites,
        ctx.config, ctx.world)
    order_type = _record_type(s, callees, kinds)
    order_slot = add_slot!(s.b.tape_layout, order_type, :task_order)
    ctx.task_order_slots[s.idx] = order_slot
    stack = emit_get_stack!(s, slot, T)
    order = emit!(s,
        Expr(
            :call, _record_tasks!, _closure(plan.fwds_mc), stack, plan.tape_layout,
            order_type.type, reused,
            _raw(resolve_val(s, call.args[2])), _loop_arguments(s, callees)...), order_type)
    emit_push!(s, order_slot, order_type, Operand(order))
    _set_value!(s, emit!(s, Expr(:call, Returns(nothing)), s.typ))
    plan.has_overwrites && (s.b.has_overwrites = true)
    return nothing
end

function _reverse_threads!(
        s::_RevStmt, call::CallParts, @nospecialize(plan::CompiledADPlan))
    callees = _loop_callees(call.args)
    grad_types = _task_cotangents(s, callees)
    order_slot = s.ctx.task_order_slots[s.idx]
    order = emit_pop!(s, order_slot, s.b.tape_layout.slots[order_slot].eltype)
    slot, T = s.ctx.rule_tape_slots[s.idx]
    stack = emit_get_stack!(s, slot, TypeRef(T))
    grads = emit!(s,
        Expr(:call, _replay_tasks!, _closure(plan.rev_mc), stack, order,
            _loop_arguments(s, callees)...),
        TypeRef(Tuple{_raw_types(grad_types)...}))
    for (k, a) in enumerate(callees)
        grad_types[k].type === Nothing && continue
        accum_adj!(s, a, Operand(emit_getfield!(s, Operand(grads), k, grad_types[k])))
    end
    return nothing
end

#=
 What the body of the loop may do
=#

const _ATOMIC_EXCHANGES = _functions([getfield(Core, name)
                                      for name in (
                                              :swapfield!, :replacefield!, :setfieldonce!,
                                              :memoryrefswap!, :memoryrefreplace!,
                                              :memoryrefsetonce!, :swapglobal!, :replaceglobal!)
                                      if isdefined(Core, name)])
const _LOCK_CALLS = _functions([lock, unlock, trylock])
const _Synchronization = Union{
    Base.AbstractLock,Base.GenericCondition,Base.Semaphore,Base.Event,
    Base.OncePerThread}

struct _LoopInspection
    config::IRDiffConfig
    world::UInt
    seen::Vector{TypeRef}
    reused::Base.RefValue{Bool}     # `threadid()` is called: tasks may use the same memory in turn
end

# Refuses the loops whose derivative depends on an order that is not recorded. Returns whether several tasks may use the
# same memory one after the other: what a task overwrites must then be put back for the previous one.
function _check_loop(body::TypeRef, config::IRDiffConfig, world::UInt)::Bool
    signature = TypeRef(Tuple{body.type,Int})
    _refuse_shared_variable(signature, config, world)
    c = _LoopInspection(config, world, TypeRef[], Ref(false))
    _inspect_function!(c, signature)
    return c.reused[]
end
@noinline function _throw_synchronization(what::String)
    throw(ArgumentError("IRDiff reverse mode cannot differentiate a `Threads.@threads` loop that uses $what: the \
derivative depends on the order of the tasks, which is not recorded. Write the result of each iteration, or of each \
group of iterations, in its own element of an array, and reduce this array after the loop. `AutoIRDiffForward()` \
supports a `SpinLock`."))
end

function _inspect_function!(c::_LoopInspection, signature::TypeRef)
    any(s -> s.type === signature.type, c.seen) && return nothing
    push!(c.seen, signature)
    _, sci, _ = capture_structured_ir_by_type(signature.type, c.config; world = c.world)
    arg_types = _map_types(widen_type, sci.argtypes)
    ssa_types = _collect_ssa_types(sci)
    defs = _collect_defs!(Dict{Int,Statement}(), sci.entry)
    for id in sort!(collect(keys(defs)))
        _inspect_statement!(c, defs[id], arg_types, ssa_types)
    end
    return nothing
end
function _inspect_statement!(
        c::_LoopInspection, @nospecialize(stmt::Statement), arg_types::TypeList, ssa_types)
    stmt isa Expr || return nothing
    if stmt.head === :foreigncall
        _foreigncall_name(stmt) === :jl_threadid && (c.reused[] = true)
        return nothing
    end
    stmt.head === :call || stmt.head === :invoke || return nothing
    call = _extract_call(stmt)
    f, args = call.fn, call.args
    types = _map_types(a -> widen_type(_orig_type(a, arg_types, ssa_types).type), args)
    for T in types
        T.type <: _Synchronization && T.type !== Union{} &&
            _throw_synchronization(T.type isa DataType ?
                                   "a `$(nameof(T.type::DataType))`" : "a lock")
    end
    f in _LOCK_CALLS && _throw_synchronization("a lock")
    f.f === put! && _throw_synchronization("`put!`")
    f in _ATOMIC_EXCHANGES && _throw_synchronization("an atomic exchange (`$(f.f)`)")
    # A flag or a turn that a task waits for. A counter that the tasks only increase has no such read.
    f.f === Core.getfield && length(args) >= 3 &&
        _symbol_name(_raw(args[3])) in (:acquire, :sequentially_consistent) &&
        _throw_synchronization("an atomic read")
    f.f === Threads.threadid && (c.reused[] = true)
    (f.f isa Core.Builtin || f.f isa Core.IntrinsicFunction || is_inactive_call(stmt)) &&
        return nothing
    F = f.f === nothing ?
        TypeRef(widen_type(_orig_type(call.callee, arg_types, ssa_types).type)) :
        TypeRef(Core.Typeof(f.f))
    F.type <: Base.OncePerThread && F.type !== Union{} &&
        _throw_synchronization("a `OncePerThread`")
    called = TypeRef(Tuple{F.type,_raw_types(types)...})
    if !Base.isdispatchtuple(called.type)
        # The function called is not known: it may use `threadid()`
        c.reused[] = true
        return nothing
    end
    # The precision of a `BigFloat` is in a `OncePerThread`
    _is_library_type(F) && all(T -> T.type <: Number, types) && return nothing
    # Julia and its libraries do not synchronize the tasks of the user by themselves
    if _is_library_type(F) && _activity(F.type) == ACT_CONST &&
       !any(T -> T.type <: Function || _activity(T.type) != ACT_CONST, types)
        return nothing
    end
    f.f === nothing ||
        _safe_resolve_call_rule(f, TypeRef(_tuple_type(types)), c.config) === :recurse ||
        return nothing
    return _inspect_function!(c, called)
end
