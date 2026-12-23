#=============================================================================
 `Threads.@threads` in forward mode

 `@threads` puts its loop in a closure `body(tid)` and passes it to `Threads.threading_run`, which calls it from one
 task per thread and waits for them. The derivative keeps this function, with another body that computes the values and
 the tangents of `body(tid)` together. Each tangent is then written by the task that writes the value, at the same time
 and in the same place: a program without data race gives a derivative without data race. The scheduling, the number
 of calls and the exceptions are those of Julia.

 The plan of the body is compiled with the function that contains the loop, before any task starts (test/threads.jl).
=============================================================================#

struct _ThreadsBody{C,F,D}
    plan::C
    body::F
    tangent::D
end
@inline (b::_ThreadsBody)(tid::Int) = (b.plan(b.body, tid, b.tangent, nothing); nothing)

@inline function _run_threads(plan, body, tangent, static::Bool)
    return Threads.threading_run(_ThreadsBody(plan, body, tangent), static)
end

# The body is always called with an `Int`
function _forward_threads!(c::_FwdCall)
    b, T = c.b, c.types[1]
    signature = TypeRef(Tuple{T.type,Int})
    _refuse_shared_variable(signature, b.config, b.world)
    d = _emit_materialized!(b, c.block, c.e, c.args[1], T, c.ds[1])
    plan = FuncRef(_child_closure(b, signature.type, (true, false)))
    c.e.vals[SSAValue(c.idx)] = Operand(_emit!(c,
        Expr(:call, _run_threads, plan.f, _raw(c.vals[1]), _raw(d), _raw(c.vals[2])), c.typ))
    return nothing
end

# A variable of the function that the loop assigns, as in `s += x[i]`, is one box that all the tasks read and write:
# the value of the program already depends on the order of the tasks. A box that the loop only reads is safe.
function _refuse_shared_variable(signature::TypeRef, config::IRDiffConfig, world::UInt)
    name = _assigned_variable(signature, BitSet(1), config, world, TypeRef[])
    name === nothing ||
        throw(ArgumentError("IRDiff cannot differentiate a `Threads.@threads` loop that assigns \
`$name`, a variable of the function that contains it: all the tasks write it at the same time. Write the \
result of each iteration, or of each group of iterations, in its own element of an array, and reduce this \
array after the loop."))
    return nothing
end
# The first captured variable assigned by a call of `signature`, whose arguments `captured` are the closure of the loop
# or a part of it. Julia 1.13 puts the loop in a closure inside this closure, hence the calls. A box made during an
# iteration belongs to its task: the objects that the loop makes are not followed.
function _assigned_variable(signature::TypeRef, captured::BitSet, config::IRDiffConfig,
        world::UInt, seen::Vector{TypeRef})::Union{Nothing,Symbol}
    any(s -> s.type === signature.type, seen) && return nothing
    push!(seen, signature)
    _, sci, _ = capture_structured_ir_by_type(signature.type, config; world)
    arg_types = _map_types(widen_type, sci.argtypes)
    ssa_types = _collect_ssa_types(sci)
    defs = _collect_defs!(Dict{Int,Statement}(), sci.entry)
    names = Dict{Int,Symbol}()       # the parts of the closure, by statement
    function is_part(o)
        _raw(o) isa Argument ? _id(o) in captured :
        _raw(o) isa SSAValue && haskey(names, _id(o))
    end
    for id in sort!(collect(keys(defs)))
        call = _extract_call(defs[id])
        f, args = call.fn, call.args
        if f.f === Core.getfield
            is_part(args[1]) || continue
            T = _orig_type(args[1], arg_types, ssa_types)
            i = T.type <: Function ? _field_path(T, args) : UInt(0)
            i == 0 || (names[id] = _fieldnames(T.type)[Int(i)]::Symbol)
        elseif f.f === Core.setfield!
            _raw(args[1]) isa SSAValue && is_part(args[1]) &&
                _orig_type(args[1], arg_types, ssa_types).type === _BOX &&
                return names[_id(args[1])]
        elseif !(f.f isa Core.Builtin || f.f isa Core.IntrinsicFunction)
            # A loop inside this one is checked when its own body is
            f.f === Threads.threading_run && continue
            values = Operand[call.callee, args...]
            parts = BitSet(i
            for i in eachindex(values)
            if is_part(values[i]) &&
               _orig_type(values[i], arg_types, ssa_types).type <: Function)
            isempty(parts) && continue
            types = _map_types(a -> _orig_type(a, arg_types, ssa_types).type, args)
            pushfirst!(types.refs,
                f.f === nothing ?
                _orig_type(call.callee, arg_types, ssa_types) :
                TypeRef(Core.Typeof(f.f)))
            called = TypeRef(_tuple_type(types))
            Base.isdispatchtuple(called.type) || continue
            name = _assigned_variable(called, parts, config, world, seen)
            name === nothing || return name
        end
    end
    return nothing
end

#=
 Forward mode over the two passes of a loop differentiated in reverse mode (`reverse/threads.jl`): the closure of each
 task computes the values and the tangents, and the tangent of its tape is the tape at the same place of the tangent
 stack.
=#

@inline _tape_tangent(::Nothing, ::Int) = nothing
@inline _tape_tangent(stack::Stack, i::Int) = stack.data[i]
@inline _tape_tangent(stacks::TangentBatch, i::Int) = TangentBatch(map(
    s -> s.data[i], stacks.vals))
@inline _each_stack(::F, ::Nothing) where {F} = nothing
@inline _each_stack(f::F, stack::Stack) where {F} = (f(stack); nothing)
@inline _each_stack(f::F, stacks::TangentBatch) where {F} = (foreach(f, stacks.vals); nothing)

struct _ForwardTask{C,O,S,D,A<:Tuple,DA<:Tuple}
    closure::C
    plan::O
    stack::S
    tangent::D
    base::Int
    order::_TaskOrder
    args::A
    tangents::DA
end
@inline function (t::_ForwardTask)(tid::Int)
    _start_task!(t.order, tid)
    i = t.base + tid
    t.closure(t.plan, t.stack.data[i], _loop_task, t.args[1], tid, Base.tail(t.args)...,
        nothing, _tape_tangent(t.tangent, i), nothing, nothing, nothing, Base.tail(t.tangents)...)
    return nothing
end

@inline _halves(::Val{N}, args::Tuple) where {N} = (
    ntuple(i -> args[i], Val(N)), ntuple(i -> args[N + i], Val(N)))

function _record_forward_tasks!(closure, n_args::Val, plan, stack::Stack, tangent,
        layout::TapeLayout, ::Type{R}, by_start::Bool, static::Bool,
        args::Vararg{Any,M}) where {R<:_TaskRecord,M}
    n = Threads.threadpoolsize()
    base = _acquire_tapes!(stack, layout, n)
    _each_stack(s -> _acquire_tapes!(s, layout, n), tangent)
    order = _TaskOrder(n, by_start)
    xs, dxs = _halves(n_args, args)
    Threads.threading_run(
        _ForwardTask(closure, plan, stack, tangent, base, order, xs, dxs), static)
    return R(order.tasks)
end

@inline _add_tangents(a, b) = accumulate_tangent(a, b)
@inline _add_tangents(a::TangentBatch, b::TangentBatch) = TangentBatch(map(
    accumulate_tangent, a.vals, b.vals))
function _replay_forward_tasks!(closure, n_args::Val, plan, stack::Stack, tangent,
        record::_TaskRecord, args::Vararg{Any,M}) where {M}
    order = record.tasks
    xs, dxs = _halves(n_args, args)
    base = stack.ptr - length(order)
    function replay(tid)
        closure(
            plan, stack.data[base + tid], nothing, _loop_task, xs[1], tid, Base.tail(xs)...,
            nothing, _tape_tangent(tangent, base + tid), nothing, nothing, nothing, nothing,
            Base.tail(dxs)...)
    end
    total, dtotal = replay(order[end])
    for k in (length(order) - 1):-1:1
        y, dy = replay(order[k])
        total = accumulate_tangent(total, y)::typeof(total)
        dtotal = _add_tangents(dtotal, dy)::typeof(dtotal)
    end
    stack.ptr = base
    _each_stack(s -> (s.ptr = base), tangent)
    return (total, dtotal)
end

# The derivative of the plan of a task. A preparation made by `static_prep` holds a closure of another kind.
function _task_closure(b::FwdBuilder, plan::FuncRef, ds::Vector{Operand})::FuncRef
    plan.f isa Core.OpaqueClosure && return FuncRef(_opaque_plan(
        plan.f, _active_mask(Operand(nothing), ds), b.config;
        world = b.world, in_progress = b.in_progress).closure)
    F = TypeRef(typeof(plan.f))
    types = _params_from(_params(F.type)[2], 1)
    return FuncRef(_child_closure(b, Tuple{F.type,_raw_types(types)...},
        _active_mask(Operand(nothing), ds)))
end
function _forward_tasks!(c::_FwdCall)
    b, none = c.b, Operand(nothing)
    records = c.fn.f === _record_tasks!
    k = records ? 7 : 4                          # the first argument of `_loop_task`
    ds = _materialize_tangents!(c)
    # Tapes that only hold integers have no tangent, even if their stack has one
    tape = _is_fwd_inactive(_params(c.types[2].type)[1]) ? none : ds[2]
    # tape, cotangent of the result, `_loop_task`, body, `tid`, captured values
    task_ds = records ? Operand[tape, none, ds[k], none, ds[(k + 1):end]...] :
              Operand[tape, none, none, ds[k], none, ds[(k + 1):end]...]
    closure = _task_closure(b, FuncRef(_raw(c.args[1])), task_ds)
    helper = FuncRef(records ? _record_forward_tasks! : _replay_forward_tasks!)
    r = _emit!(c,
        Expr(:call, helper.f, closure.f, Val(length(ds) - k + 1), _raw(c.args[1]),
            _raw(c.vals[2]), _raw(tape), _raws(c.vals[3:end])..., _raws(ds[k:end])...),
        records ? c.typ : TypeRef(_closure_result_type(TypeRef(typeof(closure.f)))))
    if records
        c.e.vals[SSAValue(c.idx)] = Operand(r)
    else
        _unpack_result!(c, r)
    end
    return nothing
end
