#=============================================================================
 OhMyThreads

 The rules of `tmapreduce`, `tmap`, `tmap!` and `tforeach`. The other functions of the same kind (`treduce`, `treducemap`,
 `tcollect`, `tmap` with a type, and the macro `@tasks`) call them.

 The tasks are those of OhMyThreads, started by it with the scheduler of the program, and each of them works on the elements that
 it would have had. In forward mode it computes the values and the derivatives together. In reverse mode, the forward pass of
 each chunk has a tape of its own, and the chunks are reversed at the same time too:
 - each element of the arrays belongs to one chunk, which adds to its shadow directly;
 - all the chunks read what the function captures: each one adds to a private copy of its shadow, and the copies are summed
   after the tasks;
 - when the function writes in what it captures, or uses `threadid()`, or when two chunks may use the same memory (the same
   vector twice in the array, views that overlap), the chunks are reversed one after the other.
 `f` and `op` run once, whatever the derivative asked.
=============================================================================#
module IRDiffOhMyThreadsExt

using IRDiff
using LinearAlgebra: Adjoint, Transpose
using OhMyThreads: OhMyThreads, tmap, tmap!, tmapreduce, tforeach, Scheduler,
                   SerialScheduler,
                   DynamicScheduler, StaticScheduler, GreedyScheduler, WithTaskIndex
using IRDiff: ReverseConfig, IRDiffConfig, CalledRecord, ACT_CONST, ACT_ACTIVE,
              ACT_DUPLICATED,
              by_value, must_restore, result_shadow, called_plan, record_call, replay_call,
              argument_activity, passed_shadow, private_shadow, add_shadow!, add_cotangent,
              called_effects, called_derivative, full_tangents, directions, from_directions,
              make_shadow, is_inactive_type, zero_tangent, SimilarCall

const OMT = OhMyThreads.Implementation
const _Internals = OMT.ChunkSplitters.Internals
# Ranges of indices, and views of an array
const _IndexChunks = Union{
    _Internals.IndexChunks,_Internals.Enumerate{<:_Internals.IndexChunks}}
const _ViewChunks = _Internals.ViewChunks{<:AbstractArray}
const _Chunks = Union{_IndexChunks,_ViewChunks}
const _Input = Union{AbstractArray,_Chunks}
const _Parallel = Union{typeof(tmap),typeof(tmap!),typeof(tmapreduce),typeof(tforeach)}

#=
 The calls. `Core.kwcall(kw, tmap, f, A)` is the call with keyword arguments: the other arguments come after two more.
=#

struct _Call{G,K<:NamedTuple,A<:Tuple}
    g::G
    kw::K
    args::A
    offset::Int
end
_call(g::_Parallel, args::Tuple) = _Call(g, (;), args, 0)
_call(::typeof(Core.kwcall), args::Tuple) = _Call(args[2], args[1], args[3:end], 2)
_own(c::_Call, xs::Tuple) = xs[(c.offset + 1):end]

const _MapArgs = Tuple{Any,_Input,Vararg{AbstractArray}}
const _FillArgs = Tuple{Any,AbstractArray,AbstractArray,Vararg{AbstractArray}}
const _ReduceArgs = Tuple{Any,Any,_Input,Vararg{AbstractArray}}
const _KW = NamedTuple
const _Signatures = (
    (typeof(tmap), _MapArgs, Tuple{_KW,typeof(tmap),Any,_Input,Vararg{AbstractArray}}),
    (typeof(tforeach), _MapArgs,
        Tuple{_KW,typeof(tforeach),Any,_Input,Vararg{AbstractArray}}),
    (typeof(tmap!), _FillArgs,
        Tuple{_KW,typeof(tmap!),Any,AbstractArray,AbstractArray,Vararg{AbstractArray}}),
    (typeof(tmapreduce), _ReduceArgs,
        Tuple{_KW,typeof(tmapreduce),Any,Any,_Input,Vararg{AbstractArray}}))

# What the tasks run: ordinary functions, which IRDiff differentiates. `task` is the number of the task, for `WithTaskIndex`.
_map_chunk(task::Int, f::F, xs::Vararg{Any,N}) where {F,N} = map(_in_task(f, task), xs...)
function _reduce_chunk(task::Int, f::F, op::O, xs::Vararg{Any,N}) where {F,O,N}
    return mapreduce(_in_task(f, task), op, xs...)
end
function _reduce_chunk_from(
        task::Int, f::F, op::O, init, xs::Vararg{Any,N}) where {F,O,N}
    return mapreduce(_in_task(f, task), op, xs...; init)
end
function _fill_chunk!(task::Int, f::F, out, xs::Vararg{Any,N}) where {F,N}
    g = _in_task(f, task)
    for k in 1:min(length(out), map(length, xs)...)
        out[k] = g(map(x -> x[k], xs)...)
    end
    return nothing
end
function _foreach_chunk(task::Int, f::F, xs::Vararg{Any,N}) where {F,N}
    g = _in_task(f, task)
    for k in 1:min(map(length, xs)...)
        g(map(x -> x[k], xs)...)
    end
    return nothing
end
struct _InTask{F} <: Function
    f::F
    task::Int
end
@inline (g::_InTask)(xs::Vararg{Any,N}) where {N} = g.f(g.task, xs...)
@inline _in_task(f, task::Int) = f
@inline _in_task(f::WithTaskIndex, task::Int) = _InTask(f.f, task)
_combine(::Int, op::O, parts) where {O} = reduce(op, parts)
_combine_from(::Int, op::O, init, parts) where {O} = reduce(op, parts; init)

# What these functions modify depends on `f`
_vector(::Type{A}) where {A} = Vector{eltype(A)}
_vector(::Type{A}) where {A<:_Chunks} = Vector{_element_type(A)}
function _element_type(::Type{<:_Internals.IndexChunks{T,C,S}}) where {T,C,S}
    S === OMT.Consecutive ?
    UnitRange{Int} :
    StepRange{Int,Int}
end
_element_type(::Type{<:_Internals.Enumerate{A}}) where {A} = Tuple{Int,_element_type(A)}
function _element_type(::Type{<:_Internals.ViewChunks{T,C,S}}) where {T,C,S}
    I = S === OMT.Consecutive ? UnitRange{Int} : StepRange{Int,Int}
    return Base.promote_op(view, T, I)
end
_code(::Type{typeof(tmap)}, F, As...) = Tuple{typeof(_map_chunk),Int,F,map(_vector, As)...}
function _code(::Type{typeof(tforeach)}, F, As...)
    return Tuple{typeof(_foreach_chunk),Int,F,map(_vector, As)...}
end
function _code(::Type{typeof(tmap!)}, F, Out, As...)
    Tuple{
        typeof(_fill_chunk!),Int,F,Out,map(_vector, As)...}
end
function _code(::Type{typeof(tmapreduce)}, F, Op, As...)
    Tuple{
        typeof(_reduce_chunk),Int,F,Op,map(_vector, As)...}
end
for (G, Args, KwArgs) in _Signatures
    @eval function IRDiff.behaves_like(::$G, ::Type{T}) where {T<:$Args}
        return SimilarCall(_code($G, T.parameters...), 0, eachindex(T.parameters)...)
    end
    @eval function IRDiff.behaves_like(::typeof(Core.kwcall), ::Type{T}) where {T<:$KwArgs}
        ps = T.parameters[3:end]
        return SimilarCall(_code($G, ps...), 0, (eachindex(ps) .+ 2)...)
    end
end

#=
 The chunks
=#

function _scheduler(kw::NamedTuple)::Scheduler
    given = get(kw, :scheduler, OMT.NotGiven())
    others = Base.structdiff(kw, NamedTuple{(:scheduler, :init, :outputtype)})
    return OMT._scheduler_from_userinput(given; others...)
end
_has_init(kw::NamedTuple) = haskey(kw, :init) && !(kw.init isa OMT.NotGiven)

# `parts`: the positions of the elements of each chunk, `nothing` for a loop in the calling task. `single`: OhMyThreads gives
# one element to each task.
struct _Split
    parts::Union{Nothing,Vector{Any}}
    single::Bool
    scheduler::Scheduler          # starts one task per chunk
end
function _split(s::Scheduler, A::_Input)::_Split
    (s isa SerialScheduler || !OMT.has_multiple_chunks(s, A)) &&
        return _Split(nothing, false, s)
    n = length(A)
    if A isa _Chunks ||
       s isa Union{DynamicScheduler,StaticScheduler,GreedyScheduler} &&
       !OMT.chunking_enabled(s)
        return _Split(Any[k:k for k in 1:n], true, _one_task_each(s))
    end
    # The schedulers with teams of tasks choose their chunks themselves
    parts = OMT.chunking_enabled(s) ? OMT._index_chunks(s, 1:n) :
            OhMyThreads.index_chunks(1:n; n = min(n, _team_chunks(s)))
    return _Split(Any[p for p in parts], false, _one_task_each(s))
end
function _one_task_each(s::DynamicScheduler)
    DynamicScheduler(;
        threadpool = OMT.get_threadpool(s), chunking = false)
end
_one_task_each(::StaticScheduler) = StaticScheduler(; chunking = false)
_one_task_each(s::GreedyScheduler) = GreedyScheduler(; ntasks = s.ntasks, chunking = false)
_one_task_each(s::Scheduler) = s
_team_chunks(::Scheduler) = Threads.nthreads()

# `work(task, i)`, where `task` is the number that `WithTaskIndex` gives
function _run_tasks(work::F, split::_Split, n::Int) where {F}
    split.parts === nothing || n == 1 ? foreach(i -> work(i, i), 1:n) :
    tforeach(WithTaskIndex(work), 1:n; scheduler = split.scheduler)
    return nothing
end

# The errors of OhMyThreads
function _check(c::_Call, scheduler::Scheduler, fs::Tuple, As::Tuple)
    if c.g === tmap && (scheduler isa GreedyScheduler ||
        OMT.chunking_enabled(scheduler) && OMT.has_chunksplit(scheduler) &&
        !(OMT.chunksplit(scheduler) isa OMT.Consecutive))
        c.g(c.args...; c.kw...)
    end
    scheduler isa SerialScheduler && return nothing
    length(As) > 1 && OMT.check_all_have_same_indices(As)
    OMT.throw_if_boxed_captures(fs...)
    return nothing
end

#=
 The arrays, with their shadows. Every function here works on one lane, or on all of them (see `called_functions.jl`).
=#

# Arrays that a chunk can view. The elements of `eachcol(X)`, or of a vector of vectors, share the memory of their shadows with
# the array itself.
function _elements(A::_Input, active::Bool)
    A isa _Chunks && return collect(A)
    A isa Union{Array,AbstractRange} && !(active && A isa AbstractRange) && return A
    active && eltype(A) <: Number &&
        !(A isa Union{AbstractRange,IRDiff.PartialMatrix} || isbits(A)) && return A
    return collect(A)
end
_shadow_elements(::_IndexChunks, _) = nothing
function _shadow_elements(A::_ViewChunks, dA)
    dA === nothing ? nothing :
    map(v -> view(_collection(dA), parentindices(v)...), collect(A))
end
_collection(dA::Base.RefValue) = dA[].collection
_collection(dA) = dA.collection
function _shadow_elements(A, dA)
    dA === nothing && return nothing
    dA isa Array || eltype(A) <: Number ? dA : [dA[i] for i in eachindex(dA)]
end
function _part(A, part)
    (A === nothing || part === nothing) && return A
    A isa AbstractRange && return A[part]
    return view(_from_one(A), part)
end
# Positions start from 1, whatever the axes
_from_one(A::AbstractArray) = Base.has_offset_axes(A) ? reshape(A, length(A)) : A

struct _Arrays{A<:Tuple,D<:Tuple}
    values::A         # one tuple per lane
    shadows::D
    apart::Bool       # two positions of an array never use the same memory of its shadow
end
function _arrays(As::Tuple, dAs::Tuple)
    active = map((A, d) -> !(d === nothing || A isa _IndexChunks), As[1], dAs[1])
    # The tangent of a chunk of `x` is that of `x`
    values = map(As) do lane
        map(lane, As[1], active) do A, first, d
            A === nothing || first isa _IndexChunks && A !== first ? nothing :
            _elements(A, d)
        end
    end
    return _Arrays(values, map(dAs) do lane
            map(_shadow_elements, As[1], lane)
        end, all(_apart, dAs[1]))
end
_parts(lanes::Tuple, part) = map(lane -> map(A -> _part(A, part), lane), lanes)

#=
 Memory that several chunks use. Two of them must not add to the same derivative at the same time, and a private copy of a
 shadow must not hide what the chunk writes in the same memory through another argument.
=#

# Whether two positions of an array always have different memory, from its type alone
_apart(::Union{Nothing,_IndexChunks}) = true
_apart(::AbstractArray) = false
_apart(::Array{T}) where {T} = isbitstype(T) || Base.isbitsunion(T)
function _apart(A::Union{Adjoint,Transpose,Base.ReshapedArray,PermutedDimsArray,Slices})
    _apart(parent(A))
end
function _apart(A::SubArray)
    _apart(parent(A)) && all(
        i -> i isa Union{Integer,AbstractRange}, parentindices(A))
end
_apart(A::Base.RefValue) = _apart(A[])
_apart(A::_ViewChunks) = _apart(A.collection)

# The memory that a value reaches, as intervals of addresses with the number of their owner
struct _Zone
    first::UInt
    last::UInt
    owner::Int
end
function _zones!(zones::Vector{_Zone}, seen::IdDict{Any,Nothing}, x, owner::Int)
    (x isa Union{Type,Module,Symbol,String} || isbits(x)) && return nothing
    if ismutable(x)
        haskey(seen, x) && return nothing
        seen[x] = nothing
    end
    if x isa Union{Array,Memory}
        isempty(x) && return nothing
        _zone!(zones, pointer(x), sizeof(x), owner)
        eltype(x) <: Union{Type,Module,Symbol,String} || isbitstype(eltype(x)) ||
            Base.isbitsunion(eltype(x)) || _zones_inside!(zones, seen, x, owner)
    elseif x isa SubArray && x isa StridedArray && parent(x) isa Array
        isempty(x) && return nothing
        spans = map((n, s) -> (n - 1) * s * Base.elsize(x), size(x), strides(x))
        start = pointer(x) + sum(d -> min(d, 0), spans; init = 0)
        _zone!(zones, start, sum(abs, spans; init = 0) + Base.elsize(x), owner)
        isbitstype(eltype(x)) || Base.isbitsunion(eltype(x)) ||
            _zones_inside!(zones, seen, x, owner)
    else
        ismutable(x) && _zone!(zones, pointer_from_objref(x), sizeof(x), owner)
        for k in 1:nfields(x)
            isdefined(x, k) && _zones!(zones, seen, getfield(x, k), owner)
        end
    end
    return nothing
end
function _zones_inside!(zones, seen, A, owner::Int)
    for k in eachindex(A)
        isassigned(A, k) && _zones!(zones, seen, A[k], owner)
    end
end
function _zone!(zones, start::Ptr, bytes::Int, owner::Int)
    bytes > 0 && push!(zones, _Zone(UInt(start), UInt(start) + UInt(bytes - 1), owner))
    return nothing
end
"Whether two of the values may use the same memory."
function _overlap(xs)::Bool
    zones = _Zone[]
    GC.@preserve xs begin
        for (owner, x) in enumerate(xs)
            _zones!(zones, IdDict{Any,Nothing}(), x, owner)
        end
    end
    sort!(zones; by = z -> z.first)
    # The zone that ends last among those seen, and the one that ends last among those of the other owners
    last, other = _Zone(0, 0, 0), _Zone(0, 0, 0)
    for z in zones
        rival = z.owner == last.owner ? other : last
        rival.owner != 0 && rival.last >= z.first && return true
        if z.owner == last.owner
            z.last > last.last && (last = z)
        elseif z.last > last.last
            last, other = z, last
        elseif z.last > other.last
            other = z
        end
    end
    return false
end
function _chunks_overlap(arrays::_Arrays, parts)::Bool
    parts === nothing && return false
    given = unique(objectid, Any[d for d in arrays.shadows[1] if d !== nothing])
    length(given) > 1 && _overlap(given) && return true
    arrays.apart && return false
    return _overlap(Any[_parts(arrays.shadows[1:1], part)[1] for part in parts])
end

#=
 Reverse mode: the forward pass
=#

# The shadows of what the functions capture, for the chunks that use them in turn
struct _Slot
    id::Int
    shadows::Tuple         # one tuple per lane
end
mutable struct _Slots
    const lock::ReentrantLock
    const new::Any         # makes the shadows of a slot
    const free::Vector{_Slot}
    const all::Vector{_Slot}
end
_Slots(new) = _Slots(ReentrantLock(), new, _Slot[], _Slot[])
function _take!(s::_Slots)::_Slot
    slot = lock(() -> isempty(s.free) ? nothing : pop!(s.free), s.lock)
    slot === nothing || return slot
    shadows = s.new()
    return lock(s.lock) do
        push!(s.all, _Slot(length(s.all) + 1, shadows))[end]
    end
end
_give_back!(s::_Slots, slot::_Slot) = (lock(() -> push!(s.free, slot), s.lock); nothing)

struct _Chunk
    record::CalledRecord
    slot::Int
    task::Task
    order::Int
end

# The chunks of one call
struct _Run
    outer::Union{Nothing,IRDiffConfig}
    split::_Split
    code::Any                             # the function that the chunks run
    plan::Any
    common::Tuple                         # what all the chunks receive (functions, `init`), one tuple per lane
    activities::Tuple
    slots::_Slots
    private::Bool                         # the slots hold private shadows
    in_turn::Bool
    chunks::Vector{_Chunk}
end

# `common`, `dcommon`: the functions, and the values, that all the chunks receive, with their shadows. `arrays`: those that
# they share out.
function _record(outer, config::ReverseConfig, split::_Split, code, common::Tuple,
        dcommon::Tuple, acts::Tuple, arrays::_Arrays)::_Run
    parts = split.parts
    xs = (
        1, common[1]...,
        _parts(arrays.values[1:1], parts === nothing ? nothing : parts[1])[1]...)
    array_acts = map(d -> d === nothing ? ACT_CONST : ACT_DUPLICATED, arrays.shadows[1])
    effects = called_effects(config, Tuple{typeof(code),map(Core.Typeof, xs)...})
    m = length(acts)
    writes_elements = any(>(m + 1), effects.written)
    # The chunk may read through what `f` captures what it has just written in an element, or the other way
    through = writes_elements && _overlap(Any[dcommon[1], arrays.shadows[1]])
    writes = through || any(k -> k + 1 in effects.written, 1:m)
    plan = called_plan(
        config, code, xs, (ACT_CONST, ACT_CONST, acts..., array_acts...);
        aliased = !isempty(effects.written), restore = must_restore(config))
    # What `f` writes must reach the shadow that the program uses
    slots = _Slots(writes ?
                   () -> map(lane -> map(passed_shadow, lane, acts), dcommon) :
                   () -> map(_ -> map(private_shadow, common[1], acts), dcommon))
    n = parts === nothing ? 1 : length(parts)
    # One slot per chunk: the reverse passes are then independent, and the sums always rounded in the same way. With one task per
    # element there may be too many of them: the tasks take the slots that others have left.
    split.single || for c in 1:n
        push!(slots.all, _Slot(c, slots.new()))
    end
    chunks = Vector{_Chunk}(undef, n)
    started = Threads.Atomic{Int}(0)
    _run_tasks(split, n) do task, c
        part = parts === nothing ? nothing : parts[c]
        slot = split.single ? _take!(slots) : slots.all[c]
        order = Threads.atomic_add!(started, 1)
        first_x = ntuple(lane -> (lane == 1 ? task : nothing,), length(common))
        first_dx = map(_ -> (nothing,), common)
        record = record_call(outer, plan, code,
            _join(first_x, common, _parts(arrays.values, part)),
            _join(first_dx, slot.shadows, _parts(arrays.shadows, part)))
        chunks[c] = _Chunk(record, slot.id, current_task(), order)
        split.single && _give_back!(slots, slot)
        nothing
    end
    return _Run(outer, split, code, plan, common, acts, slots, !writes,
        writes || effects.in_turn || _chunks_overlap(arrays, parts), chunks)
end
_join(lanes::Tuple...) = map((xs...) -> foldl((x, y) -> (x..., y...), xs), lanes...)
_results(run::_Run, lane::Int) = Any[c.record.ys[lane] for c in run.chunks]

# The chunks that share a task or a slot use the same memory in turn, in the forward pass: their reverse passes follow each other,
# from the last one
function _groups(run::_Run)::Vector{Vector{Int}}
    n = length(run.chunks)
    group = collect(1:n)
    find(i) = (
    while group[i] != i
        i = group[i] = group[group[i]]
    end;
    i)
    owners = IdDict{Any,Int}()
    for (i, c) in enumerate(run.chunks), owner in (c.task, c.slot)
        j = get!(owners, run.in_turn ? :all : owner, i)
        group[find(i)] = find(j)
    end
    members = Dict{Int,Vector{Int}}()
    for i in 1:n
        push!(get!(() -> Int[], members, find(i)), i)
    end
    groups = [members[k] for k in sort!(collect(keys(members)))]
    foreach(g -> sort!(g; by = i -> -run.chunks[i].order), groups)
    return groups
end

# `seed(c)`: the cotangents of the result of the chunk `c`, one per lane. `dcommon` receives the derivative of what the chunks
# capture. Gives the cotangents of the common arguments passed by value, one tuple per lane.
function _replay!(run::_Run, dcommon::Tuple, seed::F) where {F}
    m = length(run.activities)
    totals = Vector{Any}(undef, length(run.chunks))
    groups = _groups(run)
    _run_tasks(run.split, length(groups)) do _, g
        for i in groups[g]
            grads = replay_call(
                run.outer, run.plan, run.code, run.chunks[i].record, seed(i))
            totals[i] = map(
                lane -> lane === nothing ? ntuple(_ -> nothing, m) : lane[2:(m + 1)], grads)
        end
        nothing
    end
    if run.private
        for slot in run.slots.all, (dxs, own) in zip(dcommon, slot.shadows)
            foreach(add_shadow!, dxs, own, run.activities)
        end
    end
    # Always in the same order: the sums are rounded in the same way at each execution
    return foldl((a, b) -> map((x, y) -> map(add_cotangent, x, y), a, b), totals)
end

#=
 Reverse mode: the rules
=#

# One call of a rule: what the reverse needs
mutable struct _Recorded
    const run::Union{Nothing,_Run}
    const reduced::Union{Nothing,_Run}    # the reduction of the results of the chunks
    const shadows::Tuple                  # those of the arguments, one tuple per lane (see `_shadows_of_values`)
end
IRDiff.EnzymeCore.EnzymeRules.inactive_type(::Type{_Recorded}) = true

function _acts(config::ReverseConfig, c::_Call, ks, dargs::Tuple)
    Tuple(argument_activity(
              by_value(
                  config, k + c.offset),
              c.args[k], dargs[k])
    for k in ks)
end
_pick(lanes::Tuple, ks) = map(lane -> Tuple(lane[k] for k in ks), lanes)
function _result_shadows(config::ReverseConfig, ys::Tuple)
    map(_ -> result_shadow(config, ys[1]), ys)
end

# An array without memory of its own, such as a `SVector`, is passed by value, and the shadow of a matrix that only stores a part
# of its entries, such as a `Symmetric`, cannot receive one entry: the chunks add to an ordinary array made for them
function _is_value_array(config::ReverseConfig, c::_Call, k::Int)
    by_value(config, k + c.offset) &&
        c.args[k] isa AbstractArray
end
_is_partial(c::_Call, k::Int, dA) = dA !== nothing && c.args[k] isa IRDiff.PartialMatrix
function _shadows_of_values(config::ReverseConfig, c::_Call, shadows::Tuple)
    return map(shadows) do lane
        ntuple(length(lane)) do k
            _is_value_array(config, c, k) || _is_partial(c, k, shadows[1][k]) ?
            zeros(eltype(c.args[k]), size(c.args[k])) : lane[k]
        end
    end
end

# Result, its shadow (one per lane), and what the reverse needs
function _forward_pass(outer, config::ReverseConfig, f, args::Tuple, shadows::Tuple)
    c = _call(f, args[1])
    own = map(a -> _own(c, a), args)
    down = _shadows_of_values(config, c, map(a -> _own(c, a), shadows))
    kws = c.offset == 0 ? map(_ -> (;), args) : map(first, args)
    return _forward_pass(c.g, outer, config, c, own, down, kws)
end

function _forward_pass(::typeof(tmap), outer, config, c::_Call, args, shadows, kws)
    ks = 2:length(c.args)
    As, dAs = _pick(args, ks), _pick(shadows, ks)
    scheduler = _scheduler(c.kw)
    _check(c, scheduler, (c.args[1],), As[1])
    split = isempty(As[1][1]) ? _Split(nothing, false, scheduler) :
            _split(scheduler, As[1][1])
    run = _record(outer, config, split, _map_chunk, _pick(args, 1:1), _pick(shadows, 1:1),
        _acts(config, c, 1:1, shadows[1]), _arrays(As, dAs))
    ys = ntuple(length(args)) do lane
        parts = _results(run, lane)
        split.parts === nothing && return parts[1]
        any(isnothing, parts) && return nothing
        y = reduce(vcat, identity.(parts))
        As[1][1] isa _Chunks ? y : reshape(y, size(As[1][1])...)
    end
    return ys, _result_shadows(config, ys), _Recorded(run, nothing, shadows)
end
function _reverse_pass(::typeof(tmap), config, c::_Call, kept::_Recorded, dys, args,
        shadows)
    run = kept.run::_Run
    first_of = cumsum([0; map(length, _results(run, 1))])
    totals = _replay!(run,
        _pick(shadows, 1:1),
        i -> map(dys) do dy
            dy === nothing ? nothing :
            run.split.parts === nothing ? dy :
            vec(dy)[(first_of[i] + 1):first_of[i + 1]]
        end)
    return map(t -> (t..., map(_ -> nothing, c.args[2:end])...), totals), nothing
end

function _forward_pass(::typeof(tforeach), outer, config, c::_Call, args, shadows, kws)
    ks = 2:length(c.args)
    As, dAs = _pick(args, ks), _pick(shadows, ks)
    scheduler = _scheduler(c.kw)
    _check(c, scheduler, (c.args[1],), As[1])
    split = isempty(As[1][1]) ? _Split(nothing, false, scheduler) :
            _split(scheduler, As[1][1])
    run = _record(outer, config, split, _foreach_chunk, _pick(args, 1:1),
        _pick(shadows, 1:1), _acts(config, c, 1:1, shadows[1]), _arrays(As, dAs))
    none = map(_ -> nothing, args)
    return none, none, _Recorded(run, nothing, shadows)
end
function _forward_pass(::typeof(tmap!), outer, config, c::_Call, args, shadows, kws)
    ks = 3:length(c.args)
    As, dAs = _pick(args, ks), _pick(shadows, ks)
    outs, douts = map(a -> a[2], args), map(a -> a[2], shadows)
    scheduler = _scheduler(c.kw)
    _check(c, scheduler, (c.args[1],), (outs[1], As[1]...))
    split = isempty(outs[1]) ? _Split(nothing, false, scheduler) :
            _split(scheduler, eachindex(outs[1]))
    arrays = _arrays(As, dAs)
    arrays = _Arrays(map((o, a) -> (o, a...), outs, arrays.values),
        map((o, a) -> (o, a...), douts, arrays.shadows), arrays.apart && _apart(douts[1]))
    run = _record(outer, config, split, _fill_chunk!, _pick(args, 1:1),
        _pick(shadows, 1:1), _acts(config, c, 1:1, shadows[1]), arrays)
    return outs, douts, _Recorded(run, nothing, shadows)
end
function _reverse_pass(::Union{typeof(tmap!),typeof(tforeach)}, config, c::_Call,
        kept::_Recorded, dys, args, shadows)
    totals = _replay!(kept.run::_Run, _pick(shadows, 1:1), _ -> map(_ -> nothing, dys))
    return map(t -> (t..., map(_ -> nothing, c.args[2:end])...), totals), nothing
end

function _forward_pass(::typeof(tmapreduce), outer, config, c::_Call, args, shadows, kws)
    ks = 3:length(c.args)
    As, dAs = _pick(args, ks), _pick(shadows, ks)
    scheduler = _scheduler(c.kw)
    if isempty(As[1][1])
        y = c.g(c.args...; c.kw...)
        ys = (y, ntuple(k -> _init_lane(kws[k + 1]), length(args) - 1)...)
        return ys, _result_shadows(config, ys), _Recorded(nothing, nothing, shadows)
    end
    _check(c, scheduler, c.args[1:2], As[1])
    split = _split(scheduler, As[1][1])
    # As OhMyThreads: `init` starts the reduction of each chunk, or that of their results
    given = _has_init(c.kw)
    alone = split.parts === nothing
    in_chunks = given && (alone || !split.single && !(scheduler isa GreedyScheduler))
    inits = map(kw -> (_init_lane(kw),), kws)
    init_act = given && c.offset == 2 && by_value(config, 1) ? ACT_ACTIVE : ACT_CONST
    acts = _acts(config, c, 1:2, shadows[1])
    common, dcommon = _pick(args, 1:2), _pick(shadows, 1:2)
    none = map(_ -> (nothing,), args)
    run = in_chunks ?
          _record(outer, config, split, _reduce_chunk_from, _join(common, inits),
        _join(dcommon, none), (acts..., init_act), _arrays(As, dAs)) :
          _record(
        outer, config, split, _reduce_chunk, common, dcommon, acts, _arrays(As, dAs))
    alone && return _reduced(config, c, run, nothing, run, shadows)
    results = ntuple(length(args)) do lane
        parts = _results(run, lane)
        all(isnothing, parts) ? (nothing,) : (identity.(parts),)
    end
    dresults = map(
        _ -> (is_inactive_type(typeof(results[1][1])) ? nothing :
              make_shadow(results[1][1]),),
        args)
    serial = _Split(nothing, false, SerialScheduler())
    op, dop = _pick(args, 2:2), _pick(shadows, 2:2)
    reduced = given && !in_chunks ?
              _record(outer, config, serial, _combine_from, _join(op, inits),
        _join(dop, none), (acts[2], init_act), _Arrays(results, dresults, true)) :
              _record(
        outer, config, serial, _combine, op, dop, (acts[2],), _Arrays(
            results, dresults, true))
    return _reduced(config, c, run, reduced, reduced, shadows)
end
function _reduced(config, c::_Call, run::_Run, reduced, last::_Run, shadows::Tuple)
    ys = last.chunks[1].record.ys
    haskey(c.kw, :outputtype) && Core.typeassert(ys[1], c.kw.outputtype)
    # The shadow of the result is added to that of the reduction by the reverse pass
    return ys, _result_shadows(config, ys), _Recorded(run, reduced, shadows)
end
_init_lane(kw) = kw === nothing || !haskey(kw, :init) ? nothing : kw.init
function _reverse_pass(::typeof(tmapreduce), config, c::_Call, kept::_Recorded, dys, args,
        shadows)
    others = map(_ -> nothing, c.args[3:end])
    # The result was `init`
    kept.run === nothing && return map(_ -> (nothing, nothing, others...), dys), dys
    if kept.reduced === nothing
        totals = _replay!(kept.run, _pick(shadows, 1:2), _ -> dys)
        return map(t -> (t[1:2]..., others...), totals),
        map(t -> get(t, 3, nothing), totals)
    end
    last = _replay!(kept.reduced, _pick(shadows, 2:2), _ -> dys)
    dresults = map(s -> s[end], kept.reduced.chunks[1].record.shadows)
    totals = _replay!(kept.run, _pick(shadows, 1:2),
        i -> map(d -> d === nothing ? nothing : d[i], dresults))
    grads = map((t, l) -> (t[1], add_cotangent(t[2], l[1]), others...), totals, last)
    inits = map(
        (t, l) -> add_cotangent(get(t, 3, nothing), get(l, 2, nothing)), totals, last)
    return grads, inits
end

# The cotangents of all the arguments, one tuple per lane. `init` is a part of the keyword arguments.
function _backward_pass(
        config::ReverseConfig, f, dys::Tuple, kept::_Recorded, args::Tuple, shadows::Tuple)
    c = _call(f, args[1])
    given = map(a -> _own(c, a), shadows)
    grads, inits = _reverse_pass(
        c.g, config, c, kept, dys, map(a -> _own(c, a), args), kept.shadows)
    grads = map(grads, kept.shadows, given) do lane, ds, dxs
        ntuple(length(lane)) do k
            _is_partial(c, k, given[1][k]) && dxs[k] !== nothing &&
                IRDiff.accumulate_natural!(dxs[k], ds[k])
            _is_value_array(config, c, k) ? typeof(c.args[k])(Tuple(ds[k])) : lane[k]
        end
    end
    c.offset == 0 && return grads
    return ntuple(length(grads)) do lane
        d = inits === nothing ? nothing : inits[lane]
        kw = by_value(config, 1) && d !== nothing ? merge(c.kw, (; init = d)) : nothing
        (kw, nothing, grads[lane]...)
    end
end

for (G, Args, KwArgs) in _Signatures, (F, A) in ((G, Args), (typeof(Core.kwcall), KwArgs))
    @eval function IRDiff.augmented_rule(
            config::ReverseConfig, f::$F, args::$A, shadows::Tuple)
        ys, dys, kept = _forward_pass(nothing, config, f, (args,), (shadows,))
        return ys[1], dys[1], kept
    end
    @eval function IRDiff.reverse_rule(
            config::ReverseConfig, f::$F, dy, kept::_Recorded, args::$A, shadows::Tuple)
        return _backward_pass(config, f, (dy,), kept, (args,), (shadows,))[1]
    end
    # Forward mode around the reverse mode
    @eval function IRDiff.forward_rule(
            outer::IRDiffConfig, ::typeof(IRDiff.augmented_rule),
            xs::Tuple{ReverseConfig,$F,$A,Tuple}, dxs::Tuple)
        config, f, args, shadows = xs
        ys, dys, kept = _forward_pass(outer, config, f, _lanes(outer, args, dxs[3]),
            _lanes(outer, shadows, dxs[4]))
        lanes = map((a, b) -> (a, b, nothing), Base.tail(ys), Base.tail(dys))
        return (ys[1], dys[1], kept), _result_tangent(outer, lanes)
    end
    @eval function IRDiff.forward_rule(outer::IRDiffConfig, ::typeof(IRDiff.reverse_rule),
            xs::Tuple{ReverseConfig,$F,Any,_Recorded,$A,Tuple}, dxs::Tuple)
        config, f, dy, kept, args, shadows = xs
        ddy = full_tangents(outer, (dy,), (dxs[3],))[1]
        grads = _backward_pass(config, f, (dy, directions(outer, ddy)...), kept,
            _lanes(outer, args, dxs[5]), _lanes(outer, shadows, dxs[6]))
        return grads[1], _result_tangent(outer, Base.tail(grads))
    end
end
# A tuple of arguments, then its tuple of tangents in each direction
function _lanes(outer::IRDiffConfig, xs::Tuple, dxs)
    dxs === nothing && return (xs, ntuple(_ -> map(_ -> nothing, xs), outer.width)...)
    parts = outer.width == 1 || !(dxs isa IRDiff.TangentBatch) ? dxs :
            ntuple(k -> from_directions(outer, map(lane -> lane[k], dxs.vals)), length(xs))
    ds = map(d -> directions(outer, d), full_tangents(outer, xs, Tuple(parts)))
    return (xs, ntuple(b -> map(d -> d[b], ds), outer.width)...)
end
function _result_tangent(outer::IRDiffConfig, lanes::Tuple)
    ntuple(
        k -> from_directions(outer, map(lane -> lane[k], lanes)), length(lanes[1]))
end

#=
 Forward mode: OhMyThreads runs the function that gives the value and the derivative
=#

struct _WithTangent{D,A<:Tuple,DA<:Tuple}
    derivative::D
    values::A
    tangents::DA
end
@inline (w::_WithTangent)(k::Int) = w.derivative(
    map(A -> A[k], w.values), map(d -> _entry(d, k), w.tangents))
@inline (w::_WithTangent)(task::Int, k::Int) = w.derivative(
    (task, map(A -> A[k], w.values)...), (nothing, map(d -> _entry(d, k), w.tangents)...))
_inner_tangent(::Nothing) = nothing
_inner_tangent(df::WithTaskIndex) = df.f
_inner_tangent(df::IRDiff.TangentBatch) = IRDiff.TangentBatch(map(_inner_tangent, df.vals))
@inline _entry(::Nothing, k::Int) = nothing
@inline _entry(d, k::Int) = d[k]
@inline _entry(d::IRDiff.TangentBatch, k::Int) = IRDiff.TangentBatch(map(
    A -> A[k], d.vals))

function _with_tangent(config::IRDiffConfig, f, df, As::Tuple, dAs::Tuple)
    values = map(A -> A isa _Chunks ? collect(A) : _from_one(A), As)
    tangents = map(As, dAs) do A, d
        d === nothing || A isa _IndexChunks ? nothing :
        from_directions(
            config, map(
                x -> x isa _Chunks ? collect(x) : _from_one(x), directions(config, d)))
    end
    active = map(!isnothing, tangents)
    f isa WithTaskIndex && return WithTaskIndex(_WithTangent(
        called_derivative(config, f.f, _inner_tangent(df),
            Tuple{Int,map(eltype, values)...}, (false, active...)),
        values, tangents))
    return _WithTangent(
        called_derivative(config, f, df, Tuple{map(eltype, values)...}, active),
        values, tangents)
end

_direction(config::IRDiffConfig, x, d) = d
function _direction(config::IRDiffConfig, x, ::Nothing)
    is_inactive_type(typeof(x)) && return nothing
    return config.width == 1 ? zero_tangent(x) :
           IRDiff.zero_tangent_batch(Val(config.width), x)
end

function _pushforward(::typeof(tmap), config, c::_Call, args, dargs, dkw)
    As = args[2:end]
    scheduler = _scheduler(c.kw)
    _check(c, scheduler, (args[1],), As)
    A = As[1]
    if isempty(A)
        y = c.g(args...; c.kw...)
        return y, _direction(config, y, nothing)
    end
    split = _split(scheduler, A)
    g = _with_tangent(config, args[1], dargs[1], As, dargs[2:end])
    pairs = split.parts === nothing ? map(OMT.promise_task_local(g, 1), 1:length(A)) :
            A isa _Chunks ? tmap(g, 1:length(A); scheduler = split.scheduler) :
            tmap(g, 1:length(A); scheduler)
    shaped(v) = A isa _Chunks ? v : reshape(v, size(A)...)
    y = shaped(map(first, pairs))
    is_inactive_type(typeof(y)) && return y, nothing
    all(p -> p[2] === nothing, pairs) && return y, nothing
    ds = ntuple(config.width) do b
        shaped(map(p -> directions(config, _direction(config, p[1], p[2]))[b], pairs))
    end
    return y, from_directions(config, ds)
end
function _pushforward(::typeof(tmap!), config, c::_Call, args, dargs, dkw)
    out, As = args[2], args[3:end]
    scheduler = _scheduler(c.kw)
    _check(c, scheduler, (args[1],), (out, As...))
    g = _with_tangent(config, args[1], dargs[1], As, dargs[3:end])
    douts = map(d -> d === nothing ? nothing : _from_one(d), directions(config, dargs[2]))
    given = _from_one(out)
    function work(k, pair)
        y, dy = pair
        given[k] = y
        ds = directions(config, _direction(config, y, dy))
        foreach(douts, ds) do dout, d
            dout === nothing ? dy === nothing || IRDiff._check_const_write(d) :
            d === nothing || (dout[k] = d)
        end
        return nothing
    end
    n = min(length(out), map(length, As)...)
    if scheduler isa SerialScheduler
        first_task = OMT.promise_task_local(g, 1)
        foreach(k -> work(k, first_task(k)), 1:n)
    elseif g isa WithTaskIndex
        tforeach(WithTaskIndex((task, k) -> work(k, g.f(task, k))), 1:n; scheduler)
    else
        tforeach(k -> work(k, g(k)), 1:n; scheduler)
    end
    return out, dargs[2]
end
function _pushforward(::typeof(tforeach), config, c::_Call, args, dargs, dkw)
    As = args[2:end]
    scheduler = _scheduler(c.kw)
    _check(c, scheduler, (args[1],), As)
    isempty(As[1]) && return nothing, nothing
    g = _with_tangent(config, args[1], dargs[1], As, dargs[2:end])
    split = _split(scheduler, As[1])
    n = min(map(length, As)...)
    if split.parts === nothing
        foreach(OMT.promise_task_local(g, 1), 1:n)
    else
        tforeach(g, 1:n; scheduler = As[1] isa _Chunks ? split.scheduler : scheduler)
    end
    return nothing, nothing
end
function _pushforward(::typeof(tmapreduce), config, c::_Call, args, dargs, dkw)
    f, op, As = args[1], args[2], args[3:end]
    init, dinit = _init_lane(c.kw), dkw
    if isempty(As[1])
        return c.g(args...; c.kw...), dinit
    end
    scheduler = _scheduler(c.kw)
    _check(c, scheduler, (f, op), As)
    g = _with_tangent(config, f, dargs[1], As, dargs[3:end])
    split = _split(scheduler, As[1])
    reduce_pairs = _Reduction(config, op, dargs[2])
    complete(p) = (p[1], _direction(config, p[1], p[2]))
    first_pair = g isa WithTaskIndex ? WithTaskIndex((task, k) -> complete(g.f(task, k))) :
                 complete ∘ g
    kw = _has_init(c.kw) ? (; init = (init, _direction(config, init, dinit))) : (;)
    n = length(As[1])
    y, dy = split.parts === nothing ?
            mapreduce(
        OMT.promise_task_local(first_pair, 1), reduce_pairs, 1:n; kw...) :
            As[1] isa _Chunks ?
            tmapreduce(first_pair, reduce_pairs, 1:n; scheduler = split.scheduler, kw...) :
            tmapreduce(first_pair, reduce_pairs, 1:n; scheduler, kw...)
    haskey(c.kw, :outputtype) && Core.typeassert(y, c.kw.outputtype)
    return y, dy
end
struct _Reduction{O,D}
    config::IRDiffConfig
    op::O
    dop::D
end
@inline (r::_Reduction)((a, da)::Tuple, (b, db)::Tuple) = _reduce_pair(
    r, r.op, a, da, b, db)
const _Sum = Union{typeof(+),typeof(Base.add_sum)}
@inline function _reduce_pair(::_Reduction, ::_Sum, a::T, da::D, b::T,
        db::D) where {
        T<:AbstractFloat,D<:AbstractFloat}
    return (a + b, da + db)
end
@inline function _reduce_pair(::_Reduction, ::_Sum, a::T, da::D, b::T,
        db::D) where {
        T<:AbstractFloat,D<:IRDiff.TangentBatch{<:Any,<:AbstractFloat}}
    return (a + b, IRDiff.TangentBatch(map(+, da.vals, db.vals)))
end
function _reduce_pair(r::_Reduction, op, a, da, b, db)
    y, dy = IRDiff.forward_call(r.config, op, r.dop, (a, b), (da, db))
    return (y, _direction(r.config, y, dy))
end

for (G, Args, KwArgs) in _Signatures
    @eval function IRDiff.forward_rule(config::IRDiffConfig, g::$G, xs::$Args, dxs::Tuple)
        return _pushforward(
            g, config, _call(g, xs), xs, full_tangents(config, xs, dxs), nothing)
    end
    @eval function IRDiff.forward_rule(
            config::IRDiffConfig, g::typeof(Core.kwcall), xs::$KwArgs, dxs::Tuple)
        c = _call(g, xs)
        ds = full_tangents(config, xs, dxs)
        dinit = ds[1] === nothing || !_has_init(c.kw) ? nothing :
                from_directions(config, map(d -> d.init, directions(config, ds[1])))
        return _pushforward(c.g, config, c, c.args, ds[3:end], dinit)
    end
end

end
