#=============================================================================
 Kernels in reverse mode

 The forward pass of a kernel and its reverse pass are two kernels, launched one after the other. What the first one records
 stays in the memory of the device: each stack of the tape is an array, with a column of entries for each item. A kernel cannot
 make an array longer, so the number of entries is known before the launch. Without a loop, each record is made at most once.
 With one, the forward pass first runs on copies of the arrays that it writes, and only counts.

 Items that read the same entry of an array add to the same entry of its shadow: these sums are atomic.
=============================================================================#

struct KernelStack{E,D<:AbstractVector{E},C<:Union{Nothing,AbstractVector}}
    data::D
    count::C              # number of entries of each item, `nothing` for a single record, made at most once
    item::Int
    items::Int
    capacity::Int         # of each item. The entries beyond are counted, not written.
end
Adapt.@adapt_structure KernelStack

# The tapes of the calls of a function: they are used in the order of a stack, and follow each other in the same arrays
struct KernelSubtapes{S<:Tuple}
    stacks::S
end
Adapt.@adapt_structure KernelSubtapes

@inline _of_item(s::KernelStack, i::Int) = KernelStack(
    s.data, s.count, i, s.items, s.capacity)
@inline _of_item(s::KernelSubtapes, i::Int) = KernelSubtapes(_map_tuple(
    x -> _of_item(x, i), s.stacks))
@inline _tape_of_item(stacks::Tuple, i::Int) = Tape(_map_tuple(s -> _of_item(s, i), stacks))

@inline _stack_ptr(s::KernelStack)::Int = @inbounds s.count[s.item] % Int
@inline _set_ptr!(s::KernelStack{E,D,C}, n::Int) where {E,D,C} = (@inbounds s.count[s.item] = n %
                                                                                              eltype(C);
nothing)
@inline _place(s::KernelStack, k::Int) = (k - 1) * s.items + s.item
@inline function _write_entry!(s::KernelStack{E}, k::Int, x) where {E}
    k <= s.capacity && (@inbounds s.data[_place(s, k)] = convert(E, x))
    return nothing
end
@inline function push_tape!(s::KernelStack, x)
    k = _stack_ptr(s) + 1
    _set_ptr!(s, k)
    return _write_entry!(s, k, x)
end
@inline function pop_tape!(s::KernelStack)
    k = _stack_ptr(s)
    _set_ptr!(s, k - 1)
    return @inbounds s.data[_place(s, k)]
end
# A single record: its place is known, and it is only read back where it was made
const _SingleRecord{E,D<:AbstractVector{E}} = KernelStack{E,D,Nothing}
@inline push_tape!(s::_SingleRecord{E}, x) where {E} = (@inbounds s.data[s.item] = convert(
    E, x);
nothing)
@inline pop_tape!(s::_SingleRecord) = @inbounds s.data[s.item]
@inline peek_tape(s::_SingleRecord) = @inbounds s.data[s.item]
@inline peek_tape(s::KernelStack) = @inbounds s.data[_place(s, _stack_ptr(s))]
@inline sizehint_tape!(s::KernelStack, n::Int) = s
@inline function _advance_tape!(s::KernelStack, n::Int)::Int
    base = _stack_ptr(s)
    _set_ptr!(s, base + n)
    return base
end
@inline function _retreat_tape!(s::KernelStack, n::Int)::Int
    base = _stack_ptr(s) - n
    _set_ptr!(s, base)
    return base
end
@inline _tape_data(s::KernelStack) = s
@inline function _store_entry!(
        s::KernelStack, base::Int, lo::Int, iv::Int, st::Int, x)
    return _write_entry!(s, _entry_index(base, lo, iv, st), x)
end
@inline _load_entry(s::KernelStack, base::Int, n::Int, k::Int) = @inbounds s.data[_place(
    s, base + n - k)]

@inline _acquire_subtape!(s::KernelSubtapes, layout) = Tape(s.stacks)
@inline pop_tape!(s::KernelSubtapes) = Tape(s.stacks)
@inline sizehint_tape!(s::KernelSubtapes, n::Int) = s
@inline _advance_tape!(::KernelSubtapes, n::Int)::Int = 0
@inline _retreat_tape!(::KernelSubtapes, n::Int)::Int = 0
@inline _tape_data(s::KernelSubtapes) = s
@inline _load_entry(s::KernelSubtapes, base::Int, n::Int, k::Int) = Tape(s.stacks)

"""
    kernel_tape(allocate, T, items, capacities) -> Tuple

The stacks of a tape of type `T` for the items of a launch. `allocate(E, n)` gives an array of the back end. Without `capacities` they
only count. `fixed`: nothing is recorded in a loop.
"""
function kernel_tape(allocate::F, ::Type{Tape{S}}, items::Int, capacities,
        fixed::Bool = false) where {F,S}
    return ntuple(fieldcount(S)) do k
        E = eltype(fieldtype(fieldtype(S, k), :data))
        capacity = capacities === nothing ? nothing : capacities[k]
        E <: Tape && return KernelSubtapes(kernel_tape(allocate, E, items, capacity))
        isbitstype(E) || throw(ArgumentError(
            "IRDiff cannot differentiate this kernel in reverse mode: a value of type `$E` cannot be kept on the device."))
        n = capacity === nothing ? 0 : capacity::Int
        data = allocate(E, n * items)
        fixed && n <= 1 ? KernelStack(data, nothing, 0, items, n) :
        KernelStack(data, fill!(allocate(Int32, items), 0), 0, items, n)
    end
end
"The largest number of entries of an item, for each stack."
tape_counts(stacks::Tuple) = map(tape_counts, stacks)
tape_counts(s::KernelSubtapes) = tape_counts(s.stacks)
tape_counts(s::KernelStack) = Int(maximum(s.count))
_fits_in(counts::Int, capacity::Int) = counts <= capacity
_fits_in(counts::Tuple, capacities::Tuple) = all(map(_fits_in, counts, capacities))

# The number of entries of each stack, `nothing` if it must be counted: when something is recorded in a loop
function _tape_capacities(src::Core.CodeInfo, ::Type{Tape{S}}) where {S}
    any(T -> eltype(fieldtype(T, :data)) <: Tape, fieldtypes(S)) && return nothing
    stacks, counts = Dict{Int,Int}(), zeros(Int, fieldcount(S))
    cfg = CC.compute_basic_blocks(src.code)
    for (i, x) in enumerate(src.code)
        x isa Expr && x.head === :call || continue
        f = _quoted(x.args[1])
        if f === get_stack
            stacks[i] = typeof(_quoted(x.args[3])).parameters[1]
        elseif f === push_tape!
            _is_in_loop(cfg, CC.block_for_inst(cfg, i)) && return nothing
            counts[stacks[(x.args[2]::Core.SSAValue).id]] += 1
        elseif f === _advance_tape! || f === _store_entry!
            return nothing
        end
    end
    return Tuple(counts)
end
# Whether the block `b` may run again after itself
function _is_in_loop(cfg::CC.CFG, b::Int)::Bool
    seen, work = BitSet(), copy(cfg.blocks[b].succs)
    while !isempty(work)
        k = pop!(work)
        k == b && return true
        k in seen && continue
        push!(seen, k)
        append!(work, cfg.blocks[k].succs)
    end
    return false
end

#=
 The passes, as they run on the device. `place` holds the context that the function of the kernel receives, if any.
=#

struct KernelForwardPass{P,F}
    pass::P
    f::F
end
Adapt.@adapt_structure KernelForwardPass
@inline function (k::KernelForwardPass)(
        place::Tuple, item::Int, stacks::Tuple, xs::Tuple, df, dxs::Tuple)
    k.pass(_tape_of_item(stacks, item), kernel_arrays(k.f), place...,
        _map_tuple(kernel_arrays, xs)..., kernel_arrays(df), _map_tuple(
            _ -> nothing, place)...,
        _map_tuple(kernel_arrays, dxs)...)
    return nothing
end

struct KernelReversePass{P,F}
    pass::P
    f::F
end
Adapt.@adapt_structure KernelReversePass
@inline function (k::KernelReversePass)(place::Tuple, item::Int, stacks::Tuple, xs::Tuple,
        df, dxs::Tuple, sums::Tuple)
    grads = k.pass(_tape_of_item(stacks, item), nothing, kernel_arrays(k.f), place...,
        _map_tuple(kernel_arrays, xs)..., kernel_arrays(df), _map_tuple(
            _ -> nothing, place)...,
        _map_tuple(kernel_arrays, dxs)...)
    _add_numbers!(sums, _without_first(Val(1 + length(place)), grads))
    return nothing
end
# What a profiler shows: the kernel of the program, and which part of its derivative runs
_label(f) = f isa Function ? string(nameof(f)) : string(nameof(typeof(f)))
_label(k::Union{KernelWithMemory,KernelWithTypes}) = _label(k.f)
Base.nameof(k::KernelForwardPass) = Symbol(_label(k.f), " (forward pass)")
Base.nameof(k::KernelReversePass) = Symbol(_label(k.f), " (reverse pass)")
Base.nameof(k::ForwardKernel) = Symbol(_label(k.f), " (derivative)")
@inline _without_first(::Val{N}, xs::Tuple) where {N} = ntuple(
    k -> xs[k + N], Val(fieldcount(typeof(xs)) - N))

# Atomic operations work on numbers of the processor: an element made of several is added part by part
@inline _parts(x::Base.IEEEFloat) = (x,)
@inline _parts(x::Complex) = (real(x), imag(x))
@inline _parts(::Union{Nothing,Integer}) = ()
@inline @generated function _parts(x::T) where {T}
    isstructtype(T) || return ()
    return Expr(:tuple, (:(_parts(getfield(x, $i))...) for i in 1:fieldcount(T))...)
end
"""
    atomic_add!(a::KernelArray, x, i::Int)

`a[i] += x`, whatever the other items do. When `a` holds the parts of `x`, they are its first elements.
"""
@inline function atomic_add!(a::KernelArray{T}, x, i::Int) where {T}
    T <: Base.IEEEFloat && x isa Number && !(x isa Complex) &&
        return device_atomic_add!(a.data, convert(T, x), i)
    parts = _parts(x)
    data = T <: Base.IEEEFloat ? a.data : reinterpret(typeof(parts[1]), a.data)
    return _add_parts!(data, parts, (i - 1) * length(parts))
end
@inline atomic_add!(a::_SliceArray, x, i::Int) = atomic_add!(
    KernelArray(a.data.data), x, a.data.offset + i)
@inline _add_parts!(data, ::Tuple{}, start::Int) = nothing
@inline function _add_parts!(data, parts::Tuple, start::Int)
    device_atomic_add!(data, convert(eltype(data), parts[1]), start + 1)
    return _add_parts!(data, Base.tail(parts), start + 1)
end
"The atomic sum of a back end, for one number. Its method is in the extension for KernelInterface."
function device_atomic_add! end
modifies(::typeof(atomic_add!)) = (1,)
@inline function forward_rule(::typeof(atomic_add!), xs::Tuple, dxs::Tuple)
    atomic_add!(xs...)
    dxs[1] === nothing || dxs[2] === nothing || atomic_add!(dxs[1], dxs[2], xs[3])
    return nothing, nothing
end
@inline function forward_rule(
        ::Val{B}, ::typeof(atomic_add!), xs::Tuple, dxs::Tuple) where {B}
    atomic_add!(xs...)
    dxs[1] === nothing || dxs[2] === nothing ||
        ntuple(b -> atomic_add!(dxs[1].vals[b], dxs[2].vals[b], xs[3]), Val(B))
    return nothing, nothing
end
# Whether an element of type `T` is only made of such numbers, all of one type
function _is_summable(@nospecialize(T))::Bool
    T <: Base.IEEEFloat && return true
    isbitstype(T) && isstructtype(T) && fieldcount(T) > 0 || return false
    F = _part_type(T)
    return F !== nothing && sizeof(T) % sizeof(F) == 0
end
function _part_type(@nospecialize(T))
    T <: Base.IEEEFloat && return T
    isstructtype(T) && fieldcount(T) > 0 || return nothing
    Fs = map(_part_type, fieldtypes(T))
    return all(F -> F === Fs[1], Fs) ? Fs[1] : nothing
end

@inline prim_getindex_rev!(::KernelArray, ::Nothing, idx...) = nothing
@inline prim_getindex_rev!(dA::KernelArray, dy, idx...) = atomic_add!(
    dA, dy, _linear_index(dA, idx...))
@inline _linear_index(dA::KernelArray, i::Integer) = i % Int
@inline _linear_index(dA::KernelArray, i::CartesianIndex) = _linear_index(dA, Tuple(i)...)
@inline _linear_index(dA::KernelArray, idx::Union{Integer,CartesianIndex}...) = _linear_index(
    dA, Tuple(CartesianIndex(idx...))...)
@inline _linear_index(dA::KernelArray, idx::Integer...) = Base._sub2ind(
    size(dA), map(i -> i % Int, idx)...)

# The cotangents of the numbers given to a kernel: each item adds its own
@inline _add_numbers!(::Tuple{}, ::Tuple{}) = nothing
@inline function _add_numbers!(sums::Tuple, grads::Tuple)
    sums[1] === nothing || atomic_add!(kernel_arrays(sums[1]), _parts(grads[1]), 1)
    return _add_numbers!(Base.tail(sums), Base.tail(grads))
end
# `template` with the numbers of `v`
_with_numbers(::Nothing, ::Nothing) = nothing
_with_numbers(template, v) = _with_numbers(template, v, Ref(0))
_with_numbers(x::Base.IEEEFloat, v, i) = oftype(x, v[i[] += 1])
_with_numbers(x::Complex, v, i) = oftype(x, Complex(v[i[] += 1], v[i[] += 1]))
_with_numbers(x::Union{Nothing,Integer}, v, i) = x
@generated function _with_numbers(x::T, v, i) where {T}
    isstructtype(T) || return :x
    fields = [:(_with_numbers(getfield(x, $k), v, i)) for k in 1:fieldcount(T)]
    return T <: Tuple ? Expr(:tuple, fields...) : Expr(:new, T, fields...)
end

#=
 On the host
=#

# Copies of the arrays of a value. Two references to one array give one copy.
struct _ArrayCopies{D<:IdDict}
    copies::D
end
_ArrayCopies() = _ArrayCopies(IdDict{Any,Any}())
function Adapt.adapt_storage(c::_ArrayCopies, a::AbstractArray)
    isbits(a) ? a :
    get!(() -> copy(a), c.copies, a)
end
function _copy_back!(c::_ArrayCopies)
    for (a, old) in c.copies
        copyto!(a, old)
    end
    return nothing
end

struct _KernelPasses{F<:_StaticClosure,R<:_StaticClosure,T<:Tape,C<:Union{Nothing,Tuple}}
    forward::F
    reverse::R
    capacities::C
    writes::Vector{Int}                            # positions among the function and its arguments
end
function _KernelPasses(forward::F, reverse::R, ::Type{T}, capacities::C,
        writes::Vector{Int}) where {F,R,T<:Tape,C}
    return _KernelPasses{F,R,T,C}(forward, reverse, capacities, writes)
end
_tape_of(::_KernelPasses{F,R,T}) where {F,R,T} = T

"""
    kernel_passes(config, table, unsupported, signature, activities)

The two passes of a kernel, as ordinary functions. The arguments are those of [`kernel_derivative`](@ref), with an activity for the
function and for each argument.
"""
function kernel_passes(
        config::ReverseConfig, table::Core.MethodTable, unsupported::Function,
        signature::Type{<:Tuple}, activities::Tuple; aliased::Bool = true)::_KernelPasses
    return _cached_code((:reverse, signature, activities, config, table, aliased)) do
        _kernel_passes(config, table, unsupported, signature, activities, aliased)
    end
end
function _kernel_passes(
        config::ReverseConfig, table::Core.MethodTable, unsupported::Function,
        signature::Type{<:Tuple}, activities::Tuple, aliased::Bool)
    ad = _derived_config(_child_config(config.ad, aliased, false); overlay = table)
    signature, target = _host_signature(signature)
    _check_kernel(ad, unsupported, signature)
    for (T, act) in zip(fieldtypes(signature), activities)
        act == ACT_CONST || _check_elements(T)
    end
    _check_lost_writes(TypeRef(signature), activities, ad)
    plan = get_or_compile_plan_by_type(signature, activities, ad)
    forward, reverse = _kernel_code(signature) do
        (_to_static_closure(plan.fwds_mc.oc, target),
            _to_static_closure(plan.rev_mc.oc, target))
    end
    T = _with_device_arrays(plan.tape_type.type, target)
    writes = _call_params(TypeRef(signature), ad, get_world_counter()).mutated
    return _KernelPasses(
        forward, reverse, T, _tape_capacities(_static_source(forward), T), writes)
end
# A value that depends on an argument with a derivative, written in an array without one
function _check_lost_writes(signature::TypeRef, activities::Tuple, config::IRDiffConfig)
    active = BitSet(k for k in eachindex(activities) if activities[k] != ACT_CONST)
    for a in _memory_summary(signature, config, get_world_counter()).accesses
        a.write && a.site.kind == _SITE_ARG && !(Int(a.site.id) in active) &&
            !isdisjoint(a.deps, active) && _throw_lost_in_kernel()
    end
    return nothing
end
_static_source(::_StaticClosure{ID}) where {ID} = _STATIC_SRCS[ID]::Core.CodeInfo
function _check_elements(@nospecialize(T))
    T isa DataType || return nothing
    if T <: KernelArray
        E = eltype(T)
        is_inactive_type(E) || _is_summable(E) ||
            throw(ArgumentError(
                "IRDiff cannot differentiate a kernel in reverse mode with an array of `$E`: its elements must be made of floating point numbers of one type."))
        return nothing
    end
    isstructtype(T) && Base.isconcretetype(T) && foreach(_check_elements, fieldtypes(T))
    return nothing
end

# Whether two arrays of these values may use the same memory
struct _Roots{V<:Vector}
    found::V
end
Adapt.adapt_storage(r::_Roots, a::AbstractArray) = (isbits(a) || push!(r.found, a); a)
function _may_alias(xs::Tuple)::Bool
    roots = _Roots(Any[])
    foreach(x -> Adapt.adapt(roots, x), xs)
    n = length(roots.found)
    return any(_may_share(roots.found[i], roots.found[j]) for i in 1:n for j in (i + 1):n)
end
function _may_share(a::AbstractArray, b::AbstractArray)::Bool
    (isempty(a) || isempty(b)) && return false
    p, q = map(x -> x isa DenseArray ? pointer(x) : nothing, (a, b))
    p isa Ptr && q isa Ptr &&
        return UInt(p) < UInt(q) + sizeof(b) && UInt(q) < UInt(p) + sizeof(a)
    # The pointers of a GPU are of another kind. Its arrays may tell which memory they use: by default, Julia only knows the object.
    tells(x) = Base.dataids(x) != (UInt(objectid(x)),)
    return !(tells(a) && tells(b)) || Base.mightalias(a, b)
end

"""
    KernelCall(launch, allocate, f, xs, df, dxs, activities[, tangents])

A call of a kernel in reverse mode. `launch(pass, args)` runs `pass` for each item, with its number, and `allocate(E, n)` gives an
array of the back end. For a second derivative, `launch(pass, args, config, dargs)` runs the derivative of `pass`, and `tangents`
holds the configuration of the forward mode with the tangents of `xs`, `df` and `dxs`.
"""
struct KernelCall{L,A,F,X<:Tuple,DF,DX<:Tuple,K<:Tuple,T}
    launch::L
    allocate::A
    f::F
    xs::X
    df::DF
    dxs::DX
    activities::K
    tangents::T
end
function KernelCall(launch, allocate, f, xs, df, dxs, activities)
    KernelCall(
        launch, allocate, f, xs, df, map(passed_shadow, dxs, activities), activities, nothing)
end
function KernelCall(launch, allocate, f, xs, df, dxs, activities, config::IRDiffConfig,
        txs::Tuple, tdf, tdxs::Tuple)
    passed = map(tdxs, activities) do t, act
        from_directions(config,
            map(d -> d === nothing ? nothing : passed_shadow(d, act),
                directions(config, t)))
    end
    return KernelCall(launch, allocate, f, xs, df, map(passed_shadow, dxs, activities),
        activities, (; config, xs = txs, df = tdf, dxs = passed))
end
function with_launch(c::KernelCall, launch::L) where {L}
    return KernelCall(launch, c.allocate, c.f, c.xs, c.df, c.dxs, c.activities, c.tangents)
end
# The same call, with the memory that the kernel makes
function call_with_memory(
        c::KernelCall, sites::Vector{_MemorySite}, items::Int, groups::Int)
    isempty(sites) && return c
    xs, t = new_memory(c.allocate, sites, items, groups), c.tangents
    return _add_memory(
        c, xs, new_shadows(xs), t === nothing ? nothing : new_tangents(t.config, xs),
        t === nothing ? nothing : new_tangents(t.config, xs))
end
function _add_memory(c::KernelCall, xs::Tuple, dxs::Tuple, txs, tdxs)
    t = c.tangents
    tangents = t === nothing ? nothing :
               (; t.config, xs = (t.xs..., txs), t.df, dxs = (t.dxs..., tdxs))
    return KernelCall(c.launch, c.allocate, KernelWithMemory(c.f), (c.xs..., xs),
        c.df === nothing ? nothing : KernelWithMemory(c.df), (c.dxs..., dxs),
        (c.activities..., ACT_DUPLICATED), tangents)
end
# The call `c` with the memory of the call `recorded`, and launched as it was
function _with_memory_of(c::KernelCall, recorded::KernelCall)
    c, t = with_launch(c, recorded.launch), recorded.tangents
    recorded.f isa KernelWithMemory || return c
    return _add_memory(c, recorded.xs[end], recorded.dxs[end],
        t === nothing ? nothing : t.xs[end], t === nothing ? nothing : t.dxs[end])
end
# What the reverse of a launch needs
struct KernelRecord{
    C<:KernelCall,P<:_KernelPasses,S<:Tuple,W<:Union{Nothing,_ArrayCopies},T}
    call::C                # with the memory that the kernel makes, see `kernel_memory.jl`
    passes::P
    stacks::S
    written::W             # the old content of the arrays, if the program needs it again
    tangents::T            # those of `stacks`, for a second derivative
end
# What the tape of the program keeps: one type, also for a second derivative, whose records hold more. `nothing` when no item is asked.
struct KernelKept{R<:Base.RefValue}
    record::R
end
KernelKept(record::Union{Nothing,KernelRecord}) = KernelKept(Ref{Any}(record))
EnzymeCore.EnzymeRules.inactive_type(::Type{<:KernelKept}) = true

# The tangent of a tuple, from those of its elements
function _tuple_tangent(config::IRDiffConfig, xs::Tuple, ts::Tuple)
    lanes = ntuple(b -> map(t -> directions(config, t)[b], ts), config.width)
    return from_directions(config, map(d -> to_tangent(xs, d), lanes))
end
# Runs a pass, with its derivative for a second derivative. `more`: its last arguments, after those of the call.
function _run_pass(c::KernelCall, pass, stacks::Tuple, xs::Tuple, dstacks,
        more::Tuple = (), dmore::Tuple = ())
    args = (stacks, xs, c.df, c.dxs, more...)
    t = c.tangents
    t === nothing && return c.launch(pass, args)
    tuple_tangent(x, d) = x isa Tuple && d isa Tuple ? _tuple_tangent(t.config, x, d) :
                          d
    dargs = (dstacks, tuple_tangent(xs, t.xs), t.df, tuple_tangent(c.dxs, t.dxs), dmore...)
    return c.launch(pass, args, t.config, dargs)
end

# The derivatives of what the stacks hold: other arrays of the same size, with the same counts
_zero_stacks(s::Tuple) = map(_zero_stacks, s)
_zero_stacks(s::KernelSubtapes) = KernelSubtapes(_zero_stacks(s.stacks))
function _zero_stacks(s::KernelStack{E}) where {E}
    # The forward pass writes the tangent of an array of the device before the reverse pass reads it: it has no zero
    data = is_inactive_type(E) ? s.data :
           _is_summable(E) ? fill!(similar(s.data), _zero_bits(E)) : similar(s.data)
    return KernelStack(data, s.count, s.item, s.items, s.capacity)
end

"""
    kernel_activities(config, xs, dxs, first) -> Tuple

The activity of each argument of a kernel, the first being the argument `first` of the call.
"""
kernel_activities(config::ReverseConfig, xs::Tuple, dxs::Tuple, first::Int) = ntuple(
    k -> argument_activity(by_value(config, first + k - 1), xs[k], dxs[k]), length(xs))

"""
    record_kernel(call, config, passes, items, context = 0)::KernelRecord

Forward pass of a kernel for `items` items. `context` is the number of arguments that the function receives before those of the call.
"""
function record_kernel(c::KernelCall, config::ReverseConfig, passes::_KernelPasses,
        items::Int, context::Int = 0)
    (; xs, allocate) = c
    is_written(k) = k + 1 + context in passes.writes
    function copied(copies, xs)
        ntuple(
            k -> is_written(k) ? Adapt.adapt(copies, xs[k]) : xs[k], length(xs))
    end
    capacities = passes.capacities
    if capacities === nothing
        copies = _ArrayCopies()
        g = 1 in passes.writes ? Adapt.adapt(copies, c.f) : c.f
        counting = kernel_tape(allocate, _tape_of(passes), items, nothing)
        c.launch(KernelForwardPass(passes.forward, g),
            (counting, copied(copies, xs), c.df, c.dxs))
        capacities = tape_counts(counting)
    end
    written = nothing
    if must_restore(config)
        # The arguments of the call are the keyword arguments, the kernel, and those of the kernel
        written = _ArrayCopies()
        1 in passes.writes && must_restore(config, 2) && Adapt.adapt(written, c.f)
        for k in eachindex(xs)
            is_written(k) && must_restore(config, k + 2) || continue
            Adapt.adapt(written, xs[k])
            c.tangents === nothing || Adapt.adapt(written, c.tangents.xs[k])
        end
    end
    stacks = kernel_tape(
        allocate, _tape_of(passes), items, capacities, passes.capacities !== nothing)
    dstacks = c.tangents === nothing ? nothing :
              from_directions(c.tangents.config,
        ntuple(_ -> _zero_stacks(stacks), c.tangents.config.width))
    _run_pass(c, KernelForwardPass(passes.forward, c.f), stacks, xs, dstacks)
    passes.capacities === nothing && !_fits_in(tape_counts(stacks), capacities) &&
        throw(ArgumentError("IRDiff cannot differentiate this kernel in reverse mode: the number of iterations of its loops changes \
            from one launch to the next."))
    return KernelRecord(c, passes, stacks, written, dstacks)
end

"""
    replay_kernel(call, record) -> (grads, tangents)

Reverse pass: adds to the shadows, and gives the cotangent of the numbers of each argument, with its tangent.
"""
function replay_kernel(c::KernelCall, r::KernelRecord)
    n = length(c.xs)
    c = _with_memory_of(c, r.call)
    templates = map(c.xs, c.activities) do x, act
        act == ACT_ACTIVE ? zero_rgrad(typeof(x)) :
        act == ACT_MIXED ? _rgrad_part(x, nothing) : nothing
    end
    function new_sums()
        map(templates) do t
            parts = _parts(t)
            isempty(parts) ? nothing :
            fill!(c.allocate(promote_type(map(typeof, parts)...), length(parts)), 0)
        end
    end
    function numbers(sums)
        map(
            (t, s) -> s === nothing ? t : _with_numbers(t, Array(s)), templates, sums)
    end
    sums, pass = new_sums(), KernelReversePass(r.passes.reverse, c.f)
    if c.tangents === nothing
        _run_pass(c, pass, r.stacks, c.xs, nothing, (sums,))
        tangents = nothing
    else
        config = c.tangents.config
        dsums = ntuple(_ -> new_sums(), config.width)
        _run_pass(
            c, pass, r.stacks, c.xs, r.tangents, (sums,), (from_directions(config, dsums),))
        lanes = map(numbers, dsums)
        tangents = ntuple(k -> from_directions(config, map(l -> l[k], lanes)), n)
    end
    r.written === nothing || _copy_back!(r.written)
    return numbers(sums), tangents
end

"""
    device_array(backend, E, n)

A new array of a back end, for `n` elements of type `E`. Its method is in the extension for KernelInterface.
"""
function device_array end

# The call `kwcall(kw, kernel, xs...)`. `callable(kernel)` is the function of a kernel, or its shadow in the shadow of a kernel.
function kernel_call(launch::L, backend, callable::C, config::ReverseConfig, args::Tuple,
        shadows::Tuple) where {L,C}
    f, df = callable(args[2]), shadows[2] === nothing ? nothing : callable(shadows[2])
    f, df, xs = hold_types(f, df, args[3:end])
    dxs = shadows[3:end]
    return KernelCall(launch, (E, n) -> device_array(backend, E, n), f, xs, df, dxs,
        kernel_activities(config, xs, dxs, 3))
end
function kernel_call(launch::L, backend, callable::C, config::ReverseConfig, args::Tuple,
        shadows::Tuple, outer::IRDiffConfig, targs::Tuple, tshadows::Tuple) where {L,C}
    targs[2] === nothing && tshadows[2] === nothing || throw(ArgumentError(
        "IRDiff cannot compute the second derivative of a kernel whose function captures an array that depends on the differentiated arguments. Pass this array as an argument of the kernel."))
    c = kernel_call(launch, backend, callable, config, args, shadows)
    return KernelCall(c.launch, c.allocate, c.f, c.xs, c.df, shadows[3:end], c.activities,
        outer, targs[3:end], nothing, tshadows[3:end])
end

# The gradients of the arguments of the call, with their types: the passes of a kernel are only known when the program runs
@inline function _call_gradients(
        config::ReverseConfig, args::NTuple{N,Any}, shadows::Tuple, grads) where {N}
    return ntuple(Val(N)) do k
        k <= 2 ? nothing :
        by_value(config, k) ? grads[k - 2]::typeof(zero_rgrad(typeof(args[k]))) :
        shadows[k] isa Base.RefValue ? grads[k - 2]::typeof(_rgrad_part(args[k], nothing)) :
        nothing
    end
end

"""
    @kernel_rules Args call record

The rules of `Core.kwcall` for the arguments `Args`, a kernel after its keyword arguments, in reverse mode and in forward mode around it.
`call(config, args, shadows, outer...)` gives the `KernelCall`, and `record(config, args, call)` its `KernelRecord`, `nothing` when no item is
asked.
"""
macro kernel_rules(Args, call, record)
    A, call, record = esc(Args), esc(call), esc(record)
    return quote
        function IRDiff.augmented_rule(
                config::ReverseConfig, ::typeof(Core.kwcall), args::$A, shadows::Tuple)
            return nothing, nothing,
            KernelKept($record(config, args, $call(config, args, shadows)))
        end
        function IRDiff.reverse_rule(
                config::ReverseConfig, ::typeof(Core.kwcall), dy, kept::KernelKept,
                args::$A, shadows::Tuple)
            record = kept.record[]
            record === nothing && return map(_ -> nothing, args)
            grads, _ = replay_kernel($call(config, args, shadows), record)
            return _call_gradients(config, args, shadows, grads)
        end
        function IRDiff.forward_rule(outer::IRDiffConfig, ::typeof(augmented_rule),
                xs::Tuple{ReverseConfig,typeof(Core.kwcall),$A,Tuple}, dxs::Tuple)
            config, _, args, shadows = xs
            c = $call(config, args, shadows, outer, argument_tangents(outer, args, dxs[3]),
                argument_tangents(outer, shadows, dxs[4]))
            return (nothing, nothing, KernelKept($record(config, args, c))), nothing
        end
        function IRDiff.forward_rule(outer::IRDiffConfig, ::typeof(reverse_rule),
                xs::Tuple{ReverseConfig,typeof(Core.kwcall),Any,KernelKept,$A,Tuple}, dxs::Tuple)
            config, _, _, kept, args, shadows = xs
            record = kept.record[]
            record === nothing && return map(_ -> nothing, args), nothing
            c = $call(config, args, shadows, outer, argument_tangents(outer, args, dxs[5]),
                argument_tangents(outer, shadows, dxs[6]))
            grads, tangents = replay_kernel(c, record)
            return _call_gradients(config, args, shadows, grads),
            (nothing, nothing, tangents...)
        end
    end
end
