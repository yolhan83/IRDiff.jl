#=============================================================================
 The memory that a kernel makes for itself, and its barriers

 A group has its own memory (`KI.localmemory`), and so has an item (`@private`). It ends with the kernel, whereas a reverse pass is
 another kernel. So the derivative of such a kernel receives this memory as one more argument: a tuple with an array of the back
 end for each call that makes some, reserved before the launch, with a slice for each group or item. Its derivative is made of
 other arrays, as for any argument, and nothing else knows of it.

 The type of this array depends on the back end, and the inference does not know it where the kernel makes its memory. In the
 code that is analyzed, `_NewArray` stands for it. The code given to the device has the real one.
=============================================================================#

# Never made. With a field, since a type without any holds nothing that could have a derivative.
struct _NewArray{T} <: DenseVector{T}
    start::Ptr{T}
end

"""
    local_array(T, ::Val{size})
    private_array(T, ::Val{size})

New memory of a group, or of an item. They only exist in the code that is analyzed: see `_take_memory!`.
"""
function local_array end
function private_array end
_is_private(f::FuncRef) = f.f === private_array
_makes_memory(f::FuncRef) = f.f === local_array || _is_private(f)

"""
    device_item() -> Int
    device_group() -> Int

The number of the item that runs, among all those of the launch, and that of its group. Their methods are in the extension for
KernelInterface.
"""
function device_item end
function device_group end

@inline function forward_rule(::typeof(memory_slice), xs::Tuple, dxs::Tuple)
    return memory_slice(xs...),
    dxs[1] === nothing ? nothing : memory_slice(dxs[1], xs[2], xs[3])
end
@inline function forward_rule(
        ::Val{B}, ::typeof(memory_slice), xs::Tuple, dxs::Tuple) where {B}
    y = memory_slice(xs...)
    dxs[1] === nothing && return y, nothing
    return y, TangentBatch(ntuple(b -> memory_slice(dxs[1].vals[b], xs[2], xs[3]), Val(B)))
end

# A kernel that makes memory: its last argument holds it
struct KernelWithMemory{F}
    f::F
end
Adapt.@adapt_structure KernelWithMemory
# A kernel that receives types. The arguments of a derivative are in tuples, where a type `T` would only be a `DataType`: this function
# receives each type in the type of a value.
struct KernelWithTypes{F}
    f::F
end
Adapt.@adapt_structure KernelWithTypes
struct _TypeArgument{T} end
@inline _released(x) = x
@inline _released(::_TypeArgument{T}) where {T} = T
# One method for each number of arguments: the code of a kernel then has its arguments one by one
for N in 1:_STATIC_MAX_ARGS
    as = [Symbol(:a, i) for i in 1:N]
    @eval @inline (k::KernelWithMemory)($(as...)) = (k.f($(as[1:(end - 1)]...)); nothing)
    @eval @inline (k::KernelWithTypes)($(as...)) = k.f($((:(_released($a)) for a in as)...))
end

# A call that makes memory
struct _MemorySite
    type::TypeRef
    size::Vector{Int}
    of_item::Bool
end
function _memory_site(call::CallParts)::_MemorySite
    T, S = _unwrap_quote(_raw(call.args[1])), _unwrap_quote(_raw(call.args[2]))
    T isa Type && S isa Val || throw(ArgumentError(
        "IRDiff cannot differentiate a kernel that makes memory of a type or of a size which is not known when it is compiled."))
    return _MemorySite(
        TypeRef(T), Int[typeof(S).parameters[1]...], _is_private(call.fn))
end
function _foreach_memory_call(f::F, block::Block) where {F}
    IRStructurizer.walk(block) do inst, _
        stmt = _statement(inst)
        stmt isa Expr && stmt.head in (:call, :invoke) || return nothing
        call = _extract_call(stmt)
        _makes_memory(call.fn) && f(inst, call)
        return nothing
    end
    return nothing
end

# Each call that makes memory reads it in its argument
function _take_memory!(sci::StructuredIRCode, arg_types::TypeList)
    F = isempty(arg_types) ? TypeRef(Nothing) : arg_types[1]
    F.type <: KernelWithMemory || return nothing
    held = Argument(length(arg_types))
    arrays = _field_types(arg_types[end].type)
    calls = Tuple{Instruction,CallParts}[]
    _foreach_memory_call((inst, call) -> push!(calls, (inst, call)), sci.entry)
    length(calls) == length(arrays) || throw(ArgumentError(
        "IRDiff internal error: a kernel has $(length(calls)) calls that make memory, not $(length(arrays))."))
    for (k, (inst, call)) in enumerate(calls)
        block, position = inst.block, SSAValue(inst.ssa_idx)
        array = IRStructurizer.insert_before!(
            block, position, Expr(:call, Core.getfield, held, k), arrays[k].type)
        place = IRStructurizer.insert_before!(block, position,
            Expr(:call, _is_private(call.fn) ? device_item : device_group), Int)
        _replace_statement!(block, inst.ssa_idx,
            Expr(:call, memory_slice, SSAValue(array.ssa_idx),
                _raw(call.args[2]), SSAValue(place.ssa_idx)))
    end
    return nothing
end

# A function with such a call is inlined in the kernel, where its memory and its barriers are found
function _needs_the_kernel(ir::IRCode)::Bool
    return any(1:length(ir.stmts)) do i
        stmt = _statement(ir[SSAValue(i)][:stmt])
        stmt isa Expr && stmt.head in (:call, :invoke) || return false
        f = _extract_call(stmt).fn
        return _makes_memory(f) || f.f === kernel_barrier
    end
end

"""
    kernel_memory(config, table, signature) -> (sites, uses_groups)

The calls of a kernel that make memory, and whether its result depends on its groups (see [`depends_on_groups`](@ref)).
"""
function kernel_memory(config::IRDiffConfig, table::Core.MethodTable,
        signature::Type{<:Tuple})::Tuple{Vector{_MemorySite},Bool}
    config = _derived_config(config; overlay = table)
    world = get_world_counter()
    key = _Key((signature, config, world))
    found = lock(() -> get(_KERNEL_MEMORY, key, nothing), _PLAN_CACHE_LOCK)
    found === nothing || return found
    sites = _MemorySite[]
    _, sci, _ = capture_structured_ir_by_type(signature, config; world)
    _foreach_memory_call((_, call) -> push!(sites, _memory_site(call)), sci.entry)
    uses_groups = !isempty(sites) ||
                  _calls_any(FuncRef(depends_on_groups), signature, config)
    lock(() -> (_KERNEL_MEMORY[key] = (sites, uses_groups)), _PLAN_CACHE_LOCK)
    return sites, uses_groups
end
"""
    calls_any(config, table, is_one, signature) -> Bool

Whether a kernel calls a function `f` for which `is_one(f)`.
"""
function calls_any(config::IRDiffConfig, table::Core.MethodTable, is_one::Function,
        signature::Type{<:Tuple})::Bool
    return _calls_any(
        FuncRef(is_one), signature, _derived_config(config; overlay = table))
end
function _calls_any(
        is_one::FuncRef, signature::Type{<:Tuple}, config::IRDiffConfig)::Bool
    function named(@nospecialize(call))
        F = fieldtype(call, 1)
        return isdefined(F, :instance) && is_one.f(F.instance)::Bool
    end
    return _find_call(FuncRef(named), TypeRef(signature), config, get_world_counter(),
        Set{TypeRef}()) !== nothing
end
const _KERNEL_MEMORY = Dict{_Key,Tuple{Vector{_MemorySite},Bool}}()

"""
    new_memory(allocate, sites, items, groups) -> Tuple

An array of the back end for each of the `sites`, full of zeros. `new_shadows` and `new_tangents` give their derivatives.
"""
function new_memory(
        allocate::F, sites::Vector{_MemorySite}, items::Int, groups::Int) where {F}
    return ntuple(length(sites)) do k
        (; type, size, of_item) = sites[k]
        fill!(allocate(type.type, prod(size) * (of_item ? items : groups)),
            _zero_bits(type.type))
    end
end
new_shadows(arrays::Tuple) = map(a -> fill!(similar(a), _zero_bits(eltype(a))), arrays)
function new_tangents(config::IRDiffConfig, arrays::Tuple)
    return from_directions(config, ntuple(_ -> new_shadows(arrays), config.width))
end
"""
    hold_types(f, df, xs[, config]) -> (f, df, xs)

The function of a kernel, its shadow and its arguments, for a derivative. With a `config`, `df` is a tangent.
"""
function hold_types(
        f, df, xs::Tuple, config::Union{Nothing,IRDiffConfig} = nothing)
    any(x -> x isa Type, xs) || return f, df, xs
    held = df === nothing ? nothing :
           config === nothing ? KernelWithTypes(df) :
           wrapped_tangent(KernelWithTypes, config, df)
    return KernelWithTypes(f), held, map(x -> x isa Type ? _TypeArgument{x}() : x, xs)
end
# The tangent of `W(f)`, from that of `f`
function wrapped_tangent(::Type{W}, config::IRDiffConfig, df) where {W}
    df === nothing && return nothing
    return from_directions(
        config, map(d -> d === nothing ? nothing : W(d), directions(config, df)))
end

# The arrays of the back end that the code for the device has in the place of each `_NewArray`
struct _DeviceTarget
    arrays::TypeList
end
const _DEVICE_MEMOS = Dict{TypeList,IdDict{Any,Any}}()
# The closures already turned into ordinary functions for this target
_device_memo(target::_DeviceTarget) = get!(IdDict{Any,Any}, _DEVICE_MEMOS, target.arrays)
function _clear_device_code!()
    (@lock _STATIC_LOCK empty!(_DEVICE_MEMOS); empty!(_KERNEL_MEMORY); nothing)
end

# `signature` with `_NewArray` as the type of the memory, and what replaces it on the device
function _host_signature(signature::Type{<:Tuple})
    F = fieldtype(signature, 1)
    F <: KernelWithMemory || return signature, _DeviceTarget(TypeList(TypeRef[]))
    types = Any[fieldtypes(signature)...]
    arrays = TypeList([TypeRef(fieldtype(A, :data)) for A in fieldtypes(types[end])])
    types[end] = Tuple{(KernelArray{T,1,_NewArray{T}}
    for T in map(eltype, fieldtypes(types[end])))...}
    return Tuple{types...}, _DeviceTarget(arrays)
end
function _with_device_arrays(@nospecialize(T), target::_DeviceTarget)
    isempty(target.arrays) && return T
    T isa DataType || return T
    if T <: _NewArray
        k = findfirst(D -> eltype(D.type) === eltype(T), target.arrays)
        return k === nothing ? T : target.arrays[k].type
    end
    any(p -> p isa Type, T.parameters) || return T
    ps = Any[p isa Type ? _with_device_arrays(p, target) : p for p in T.parameters]
    all(k -> ps[k] === T.parameters[k], eachindex(ps)) && return T
    return T.name.wrapper{ps...}
end
