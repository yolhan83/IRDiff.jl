#=============================================================================
 Kernels

 A back end compiles a kernel itself, from an ordinary function. So the derivative of the function of a kernel is made
 here as any other, then turned into an ordinary function, which the back end compiles as it did the first one.

 The functions that a kernel calls on the device (its position, the accesses to its arrays) have no code on the host. An extension
 gives a method table with stand-ins, which only tell their types to the inference. In the code given to the back end, the
 calls are those of the real functions again.
=============================================================================#

# Never run: the value must not be known, nor the call removed or moved
const _UNKNOWN = Ref(1)
@noinline _unknown(::Type{T}) where {T} = (_UNKNOWN[]; Base.inferencebarrier(nothing)::T)

"""
    @kernel_table name

Defines a method table for [`kernel_derivative`](@ref), with the accesses to the arrays.
"""
macro kernel_table(name)
    # The caller has the name `IRDiff`
    return esc(quote
        Base.Experimental.@MethodTable $name
        Base.Experimental.@overlay $name @noinline function IRDiff._load(
                a::IRDiff.KernelArray{T}, i::Integer...) where {T}
            return IRDiff._unknown(T)
        end
        Base.Experimental.@overlay $name @noinline function IRDiff._store!(
                a::IRDiff.KernelArray, v, i::Integer...)
            IRDiff._UNKNOWN[] = 2
            return nothing
        end
        for f in (:local_array, :private_array)
            @eval Base.Experimental.@overlay $name @noinline function IRDiff.$(Expr(:$, :f))(
                    ::Type{T}, ::Val{S}) where {T,S}
                IRDiff._UNKNOWN[] = 2
                return IRDiff._unknown(IRDiff._slice_type(T, S, IRDiff._NewArray{T}))
            end
        end
        Base.Experimental.@overlay $name @noinline function IRDiff.memory_slice(
                a::IRDiff.KernelArray{T,1,D}, ::Val{S}, place::Int) where {T,S,D}
            return IRDiff._unknown(IRDiff._slice_type(T, S, D))
        end
        Base.Experimental.@overlay $name @noinline IRDiff.device_item() = IRDiff._unknown(Int)
        Base.Experimental.@overlay $name @noinline IRDiff.device_group() = IRDiff._unknown(Int)
        # The values and their derivatives wait at the same barrier. The write keeps the call at its place.
        Base.Experimental.@overlay $name @noinline function IRDiff.kernel_barrier(
                barrier, args...)
            IRDiff._UNKNOWN[] = 2
            return nothing
        end
    end)
end

# The kernels whose calls were read, and in which nothing was found
const _KNOWN_KERNELS = Set{_Key}()
# The code already made for the device: each launch asks for it. The world is in the key, so a function defined again is read again.
const _KERNEL_CODE = Dict{_Key,Any}()
_clear_known_kernels!() = (empty!(_KNOWN_KERNELS);
empty!(_KERNEL_CODE);
empty!(_tape_pool());
empty!(_memory_pool());
nothing)
function _cached_code(make::F, @nospecialize(key::Tuple)) where {F}
    key = _Key((key..., get_world_counter()))
    found = lock(() -> get(_KERNEL_CODE, key, nothing), _PLAN_CACHE_LOCK)
    found === nothing || return found
    code = make()
    lock(() -> (_KERNEL_CODE[key] = code), _PLAN_CACHE_LOCK)
    return code
end

"""
    kernel_derivative(config, table, unsupported, signature, active) -> d

`d(f, xs..., df, dxs...)` runs `f(xs...)` with its derivative. It is an ordinary function, which a back end can compile. `signature` is
the `Tuple` type of the call on the device (see [`kernel_arrays`](@ref)), and `active` tells which of its elements have a
derivative. `unsupported(call)` tells whether a kernel with a call of this signature is refused.
"""
function kernel_derivative(
        config::IRDiffConfig, table::Core.MethodTable, unsupported::Function,
        signature::Type{<:Tuple}, active::Tuple)
    return _cached_code((:forward, signature, active, config, table)) do
        _kernel_derivative(config, table, unsupported, signature, active)
    end
end
function _kernel_derivative(
        config::IRDiffConfig, table::Core.MethodTable, unsupported::Function,
        signature::Type{<:Tuple}, active::Tuple)
    config = _derived_config(_with_discarded_result(config, false); overlay = table)
    signature, target = _host_signature(signature)
    _check_kernel(config, unsupported, signature)
    plan = _checked_forward_plan(signature, active, config)
    return _kernel_code(
        () -> _StaticForwardClosure(_to_static_closure(plan.closure.oc, target)), signature)
end
function _check_kernel(
        config::IRDiffConfig, unsupported::Function, signature::Type{<:Tuple})
    Base.isdispatchtuple(signature) || throw(ArgumentError(
        "IRDiff cannot differentiate a kernel whose arguments have types that are not known: $signature"))
    world = get_world_counter()
    key = _Key((signature, config, world))
    lock(() -> key in _KNOWN_KERNELS, _PLAN_CACHE_LOCK) && return nothing
    found = _find_call(
        FuncRef(unsupported), TypeRef(signature), config, world, Set{TypeRef}())
    found === nothing || throw(ArgumentError(
        "IRDiff cannot differentiate the kernel `$(_kernel_name(signature))` in $(config.forward ? "forward" : "reverse") mode yet: it calls `$(_kernel_name(found.type))`$(_atomic_operation(found.type)). See \"Kernels\" in the documentation."))
    lock(() -> push!(_KNOWN_KERNELS, key), _PLAN_CACHE_LOCK)
    return nothing
end
function _kernel_code(convert_code::F, signature::Type{<:Tuple}) where {F}
    try
        return convert_code()
    catch e
        e isa ArgumentError || rethrow()
        throw(ArgumentError(
            "IRDiff cannot differentiate the kernel `$(_kernel_name(signature))`: the types of all its calls must be known when it is compiled."))
    end
end
# `modify!` is what `@atomic` calls, with its operation
function _atomic_operation(@nospecialize(call))::String
    _kernel_name(call) == "modify!" && fieldcount(call) >= 3 || return ""
    op = fieldtype(call, 3)
    return string(" (`@atomic` with `", isdefined(op, :instance) ? op.instance : op, "`)")
end
function _kernel_name(@nospecialize(signature))::String
    F = fieldtype(signature, 1)
    return isdefined(F, :instance) ? string(F.instance) : string(nameof(F))
end

# The types of the function and of the arguments of a call, `nothing` for another statement
function _called_types(ir::IRCode, @nospecialize(stmt::Statement))::Union{Nothing,TypeRef}
    stmt isa Expr && (stmt.head === :invoke || stmt.head === :call) || return nothing
    types = TypeList()
    for a in _operands(stmt.args[(stmt.head === :invoke ? 2 : 1):end])
        T = _argument_type(ir, a)
        T.type isa Type || return nothing
        push!(types, T.type)
    end
    return TypeRef(_tuple_type(types))
end
_argument_type(ir::IRCode, a::Operand)::TypeRef = TypeRef(widen_type(CC.argextype(
    _raw(a), ir)))
# The first call that `unsupported` names, among those that the call `tt` reaches
function _find_call(unsupported::FuncRef, tt::TypeRef, config::IRDiffConfig,
        world::UInt, seen::Set{TypeRef})::Union{Nothing,TypeRef}
    tt in seen && return nothing
    push!(seen, tt)
    _is_unsupported(unsupported.f, tt.type) && return tt
    F = TypeRef(_params(tt.type)[1])
    if F.type isa DataType && isdefined(F.type, :instance)
        f = FuncRef(F.type.instance)
        (f.f isa Core.Builtin || f.f isa Core.IntrinsicFunction) && return nothing
    end
    Base.isdispatchtuple(tt.type) || return nothing
    mi = try
        resolve_method_instance(tt.type, world)
    catch
        _rethrow_interrupt()
        return nothing
    end
    ir, _ = _infer_ir(IRDiffInterpreter(config; world), mi)
    ir === nothing && return nothing
    for i in 1:length(ir.stmts)
        called = _called_types(ir, _statement(ir[SSAValue(i)][:stmt]))
        called === nothing && continue
        found = _find_call(unsupported, called, config, world, seen)
        found === nothing || return found
    end
    return nothing
end

# The code of a kernel names functions, never the methods found on the host: a stand-in, or what the device replaces
function _device_call(@nospecialize(x))
    x isa Expr || return x
    x.head === :invoke && return _device_call(Expr(:call, x.args[2:end]...))
    args = Any[_device_call(a) for a in x.args]
    if x.head === :call && length(args) >= 3 && _quoted(args[1]) === Core.invoke
        m = _quoted(args[3])
        m isa Method && isdefined(m, :external_mt) && m.external_mt !== nothing &&
            return Expr(:call, args[2], args[4:end]...)
    end
    return Expr(x.head, args...)
end
function _quoted(@nospecialize(x))
    x isa QuoteNode ? x.value :
    x isa GlobalRef && isdefined(x.mod, x.name) ?
    getglobal(x.mod, x.name) : x
end
function _for_device!(src::Core.CodeInfo)
    src.code = Any[_device_call(x) for x in src.code]
    # What the host knew of the statements may be wrong on the device
    src.ssavaluetypes = length(src.code)
    # `@inbounds` comes from the program
    src.ssaflags = src.ssaflags .& _IR_FLAG_INBOUNDS
    src.inlining = 0x01
    return src
end

"""
    device_derivative(config, signature, active)

[`kernel_derivative`](@ref) with the functions of KernelInterface. Its method is in the extension for this package.
"""
function device_derivative end
"""
    device_passes(config, signature, activities; aliased)

[`kernel_passes`](@ref) with the functions of KernelInterface.
"""
function device_passes end

# The kernel launched in the place of that of `f`. The arrays are wrapped on the device: before, the back end converts them.
struct ForwardKernel{D,F,DF}
    derivative::D
    f::F
    df::DF
end
Adapt.@adapt_structure ForwardKernel
@inline function (k::ForwardKernel)(xs::Tuple, dxs::Tuple)
    k.derivative(kernel_arrays(k.f), _map_tuple(kernel_arrays, xs)...,
        kernel_arrays(k.df), _map_tuple(kernel_arrays, dxs)...)
    return nothing
end

"""
    argument_tangents(config, xs::Tuple, dxs) -> Tuple

The derivative of each argument of a kernel, from that of the tuple `xs` that holds them, `nothing` for those that have none.
"""
function argument_tangents(config::IRDiffConfig, xs::Tuple, dxs)
    dxs === nothing && return map(_ -> nothing, xs)
    # See `is_opaque`
    dxs isa Tuple && return map((x, d) -> full_tangent(config, x, d), xs, dxs)
    lanes = directions(config, full_tangent(config, xs, dxs))
    return ntuple(length(xs)) do k
        _is_fwd_inactive(Core.Typeof(xs[k])) ? nothing :
        from_directions(config, map(lane -> lane[k], lanes))
    end
end
