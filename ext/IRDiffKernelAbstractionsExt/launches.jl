#=============================================================================
 KernelAbstractions

 A kernel of `@kernel` is an ordinary function too, that receives the place of its item in a context. Its launch hides types
 from the compiler on purpose, to save compilation time: the rule is on the whole launch, instead of `KI.call_kernel` (see
 `IRDiffKernelInterfaceExt.jl`).
=============================================================================#
# KernelAbstractions has rules of `EnzymeRules` for its launches, which need the compiler of Enzyme
IRDiff._is_ignored_rule(::KA.Kernel, @nospecialize(argtypes)) = true
# A kernel has a derivative through what its function captures. The size of its groups, in its type, may not be known.
function IRDiff.is_inactive_type(::Type{T}) where {T<:KA.Kernel}
    T === Union{} && return true
    F = Base.unwrap_unionall(T).parameters[4]
    return F isa Type && IRDiff.is_inactive_type(F)
end

# `@private`, a memory of each item, only exists here: see `src/compiler/kernel_memory.jl`
const _KernelInterfaceExt = Base.get_extension(IRDiff, :IRDiffKernelInterfaceExt)
Base.Experimental.@overlay _KernelInterfaceExt.DEVICE @inline function KA.Scratchpad(
        ctx, ::Type{T}, ::Val{S}) where {T,S}
    return IRDiff.private_array(T, Val((S...,)))
end
function _memory(config::IRDiffConfig, kernel::KA.Kernel, context, args::Tuple)
    return kernel_memory(
        config, _KernelInterfaceExt.DEVICE, _signature(kernel, context, args))
end
# The keyword arguments of a launch with the groups of the kernel itself: those of its derivative must be the same when its
# items wait for each other. KernelAbstractions gives to a kernel without a size of groups the size that it finds the best.
function _with_groups(kernel::KA.Kernel, kw::NamedTuple, context, args::Tuple)
    KA.workgroupsize(kernel) <: KA.NDIteration.DynamicSize &&
        get(kw, :workgroupsize, nothing) === nothing || return kw
    backend, range = KA.backend(kernel), KA.ndrange(context)
    _, types = KA.prepare_arguments(backend, kernel.f, context, args)
    compiled = KI.kernel_function(backend, kernel.f, types)
    size = KI.launch_configuration(compiled; nitems = length(range)).workgroupsize
    size = KA.launch_workgroupsize(backend, context.launch, size, Base.size(range))
    return merge(kw, (; workgroupsize = size))
end
# How many items and groups run, with those that complete the last groups
function _counts(context)
    space = KA.__iterspace(context)
    groups = length(KA.NDIteration.blocks(space))
    return groups * length(KA.NDIteration.workitems(space)), groups
end

# The kernel launched. A launch may tell in the type of the context that no item is out of the range: the derivative is made
# once, for the context that checks.
struct ContextKernel{K}
    kernel::K
end
IRDiff.Adapt.@adapt_structure ContextKernel
@inline function (k::ContextKernel)(ctx, args::Tuple, dargs::Tuple)
    # KernelAbstractions asks which arguments are `@Const`
    ctx isa KA.ConstArgs && return nothing
    return k.kernel((_checked(ctx), args...), (nothing, dargs...))
end
@inline _checked(ctx::KA.CompilerMetadata{N,KA.DynamicCheck}) where {N} = ctx
@inline function _checked(ctx::KA.CompilerMetadata{N}) where {N}
    KA.CompilerMetadata{N,KA.DynamicCheck}(
        ctx.ndrange, ctx.iterspace; ctx.launch, ctx.subgroups)
end

function _launch(
        config::IRDiffConfig, kw::NamedTuple, kernel::KA.Kernel, args::Tuple, dkernel, dargs)
    f = kernel.f
    df = dkernel === nothing ? nothing :
         from_directions(
        config, map(d -> d === nothing ? nothing : d.f,
            directions(config, dkernel)))
    ds = argument_tangents(config, args, dargs)
    f, df, args = hold_types(f, df, args, config)
    kernel = similar(kernel, f)
    f, args, df, ds, kw = _with_memory(config, kw, kernel, args, df, ds)
    kernel = similar(kernel, f)
    derivative = _derivative(config, kw, kernel, args, (df, nothing, ds...))
    # Nothing to run, nor to compile
    derivative === nothing && return nothing, nothing
    similar(kernel, ContextKernel(ForwardKernel(derivative, f, df)))(args, ds; kw...)
    return nothing, nothing
end
# The arguments of a launch, followed by the memory that the kernel makes
function _with_memory(
        config::IRDiffConfig, kw::NamedTuple, kernel::KA.Kernel, args::Tuple, df, ds::Tuple)
    unchanged = (kernel.f, args, df, ds, kw)
    context = _context(kernel, kw)
    context === nothing && return unchanged
    sites, uses_groups = _memory(config, kernel, context, args)
    uses_groups || return unchanged
    kw = _with_groups(kernel, kw, context, args)
    isempty(sites) && return kernel.f, args, df, ds, kw
    backend = KA.backend(kernel)
    arrays = new_memory((E, n) -> IRDiff.device_array(backend, E, n), sites,
        _counts(_context(kernel, kw)::KA.CompilerMetadata)...)
    return KernelWithMemory(kernel.f), (args..., arrays),
    wrapped_tangent(KernelWithMemory, config, df), (ds..., new_tangents(config, arrays)), kw
end
function _derivative(
        config::IRDiffConfig, kw::NamedTuple, kernel::KA.Kernel, args::Tuple, dxs::Tuple)
    context = _context(kernel, kw)
    context === nothing && return nothing
    return IRDiff.device_derivative(
        config, _signature(kernel, context, args), map(!isnothing, dxs))
end
# The context of a launch, `nothing` when no item is asked
function _context(kernel::KA.Kernel, kw::NamedTuple)
    skip, ndrange, workgroupsize, space = KA.launch_setup(
        kernel, get(kw, :ndrange, nothing), get(kw, :workgroupsize, nothing))
    skip && return nothing
    return _checked(KA.mkcontext(
        kernel, ndrange, space, KA.select_launch(kernel, workgroupsize, space)))
end
function _signature(kernel::KA.Kernel, context, args::Tuple)
    on_device(x) = Core.Typeof(kernel_arrays(KI.argconvert(KA.backend(kernel), x)))
    return Tuple{on_device(kernel.f),on_device(context),map(on_device, args)...}
end
# Without derivative
for f in (_derivative, _context, _memory, _with_groups, _counts)
    @eval IRDiff.forward_rule(::typeof($f), xs::Tuple, dxs::Tuple) = ($f(xs...), nothing)
    @eval IRDiff.is_opaque(::typeof($f), ::Type{<:Tuple}) = true
end
const _Launch = Tuple{KA.Kernel,Tuple}
const _KwLaunch = Tuple{NamedTuple,typeof(KA.launch_tuple),KA.Kernel,Tuple}
function IRDiff.forward_rule(
        config::IRDiffConfig, ::typeof(KA.launch_tuple), xs::_Launch, dxs::Tuple)
    return _launch(config, (;), xs..., dxs...)
end
function IRDiff.forward_rule(
        config::IRDiffConfig, ::typeof(Core.kwcall), xs::_KwLaunch, dxs::Tuple)
    return _launch(config, xs[1], xs[3], xs[4], dxs[3], dxs[4])
end
# What a launch writes: the arrays of its arguments, and those that the function captures
IRDiff.modifies(::typeof(KA.launch_tuple)) = (1, 2)
IRDiff.modifies(::typeof(Core.kwcall), ::Type{<:_KwLaunch}) = (3, 4)
IRDiff.is_opaque(::typeof(KA.launch_tuple), ::Type{<:_Launch}) = true
IRDiff.is_opaque(::typeof(Core.kwcall), ::Type{<:_KwLaunch}) = true

#=
 Reverse mode. The rule is on the call of the kernel itself, `kernel(args...; kw...)`: it receives the shadow of each argument.
=#

# `ALL`: the items that complete the last group run too, since the others may wait for them. The code of KernelAbstractions then checks
# which items are in the range.
struct ContextPass{ALL,P}
    pass::P
end
ContextPass{ALL}(pass::P) where {ALL,P} = ContextPass{ALL,P}(pass)
function IRDiff.Adapt.adapt_structure(to, k::ContextPass{ALL}) where {ALL}
    ContextPass{ALL}(IRDiff.Adapt.adapt(
        to, k.pass))
end
@inline function (k::ContextPass{ALL})(ctx, args::Vararg{Any,N}) where {ALL,N}
    ctx isa KA.ConstArgs && return nothing
    context = _checked(ctx)
    ALL && return k.pass((context,), IRDiff.device_item(), args...)
    # The items out of the range have no place in the tape
    KA.__validindex(context) || return nothing
    return k.pass((context,), KA.__index_Global_Linear(context) % Int, args...)
end

const _KwCall = Tuple{NamedTuple,KA.Kernel,Vararg}
function _reverse_call(config::ReverseConfig, args::Tuple, shadows::Tuple, outer...)
    shadows[2] isa Union{Nothing,KA.Kernel} && !by_value(config, 2) || throw(ArgumentError(
        "IRDiff reverse mode cannot differentiate a kernel whose function captures a number that depends on the differentiated arguments. Pass this number as an argument of the kernel."))
    kernel = args[2]
    return IRDiff.kernel_call(
        _launcher(kernel, args[1], Val(false)), KA.backend(kernel), k -> k.f, config, args, shadows, outer...)
end
function _launcher(kernel::KA.Kernel, kw::NamedTuple, ::Val{ALL}) where {ALL}
    launch(pass, xs) = (similar(kernel, ContextPass{ALL}(pass))(xs...; kw...); nothing)
    function launch(pass, xs, config, dxs)
        _launch(config, kw, similar(kernel, ContextPass{ALL}(pass)), xs, nothing, dxs)
        return nothing
    end
    return launch
end
function _record(config::ReverseConfig, args::Tuple, call)
    kw, kernel = args[1], args[2]
    context = _context(kernel, kw)
    context === nothing && return nothing
    kernel = similar(kernel, call.f)
    items = length(KA.ndrange(context))
    sites, uses_groups = _memory(config.ad, kernel, context, call.xs)
    if uses_groups
        kw = _with_groups(kernel, kw, context, call.xs)
        context = _context(kernel, kw)::KA.CompilerMetadata
        items, groups = _counts(context)
        call = call_with_memory(
            with_launch(call, _launcher(kernel, kw, Val(true))), sites, items, groups)
    end
    passes = IRDiff.device_passes(
        config, _signature(similar(kernel, call.f), context, call.xs),
        (call.df === nothing ? ACT_CONST : ACT_DUPLICATED, ACT_CONST, call.activities...);
        aliased = IRDiff._may_alias((call.f, call.xs...)))
    return record_kernel(call, config, passes, items, 1)
end
@kernel_rules _KwCall _reverse_call _record
function IRDiff.modifies(::typeof(Core.kwcall), T::Type{<:_KwCall})
    ntuple(
        k -> k + 1, fieldcount(T) - 1)
end
IRDiff.is_opaque(::typeof(Core.kwcall), ::Type{<:_KwCall}) = true
