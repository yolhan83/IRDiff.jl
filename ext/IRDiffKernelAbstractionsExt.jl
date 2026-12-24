#=============================================================================
 KernelAbstractions

 A kernel of `@kernel` is an ordinary function too, that receives the place of its item in a context. Its launch hides types
 from the compiler on purpose, to save compilation time: the rule is on the whole launch, instead of `KI.call_kernel` (see
 `IRDiffKernelInterfaceExt.jl`).
=============================================================================#
module IRDiffKernelAbstractionsExt

using IRDiff
import KernelAbstractions as KA
const KI = KA.KI
using IRDiff: IRDiffConfig, ReverseConfig, KernelArray, kernel_arrays, ForwardKernel,
              argument_tangents, directions, from_directions

# KernelAbstractions has rules of `EnzymeRules` for its launches, which need the compiler of Enzyme
IRDiff._is_ignored_rule(::KA.Kernel, @nospecialize(argtypes)) = true

# `@private`, a memory of each item, only exists on the device too. Its accesses are those of a `KernelArray`.
@inline function IRDiff.private_array(ctx, ::Type{T}, size::Val) where {T}
    return KernelArray(KA.Scratchpad(ctx, T, size))
end
const _KernelInterfaceExt = Base.get_extension(IRDiff, :IRDiffKernelInterfaceExt)
Base.Experimental.@overlay _KernelInterfaceExt.DEVICE @inline function KA.Scratchpad(
        ctx, ::Type{T}, size::Val) where {T}
    return IRDiff.private_array(ctx, T, size)
end
Base.Experimental.@overlay _KernelInterfaceExt.DEVICE @noinline function IRDiff.private_array(
        ctx, ::Type{T}, ::Val{D}) where {T,D}
    return IRDiff._unknown(KernelArray{
        T,length(D),KA.PrivateArray{T,Tuple{D...},length(D),prod(D)}})
end
@inline function IRDiff.zero_component(
        ::KernelArray{T,N,KA.PrivateArray{T,S,N,L}}) where {T,N,S,L}
    dx = IRDiff.private_array(nothing, T, Val(Tuple(S.parameters)))
    for i in 1:length(dx)
        @inbounds dx[i] = zero(T)
    end
    return dx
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
    derivative = _derivative(config, kw, kernel, args, (df, nothing, ds...))
    # Nothing to run, nor to compile
    derivative === nothing && return nothing, nothing
    similar(kernel, ContextKernel(ForwardKernel(derivative, f, df)))(args, ds; kw...)
    return nothing, nothing
end
function _derivative(
        config::IRDiffConfig, kw::NamedTuple, kernel::KA.Kernel, args::Tuple, dxs::Tuple)
    skip, ndrange, workgroupsize, space = KA.launch_setup(
        kernel, get(kw, :ndrange, nothing), get(kw, :workgroupsize, nothing))
    skip && return nothing
    context = _checked(KA.mkcontext(
        kernel, ndrange, space, KA.select_launch(kernel, workgroupsize, space)))
    backend = KA.backend(kernel)
    on_device(x) = typeof(kernel_arrays(KI.argconvert(backend, x)))
    signature = Tuple{on_device(kernel.f),on_device(context),map(on_device, args)...}
    return IRDiff.device_derivative(config, signature, map(!isnothing, dxs))
end
# Without derivative
function IRDiff.forward_rule(::typeof(_derivative), xs::Tuple, dxs::Tuple)
    (_derivative(xs...), nothing)
end
IRDiff.is_opaque(::typeof(_derivative), ::Type{<:Tuple}) = true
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

@noinline _no_reverse() = throw(ArgumentError(
    "IRDiff reverse mode does not differentiate kernels yet. Use the forward mode, `AutoIRDiffForward()`."))
for (F, A) in ((typeof(KA.launch_tuple), _Launch), (typeof(Core.kwcall), _KwLaunch))
    @eval IRDiff.augmented_rule(::ReverseConfig, ::$F, args::$A, shadows::Tuple) = _no_reverse()
    @eval function IRDiff.reverse_rule(
            ::ReverseConfig, ::$F, dy, kept, args::$A, shadows::Tuple)
        _no_reverse()
    end
end

end
