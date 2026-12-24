#=============================================================================
 KernelInterface

 Every kernel is launched by `KI.call_kernel`, whatever its back end. The rule of this function launches another kernel in its
 place, which computes the values and their derivatives together, with the same groups. The back end compiles it as any
 kernel: nothing here depends on it (see `src/compiler/kernels.jl`).
=============================================================================#
module IRDiffKernelInterfaceExt

using IRDiff
import KernelInterface as KI
import Atomix
using IRDiff: IRDiffConfig, ReverseConfig, @kernel_rules, KernelArray, by_value,
              record_kernel,
              SimilarCall, @kernel_table, _unknown,
              kernel_arrays,
              kernel_derivative, ForwardKernel, argument_tangents, full_tangent,
              directions, from_directions, zero_tangent

# What the host knows of the functions of the device
@kernel_table DEVICE
for f in (:get_local_id, :get_local_size, :get_group_id, :get_num_groups)
    @eval Base.Experimental.@overlay DEVICE @noinline KI.$f(::Type{T}) where {T} = _unknown(@NamedTuple{
        x::T, y::T, z::T})
end
for f in (:get_sub_group_size, :get_max_sub_group_size, :get_num_sub_groups,
    :get_sub_group_id, :get_sub_group_local_id)
    @eval Base.Experimental.@overlay DEVICE @noinline KI.$f(::Type{T}) where {T} = _unknown(T)
end
const _COMMUNICATIONS = (KI.localmemory, KI.shfl, KI.shfl_down, KI.shfl_up,
    KI.shfl_xor, KI.sub_group_any, KI.sub_group_all, KI.sub_group_ballot,
    KI.sub_group_reduce, KI.sub_group_scan, KI.sub_group_exclusive_scan, KI._print)
for f in _COMMUNICATIONS
    @eval Base.Experimental.@overlay DEVICE @noinline function KI.$(nameof(f))(args...)
        IRDiff._UNKNOWN[] = 2
        return _unknown(Any)
    end
end
# The values and their derivatives wait at the same barrier. The write keeps the call at its place.
for f in (:barrier, :sub_group_barrier)
    @eval Base.Experimental.@overlay DEVICE @noinline function KI.$f(args...)
        IRDiff._UNKNOWN[] = 2
        return nothing
    end
end

# Atomic operations on the elements of an array
const _Element{T} = Atomix.IndexableRef{<:KernelArray{T}}
_on_device(ref) = Atomix.IndexableRef(ref.data.data, ref.indices)
@inline Atomix.modify!(ref::_Element, op::O, x, order) where {O} = Atomix.modify!(
    _on_device(ref), op, x, order)
@inline Atomix.get(ref::_Element, order) = Atomix.get(_on_device(ref), order)
@inline Atomix.set!(ref::_Element, x, order) = Atomix.set!(_on_device(ref), x, order)
@inline Atomix.replace!(ref::_Element, old, new, success, failure) = Atomix.replace!(
    _on_device(ref), old, new, success, failure)
Base.Experimental.@overlay DEVICE @noinline function Atomix.modify!(
        ref::_Element{T}, op::O, x, order) where {T,O}
    IRDiff._UNKNOWN[] = 2
    return _unknown(Pair{T,T})
end
Base.Experimental.@overlay DEVICE @noinline function Atomix.get(
        ref::_Element{T}, order) where {T}
    return _unknown(T)
end
Base.Experimental.@overlay DEVICE @noinline function Atomix.set!(ref::_Element, x, order)
    IRDiff._UNKNOWN[] = 2
    return nothing
end
Base.Experimental.@overlay DEVICE @noinline function Atomix.replace!(
        ref::_Element{T}, old, new, success, failure) where {T}
    IRDiff._UNKNOWN[] = 2
    return _unknown(@NamedTuple{old::T, success::Bool})
end

# `@atomic y[i] += x`, or `-=`. `@atomic` gives the old and the new value.
const _Linear = Union{typeof(+),typeof(-)}
@inline _atomic_tangent!(dref, op, ::Nothing, order) = _atomic_tangent!(
    dref, op, zero(eltype(dref)), order)
@inline _atomic_tangent!(dref, op, dx, order) = Atomix.modify!(dref, op, dx, order)
@inline function IRDiff.forward_rule(::typeof(Atomix.modify!),
        xs::Tuple{_Element,_Linear,Any,Any}, dxs::Tuple)
    y = Atomix.modify!(xs...)
    return y, dxs[1] === nothing ? nothing :
    _atomic_tangent!(dxs[1], xs[2], dxs[3], xs[4])
end
@inline function IRDiff.forward_rule(::Val{B}, ::typeof(Atomix.modify!),
        xs::Tuple{_Element,_Linear,Any,Any}, dxs::Tuple) where {B}
    y = Atomix.modify!(xs...)
    dxs[1] === nothing && return y, nothing
    return y,
    TangentBatch(ntuple(
        b -> _atomic_tangent!(dxs[1].vals[b], xs[2],
            dxs[3] === nothing ? nothing : dxs[3].vals[b], xs[4]),
        Val(B)))
end
IRDiff.modifies(::typeof(Atomix.modify!)) = (1,)

# What a kernel cannot do yet: exchange values between its items, by a barrier, a memory of the group, or an atomic operation that
# is not a sum
function _is_unsupported(@nospecialize(call))
    F = fieldtype(call, 1)
    any(f -> F === typeof(f), _COMMUNICATIONS) && return true
    F in (typeof(Atomix.modify!), typeof(Atomix.get), typeof(Atomix.set!),
        typeof(Atomix.replace!)) || return false
    ref = fieldtype(call, 2)
    ref <: _Element && !IRDiff.is_inactive_type(eltype(ref)) || return false
    return !(F === typeof(Atomix.modify!) && fieldtype(call, 3) <: _Linear)
end

function IRDiff.device_derivative(
        config::IRDiffConfig, signature::Type{<:Tuple}, active::Tuple)
    return kernel_derivative(config, DEVICE, _is_unsupported, signature, active)
end

#=
 The function of a compiled kernel. A back end keeps it in its own object, as given in `source`, or in `f`.
=#

function _callable_field(::Type{K}) where {K}
    hasfield(K, :source) ? :source : hasfield(K, :f) ? :f : nothing
end
function _callable(kernel::KI.Kernel)
    field = _callable_field(typeof(kernel.kern))
    field === nothing && throw(ArgumentError(
        "IRDiff cannot differentiate a kernel of the back end $(kernel.backend): its function is not found in a `$(typeof(kernel.kern))`."))
    return getfield(kernel.kern, field)
end
# A kernel has a derivative through the arrays that its function captures
function IRDiff.is_inactive_type(::Type{KI.Kernel{B,K}}) where {B,K}
    field = _callable_field(K)
    return field === nothing || IRDiff.is_inactive_type(fieldtype(K, field))
end

IRDiff.is_opaque(::typeof(KI.kernel_function), ::Type{<:Tuple}) = true
function IRDiff.is_opaque(::typeof(Core.kwcall),
        ::Type{<:Tuple{NamedTuple,typeof(KI.kernel_function),Vararg}})
    return true
end
# The tangent of a kernel is the kernel of the tangent of its function
function _compile(config::IRDiffConfig, kw::NamedTuple, xs::Tuple, df)
    backend, f, rest... = xs
    kernel = KI.kernel_function(backend, f, rest...; kw...)
    IRDiff.is_inactive_type(typeof(kernel)) && return kernel, nothing
    ds = map(directions(config, full_tangent(config, f, df))) do d
        KI.kernel_function(backend, d === nothing ? zero_tangent(f) : d, rest...; kw...)
    end
    return kernel, from_directions(config, ds)
end
function IRDiff.forward_rule(
        config::IRDiffConfig, ::typeof(KI.kernel_function), xs::Tuple, dxs::Tuple)
    return _compile(config, (;), xs, dxs[2])
end
function IRDiff.forward_rule(config::IRDiffConfig, ::typeof(Core.kwcall),
        xs::Tuple{NamedTuple,typeof(KI.kernel_function),Vararg}, dxs::Tuple)
    return _compile(config, xs[1], xs[3:end], dxs[4])
end

function _launch(config::IRDiffConfig, kw::NamedTuple, kernel::KI.Kernel, args::Tuple,
        dkernel, dargs)
    df = dkernel === nothing ? nothing :
         from_directions(config,
        map(d -> d === nothing ? nothing : _callable(d),
            directions(config, dkernel)))
    return _start_derivative(config, kernel, kw, _callable(kernel), df, args, dargs)
end
function _start_derivative(
        config::IRDiffConfig, kernel::KI.Kernel, kw::NamedTuple, f, df, args::Tuple, dargs)
    ds = argument_tangents(config, args, dargs)
    derivative = _derivative(config, kernel.backend, (f, args...), (df, ds...))
    _start(kernel, kw, ForwardKernel(derivative, f, df), (args, ds))
    return nothing, nothing
end
# Runs `f(args...)` on the device, with the groups of `kernel`, which may depend on them
function _start(kernel::KI.Kernel, kw::NamedTuple, f, args::Tuple)
    backend = kernel.backend
    compiled = KI.kernel_function(
        backend, f, Tuple{map(x -> typeof(KI.argconvert(backend, x)), args)...})
    groups, items = _geometry(kernel, compiled, kw)
    others = Base.structdiff(kw, _Geometry)
    KI.call_kernel(compiled, args; numgroups = groups, workgroupsize = items, others...)
    return nothing
end
# The derivative of a derivative: the same launch, without reading the code of the back end that compiles it
function IRDiff.forward_rule(
        config::IRDiffConfig, ::typeof(_start), xs::Tuple, dxs::Tuple)
    kernel, kw, f, args = xs
    return _start_derivative(
        config, kernel, kw, f, full_tangent(config, f, dxs[3]), args, dxs[4])
end
IRDiff.modifies(::typeof(_start)) = (3, 4)
IRDiff.is_opaque(::typeof(_start), ::Type{<:Tuple}) = true
function _derivative(config::IRDiffConfig, backend, xs::Tuple, dxs::Tuple)
    signature = Tuple{map(x -> typeof(kernel_arrays(KI.argconvert(backend, x))), xs)...}
    return IRDiff.device_derivative(config, signature, map(!isnothing, dxs))
end
function _geometry(kernel::KI.Kernel, compiled::KI.Kernel, kw::NamedTuple)
    groups, items = KI.launch_geometry(
        kernel, get(kw, :numgroups, ()), get(kw, :workgroupsize, ()),
        get(kw, :ndrange, ()), get(kw, :max_work_group_size, typemax(Int)))
    limit = KI.max_work_group_size(compiled)
    prod(items) <= limit || throw(ArgumentError(
        "the derivative of this kernel can only be launched with groups of $limit items, not $(prod(items)): give a smaller `workgroupsize`."))
    return groups, items
end
const _Geometry = NamedTuple{(:numgroups, :workgroupsize, :ndrange, :max_work_group_size)}
const _Launch = Tuple{KI.Kernel,Tuple}
const _KwLaunch = Tuple{NamedTuple,typeof(KI.call_kernel),KI.Kernel,Tuple}
function IRDiff.forward_rule(
        config::IRDiffConfig, ::typeof(KI.call_kernel), xs::_Launch, dxs::Tuple)
    return _launch(config, (;), xs..., dxs...)
end
function IRDiff.forward_rule(
        config::IRDiffConfig, ::typeof(Core.kwcall), xs::_KwLaunch, dxs::Tuple)
    return _launch(config, xs[1], xs[3], xs[4], dxs[3], dxs[4])
end
# What a launch writes: the arrays of its arguments, and those that the function captures
IRDiff.modifies(::typeof(KI.call_kernel)) = (1, 2)
IRDiff.modifies(::typeof(Core.kwcall), ::Type{<:_KwLaunch}) = (3, 4)
IRDiff.is_opaque(::typeof(KI.call_kernel), ::Type{<:_Launch}) = true
IRDiff.is_opaque(::typeof(Core.kwcall), ::Type{<:_KwLaunch}) = true

# The functions of a launch that have no derivative. Their code asks the back end, and is not read.
for f in (KI.argument_types, KI.get_backend, KI.synchronize, _derivative)
    @eval IRDiff.forward_rule(::typeof($f), xs::Tuple, dxs::Tuple) = ($f(xs...), nothing)
    @eval IRDiff.is_opaque(::typeof($f), ::Type{<:Tuple}) = true
    @eval function IRDiff.reverse_rule(
            ::ReverseConfig, ::typeof($f), dy, kept, args::Tuple, shadows::Tuple)
        return map(_ -> nothing, args)
    end
end

#=
 Reverse mode. The rule is on the call of the kernel itself, `kernel(args...; kw...)`: it receives the shadow of each argument.
=#

# The function of a kernel, and its shadow, are found in the kernel and in its shadow
function IRDiff.classify_type(::Type{KI.Kernel{B,K}}) where {B,K}
    return IRDiff.is_inactive_type(KI.Kernel{B,K}) ? ACT_CONST : ACT_DUPLICATED
end
function _compile_reverse(kw::NamedTuple, xs::Tuple, by_value::Bool, df)
    kernel = KI.kernel_function(xs...; kw...)
    IRDiff.is_inactive_type(typeof(kernel)) && return kernel, nothing, nothing
    df === nothing && !by_value && return kernel, zero_kernel(kernel, kw, xs), nothing
    IRDiff.classify_type(typeof(xs[2])) == ACT_DUPLICATED || throw(ArgumentError(
        "IRDiff reverse mode cannot differentiate a kernel whose function captures a number that depends on the differentiated arguments. Pass this number as an argument of the kernel."))
    return kernel, KI.kernel_function(xs[1], df, xs[3:end]...; kw...), nothing
end
# The function captures arrays, of which none has a derivative
function zero_kernel(kernel, kw, xs)
    KI.kernel_function(
        xs[1], IRDiff.make_shadow(xs[2]), xs[3:end]...; kw...)
end
# The kernel holds the arrays that its function captures: what it writes is seen through them
struct _Holder{F}
    f::F
end
function IRDiff.behaves_like(::typeof(KI.kernel_function), T::Type{<:Tuple})
    SimilarCall(
        Tuple{Type{_Holder},fieldtype(T, 2)}, 2)
end
function IRDiff.behaves_like(::typeof(Core.kwcall),
        T::Type{<:Tuple{NamedTuple,typeof(KI.kernel_function),Vararg}})
    return SimilarCall(Tuple{Type{_Holder},fieldtype(T, 4)}, 4)
end
const _KwCompile = Tuple{NamedTuple,typeof(KI.kernel_function),Vararg}
function IRDiff.augmented_rule(config::ReverseConfig, ::typeof(KI.kernel_function),
        xs::Tuple, dxs::Tuple)
    return _compile_reverse((;), xs, by_value(config, 2), dxs[2])
end
function IRDiff.augmented_rule(
        config::ReverseConfig, ::typeof(Core.kwcall), xs::_KwCompile, dxs::Tuple)
    return _compile_reverse(xs[1], xs[3:end], by_value(config, 4), dxs[4])
end
function IRDiff.reverse_rule(::ReverseConfig, ::typeof(KI.kernel_function), dy, kept,
        xs::Tuple, dxs::Tuple)
    return map(_ -> nothing, xs)
end
function IRDiff.reverse_rule(::ReverseConfig, ::typeof(Core.kwcall), dy, kept,
        xs::_KwCompile, dxs::Tuple)
    return map(_ -> nothing, xs)
end

function _is_unsupported_reverse(@nospecialize(call))
    F = fieldtype(call, 1)
    return _is_unsupported(call) ||
           F in (typeof(KI.barrier), typeof(KI.sub_group_barrier),
        typeof(IRDiff.private_array))
end
function IRDiff.device_passes(config::ReverseConfig, signature::Type{<:Tuple},
        activities::Tuple; aliased::Bool = true)
    return IRDiff.kernel_passes(
        config, DEVICE, _is_unsupported_reverse, signature, activities; aliased)
end
@inline function IRDiff.device_atomic_add!(a, x, i::Int)
    Atomix.modify!(Atomix.IndexableRef(a, (i,)), +, x, Atomix.monotonic)
    return nothing
end
Base.Experimental.@overlay DEVICE @noinline function IRDiff.atomic_add!(
        a::KernelArray, x, i::Int)
    IRDiff._UNKNOWN[] = 2
    return nothing
end

# `y[i] += x`: the derivative of `y[i]` is also that of `x`. The old and the new value may be used too.
function IRDiff.augmented_rule(::ReverseConfig, ::typeof(Atomix.modify!),
        xs::Tuple{_Element,_Linear,Any,Any}, dxs::Tuple)
    return Atomix.modify!(xs...), nothing, nothing
end
@inline function IRDiff.reverse_rule(
        config::ReverseConfig, ::typeof(Atomix.modify!), dy, kept,
        xs::Tuple{_Element,_Linear,Any,Any}, dxs::Tuple)
    dref = dxs[1]
    dref === nothing && return map(_ -> nothing, xs)
    a, i = dref.data, dref.indices
    dnew = @inbounds a[i...]
    if dy !== nothing
        dnew += dy.second
        IRDiff.atomic_add!(a, dy.first + dy.second, IRDiff._linear_index(a, i...))
    end
    return (nothing, nothing, by_value(config, 3) ? xs[2](dnew) : nothing, nothing)
end

# What runs on the device: the passes receive the number of the item
struct ItemPass{P}
    pass::P
end
IRDiff.Adapt.@adapt_structure ItemPass
@inline function (k::ItemPass)(args::Vararg{Any,N}) where {N}
    i, n = KI.get_global_id(), KI.get_global_size()
    return k.pass((), i.x + (i.y - 1) * n.x + (i.z - 1) * n.x * n.y, args...)
end

const _KwCall = Tuple{NamedTuple,KI.Kernel,Vararg}
# `outer...`: the forward mode, and the tangents of the arguments and of the shadows, for a second derivative
function _reverse_call(config::ReverseConfig, args::Tuple, shadows::Tuple, outer...)
    kw, kernel = args[1], args[2]
    launch(pass, xs) = _start(kernel, kw, ItemPass(pass), xs)
    function launch(pass, xs, config, dxs)
        _start_derivative(
            config, kernel, kw, ItemPass(pass), nothing, xs, dxs)
    end
    return IRDiff.kernel_call(
        launch, kernel.backend, _callable, config, args, shadows, outer...)
end
function _record(config::ReverseConfig, args::Tuple, call)
    kw, kernel = args[1], args[2]
    groups, items = _geometry(kernel, kernel, kw)
    any(iszero, groups) && return nothing
    xs = (call.f, call.xs...)
    signature = Tuple{map(
        x -> typeof(kernel_arrays(KI.argconvert(kernel.backend, x))), xs)...}
    passes = IRDiff.device_passes(
        config, signature, (
            call.df === nothing ? ACT_CONST : ACT_DUPLICATED, call.activities...);
        aliased = IRDiff._may_alias(xs))
    return record_kernel(call, config, passes, prod(groups) * prod(items))
end
function IRDiff.device_array(backend::KI.Backend, E::Type, n::Int)
    KI.allocate(
        backend, E, (max(n, 1),))
end
@kernel_rules _KwCall _reverse_call _record
function IRDiff.modifies(::typeof(Core.kwcall), T::Type{<:_KwCall})
    ntuple(
        k -> k + 1, fieldcount(T) - 1)
end
IRDiff.is_opaque(::typeof(Core.kwcall), ::Type{<:_KwCall}) = true

end
