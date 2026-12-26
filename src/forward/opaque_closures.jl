# Plans of `OpaqueClosure`s in forward mode (user closures and derivatives of higher order)

const _OPAQUE_PLAN_CACHE = Dict{_Key,_CachedPlan}()

function _opaque_plan(@nospecialize(oc::Core.OpaqueClosure),
        @nospecialize(mask::_Mask), config::IRDiffConfig;
        world::UInt = get_world_counter(), in_progress::_InProgress = _InProgress(),
        argtypes::TypeRef = TypeRef(_params(typeof(oc))[1]))
    oc_world = UInt(oc.world)
    captures = typeof(oc.captures)
    key = _Key((oc.source, oc_world, captures, argtypes.type, mask, config))
    cached = _cached_plan(_OPAQUE_PLAN_CACHE, key, world)
    cached === nothing || return cached::ForwardADPlan
    R = TypeRef(_params(typeof(oc))[2])
    arg_ts = _params_from(argtypes.type, 1)
    mi, sci, R_cap = _capture_opaque(
        _opaque_info_of(FuncRef(oc)), TypeRef(typeof(oc)), arg_ts, R, config)
    R_use = Base.isconcretetype(R.type) ? R : R_cap
    # A gradient may only use the tape of the forward pass. Keep the calling
    # convention but let the compiler remove dead scalar reductions.
    if config.discard_result && R_use.type <: Base.IEEEFloat &&
       sci.entry.terminator isa ReturnNode
        sci.entry.terminator = ReturnNode(R_use.type === Float64 ? 0.0 :
                                          R_use.type === Float32 ? 0.0f0 : Float16(0))
    end
    cis = Core.CodeInstance[]
    plan = @_collect_cis cis begin
        _compile_forward_plan(
            _Key((oc.source, oc_world, captures, argtypes.type, mask)),
            TypeRef(Tuple{typeof(oc),_raw_types(arg_ts)...}), mask,
            sci, mi, R_use, _with_discarded_result(config, false), world, in_progress)
    end
    _store_plan!(_OPAQUE_PLAN_CACHE, key, plan, world, cis)
    _propagate_cis!(cis)
    return plan
end
# As `_forward_plan`: for the code that runs, without keywords
@noinline function _plan_of_opaque(@nospecialize(oc::Core.OpaqueClosure),
        @nospecialize(mask::Tuple), config::IRDiffConfig,
        argtypes::TypeRef = TypeRef(_params(typeof(oc))[1]))
    return _opaque_plan(oc, mask, config; argtypes)
end

# The trailing arguments are the function tangent and one tangent per primal.
@inline function _opaque_call_plan(oc, mask, config, args::Tuple)
    n = (length(args) - 1) ÷ 2
    argtypes = Tuple{map(Core.Typeof, args[1:n])...}
    return _plan_of_opaque(oc, _opaque_mask(mask), config, TypeRef(argtypes))
end

struct _OpaqueSlot{C}
    source::Method
    captures::DataType
    oc_world::UInt
    config::IRDiffConfig
    world::UInt
    closure::C
end

mutable struct _OpaqueFastCache{C}
    @atomic slot::Union{Nothing,_OpaqueSlot{C}}
    _OpaqueFastCache{C}() where {C} = new{C}(nothing)
end

const _OPAQUE_FAST_CACHES = Vector{Any}()
function _clear_opaque_plans!()
    empty!(_OPAQUE_PLAN_CACHE)
    for c in _OPAQUE_FAST_CACHES
        @atomic c.slot = nothing
    end
    return nothing
end

function _new_opaque_fast_cache(::Type{C}) where {C}
    c = _OpaqueFastCache{C}()
    lock(_PLAN_CACHE_LOCK) do
        push!(_OPAQUE_FAST_CACHES, c)
    end
    return c
end

@noinline function _call_opaque_slow(
        cache::_OpaqueFastCache{C}, config::IRDiffConfig, ::Val{Mask}, argtypes::TypeRef,
        oc::Core.OpaqueClosure, args::Vararg{Any,N}) where {C,Mask,N}
    w = Base.get_world_counter()
    oc_world = UInt(oc.world)
    caps = typeof(oc.captures)
    plan = _plan_of_opaque(oc, Mask, config, argtypes)
    cl = plan.closure::C
    @atomic cache.slot = _OpaqueSlot{C}(oc.source::Method, caps, oc_world, config, w, cl)
    return cl(oc, args...)
end

# The plan is looked up at run time, but the type of its closure follows from the type of `oc` when `R` is concrete.
# A lock-free atomic 1-slot cache per `(Mask, W, A_call, R)` avoids locking and allocating `_Key` on hot paths.
@generated function _call_opaque(
        config::IRDiffConfig, ::Val{Mask}, ::Val{W}, oc::Core.OpaqueClosure{A,R},
        args::Vararg{Any,N}) where {Mask,W,A,R,N}
    nvals = (N - 1) ÷ 2
    A_call = Tuple{args[1:nvals]...}
    A_call <: A || return :(_check_opaque_signature(TypeRef(typeof(oc)), TypeRef($A_call)))
    if Base.isconcretetype(R)
        C = _forward_closure_type(vcat(TypeList[oc], _params_from(A_call, 1)), Mask, R, W)
        cache = _new_opaque_fast_cache(C)
        return quote
            Base.@_inline_meta
            s = @atomic $(cache).slot
            w = Base.get_world_counter()
            oc_world = UInt(oc.world)
            caps = typeof(oc.captures)
            if s !== nothing && s.source === oc.source && s.captures === caps &&
               s.oc_world == oc_world && s.config === config && s.world == w
                return s.closure(oc, args...)
            end
            return _call_opaque_slow(
                $cache, config, Val(Mask), TypeRef($A_call), oc, args...)
        end
    end
    return quote
        plan = _plan_of_opaque(oc, Mask, config, TypeRef($A_call))
        return plan.closure(oc, args...)
    end
end
@inline function _call_opaque(
        config::IRDiffConfig, mask::Val, oc::Core.OpaqueClosure,
        args::Vararg{Any,N}) where {N}
    return _call_opaque(config, mask, Val(config.width), oc, args...)
end

function _child_closure(b::FwdBuilder, @nospecialize(tt), @nospecialize(mask::_Mask))
    rec = get(b.in_progress, _Key((tt, mask)), nothing)
    if rec !== nothing
        rec.used = true
        return rec
    end
    return get_or_compile_forward_plan(
        tt, mask, b.config; world = b.world, in_progress = b.in_progress).closure
end
