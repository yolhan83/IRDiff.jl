# IRDiffInterpreter and IR capture pipeline

# The code inferred for one configuration contains its inlining decisions: the owner holds every option that
# `CC.src_inlining_policy` reads. Forward and reverse mode, for instance, keep different calls atomic.
# `rule_world` partitions the cache whenever a new AD rule (rrule/frule/EnzymeRules/@import_chainrule/forward_rule)
# is defined, so previously inlined callees are re-inferred with updated inlining barriers.
#
# A search of the types of boxed variables (`boxes.jl`) has a cache of its own: each inference must see all the writes. Two
# searches are never equal, also after the precompilation of a package.
mutable struct _BoxSearch
    const types::Dict{Symbol,TypeList}         # what is written in each variable
    const visited::Set{Method}                        # the functions inferred
    const writers::Dict{Method,Vector{Symbol}}        # the closures made, and the variables that they write
    changed::Bool
    failed::Bool
end
function _BoxSearch()
    _BoxSearch(Dict{Symbol,TypeList}(), Set{Method}(),
        Dict{Method,Vector{Symbol}}(), false, false)
end

struct IRDiffCacheOwner
    forward::Bool
    numbers::TypeRef
    chainrules_fallback::Bool
    enzyme_rules::Bool
    rule_world::UInt
    boxes::TypeRef
    search::Union{Nothing,_BoxSearch}
    overlay::Union{Nothing,Core.MethodTable}
end

# Julia 1.14 keeps the local inference results in an `InferenceCache`, 1.13 in a vector
const _InferenceCache = isdefined(CC, :InferenceCache) ? CC.InferenceCache :
                        Vector{CC.InferenceResult}

struct IRDiffInterpreter <: CC.AbstractInterpreter
    world::UInt
    rule_world::UInt
    method_table::Union{CC.CachedMethodTable{CC.InternalMethodTable},
        CC.CachedMethodTable{CC.OverlayMethodTable}}
    inf_cache::_InferenceCache
    inf_params::CC.InferenceParams
    opt_params::CC.OptimizationParams
    config::IRDiffConfig
    search::Union{Nothing,_BoxSearch}
end

function IRDiffInterpreter(
        config::IRDiffConfig = IRDiffConfig(); world::UInt = get_world_counter(),
        search::Union{Nothing,_BoxSearch} = nothing)
    overlay = config.overlay
    mt = overlay === nothing ? CC.CachedMethodTable(CC.InternalMethodTable(world)) :
         CC.CachedMethodTable(CC.OverlayMethodTable(world, overlay))
    inf_cache = _InferenceCache()
    inf_params = CC.InferenceParams()
    opt_params = CC.OptimizationParams(
        inlining = true,
        assume_fatal_throw = false
    )
    return IRDiffInterpreter(
        world, _latest_rule_world(world), mt, inf_cache, inf_params, opt_params, config, search)
end

CC.InferenceParams(i::IRDiffInterpreter) = i.inf_params
CC.OptimizationParams(i::IRDiffInterpreter) = i.opt_params
CC.get_inference_world(i::IRDiffInterpreter) = i.world
CC.get_inference_cache(i::IRDiffInterpreter) = i.inf_cache
function CC.cache_owner(i::IRDiffInterpreter)
    IRDiffCacheOwner(
        i.config.forward, i.config.numbers, i.config.chainrules_fallback,
        i.config.enzyme_rules, i.rule_world, i.config.boxes, i.search, i.config.overlay)
end
CC.method_table(i::IRDiffInterpreter) = i.method_table

function CC.src_inlining_policy(
        interp::IRDiffInterpreter,
        mi::Core.MethodInstance,
        @nospecialize(src),
        @nospecialize(info::CC.CallInfo),
        stmt_flag::UInt32
)
    should_block_inlining(interp, mi) && return false
    return invoke(
        CC.src_inlining_policy,
        Tuple{CC.AbstractInterpreter,Core.MethodInstance,Any,CC.CallInfo,UInt32},
        interp, mi, src, info, stmt_flag
    )
end

# Julia only keeps the code of the functions that this cost lets it inline
function CC.compute_inlining_cost(
        interp::IRDiffInterpreter, result::CC.InferenceResult, @nospecialize(optresult))
    !interp.config.forward && _is_threads_body(result.linfo) && return CC.MIN_INLINE_COST
    interp.config.overlay !== nothing && optresult.ir isa IRCode &&
        _needs_the_kernel(optresult.ir) && return CC.MIN_INLINE_COST
    return invoke(CC.compute_inlining_cost,
        Tuple{CC.AbstractInterpreter,CC.InferenceResult,Any}, interp, result, optresult)
end

# The closures of `Threads.@threads`, too long for the cost model of Julia. Inlined in `_loop_task`, their loop accesses its
# arrays directly, and nothing is recorded for the closures. This only matters for the speed.
function _is_threads_body(mi::MethodInstance)::Bool
    def = mi.def
    def isa Method || return false
    occursin("threadsfor_fun", String(def.name)) && return true
    # Julia 1.13 has a closure inside another one, and calls it with this other one
    types = _params(mi.specTypes)
    F = TypeRef(types[1])
    _is_loop_part(F) || return false
    return any(2:length(types)) do i
        T = TypeRef(types[i])
        _is_loop_part(T) && any(P -> P === F.type, fieldtypes(T.type))
    end
end

# Built-in primitive & boundary functions whose calls should remain atomic in IR
const _BLOCKED_MATH_FUNCS = _functions([
    Base.sin, Base.cos, Base.tan, Base.asin, Base.acos, Base.atan,
    Base.sinh, Base.cosh, Base.tanh, Base.asinh, Base.acosh, Base.atanh,
    Base.exp, Base.exp2, Base.exp10, Base.expm1, Base.log, Base.log2, Base.log10, Base.log1p,
    Base.sqrt, Base.cbrt, Base.hypot, Base.sincos, Base.:^, Base.sinpi, Base.cospi, Base.tanpi
])

const _BLOCKED_ARRAY_FUNCS = _functions([
    Base.sum, Base.prod, Base.maximum, Base.minimum, Base.mapreduce,
    LinearAlgebra.dot, LinearAlgebra.norm, LinearAlgebra.tr, LinearAlgebra.det,
    LinearAlgebra.logdet, LinearAlgebra.mul!, LinearAlgebra.lmul!, LinearAlgebra.rmul!,
    LinearAlgebra.ldiv!, LinearAlgebra.rdiv!, LinearAlgebra.axpy!, LinearAlgebra.axpby!,
    LinearAlgebra.cholesky, LinearAlgebra.lu, LinearAlgebra.svd, LinearAlgebra.svdvals,
    LinearAlgebra.eigen, LinearAlgebra.eigvals, LinearAlgebra.opnorm, Base.exp, Base.sqrt,
    Base.view, Base.reshape, Base.vec, Base.permutedims,
    LinearAlgebra.transpose, LinearAlgebra.adjoint,
    Base.copy, Base.copyto!, Base.cat, Base.vcat, Base.hcat, Base.fill!,
    Base.Broadcast.materialize, Base.Broadcast.materialize!
])

const _ALWAYS_INLINE_HELPERS = _functions([
    Base.iterate, Base.eachindex, Base.axes, Base.size, Base.length, Base.ndims,
    Base.eltype, Base.firstindex, Base.lastindex,
    Base.CartesianIndex, Base.UnitRange, Base.StepRange, Base.OneTo, Base.Colon,
    Base.unitrange_last, Base.unsafe_length, Core.nfields, Core.tuple
])

@inline function _is_always_inline_helper(f_val::FuncRef, F::TypeRef)::Bool
    f_val in _ALWAYS_INLINE_HELPERS && return true
    if Base.isType(F.type)
        T = _unwrap_type(TypeRef(_params(F.type)[1]))
        FuncRef(T.type) in _ALWAYS_INLINE_HELPERS && return true
        FuncRef(_wrapper(T)) in _ALWAYS_INLINE_HELPERS &&
            return true
    end
    return false
end

# Additional calls kept atomic in forward mode only (each one has a `forward_rule` or an `frule`).
const _FWD_BLOCKED_MATH_FUNCS = _functions([
    Base.rem, Base.mod, Base.mod2pi, Base.rem2pi, Base.ldexp,
    Base.sinpi, Base.cospi, Base.sincospi, Base.sinc, Base.cosc,
    Base.max, Base.min, Base.abs, Base.abs2, Base.inv,
    Base.copysign, Base.flipsign, Base.clamp,
    Base.:(:), Base.range_start_stop_length, Base.range_start_step_length
])

const _FWD_BLOCKED_ARRAY_FUNCS = _functions([
    Base.push!, Base.pop!, Base.append!, Base.prepend!, Base.resize!, Base.pushfirst!, Base.popfirst!,
    Base.deleteat!, Base.insert!, Base.empty!, Base.sizehint!,
    Base.inv, Base.:/, Base.:\, Base.map, Base.map!, Base.cumsum,
    Base.reverse, Base.reverse!, Base.repeat, Base.circshift, Base.diff, Base.deepcopy,
    LinearAlgebra.lu!, LinearAlgebra.inv!
])

"""
    _should_block_inlining_forward(interp, mi, f_val, arg_params)::Bool

Forward-mode-only part of the inlining barrier: reductions called through `Core.kwcall`, growable
vectors, and functions with an `EnzymeRules.forward` or `ChainRulesCore.frule` rule.
"""
function _should_block_inlining_forward(
        interp::IRDiffInterpreter, mi::MethodInstance,
        f_val::FuncRef, arg_params::TypeList)::Bool
    if f_val.f === Core.kwcall && length(arg_params) >= 3
        _kw_enzyme_rule(
            f_val, TypeRef(Tuple{_raw_types(arg_params)...}), interp.config, true) !==
        :recurse &&
            return true
        _forward_rule_takes_config(f_val, TypeRef(Tuple{_raw_types(arg_params)...})) &&
            return true
        K = _unwrap_type(arg_params[2])
        if K.type isa DataType && isdefined(K.type, :instance) &&
           K.type.instance isa Function
            kf = FuncRef(K.type.instance)
            return (kf in _BLOCKED_ARRAY_FUNCS || kf in _FWD_BLOCKED_ARRAY_FUNCS) &&
                   any(_type_contains_array, arg_params)
        end
        return false
    end
    # The storage of a GPU array is an opaque reference: allocate its tangent as a whole
    if Base.isType(f_val.f) &&
       any((T) -> T.type === UndefInitializer, arg_params) &&
       _unwrap_type(TypeRef(_params(f_val.f)[1])).type <: AbstractGPUArray
        return true
    end
    (f_val.f === _unsetindex! || f_val.f === Base._unsetindex! ||
     f_val.f === Base.deepcopy) &&
        return true
    if f_val in _FWD_BLOCKED_MATH_FUNCS && any(arg_params) do p
        u = _unwrap_type(p).type
        u isa DataType && (u <: AbstractFloat || u <: Complex{<:AbstractFloat})
    end
        return true
    end
    has_arr = any(_type_contains_array, arg_params)
    has_arr && f_val in _FWD_BLOCKED_ARRAY_FUNCS && return true
    argtypes = TypeRef(try
        Tuple{_raw_types(arg_params)...}
    catch
        return false
    end)
    # The rules for functions of other packages; those of Base and its standard libraries are covered above
    mi.def isa Method &&
        !(nameof(Base.moduleroot(mi.def.module)) in (:Core, :Base, :LinearAlgebra)) &&
        has_forward_rule(f_val, argtypes) &&
        return true
    is_enzyme_inactive(f_val, argtypes, true) && return true
    # Its code is differentiated
    ignores_rules(f_val, argtypes) && return false
    _uses_enzyme_forward(f_val, argtypes, interp.config) && return true
    is_imported_chainrule(f_val, argtypes) && return true
    # The rules of ChainRules.jl for Base functions are slower than differentiating their body
    in_linalg = mi.def isa Method && mi.def.module === LinearAlgebra
    return interp.config.chainrules_fallback &&
           has_frule(f_val, argtypes, interp.config; user_only = !in_linalg)
end

function _unwrap_type(T::TypeRef)
    while T.type isa UnionAll
        T = TypeRef(T.type.body)
    end
    return T
end

function _type_contains_gpu(T::TypeRef)::Bool
    T = _unwrap_type(T)
    T.type isa DataType || return false
    if T.type <: AbstractGPUArray
        return true
    end
    if T.type <: SubArray || T.type <: Base.ReshapedArray || T.type <: Transpose ||
       T.type <: Adjoint
        for p in _type_params(T)
            _type_contains_gpu(p) && return true
        end
    end
    if T.type <: Union{Base.Broadcast.Broadcasted,Base.RefValue}
        for p in _type_params(T)
            _type_contains_gpu(p) && return true
        end
    end
    if T.type <: Tuple
        for p in _type_params(T)
            _type_contains_gpu(p) && return true
        end
    end
    return false
end

# Reverse mode differentiates the methods of immutable arrays: no rule writes the shadow that they do not have
function _has_value_array(T::TypeRef)::Bool
    T = _unwrap_type(T)
    T.type isa DataType || return false
    return _is_value_array(T.type) ||
           (T.type <: Union{Base.Broadcast.Broadcasted,Tuple} &&
            any(_has_value_array, _type_params(T)))
end

function _type_contains_array(T::TypeRef)::Bool
    T = _unwrap_type(T)
    T.type isa DataType || return false
    return T.type <: AbstractArray || T.type <: Base.Broadcast.Broadcasted
end

"""
    number_types(T)

`Union` of the dual number types of other packages (real, but neither exact nor `AbstractFloat`) found in `T`.
"""
function number_types(@nospecialize(T), seen::Base.IdSet{Type} = Base.IdSet{Type}())
    T = _unwrap_type(TypeRef(T)).type
    (T isa DataType && !(T in seen)) || return Union{}
    push!(seen, T)
    if T <: Real
        exact = T <: Union{AbstractFloat,Integer,Rational,AbstractIrrational}
        return exact || !Base.isconcretetype(T) || _inactive(T) ? Union{} : T
    elseif T <: Union{AbstractArray,Base.RefValue,Complex}
        found = number_types(_eltype(T), seen)
        found === Union{} || return found
    end
    Base.isconcretetype(T) || return Union{}
    found = TypeList()
    for F in _raw_field_types(T)
        push!(found, number_types(F.type, seen))
    end
    return Union{_raw_types(found)...}
end

# `numbers` if one of the active arguments contains some
function _active_numbers(
        numbers::TypeRef, tt::TypeRef, @nospecialize(activities::Tuple))
    numbers.type === Union{} && return Union{}
    types = _params_from(tt.type, 1)
    for i in 1:min(length(types), length(activities))
        act = activities[i]::ActivityKind
        act != ACT_CONST && number_types(types[i].type) !== Union{} && return numbers.type
    end
    return Union{}
end

# Whether a call on dual numbers must stay as it is: their own package implements it on their fields
function _is_number_call(
        numbers::TypeRef, def::Union{Method,Module}, f::FuncRef, arg_params::TypeList)::Bool
    types = _map_types(_unwrap_type, arg_params)
    # Keep complex arithmetic on dual components intact for the scalar pullbacks.
    if !any(T -> T.type isa DataType && T.type <: numbers.type, types)
        return any(T -> T.type isa DataType && T.type <: Complex{<:numbers.type}, types) &&
               has_primitive_rule(f, types)
    end
    _among(f.f, (convert, float, Base.literal_pow)) && return true
    has_primitive_rule(f, types) && return true
    def isa Method || return false
    for T in types
        T.type isa DataType && T.type <: numbers.type &&
            parentmodule(T.type) === def.module && return true
    end
    return false
end

# The operations of `BigFloat` are foreign calls: they must stay as they are. Those without a rule that return a
# number are refused later, the other ones (comparisons...) are constant.
function _is_bigfloat_call(
        f::FuncRef, F::TypeRef, arg_params::TypeList, def::Union{Method,Module})::Bool
    types = _map_types(_unwrap_type, arg_params)
    has_big = any((T) -> T.type === BigFloat, types)
    has_big && def isa Method && def.module === Base.MPFR && return true
    all(T -> T.type isa DataType && T.type <: Real, types) || return false
    if Base.isType(F.type)
        T = TypeRef(_params(F.type)[1])
        return length(types) == 1 && T.type isa DataType && T.type <: AbstractFloat &&
               (T.type === BigFloat || types[1].type === BigFloat)
    end
    (has_big && !_among(f.f, (real, imag, conj))) || return false
    return has_primitive_rule(f, types) || _is_nary_operation(f, length(types))
end
# `a + b + c` and `a * b * c`, see `rewrite_calls!`
_is_nary_operation(f::FuncRef, n::Int) = n > 2 && (f.f === (+) || f.f === (*))

"""
    should_block_inlining(interp, mi)::Bool

Whether the call of `mi` must stay in the code that is differentiated, because its derivative is known as a whole: a rule,
a primitive, or a function that IRDiff replaces.
"""
function should_block_inlining(interp::IRDiffInterpreter, mi::MethodInstance)::Bool
    T = _unwrap_type(TypeRef(mi.specTypes))
    (T.type isa DataType && T.type <: Tuple) || return false
    params = _params_from(T.type, 1)
    isempty(params) && return false

    F = _unwrap_type(params[1])
    f = (F.type isa DataType && isdefined(F.type, :instance)) ?
        FuncRef(F.type.instance) : FuncRef(F.type)
    args = params[2:end]
    types = _map_types(_unwrap_type, args)
    forward = interp.config.forward

    F.type isa Type && F.type <: _ForwardClosure && return true
    !forward && _is_launch(F, args) && return true
    (forward ? _is_fwd_dict_call(f, F, args) : _is_dict_call(f, F, args)) && return true
    _is_qr_call(f, F, args) && return true
    G = Base.isType(F.type) ? FuncRef(_params(F.type)[1]) : f
    _base_call(G, types, forward) === :none || return true
    # Keep dense workspace allocation as one operation, including its shadow.
    !forward && f.f === similar && length(types) == 1 &&
        types[1].type <: Array{<:Base.IEEEFloat} && return true
    # Always allow small pure-Julia iteration/index helpers to inline so ForOp is clean
    _is_always_inline_helper(f, F) && return false
    _is_entry_access(f, args, forward) && return true
    interp.config.numbers.type === Union{} ||
        !_is_number_call(TypeRef(interp.config.numbers.type), mi.def, f, args) ||
        return true
    _is_kept_number_operation(f, F, args, types, mi.def) && return true
    _is_array_operation(f, args, types, forward) && return true
    _is_spectral_call(f, types) && return true
    (_is_sort_algorithm(f, types) || _random_fill_target(f, types) != 0) && return true
    if forward
        f.f === Core.kwcall && length(args) == 3 && args[2].type === typeof(sort) &&
            _is_sort_call(f, args) && return true
        _should_block_inlining_forward(interp, mi, f, args) && return true
        return interp.config.reverse_rules && _has_reverse_rule(interp, mi, f, args)
    end
    return _is_rewritten_operation(f, args, types) || _has_reverse_rule(interp, mi, f, args)
end

# CRITICAL: Block array getindex/setindex! to keep ForOp clean (no boundscheck CFG pollution)
# and preserve GPU slices / indirect indexing!
function _is_entry_access(f::FuncRef, args::TypeList, forward::Bool)::Bool
    (f.f === Base.getindex || f.f === Base.setindex!) && !isempty(args) &&
        _type_contains_array(args[1]) || return false
    return forward ||
           !_is_array_broadcast(_unwrap_type(args[1])) && !_has_value_array(args[1])
end

# Operations of floating point numbers with a derivative of their own: special functions, which reverse mode sees as
# primitives, and what works on the bits of the numbers
function _is_kept_number_operation(f::FuncRef, F::TypeRef, args::TypeList, types::TypeList,
        def::Union{Method,Module})::Bool
    f in _BLOCKED_MATH_FUNCS &&
        any(
            T -> T.type isa DataType &&
                T.type <: Union{AbstractFloat,Complex{<:AbstractFloat}}, types) &&
        return true
    _is_bigfloat_call(f, F, args, def) && return true
    f.f === fma && has_primitive_rule(f, types) && return true
    (f.f === copysign || f.f === flipsign ||
     f.f === mod && all(T -> T.type === args[1].type, args)) &&
        any(T -> T.type <: AbstractFloat, types) && has_primitive_rule(f, types) &&
        return true
    # `rem(x, y, RoundNearest)`
    f.f === rem && has_primitive_rule(f, types) && return true
    _is_float_part(f, types) && return true
    (f.f === _with_precision || _is_precision_call(f, types)) && return true
    f.f === Base.deepcopy && return true
    G = Base.isType(F.type) ? FuncRef(_params(F.type)[1]) : f
    return _rounding_call(G, types) !== nothing
end

const _REDUCTIONS = (Base.sum, Base.prod, Base.maximum, Base.minimum, Base.mapreduce)

# Broadcasts, and high-level operations on whole arrays (BLAS, ChainRules, primitives)
function _is_array_operation(
        f::FuncRef, args::TypeList, types::TypeList, forward::Bool)::Bool
    # ALWAYS on arrays (CPU & GPU fused broadcast AD)
    _among(f.f, (Base.Broadcast.materialize, Base.Broadcast.materialize!)) && return true
    # Never enter GPUArrays.gpu_call / kernels!
    has_gpu = any(_type_contains_gpu, args)
    has_gpu && (f.f === (+) || f.f === (-)) && return true
    # The shadow of a new array starts at zero, which the code of an allocation does not do
    (has_gpu && f.f === Base.similar || _is_new_gpu_array(f, args)) && return true
    # Reverse mode differentiates the methods of immutable arrays
    has_gpu ||
        any(_type_contains_array, args) &&
            (forward || !any(_has_value_array, args)) || return false
    (f in _BLOCKED_ARRAY_FUNCS || f.f === (*) || f.f === (\)) && return true
    f.f === Core.kwcall && length(args) >= 3 || return false
    K = types[2]
    return K.type isa DataType && isdefined(K.type, :instance) &&
           _among(K.type.instance, _REDUCTIONS)
end

# Calls that `rewrite_calls!` replaces before the reverse pass
function _is_rewritten_operation(f::FuncRef, args::TypeList, types::TypeList)::Bool
    (f.f === prepare_ad || f.f === execute_ad!) && return true
    has_gpu = any(_type_contains_gpu, args)
    if has_gpu
        f.f === Base.map! && return true
    elseif f.f === Base.map
        any(_type_contains_array, args) && !any(_has_value_array, args) && return true
    end
    f.f === Base.mapreduce && length(types) == 3 && _is_array_broadcast(types[3]) &&
        return true
    (f.f === push! || f.f === pop!) && !isempty(types) && types[1].type <: Vector &&
        return true
    return _is_vector_change(f, types) || _is_sort_call(f, types) ||
           _is_object_copy(f, types)
end

# The rules of IRDiff, those of `EnzymeRules`, and those imported from ChainRules (`src/rules/`)
function _has_reverse_rule(
        interp::IRDiffInterpreter, mi::MethodInstance, f::FuncRef, args::TypeList)::Bool
    config = interp.config
    tt = TypeRef(try
        Tuple{_raw_types(args)...}
    catch
        Tuple
    end)
    is_enzyme_inactive(f, tt, true) && return true
    _kw_enzyme_rule(f, tt, config, false) === :enzyme && return true
    has_rule(f, tt) && return true
    # Its code is differentiated
    ignores_rules(f, tt) && return false
    config.enzyme_rules && has_enzyme_rule(f, tt) && return true
    is_imported_chainrule(f, tt) && return true
    # The rules of ChainRules.jl for Base functions are slower than differentiating their body
    in_linalg = mi.def isa Method && mi.def.module === LinearAlgebra
    return config.chainrules_fallback &&
           has_chainrule(f, tt, config; user_only = !in_linalg)
end

function _collect_ir_locations(ir::IRCode)::Vector{String}
    locs = String[]
    seen = Set{String}()
    try
        for i in 1:length(ir.stmts)
            stmt = ir.stmts.stmt[i]
            if stmt isa Core.EnterNode ||
               (stmt isa Expr && stmt.head in (:enter, :leave, :throw_undef_if_not))
                s = "stmt %$i: $(_show_string(stmt))"
                if !(s in seen)
                    push!(seen, s)
                    push!(locs, s)
                end
            end
        end
    catch
    end
    return locs
end

function capture_structured_ir(
        @nospecialize(f),
        @nospecialize(argtypes::Type{<:Tuple}),
        config::IRDiffConfig = IRDiffConfig();
        world::UInt = get_world_counter()
)
    tt = Tuple{Core.Typeof(f),argtypes.parameters...}
    return capture_structured_ir_by_type(
        tt, config; world = world, f = FuncRef(f), argtypes = argtypes)
end

# Value of the `n`-th static parameter of the method `m` called with `args`; the last one holds the variable
# arguments when `isva`
@noinline function _static_parameter(m::Method, n::Int, isva::Bool, args...)
    ps = isva ? Core._compute_sparams(m, Base.front(args)..., last(args)...) :
         Core._compute_sparams(m, args...)
    p = Core._svec_ref(ps, n)
    p isa TypeVar && throw(UndefVarError(p.name, :static_parameter))
    return p
end

# The argument of `m` whose type is its `n`-th static parameter
function _position_of_parameter(m::Method, n::Int)::Union{Nothing,Int}
    sig = TypeRef(m.sig)
    tv = nothing
    for _ in 1:n
        sig.type isa UnionAll || return nothing
        tv, sig = sig.type.var, TypeRef(sig.type.body)
    end
    ps = _params(m.sig)
    for k in 1:length(ps)
        ps[k] === tv && return k
    end
    return nothing
end

"""
    _resolve_static_parameters!(ir, m)

A static parameter is not a constant when an argument is only known by a union of types: compute it from the
arguments, because a generated closure has no static parameters.
"""
function _resolve_static_parameters!(ir::CC.IRCode, m::Method)
    nargs = Int(m.nargs)
    for i in 1:length(ir.stmts)
        inst = ir[SSAValue(i)]
        stmt = inst[:stmt]
        stmt isa Expr || continue
        stmt.head === :static_parameter || continue
        n = stmt.args[1]::Int
        k = _position_of_parameter(m, n)
        inst[:stmt] = if k !== nothing
            Expr(:call, GlobalRef(Core, :typeof), Argument(k))
        else
            Expr(:call, GlobalRef(IRDiff, :_static_parameter), QuoteNode(m), n, m.isva,
                Argument.(1:nargs)...)
        end
    end
    return ir
end

# The IR of `f(x, ys...)` takes `ys` as one tuple: take each of its elements as an argument instead
function _unpack_vararg!(ir::CC.IRCode, tt::TypeRef, n_fixed::Int)
    types = _params_from(tt.type, 1)
    rest = (n_fixed + 1):length(types)
    packed = Argument(n_fixed + 1)
    splice!(ir.argtypes, (n_fixed + 1):length(ir.argtypes), types[rest])
    tup = CC.insert_node!(ir,
        1,
        CC.NewInstruction(
            Expr(:call, GlobalRef(Core, :tuple), Argument.(rest)...), Tuple{_raw_types(types[rest])...}))
    for i in 1:length(ir.stmts)
        inst = ir[SSAValue(i)]
        urs = CC.userefs(inst[:stmt])
        for ur in urs
            ur[] === packed && (ur[] = tup)
        end
        inst[:stmt] = urs[]
    end
    return CC.compact!(ir)
end

# An extension of AbstractInterpreter can invalidate the optimizer, and new
# numeric methods can invalidate IRStructurizer. Keep those dependencies out
# of the recursive AD transforms. Pin only our own single-method entry points.
# Loading a Method from a Ref prevents constant propagation through invoke,
# while the calls inside each entry still use the caller's world.
function _dependency_entry(interp::IRDiffInterpreter, mi::Core.MethodInstance)
    return CC.typeinf_ext_toplevel(interp, mi, CC.SOURCE_MODE_NOT_REQUIRED)
end
function _ir_entry(interp::IRDiffInterpreter, mi::Core.MethodInstance)
    ir, R = CC.typeinf_ircode(interp, mi, nothing)
    return (ir isa IRCode ? _remove_handlers(_remove_disabled_checks(ir)) : ir, TypeRef(R))
end
# The code of a `try` as if no error happened in it: without the `catch`, nor the copy of the `finally` that follows an error (in
# this code, a `finally` is a `catch` that throws the error again). An error that arrives there leaves the function: there is no
# derivative, rather than a wrong one. The same instruction gives their values to the `ScopedValue`s: without it, the
# function would read other ones, so this code is left as it is, and refused later.
function _remove_handlers(ir::IRCode)::IRCode
    enters = filter(s -> s isa Core.EnterNode, ir.stmts.stmt)
    (isempty(enters) || any(s -> isdefined(s, :scope), enters)) && return ir
    for (k, block) in enumerate(ir.cfg.blocks), i in block.stmts
        inst = ir[SSAValue(i)]
        stmt = inst[:stmt]
        if stmt isa Core.EnterNode
            inst[:stmt] = nothing
            stmt.catch_dest == 0 || CC.kill_edge!(ir, k, stmt.catch_dest)
        elseif stmt isa Core.UpsilonNode || stmt isa Expr && stmt.head === :leave
            inst[:stmt] = nothing
        end
    end
    return CC.cfg_simplify!(CC.compact!(ir, true))
end
function _struct_entry(ir::IRCode)
    return _complete_loop_types!(
        IRStructurizer.StructuredIRCode(ir; validate = true, promote = true))
end
# A statement that is only another value, `%6 = %3`, as a `PiNode`: the passes give the derivative of `%6` to `%3` through it. Such
# a copy is what remains of a variable that had several values, before Julia, or `_remove_handlers`, removed the other ones.
function _type_copies!(sci::StructuredIRCode)
    IRStructurizer.walk(sci) do inst, block
        stmt = _statement(inst)
        stmt isa Operand && _is_ref(stmt) && !_is_undef(stmt) &&
            _replace_statement!(
                block, inst.ssa_idx, PiNode(_raw(stmt), _result_type(inst).type))
        nothing
    end
    return sci
end
# The IR of `mi`, and the type of its result
function _infer_ir(interp::IRDiffInterpreter,
        mi::Core.MethodInstance)::Tuple{Union{Nothing,IRCode},TypeRef}
    return invoke(_ir_entry, _IR_METHOD[], interp, mi)::Tuple{Union{Nothing,IRCode},TypeRef}
end
# The type of the result of a rule. In a kernel, the functions that it calls may only have code on the device, for which the table of
# the kernels has stand-ins.
function _rule_return_type(
        f::FuncRef, tt::TypeRef, config::IRDiffConfig, world::UInt)::TypeRef
    config.overlay === nothing && return TypeRef(infer_return_type(f, tt.type, world))
    signature = TypeRef(Tuple{Core.Typeof(f.f),_raw_types(_params_from(tt.type, 1))...})
    mi = try
        resolve_method_instance(signature.type, world)
    catch
        _rethrow_interrupt()
        return TypeRef(Any)
    end
    return _infer_ir(IRDiffInterpreter(config; world), mi)[2]
end
const _DEPENDENCY_METHOD = Ref(only(methods(_dependency_entry)))
const _IR_METHOD = Ref(only(methods(_ir_entry)))
const _STRUCT_METHOD = Ref(only(methods(_struct_entry)))

# Other interpreters can invalidate these independent specializations after
# package precompilation. Overlap their compilation on the first capture only.
# Keep the cost in preparation, and never reserve a thread during execution.
const _warm_compiler = Base.OncePerProcess{Nothing}() do
    if Threads.nthreads() > 1
        @sync begin
            Threads.@spawn precompile(CC.typeinf_local,
                (IRDiffInterpreter, CC.InferenceState, CC.CurrentState))
            Threads.@spawn precompile(_struct_entry, (IRCode,))
            precompile(_ir_entry, (IRDiffInterpreter, Core.MethodInstance))
        end
    end
    return nothing
end

# SOURCE_MODE_NOT_REQUIRED needs only a dependency valid for this owner and
# world. A cache hit needs no new compiler invocation or executable code.
function _infer_dependency(interp::IRDiffInterpreter, mi::Core.MethodInstance)
    ci = CC.get(CC.code_cache(interp), mi, nothing)
    ci isa Core.CodeInstance && return ci
    return invoke(_dependency_entry, _DEPENDENCY_METHOD[],
        interp, mi)::Union{Nothing,Core.CodeInstance}
end

function _track_code_instance!(mi::Core.MethodInstance, interp::IRDiffInterpreter)
    mi.def isa Method || return nothing
    ci = _infer_dependency(interp, mi)
    if ci isa Core.CodeInstance
        stack = _ci_stack()
        isempty(stack) || _push_ci!(stack[end], ci)
    end
    return ci
end

# A generated closure depends on methods that the captured code does not mention: those that the rules call, in
# particular in their pullbacks. Julia ends the validity of its `CodeInstance` when one of them is redefined.
# Not specialized, as `check_strict`: each closure has its own type.
function _track_closure!(@nospecialize(oc::Core.OpaqueClosure))
    stack = _ci_stack()
    isempty(stack) && return nothing
    for mi in Base.specializations(oc.source::Method)
        mi isa Core.MethodInstance && isdefined(mi, :cache) || continue
        ci = mi.cache::Core.CodeInstance
        while true
            _push_ci!(stack[end], ci)
            isdefined(ci, :next) || break
            ci = ci.next::Core.CodeInstance
        end
    end
    return nothing
end

"""
    capture_structured_ir_by_type(tt, config; world) -> (mi, sci, ret_type)

Same as `capture_structured_ir`, for a full call signature `Tuple{typeof(f), argtypes...}`
(`f` itself may only be known by its type, e.g. a closure built inside the differentiated code).
"""
function capture_structured_ir_by_type(
        @nospecialize(tt::Type{<:Tuple}),
        config::IRDiffConfig = IRDiffConfig();
        world::UInt = get_world_counter(),
        f::FuncRef = FuncRef(_params(tt)[1]),
        @nospecialize(argtypes=_tuple_type(_params_from(tt, 2)))
)
    mi, sci, R, _ = _capture_with_boxes(tt, config, world, f, argtypes)
    return (mi, sci, R)
end

# As `capture_structured_ir_by_type`, with the configuration to use for the functions called: it holds the types found for the
# boxed variables
function _capture_with_boxes(@nospecialize(tt::Type{<:Tuple}), config::IRDiffConfig,
        world::UInt, f::FuncRef, @nospecialize(argtypes))
    F = TypeRef(_params(tt)[1])
    _is_opaque_function(F) &&
        return _capture_opaque(
            _opaque_info(F), F, _params_from(tt, 2), _opaque_result_of(F), config)
    if F.type isa DataType && F.type <: Core.OpaqueClosure
        # The same entry plan can receive different closures of this signature.
        _check_opaque_signature(F, TypeRef(argtypes))
        R = TypeRef(_params(F.type)[2])
        mi = resolve_method_instance(tt, world)
        return mi, _single_call_sci(FuncRef(Argument(1)), TypeRef(tt), R), R, config
    end
    mi = resolve_method_instance(tt, world)
    if F.type isa Type && F.type <: _ForwardClosure
        sci, R = _forward_closure_source(tt, config, world)
        return (mi, sci, R, config)
    end
    # The tasks of a `Threads.@threads` loop, one after the other
    serial = F.type === typeof(_run_loop) ? FuncRef(_serial_loop) :
             F.type === typeof(Threads.threading_run) ? FuncRef(_serial_threading_run) :
             FuncRef(nothing)
    if serial.f !== nothing
        types = _params_from(tt, 2)
        _, sci, R, config = _capture_with_boxes(
            Tuple{Core.Typeof(serial.f),_raw_types(types)...}, config, world, serial, _tuple_type(types))
        return (mi, sci, R, config)
    end
    interp = IRDiffInterpreter(config; world = world)
    # Resolve once: the IR and the tracked dependency must use the same specialization.
    _warm_compiler()
    ir, inferred = _infer_ir(interp, mi)
    if ir !== nothing && _makes_box(ir)
        _warn_boxes(ir, mi, config, world)
        boxes = _find_boxes(mi, config, world)
        if boxes !== config.boxes
            config = _derived_config(config; boxes)
            interp = IRDiffInterpreter(config; world)
            ir, inferred = _infer_ir(interp, mi)
        end
    end
    if ir === nothing
        throw(IRDiffStructurizationError(
            f.f, argtypes, "typeinf_ircode returned no IR", String[]))
    end
    _track_code_instance!(mi, interp)
    _resolve_const_partitions!(ir)
    mi.def isa Method && _resolve_static_parameters!(ir, mi.def)
    def = mi.def
    if !config.forward && def isa Method && def.isva
        ir = _unpack_vararg!(ir, TypeRef(tt), Int(def.nargs) - 1)
    end
    sci = try
        _structured_code!(ir, inferred, config)
    catch e
        locs = _collect_ir_locations(ir)
        throw(IRDiffStructurizationError(
            f.f, argtypes, _error_string(e), locs))
    end
    return (mi, sci, inferred, config)
end
function _structured_code!(
        ir::IRCode, inferred::TypeRef, config::IRDiffConfig)::StructuredIRCode
    sci = invoke(_struct_entry, _STRUCT_METHOD[], ir)::StructuredIRCode
    _type_copies!(sci)
    config.forward || _count_array_loops!(sci, config.verify_ir)
    # Each return must end the code that runs (see `early_returns.jl`)
    _lift_nested_returns!(sci, inferred.type, config.verify_ir)
    config.forward || _lift_loop_exits!(sci, config.verify_ir)
    return _name_opaques!(sci)
end
