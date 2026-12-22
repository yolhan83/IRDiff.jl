# IRDiffInterpreter and IR capture pipeline for Julia 1.13

# The code inferred for one configuration contains its inlining decisions: the owner holds every option that
# `CC.src_inlining_policy` reads. Forward and reverse mode, for instance, keep different calls atomic.
# `rule_world` partitions the cache whenever a new AD rule (rrule/frule/EnzymeRules/@import_chainrule/jvp)
# is defined, so previously inlined callees are re-inferred with updated inlining barriers.
struct IRDiffCacheOwner
    forward::Bool
    numbers::TypeRef
    chainrules_fallback::Bool
    enzyme_rules::Bool
    rule_world::UInt
end

# Julia 1.14 keeps the local inference results in an `InferenceCache`, 1.13 in a vector
const _InferenceCache = isdefined(CC, :InferenceCache) ? CC.InferenceCache :
                        Vector{CC.InferenceResult}

struct IRDiffInterpreter <: CC.AbstractInterpreter
    world::UInt
    rule_world::UInt
    method_table::CC.CachedMethodTable{CC.InternalMethodTable}
    inf_cache::_InferenceCache
    inf_params::CC.InferenceParams
    opt_params::CC.OptimizationParams
    config::IRDiffConfig
end

function IRDiffInterpreter(
        config::IRDiffConfig = IRDiffConfig(); world::UInt = get_world_counter())
    mt = CC.CachedMethodTable(CC.InternalMethodTable(world))
    inf_cache = _InferenceCache()
    inf_params = CC.InferenceParams()
    opt_params = CC.OptimizationParams(
        inlining = true,
        assume_fatal_throw = false
    )
    return IRDiffInterpreter(
        world, _latest_rule_world(world), mt, inf_cache, inf_params, opt_params, config)
end

CC.InferenceParams(i::IRDiffInterpreter) = i.inf_params
CC.OptimizationParams(i::IRDiffInterpreter) = i.opt_params
CC.get_inference_world(i::IRDiffInterpreter) = i.world
CC.get_inference_cache(i::IRDiffInterpreter) = i.inf_cache
function CC.cache_owner(i::IRDiffInterpreter)
    IRDiffCacheOwner(
        i.config.forward, i.config.numbers, i.config.chainrules_fallback,
        i.config.enzyme_rules, i.rule_world)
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

# Additional calls kept atomic in forward mode only (each one has a `jvp` or an `frule`).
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
    Base.reverse, Base.reverse!, Base.repeat, Base.circshift, Base.diff, Base.deepcopy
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
    # `jvp` rules of other packages; those of Base and its standard libraries are covered above
    mi.def isa Method &&
        !(nameof(Base.moduleroot(mi.def.module)) in (:Core, :Base, :LinearAlgebra)) &&
        hasmethod(
            jvp, Tuple{Core.Typeof(f_val.f),Tuple{_raw_types(arg_params)...},Tuple}) &&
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
    if T.type <: Base.Broadcast.Broadcasted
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

function should_block_inlining(interp::IRDiffInterpreter, mi::MethodInstance)::Bool
    T = _unwrap_type(TypeRef(mi.specTypes))
    (T.type isa DataType && T.type <: Tuple) || return false
    params = _params_from(T.type, 1)
    isempty(params) && return false

    F = _unwrap_type(params[1])
    f_val = (F.type isa DataType && isdefined(F.type, :instance)) ?
            FuncRef(F.type.instance) : FuncRef(F.type)
    arg_params = params[2:end]

    F.type isa Type && F.type <: _ForwardClosure && return true
    (interp.config.forward ? _is_fwd_dict_call(f_val, F, arg_params) :
     _is_dict_call(f_val, F, arg_params)) && return true
    _is_qr_call(f_val, F, arg_params) && return true

    # Keep dense workspace allocation as one operation, including its shadow.
    if !interp.config.forward && f_val.f === similar && length(arg_params) == 1 &&
       _unwrap_type(arg_params[1]).type <: Array{<:Base.IEEEFloat}
        return true
    end

    # Always allow small pure-Julia iteration/index helpers to inline so ForOp is clean
    if _is_always_inline_helper(f_val, F)
        return false
    end

    # CRITICAL: Block array getindex/setindex! to keep ForOp clean (no boundscheck CFG pollution)
    # and preserve GPU slices / indirect indexing!
    immutable_arrays = !interp.config.forward && any(_has_value_array, arg_params)
    if f_val.f === Base.getindex || f_val.f === Base.setindex!
        if !isempty(arg_params) && _type_contains_array(arg_params[1]) &&
           (interp.config.forward || !_is_array_broadcast(_unwrap_type(arg_params[1]))) &&
           !(immutable_arrays && _has_value_array(arg_params[1]))
            return true
        end
    end

    interp.config.numbers.type === Union{} ||
        !_is_number_call(TypeRef(interp.config.numbers.type), mi.def, f_val, arg_params) ||
        return true

    # Block core transcendental/special math calls on floats so reverse uses clean primitives
    if f_val in _BLOCKED_MATH_FUNCS
        if any(
            (p) -> let u = _unwrap_type(p).type
                u isa DataType && (u <: AbstractFloat || u <: Complex{<:AbstractFloat})
            end, arg_params)
            return true
        end
    end

    _is_bigfloat_call(f_val, F, arg_params, mi.def) && return true
    # These work on the bits of the numbers
    (f_val.f === copysign ||
     f_val.f === mod && all(T -> T.type === arg_params[1].type, arg_params)) &&
        any(T -> _unwrap_type(T).type <: AbstractFloat, arg_params) &&
        has_primitive_rule(f_val, _map_types(_unwrap_type, arg_params)) &&
        return true
    number_types = _map_types(_unwrap_type, arg_params)
    _is_float_part(f_val, number_types) && return true
    (f_val.f === _with_precision || _is_precision_call(f_val, number_types)) && return true
    f_val.f === Base.deepcopy && return true
    _rounding_call(
        Base.isType(F.type) ? FuncRef(_params(F.type)[1]) : f_val, number_types) ===
    nothing ||
        return true

    # `rem(x, y, RoundNearest)` works on the bits of the numbers
    f_val.f === rem &&
        has_primitive_rule(FuncRef(rem), _map_types(_unwrap_type, arg_params)) &&
        return true

    # Block Broadcast.materialize / materialize! ALWAYS on arrays (CPU & GPU fused broadcast AD)
    if f_val.f === Base.Broadcast.materialize || f_val.f === Base.Broadcast.materialize!
        return true
    end

    # Block GPU boundary operations completely (never enter GPUArrays.gpu_call / kernels!)
    has_gpu = any(_type_contains_gpu, arg_params)
    if has_gpu
        if f_val in _BLOCKED_ARRAY_FUNCS || f_val.f === (*) || f_val.f === (\) ||
           f_val.f === (+) || f_val.f === (-)
            return true
        end
    end

    # Block LinearAlgebra / high-level array operations on AbstractArray (use BLAS / ChainRules / primitives)
    has_arr = has_gpu || (!immutable_arrays && any(_type_contains_array, arg_params))
    if has_arr
        if f_val in _BLOCKED_ARRAY_FUNCS || f_val.f === (*) || f_val.f === (\)
            return true
        end
        if f_val.f === Core.kwcall && length(arg_params) >= 3
            K = _unwrap_type(arg_params[2])
            if K.type isa DataType && isdefined(K.type, :instance) &&
               (K.type.instance === Base.sum || K.type.instance === Base.prod ||
                K.type.instance === Base.maximum || K.type.instance === Base.minimum ||
                K.type.instance === Base.mapreduce)
                return true
            end
        end
    end

    if interp.config.forward
        f_val.f === Core.kwcall && length(arg_params) == 3 &&
            arg_params[2].type === typeof(sort) && _is_sort_call(f_val, arg_params) &&
            return true
        return _should_block_inlining_forward(interp, mi, f_val, arg_params)
    end

    (f_val.f === prepare_ad || f_val.f === execute_ad!) && return true
    # `rewrite_calls!` replaces `map` over arrays
    has_arr && !has_gpu && f_val.f === Base.map && return true
    has_gpu && f_val.f === Base.map! && return true
    f_val.f === Base.mapreduce && length(arg_params) == 3 &&
        _is_array_broadcast(_unwrap_type(arg_params[3])) &&
        return true
    (f_val.f === push! || f_val.f === pop!) && !isempty(arg_params) &&
        _unwrap_type(arg_params[1]).type <: Vector && return true
    _is_vector_change(f_val, _map_types(T -> _unwrap_type(T).type, arg_params)) &&
        return true
    _is_sort_call(f_val, _map_types(T -> _unwrap_type(T).type, arg_params)) && return true
    _is_object_copy(f_val, _map_types(T -> _unwrap_type(T).type, arg_params)) && return true

    # Check registered EnzymeRules & imported ChainRules (defined in rules.jl)
    argtypes_tup = TypeRef(try
        Tuple{_raw_types(arg_params)...}
    catch
        Tuple
    end)
    is_enzyme_inactive(f_val, argtypes_tup, true) && return true
    _kw_enzyme_rule(f_val, argtypes_tup, interp.config, false) === :enzyme && return true
    # Its code is differentiated
    ignores_rules(f_val, argtypes_tup) && return false
    has_enzyme_rule(f_val, argtypes_tup, !interp.config.enzyme_rules) && return true
    is_imported_chainrule(f_val, argtypes_tup) && return true
    if interp.config.chainrules_fallback
        # The rules of ChainRules.jl for Base functions are slower than differentiating their body
        in_linalg = mi.def isa Method && mi.def.module === LinearAlgebra
        if has_chainrule(f_val, argtypes_tup, interp.config; user_only = !in_linalg)
            return true
        end
    end

    return false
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
    return CC.typeinf_ircode(interp, mi, nothing)
end
function _struct_entry(ir::IRCode)
    return IRStructurizer.StructuredIRCode(ir; validate = true, promote = true)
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
function _track_closure!(oc::Core.OpaqueClosure)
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
    mi = resolve_method_instance(tt, world)
    F = TypeRef(_params(tt)[1])
    if F.type isa Type && F.type <: _ForwardClosure
        sci, R = _forward_closure_source(tt, config, world)
        return (mi, sci, R)
    end
    interp = IRDiffInterpreter(config; world = world)
    # Resolve once: the IR and the tracked dependency must use the same specialization.
    _warm_compiler()
    ir, inferred = invoke(
        _ir_entry, _IR_METHOD[], interp, mi)::Tuple{Union{Nothing,IRCode},Type}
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
        invoke(_struct_entry, _STRUCT_METHOD[], ir)::StructuredIRCode
    catch e
        locs = _collect_ir_locations(ir)
        throw(IRDiffStructurizationError(
            f.f, argtypes, _error_string(e), locs))
    end
    config.forward || _count_array_loops!(sci, config.verify_ir)
    # Each return must end the code that runs (see `early_returns.jl`)
    _lift_nested_returns!(sci, inferred, config.verify_ir)
    return (mi, sci, TypeRef(inferred))
end
