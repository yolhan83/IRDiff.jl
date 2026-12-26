#=============================================================================
 The code of an `OpaqueClosure`, for both modes

 Its type gives its arguments and its result, not its code. IRDiff finds the code of a function, its plans and its effects
 from its type: where the closure is known, `_OpaqueFunction{id}` replaces it, an ordinary function whose type says which
 code it has. Two closures with the same code, world and capture type have the same `id`: what they capture is read in the
 closure that runs.
=============================================================================#

struct _OpaqueFunction{id,O<:Core.OpaqueClosure} <: Function
    closure::O
end
const _OPAQUE_FUNCTION_NAME = Base.typename(_OpaqueFunction)
_is_opaque_function(F::TypeRef)::Bool = F.type isa DataType &&
                                        F.type.name === _OPAQUE_FUNCTION_NAME
@inline (f::_OpaqueFunction)(args::Vararg{Any,N}) where {N} = f.closure(args...)

# Metadata of an `OpaqueClosure` code entry, without retaining runtime instances or captured data.
struct _OpaqueInfo
    source::Method
    world::UInt
    captures::TypeRef
end

# One id per `(source, world, typeof(captures))`. It calls the functions as they were defined in the world where it was created.
const _OPAQUE_CODES = Dict{Int,_OpaqueInfo}()
const _OPAQUE_IDS = Dict{Tuple{Method,UInt,DataType},Int}()
const _LAST_OPAQUE_ID = Ref(0)
# The numbers are not used again: a type that is still in use must not get another code
_clear_opaque_codes!() = (empty!(_OPAQUE_CODES); empty!(_OPAQUE_IDS); nothing)

_opaque_source(oc::FuncRef)::Method = getfield(oc.f::Core.OpaqueClosure, :source)::Method
_opaque_world(oc::FuncRef)::UInt = UInt(getfield(oc.f::Core.OpaqueClosure, :world)::Int)
_captured_type(oc::FuncRef)::TypeRef = TypeRef(typeof(getfield(
    oc.f::Core.OpaqueClosure, :captures)))
_opaque_info_of(oc::FuncRef)::_OpaqueInfo = _OpaqueInfo(
    _opaque_source(oc), _opaque_world(oc), _captured_type(oc))
_opaque_type_of(F::TypeRef)::TypeRef = TypeRef(_params(F.type)[2])
_opaque_result_of(F::TypeRef)::TypeRef = TypeRef(_params(_opaque_type_of(F).type)[2])

function _opaque_function(oc::FuncRef)::FuncRef
    info = _opaque_info_of(oc)
    key = (info.source, info.world, info.captures.type::DataType)
    id = lock(_PLAN_CACHE_LOCK) do
        get!(_OPAQUE_IDS, key) do
            _OPAQUE_CODES[_LAST_OPAQUE_ID[] += 1] = info
            _LAST_OPAQUE_ID[]
        end
    end
    return FuncRef(_construct(_OpaqueFunction{id,typeof(oc.f)}, oc.f))
end
function _opaque_info(F::TypeRef)::_OpaqueInfo
    id = _params(F.type)[1]::Int
    return lock(_PLAN_CACHE_LOCK) do
        get(_OPAQUE_CODES, id) do
            throw(ArgumentError("IRDiff: the code of an `OpaqueClosure` was forgotten by `clear_plan_cache!`. Prepare the derivative again."))
        end
    end
end

# The code of a derivative: the passes that prepare the code of the user have already run on it, and its loops give more
# values than they receive
function _is_derivative_code(F::TypeRef)::Bool
    F.type isa Type || return false
    F.type <: _ForwardClosure && return true
    return _is_opaque_function(F) &&
           haskey(_CLOSURE_SOURCES, _opaque_info(F).source)
end

# The closures that the code calls, once they are known
function _name_opaques!(sci::StructuredIRCode)
    IRStructurizer.walk(sci) do inst, block
        call = _extract_call(_statement(inst))
        call.fn.f isa Core.OpaqueClosure && _replace_statement!(block, inst.ssa_idx,
            Expr(:call, _opaque_function(call.fn).f, _raws(call.args)...))
        nothing
    end
    return sci
end

# The method behind an opaque closure may accept a wider signature than its public
# interface. Never specialize it for arguments rejected by the closure itself.
function _check_opaque_signature(O::TypeRef, args::TypeRef)
    A = TypeRef(_params(O.type)[1])
    args.type <: A.type || throw(ArgumentError(
        "IRDiff cannot call OpaqueClosure $(O.type) with arguments $(args.type), expected $(A.type)"))
    return nothing
end

# Its method takes what it captures as its first argument. `T`: the type that stands for it.
function _opaque_instance(info::_OpaqueInfo, T::TypeRef, arg_ts::TypeList)::MethodInstance
    return CC.specialize_method(
        info.source, Tuple{T.type,_raw_types(arg_ts)...}, Core.svec())
end

# As `_capture_with_boxes`. `F` is the type of the first argument of the code: that of the closure, or an `_OpaqueFunction`.
function _capture_opaque(
        info::_OpaqueInfo, F::TypeRef, arg_ts::TypeList, R::TypeRef, config::IRDiffConfig)
    O = _is_opaque_function(F) ? _opaque_type_of(F) : F
    _check_opaque_signature(O, TypeRef(_tuple_type(arg_ts)))
    mi = _opaque_instance(info, F, arg_ts)
    if haskey(_CLOSURE_SOURCES, info.source)
        sci = copy(_CLOSURE_SOURCES[info.source]::StructuredIRCode)
        _read_captures_sci!(sci, info, F)
        return (mi, _name_opaques!(sci), R, config)
    end
    interp = IRDiffInterpreter(config; world = info.world)
    _warm_compiler()
    own = _opaque_instance(info, info.captures, arg_ts)
    ir, inferred = _infer_ir(interp, own)
    if ir !== nothing && _makes_box(ir)
        _warn_boxes(ir, own, config, info.world)
        boxes = _find_boxes(own, config, info.world)
        if boxes !== config.boxes
            config = _derived_config(config; boxes)
            interp = IRDiffInterpreter(config; world = info.world)
            ir, inferred = _infer_ir(interp, own)
        end
    end
    ir === nothing && throw(ArgumentError(
        "IRDiff cannot read the code of the `OpaqueClosure` $(info.source)"))
    _track_code_instance!(own, interp)
    _resolve_const_partitions!(ir)
    _resolve_static_parameters!(ir, info.source)
    if !config.forward && info.source.isva
        ir = _unpack_vararg!(ir, TypeRef(own.specTypes), Int(info.source.nargs) - 1)
    end
    ret = inferred.type !== Union{} && inferred.type <: R.type ? inferred : R
    return (mi, _structured_code!(_read_captures!(ir, info, F), ret, config), ret, config)
end

# Replace `Argument(1)` (the closure environment) in a registered `StructuredIRCode` when it is read,
# as in `_avoid_hoisted_zero_capture`.
function _read_captures_sci!(
        sci::StructuredIRCode, info::_OpaqueInfo, F::TypeRef)::StructuredIRCode
    if _count_uses(sci.entry, _arg_key(1)) > 0
        m = sci.entry.body
        if _is_opaque_function(F)
            self_id = (sci.max_ssa_idx += 1)
            cap_id = (sci.max_ssa_idx += 1)
            _count_uses!(sci.entry, _arg_key(1), Operand(SSAValue(cap_id)), true)
            idxes = Int[self_id; cap_id; m.ssa_idxes]
            flags = UInt32[0x0; 0x0; m.flags]
            pos = Dict{Int,Int}(idx => j for (j, idx) in enumerate(idxes))
            sci.entry.body = IRStructurizer.SSAMap(idxes,
                pushfirst!(copy(m.stmts),
                    Expr(:call, Core.getfield, Argument(1), 1),
                    Expr(:call, Core.getfield, SSAValue(self_id), QuoteNode(:captures))),
                pushfirst!(copy(m.types), _opaque_type_of(F).type, info.captures.type),
                flags, pos)
        else
            cap_id = (sci.max_ssa_idx += 1)
            _count_uses!(sci.entry, _arg_key(1), Operand(SSAValue(cap_id)), true)
            idxes = Int[cap_id; m.ssa_idxes]
            flags = UInt32[0x0; m.flags]
            pos = Dict{Int,Int}(idx => j for (j, idx) in enumerate(idxes))
            sci.entry.body = IRStructurizer.SSAMap(idxes,
                pushfirst!(copy(m.stmts),
                    Expr(:call, Core.getfield, Argument(1), QuoteNode(:captures))),
                pushfirst!(copy(m.types), info.captures.type),
                flags, pos)
        end
    end
    sci.argtypes[1] = F.type
    return sci
end

function _insert_first!(ir::IRCode, stmt::Expr, T::TypeRef)::SSAValue
    return CC.insert_node!(ir, SSAValue(1), CC.NewInstruction(stmt, T.type))
end
function _read_captures!(ir::IRCode, info::_OpaqueInfo, F::TypeRef)::IRCode
    self = Operand(Argument(1))
    _is_opaque_function(F) && (self = Operand(_insert_first!(
        ir, Expr(:call, Core.getfield, Argument(1), 1), _opaque_type_of(F))))
    captures = _insert_first!(ir,
        Expr(:call, Core.getfield, _raw(self), QuoteNode(:captures)), info.captures)
    for i in 1:length(ir.stmts)
        inst = ir[SSAValue(i)]
        urs = CC.userefs(inst[:stmt])
        for ur in urs
            ur[] === Argument(1) && (ur[] = captures)
        end
        inst[:stmt] = urs[]
    end
    ir.argtypes[1] = F.type
    return CC.compact!(ir)
end
