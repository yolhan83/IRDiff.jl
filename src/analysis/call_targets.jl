#=============================================================================
 Statement & Call Inspection Helpers
=============================================================================#

function _resolve_fn_obj(@nospecialize(fn_expr))
    if fn_expr isa GlobalRef
        return isdefined(fn_expr.mod, fn_expr.name) ?
               FuncRef(getfield(fn_expr.mod, fn_expr.name)) :
               FuncRef(nothing)
    elseif fn_expr isa QuoteNode
        return FuncRef(fn_expr.value)
    elseif !(fn_expr isa SSAValue || fn_expr isa Argument || fn_expr isa BlockArgument ||
             fn_expr isa Expr)
        return FuncRef(fn_expr)
    end
    return FuncRef(nothing)
end

function _extract_call(@nospecialize(stmt::Statement))::CallParts
    if stmt isa Expr
        if stmt.head === :call && !isempty(stmt.args)
            # These explicit invocations only guide inference in the generated
            # forward code. Differentiate the selected function on the next pass.
            if stmt.args[1] === invoke && length(stmt.args) >= 3 &&
               ((stmt.args[2] === to_tangent_batch &&
                 stmt.args[3] === Tuple{Val,Tuple,Tuple}) ||
                (stmt.args[2] === forward_split && stmt.args[3] === _SPLIT_ARGS))
                return CallParts(FuncRef(stmt.args[2]), Operand(stmt.args[2]),
                    _operands(stmt.args[4:end]), false, nothing)
            end
            return CallParts(_resolve_fn_obj(stmt.args[1]), Operand(stmt.args[1]),
                _operands(stmt.args[2:end]), false, nothing)
        elseif stmt.head === :invoke && length(stmt.args) >= 2
            return CallParts(_resolve_fn_obj(stmt.args[2]), Operand(stmt.args[2]),
                _operands(stmt.args[3:end]), true, stmt.args[1])
        end
    end
    return CallParts(FuncRef(nothing), Operand(nothing), Operand[], false, nothing)
end

function _orig_type(
        v::Operand,
        orig_argtypes::TypeList,
        ssa_types::TypeMap
)::TypeRef
    if _raw(v) isa Argument
        return 1 <= _id(v) <= length(orig_argtypes) ?
               TypeRef(widen_type(orig_argtypes[_id(v)].type)) : TypeRef(Any)
    elseif _raw(v) isa SSAValue
        return TypeRef(widen_type(get(ssa_types, _id(v), Any)))
    elseif _raw(v) isa BlockArgument
        return TypeRef(widen_type(_barg_type(v).type))
    elseif _raw(v) isa QuoteNode
        return TypeRef(Core.Typeof(_quote_value(v)))
    elseif _raw(v) isa GlobalRef
        return isdefined(_global_mod(v), _global_name(v)) ?
               TypeRef(Core.Typeof(getfield(_global_mod(v), _global_name(v)))) :
               TypeRef(Any)
    else
        return TypeRef(Core.Typeof(_raw(v)))
    end
end

function _orig_activity(
        v::Operand,
        analysis::AnalysisResult
)::ActivityKind
    if _raw(v) isa Argument
        return 1 <= _id(v) <= length(analysis.arg_activities) ?
               analysis.arg_activities[_id(v)] :
               ACT_CONST
    elseif _raw(v) isa SSAValue
        return get(analysis.ssa_activities, _id(v), ACT_CONST)
    elseif _raw(v) isa BlockArgument
        return get(analysis.blockarg_activities, _id(v), ACT_CONST)
    else
        return ACT_CONST
    end
end

function _is_zero_copy_view_fn(fn::FuncRef)::Bool
    return fn.f === Base.view || fn.f === Base.reshape || fn.f === Base.vec ||
           fn.f === LinearAlgebra.transpose || fn.f === LinearAlgebra.adjoint ||
           fn.f === Core.memoryrefnew || fn.f === Base.memoryref ||
           fn.f === memory_slice
end
# A view that shares the shadow of its array. That of a value array (`SVector`) is a new value, without shadow: it is
# differentiated as any call
function _is_shadow_view(ctx, fn::FuncRef, args::Vector{Operand})::Bool
    _is_zero_copy_view_fn(fn) && !isempty(args) || return false
    return !_is_value_array(widen_type(_orig_type(
        args[1], ctx.arg_types, ctx.ssa_types).type))
end

# Whether a value of type `T` is stored as a reference in an array of type `A`
function _is_memory_element(A::TypeRef, T::TypeRef)::Bool
    A, T = TypeRef(widen_type(A.type)), TypeRef(widen_type(T.type))
    A.type isa DataType && A.type <: Union{AbstractArray,Core.MemoryRef} &&
        !is_gpu_array_type(A) ||
        return false
    return !isbitstype(T.type) && _holds_memory(T) && T.type <: _eltype(A.type) &&
           !_inactive(T.type) && _activity(T.type) != ACT_ACTIVE
end
# An array whose elements are in memory, with a shadow. A value array (`SVector`, `Diagonal` of an `SVector`) has none:
# its `getindex` is differentiated as any call
_is_memory_array_type(T::TypeRef)::Bool = _is_array_type(T) && !_is_value_array(T.type)
const _ABSTRACT_SETINDEX = which(Base.setindex!, Tuple{AbstractArray,Any,Vararg{Any}})
const _ABSTRACT_ARRAY_NAME = Base.typename(AbstractArray)
function _array_ndims(T::TypeRef)::Int
    T.type isa DataType || return 0
    S::DataType = T.type
    while true
        S.name === _ABSTRACT_ARRAY_NAME && return _params(S)[2]::Int
        S === Any && return 0
        S = supertype(S)::DataType
    end
end
# Whether `A` can be written through `setindex!` (or has a dedicated `prim_getindex_rev!` / GPU gather).
# Read-only `AbstractArray` wrappers that compute elements on the fly (e.g. `_BatchBroadcastArray`, custom views)
# do not define `setindex!`: differentiating `getindex` by recursing into its body handles them in general.
function _is_writable_array(A::TypeRef, world::UInt)::Bool
    T = TypeRef(widen_type(A.type))
    T.type isa DataType && T.type <: AbstractArray || return false
    (T.type <: Array || T.type <: PartialMatrix || is_gpu_array_type(T)) && return true
    Base.isconcretetype(T.type) || return true
    E = TypeRef(_eltype(T.type))
    _only_method(
        TypeRef(Tuple{typeof(Base.setindex!),T.type,E.type,Int}),
        _ABSTRACT_SETINDEX, world) || return true
    N = _array_ndims(T)
    N <= 1 && return false
    return !_only_method(
        TypeRef(Tuple{typeof(Base.setindex!),T.type,E.type,Vararg{Int,N}}),
        _ABSTRACT_SETINDEX, world)
end
function _is_memory_element_access(
        ctx, fn::FuncRef, args::Vector{Operand}, typ::TypeRef, act::ActivityKind)::Bool
    (fn.f === Base.getindex || fn.f === Core.memoryrefget) && !isempty(args) &&
        act != ACT_CONST || return false
    _is_memory_element(_orig_type(args[1], ctx.arg_types, ctx.ssa_types), typ) ||
        return false
    return act in (ACT_DUPLICATED, ACT_MIXED)
end

function _is_alloc_fn(fn::FuncRef)::Bool
    return fn.f === Base.zeros || fn.f === Base.ones || fn.f === Base.fill ||
           fn.f === Base.similar || fn.f === Core.tuple || fn.f === Core.memorynew ||
           fn.f === _new_gpu_array
end

function _is_mutating_builtin(fn::FuncRef)::Bool
    return fn.f === Core.setfield! || fn.f === Base.setindex! ||
           fn.f === Core.memoryrefset! || fn.f === Base.fill! || fn.f === Base.copyto!
end

function _collect_ssa_types!(ssa_types::TypeMap, block::Block)
    IRStructurizer.walk(block) do inst, _
        ssa_types[inst.ssa_idx] = TypeRef(inst[:type]).type
    end
    return nothing
end

function _collect_used_values!(out::Set{IRRef}, o::Operand)
    v = unwrap(o)
    if v isa Constant
        x = _statement(v.value)
        x isa Operand || _collect_used_values!(out, x)
    else
        push!(out, v)
    end
    return nothing
end
function _collect_used_values!(out::Set{IRRef}, @nospecialize(x::Statement))
    if x isa Operand
        _collect_used_values!(out, x)
    elseif x isa PiNode
        _collect_used_values!(out, Operand(x.val))
    elseif x isa Expr
        for a in _operands(x.args)
            _collect_used_values!(out, a)
        end
    elseif x isa ControlFlowOp
        if x isa IfOp
            _collect_used_values!(out, Operand(x.condition))
        elseif x isa ForOp
            _collect_used_values!(out, Operand(x.lower))
            _collect_used_values!(out, Operand(x.upper))
            _collect_used_values!(out, Operand(x.step))
            for v in _operands(x.init_values)
                _collect_used_values!(out, v)
            end
        elseif x isa Union{WhileOp,LoopOp}
            for v in _operands(x.init_values)
                _collect_used_values!(out, v)
            end
        end
        _walk_child_blocks(b -> _collect_block_used_values!(out, b), x)
    end
end

function _collect_block_used_values!(out::Set{IRRef}, block::Block)
    for inst in instructions(block)
        _collect_used_values!(out, _statement(inst))
    end
    term = terminator(block)
    if term isa YieldOp || term isa ContinueOp || term isa BreakOp
        for v in _operands(term.values)
            _collect_used_values!(out, v)
        end
    elseif term isa ConditionOp
        _collect_used_values!(out, Operand(term.condition))
        for v in _operands(term.args)
            _collect_used_values!(out, v)
        end
    elseif term isa ReturnNode && isdefined(term, :val)
        _collect_used_values!(out, Operand(term.val))
    end
end

# Values defined anywhere inside `block`, nested regions included
function _collect_block_defs!(out::Set{IRRef}, block::Block)
    union!(out, block.args)
    for inst in instructions(block)
        push!(out, SSAValue(inst.ssa_idx))
        x = _statement(inst)
        x isa ForOp && push!(out, x.iv_arg)
        x isa ControlFlowOp && _walk_child_blocks(b -> _collect_block_defs!(out, b), x)
    end
    return out
end

# Active values used inside `blocks` but defined outside of them: the reverse of a control-flow operation
# takes their adjoints as inputs and returns the updated ones
function _outer_active_values(analysis::AnalysisResult, blocks::Block...)
    used, defs = Set{IRRef}(), Set{IRRef}()
    for block in blocks
        _collect_block_used_values!(used, block)
        _collect_block_defs!(defs, block)
    end
    return IRRef[u
                 for u in used
                 if !(u in defs) &&
                    _orig_activity(Operand(u), analysis) in (ACT_ACTIVE, ACT_MIXED)]
end
