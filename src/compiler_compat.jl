# Compiler compatibility layer for Julia 1.13 & IRDiff.jl

get_world_counter()::UInt = Base.get_world_counter()

function widen_type(@nospecialize(T))::Type
    T isa Type && return T
    return _widenconst(T)
end

ir_compact!(ir::IRCode)::IRCode = CC.compact!(ir)

ir_verify(ir::IRCode) = CC.verify_ir(ir)

widen_type(T::TypeRef)::TypeRef = TypeRef(widen_type(T.type))

function infer_return_type(f::FuncRef, @nospecialize(tt::Type{<:Tuple}),
        world::UInt = get_world_counter())
    return try
        widen_type(_return_type(f.f, tt, world))
    catch
        Any
    end
end

function resolve_method_instance(
        @nospecialize(tt::Type{<:Tuple}), world::UInt = get_world_counter())::MethodInstance
    matches = Base._methods_by_ftype(tt, 1, world)
    if matches === nothing || isempty(matches)
        unknown = any(T -> T.type === Any, _params_from(tt, 1))
        throw(ArgumentError(string("IRDiff: no unique method for the call signature ", tt,
            unknown ?
            ". The type of an argument is not known at compile time: is it a global variable that is \
             not `const`?" : "")))
    end
    match = only(matches)
    return CC.specialize_method(match)
end

function _resolve_gr_val(@nospecialize(x))
    if x isa GlobalRef && isdefined(x.mod, x.name) && isconst(x.mod, x.name)
        return _as_ir_value(getfield(x.mod, x.name))
    elseif _is_const_partition(x)
        return _preserve_partition_identity(x) ? _partition_globalref(x) :
               _as_ir_value(Base.partition_restriction(x))
    end
    return x
end
function _as_ir_value(@nospecialize(v))
    return (v isa Symbol || v isa Expr || v isa SSAValue || v isa Argument ||
            v isa GlobalRef || v isa QuoteNode) ? QuoteNode(v) : v
end

# Julia 1.14: typed IR refers to globals by their `Core.BindingPartition` rather than by a `GlobalRef`
@static if isdefined(Core, :BindingPartition)
    _is_global(@nospecialize(x)) = x isa GlobalRef || x isa Core.BindingPartition
    function _is_const_partition(@nospecialize(x))
        x isa Core.BindingPartition || return false
        return Base.is_defined_const_binding(Base.binding_kind(x))
    end
    # IRStructurizer.copy deep-copies resolved user literals. Keep a GlobalRef for
    # non-isbits values so copying the IR cannot duplicate global mutable state,
    # including state nested in an immutable container. The reference is resolved
    # only when the final closure is lowered. Compiler objects and immutable values
    # already shared by deepcopy keep the immediate constant-resolution path.
    @static if isdefined(Base, :partition_owner)
        function _preserve_partition_identity(x::Core.BindingPartition)
            isbits(Base.partition_restriction(x)) && return false
            return !(Base.partition_restriction(x) isa Union{Symbol,Expr,SSAValue,Argument,
                GlobalRef,QuoteNode,Type,Module,String,Core.CodeInstance,Core.Binding,
                Core.BindingPartition,Core.MethodInstance,Method,Task})
        end
        _partition_globalref(x::Core.BindingPartition) = Base.partition_owner(x).globalref
    else
        _preserve_partition_identity(x::Core.BindingPartition) = false
        _partition_globalref(x::Core.BindingPartition) = x
    end
else
    _is_global(@nospecialize(x)) = x isa GlobalRef
    _is_const_partition(@nospecialize(x)) = false
    _preserve_partition_identity(x::GlobalRef) = false
    _partition_globalref(x::GlobalRef) = x
end

_sanitize_ir_globalrefs!(ir::IRCode)::IRCode = _replace_globals!(ir, _is_global)
# Resolve constant partitions at capture, except user values whose identity must survive IR copies
_resolve_const_partitions!(ir::IRCode)::IRCode = _replace_globals!(ir, _is_const_partition)

# Julia 1.14: the library of a `ccall`, `(:name, lib)`, may hold a partition inside an expression
function _resolve_nested_partitions!(ex::Expr)
    args = ex.args
    for j in eachindex(args)
        a = args[j]
        if _is_const_partition(a)
            args[j] = _resolve_gr_val(a)
        elseif a isa Expr
            _resolve_nested_partitions!(a)
        end
    end
    return nothing
end

# Replaces the references to globals for which `is(x)` is true by their values
function _replace_globals!(ir::IRCode, is::F)::IRCode where {F}
    stmts = ir.stmts.stmt
    for i in eachindex(stmts)
        s = stmts[i]
        if s isa Expr
            args = s.args
            for j in eachindex(args)
                a = args[j]
                if is(a)
                    nv = _resolve_gr_val(a)
                    if nv !== a
                        args[j] = nv
                    end
                elseif a isa Expr
                    _resolve_nested_partitions!(a)
                end
            end
        elseif is(s)
            nv = _resolve_gr_val(s)
            if nv !== s
                stmts[i] = nv
            end
        elseif s isa ReturnNode && isdefined(s, :val) && is(s.val)
            nv = _resolve_gr_val(s.val)
            if nv !== s.val
                stmts[i] = ReturnNode(nv)
            end
        elseif s isa Core.PiNode && is(s.val)
            stmts[i] = Core.PiNode(_resolve_gr_val(s.val), s.typ)
        elseif s isa Core.PhiNode
            vals = s.values
            for j in eachindex(vals)
                if isassigned(vals, j) && is(vals[j])
                    nv = _resolve_gr_val(vals[j])
                    if nv !== vals[j]
                        vals[j] = nv
                    end
                end
            end
        end
    end
    return ir
end

@noinline _unreachable() = throw(ErrorException("IRDiff: unreachable code was reached. Please report it as a bug."))

function _rewrite_codeinfo_for_inference(@nospecialize(x))
    if x isa Argument
        return Core.SlotNumber(x.n)
    elseif x isa Expr
        if x.head === :invoke
            return Expr(
                :call, Any[_rewrite_codeinfo_for_inference(a)
                           for a in x.args[2:end]]...)
        else
            return Expr(x.head, Any[_rewrite_codeinfo_for_inference(a) for a in x.args]...)
        end
    elseif x isa ReturnNode
        # The end of a block that throws. Inference fails on it when it does not see again that the block throws.
        isdefined(x, :val) || return Expr(:call, _unreachable)
        return ReturnNode(_rewrite_codeinfo_for_inference(x.val))
    elseif x isa Core.GotoIfNot
        return Core.GotoIfNot(_rewrite_codeinfo_for_inference(x.cond), x.dest)
    elseif x isa Core.PhiNode
        vals = Vector{Any}(undef, length(x.values))
        for j in eachindex(x.values)
            if isassigned(x.values, j)
                vals[j] = _rewrite_codeinfo_for_inference(x.values[j])
            end
        end
        return Core.PhiNode(copy(x.edges), vals)
    elseif x isa PiNode
        return _rewrite_codeinfo_for_inference(x.val)
    end
    return x
end

"""
    make_misty_closure(ir::IRCode, env...; verify=true, do_compile=true, optimize=true)

Verify, compact, and compile `ir` into a `MistyClosure` (wrapping `Core.OpaqueClosure`).
When `optimize=true` (default), lowers to un-inferred `CodeInfo` with `isinferred=false`
so Julia 1.13 runs full type inference, inlining (of `get_stack`, `push_tape!`, `pop_tape!`,
primitives, array ops), SROA, ADCE, and LLVM codegen -> zero allocations and native speed!
"""
# `@inbounds`, kept from the original code
const _IR_FLAG_INBOUNDS = UInt32(CC.IR_FLAG_INBOUNDS)
_inbounds_flag(inst) = (inst[:flag]::UInt32) & _IR_FLAG_INBOUNDS

function make_misty_closure(
        ir::IRCode,
        env...;
        verify::Bool = true,
        do_compile::Bool = true,
        optimize::Bool = true,
        narrow_return::Bool = false,
        @nospecialize(rettype::Union{Nothing,Type}=nothing)
)
    ir = CC.copy(ir)
    ir.argtypes[1] = Tuple{map(Core.Typeof, env)...}
    ir = _sanitize_ir_globalrefs!(ir)
    ir = ir_compact!(ir)
    ir = CC.cfg_simplify!(ir)
    ir = ir_compact!(ir)
    if verify
        ir_verify(ir)
    end
    if !optimize
        return MistyClosure(ir, env...; do_compile = do_compile)
    end

    ir_ci = CC.copy(ir)
    ir_ci.debuginfo.def === nothing && (ir_ci.debuginfo.def = :var"IRDiff generated")
    nargtypes = length(ir_ci.argtypes)
    src = ccall(:jl_new_code_info_uninit, Ref{CodeInfo}, ())
    src.slotnames = fill(:none, nargtypes)
    src.slotflags = fill(zero(UInt8), nargtypes)
    src.slottypes = copy(ir_ci.argtypes)
    src.min_world = UInt(1)
    src.max_world = typemax(UInt)
    src.isva = false
    src.nargs = UInt(nargtypes)
    src = CC.ir_to_codeinf!(src, ir_ci)
    last_stmt = src.code[end]
    ends_unreachable = last_stmt isa ReturnNode && !isdefined(last_stmt, :val)
    for i in eachindex(src.code)
        src.code[i] = _rewrite_codeinfo_for_inference(src.code[i])
    end
    if ends_unreachable
        push!(src.code, ReturnNode(nothing))
        push!(src.ssaflags, zero(UInt32))
    end
    src.ssavaluetypes = length(src.code)
    src.slottypes = nothing
    src.ssaflags = src.ssaflags .& _IR_FLAG_INBOUNDS

    sig = Tuple{_raw_types(_map_types(i -> widen_type(ir_ci.argtypes[i]), 2:nargtypes))...}
    rt = rettype === nothing ? CC.compute_ir_rettype(ir_ci) : rettype
    # An explicit `rettype` is also the lower bound: the type of the closure then does not depend on inference
    rt_lb = rettype === nothing || narrow_return ? Union{} : rettype
    oc = Base.Experimental.generate_opaque_closure(
        sig, rt_lb, rt, src, nargtypes - 1, false, env...;
        mod = IRDiff, do_compile = do_compile, isinferred = false
    )
    # B1/CRASH-1: an eagerly compiled opaque closure whose type parameter declares a
    # return type that disagrees with the return type Julia infers for its code corrupts
    # memory when called through the generic (dynamic) dispatch path — observed as a
    # segfault in `typekeyvalue_hash` for forward plans whose return type is a
    # non-concrete Union with an inactive tangent (e.g. `f(x::Int) = x == 0 ? 0 : (x,)`).
    # Eager compilation bakes a return layout that disagrees with the closure's type
    # parameter; deferring compilation to the first call compiles consistently and
    # returns correct values through every call path. Detect the mismatch (only possible
    # when the declared return type is non-concrete, so concrete plans pay nothing) and
    # fall back to lazy compilation.
    # `generate_opaque_closure` is seen as `Any` by inference. Pin the method signature
    # with `invoke` so this compiler-part call remains statically dispatched (JET).
    if do_compile && !Base.isconcretetype(rt) &&
       !(invoke(_oc_return_consistent, Tuple{Core.OpaqueClosure,Type}, oc, sig)::Bool)
        oc = Base.Experimental.generate_opaque_closure(
            sig, rt_lb, rt, src, nargtypes - 1, false, env...;
            mod = IRDiff, do_compile = false, isinferred = false
        )
    end
    return _construct(MistyClosure, oc, Ref(ir))::MistyClosure
end

# Whether the eager compilation of `oc` agrees with the return type its own type
# parameter declares. `Base.return_types` re-runs inference on the closure's code; when
# it disagrees with the declared parameter, calls through the generic dispatch path read
# the return value with the wrong layout (B1/CRASH-1: segfault in `typekeyvalue_hash`).
# An inference failure is treated as inconsistent: lazy compilation is the safe direction.
function _oc_return_consistent(oc::Core.OpaqueClosure, sig::Type)::Bool
    param = Base.unwrap_unionall(typeof(oc)).parameters[2]
    inferred = try
        Base.return_types(oc, sig.parameters)
    catch
        return false
    end
    return length(inferred) == 1 && param === inferred[1]
end

function extract_callee_and_argtypes(@nospecialize(specTypes))
    T = specTypes
    while T isa UnionAll
        T = T.body
    end
    if !(T <: Tuple)
        return (nothing, ())
    end
    params = T.parameters
    if isempty(params)
        return (nothing, ())
    end
    F = params[1]
    f_val = if isdefined(F, :instance)
        F.instance
    else
        F
    end
    argtypes_tuple = Tuple{params[2:end]...}
    return (f_val, argtypes_tuple)
end

# AD appends different tangents to a loop's carries and results. The 0.8.1
# validator assumes that every break has the same arity as a continue.
function _verify_ad_terminators(sci::StructuredIRCode)
    IRStructurizer.walk(sci) do inst, _
        op = _statement(inst)
        op isa ControlFlowOp || return
        idx = inst.ssa_idx
        results = length(_output_types(_result_type(inst)))
        if op isa IfOp
            for b in (op.then_region, op.else_region)
                t = terminator(b)
                t isa Union{YieldOp,ReturnNode,ContinueOp,BreakOp} ||
                    error("Invalid IfOp exit at %$idx")
                t isa YieldOp && length(t.values) != results &&
                    error("IfOp at %$idx expects $results yielded values")
            end
        elseif op isa Union{LoopOp,ForOp,WhileOp}
            n = length(op.init_values)
            if op isa WhileOp
                length(op.before.args) == n || error("Invalid WhileOp arguments at %$idx")
                terminator(op.before) isa ConditionOp ||
                    error("Invalid WhileOp condition at %$idx")
                t = terminator(op.after)
                t isa YieldOp && length(t.values) == n ||
                    error("Invalid WhileOp yield at %$idx")
            else
                length(op.body.args) == n || error("Invalid loop arguments at %$idx")
                if op isa ForOp
                    terminator(op.body) isa ContinueOp ||
                        error("Invalid ForOp exit at %$idx")
                end
                for t in IRStructurizer.reachable_terminators(op.body)
                    t isa ContinueOp && length(t.values) != n &&
                        error("Invalid continue at %$idx")
                    t isa BreakOp && (op isa ForOp || length(t.values) != results) &&
                        error("Invalid break at %$idx")
                end
            end
        end
        return nothing
    end
end

function _verify_structured_ir(sci::StructuredIRCode, differentiated::Bool = false)
    IRStructurizer.validate_ssa_uniqueness(sci)
    IRStructurizer.validate_ssa_defs(sci)
    differentiated ? _verify_ad_terminators(sci) : IRStructurizer.validate_terminators(sci)
    return nothing
end

"""
    lower_to_ir(sci::StructuredIRCode, verify::Bool = true)

The `IRCode` of `sci`. IRStructurizer identifies the arguments of the two regions of a `WhileOp` with each other,
whatever its condition forwards: a condition that forwards them in another order would exchange them silently, so it is
an error.
"""
function lower_to_ir(sci::StructuredIRCode, verify::Bool = true)
    verify && _verify_structured_ir(sci, true)
    _check_while_loops(sci.entry)
    return CC.IRCode(sci)
end
function _check_while_loops(block::Block)
    for inst in instructions(block)
        op = _statement(inst)
        op isa ControlFlowOp || continue
        if op isa WhileOp
            args = op.before.args
            vals = (op.before.terminator::ConditionOp).args
            (length(args) == length(vals) == length(op.after.args) &&
             all(i -> vals[i] === args[i], eachindex(args))) ||
                error("IRDiff: internal error, the condition of a `while` loop does not forward its variables")
        end
        foreach(_check_while_loops, _child_blocks(op))
    end
    return nothing
end

# Speculation also requires a separate proof of memory independence.
function _pure_terminating(inst::Instruction)
    required = CC.IR_FLAG_EFFECT_FREE | CC.IR_FLAG_NOTHROW | CC.IR_FLAG_TERMINATES
    return (inst[:flag]::UInt32 & required) == required
end
