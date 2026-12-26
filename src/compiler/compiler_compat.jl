# Compiler compatibility layer for Julia 1.13 and 1.14 & IRDiff.jl

get_world_counter()::UInt = Base.get_world_counter()

function widen_type(@nospecialize(T))::Type
    T isa Type && return T
    return _widenconst(T)
end

ir_compact!(ir::IRCode)::IRCode = CC.compact!(ir)

ir_verify(ir::IRCode) = CC.verify_ir(ir)

widen_type(T::TypeRef)::TypeRef = TypeRef(widen_type(T.type))

# A failed query means that the types are too general to answer. An interruption says nothing about them: taken for an
# answer, it would hide a rule. To call in a `catch` block.
function _rethrow_interrupt()
    last(current_exceptions()).exception isa InterruptException && rethrow()
    return nothing
end

function infer_return_type(f::FuncRef, @nospecialize(tt::Type{<:Tuple}),
        world::UInt = get_world_counter())
    return try
        close_type(TypeRef(_return_type(f.f, tt, world))).type::Type
    catch
        _rethrow_interrupt()
        Any
    end
end

# `Base.@assume_effects :foldable`, also for a compiler that replaces methods, as those of the GPUs: it only runs a function when it
# compiles if it knows that none of them changes the result (`:consistent_overlay`, which the macro of Base does not take)
macro _foldable_everywhere(def)
    override = Base.EffectsOverride(; consistent = true, effect_free = true,
        terminates_globally = true, noub = true, nortcall = true, consistent_overlay = true)
    return esc(Base.pushmeta!(def, Base.form_purity_expr(override)))
end

function resolve_method_instance(
        @nospecialize(tt::Type{<:Tuple}), world::UInt = get_world_counter())::MethodInstance
    ps = _params(tt)
    # An `OpaqueClosure` has a method of its own, identified by its `_OpaqueFunction` wrapper type
    if !isempty(ps) && _is_opaque_function(TypeRef(ps[1]))
        F = TypeRef(ps[1])
        return _opaque_instance(_opaque_info(F), F, _params_from(tt, 2))
    end
    matches = Base._methods_by_ftype(tt, 1, world)
    if matches === nothing || isempty(matches)
        unknown = any(T -> T.type === Any, _params_from(tt, 1))
        throw(ArgumentError(string("IRDiff: no unique method for the call signature ", tt,
            unknown ?
            ". The type of an argument is not known at compile time: is it a global variable that is \
             not `const`?" : "")))
    end
    return CC.specialize_method(only(matches))
end

# Whether a call by dispatch with arguments of type `tt` can only run the method `m`
function _only_method(tt::TypeRef, m::Method, world::UInt)::Bool
    matches = Base._methods_by_ftype(tt.type, 4, world)
    matches isa Vector || return false
    isempty(matches) && return false
    for match in matches
        (match::Core.MethodMatch).method === m || return false
    end
    return true
end

# `invoke(f, Tuple{Real}, x)` may run another method than `f(x)`
function _invokes_other_method(mi::Union{Nothing,MethodInstance,Core.CodeInstance},
        tt::TypeRef, world::UInt)::Bool
    mi === nothing && return false
    mi isa Core.CodeInstance && return _invokes_other_method(
        CC.get_ci_mi(mi)::MethodInstance, tt, world)
    mi.def isa Method || return false
    # The types of the arguments may be less precise in the generated code than where the method was chosen
    return !_only_method(tt, mi.def, world) &&
           !_only_method(TypeRef(mi.specTypes), mi.def, world)
end

# A module holds its own name, except one made with `Module(name, false, false)`
function _module_name(m::Module)
    name = nameof(m)
    return isdefined(m, name) && getglobal(m, name) === m ? GlobalRef(m, name) : m
end
function _resolve_gr_val(@nospecialize(x))
    if x isa GlobalRef && isdefined(x.mod, x.name) && isconst(x.mod, x.name)
        return _as_ir_value(getfield(x.mod, x.name))
    elseif _is_const_partition(x)
        return _preserve_partition_identity(x) ? _partition_globalref(x) :
               _as_ir_value(Base.partition_restriction(x))
    elseif x isa Module
        return _module_name(x)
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

# The global that an operand designates, whatever the version of Julia
function _global_of(o::Operand)::Union{Nothing,GlobalRef}
    _raw(o) isa GlobalRef && return _raw(o)::GlobalRef
    @static if isdefined(Core, :BindingPartition) && isdefined(Base, :partition_owner)
        _raw(o) isa Core.BindingPartition &&
            return Base.partition_owner(_raw(o)::Core.BindingPartition).globalref::GlobalRef
    end
    return nothing
end
# The global that `global x = v` writes
function _assigned_global(stmt::Expr)::Union{Nothing,GlobalRef}
    stmt.head === :(=) && length(stmt.args) == 2 || return nothing
    return _global_of(Operand(stmt.args[1]))
end

_sanitize_ir_globalrefs!(ir::IRCode)::IRCode = _replace_globals!(ir, _is_global)
# Resolve constant partitions at capture, except user values whose identity must survive IR copies
function _resolve_const_partitions!(ir::IRCode)::IRCode
    _replace_globals!(_atomic_updates!(_global_assignments!(ir)), _is_const_partition)
    # The code is copied, which a module cannot be: its name instead. `@info` gives the module where it is written to the logger.
    return _replace_globals!(ir, Base.Fix2(isa, Module))
end
# `@atomic a.v += x` is `modifyfield!(a, :v, +, x, order)`. When the compiler knows the method of `+`, it stores it with
# the call as an `invoke_modify`, which no analysis would see as a call. The method found is that of the interpreter of
# IRDiff, which Julia 1.14 refuses to run. Without it, the call is the same.
function _atomic_updates!(ir::IRCode)::IRCode
    for i in eachindex(ir.stmts.stmt)
        ir.stmts.stmt[i] isa Expr || continue
        stmt = ir.stmts.stmt[i]::Expr
        stmt.head === :invoke_modify &&
            (ir.stmts.stmt[i] = Expr(:call, stmt.args[2:end]...))
    end
    return ir
end
# Julia 1.13 optimizes `global x = v` into `setglobal!(module, :x, v)`: IRStructurizer.copy cannot copy the module. It gets
# the form that Julia 1.14 uses (see `_assigned_global`), until the final closure is lowered.
function _global_assignments!(ir::IRCode)::IRCode
    for i in eachindex(ir.stmts.stmt)
        ir.stmts.stmt[i] isa Expr || continue
        stmt = ir.stmts.stmt[i]::Expr
        stmt.head === :call && length(stmt.args) == 4 || continue
        f, mod, name = Operand(stmt.args[1]), Operand(stmt.args[2]), Operand(stmt.args[3])
        is_set = _raw(f) === Core.setglobal! ||
                 _raw(f) isa GlobalRef && (_raw(f)::GlobalRef).name === :setglobal!
        is_set && _raw(mod) isa Module && _raw(name) isa QuoteNode &&
            _quote_value(name) isa Symbol || continue
        ir.stmts.stmt[i] = Expr(
            :(=), GlobalRef(_raw(mod)::Module, _quote_value(name)::Symbol), stmt.args[4])
    end
    return ir
end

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
        elseif s isa Core.GotoIfNot && is(s.cond)
            stmts[i] = Core.GotoIfNot(_resolve_gr_val(s.cond), s.dest)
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

# The generated code is inferred again, from calls resolved by dispatch: an `invoke` of another method than the one that
# dispatch selects keeps its method, which the builtin `invoke` accepts in place of a signature.
function _invoked_instance(@nospecialize(x))::Union{Nothing,MethodInstance}
    x isa Core.CodeInstance && return CC.get_ci_mi(x)::MethodInstance
    return x isa MethodInstance ? x : nothing
end
function _keep_invoked_methods!(ir::IRCode, world::UInt)
    for i in eachindex(ir.stmts.stmt)
        ir.stmts.stmt[i] isa Expr || continue
        stmt = ir.stmts.stmt[i]::Expr
        stmt.head === :invoke || continue
        mi = _invoked_instance(stmt.args[1])
        mi === nothing && continue
        types = _map_types(
            k -> widen_type(CC.argextype(stmt.args[k], ir)), 2:length(stmt.args))
        _invokes_other_method(mi, TypeRef(Tuple{_raw_types(types)...}), world) || continue
        ir.stmts.stmt[i] = Expr(
            :call, Core.invoke, stmt.args[2], mi.def::Method, stmt.args[3:end]...)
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
        val, T = _rewrite_codeinfo_for_inference(x.val), widen_type(x.typ)
        # Inference does not find this type again, as that of `d[:a]::Float64` when `d` holds anything: the code would be
        # typed `Any`, and interpreted. The check costs nothing where the type is known.
        return T isa Type && T !== Any ? Expr(:call, GlobalRef(Core, :typeassert), val, T) :
               val
    elseif _is_unhandled_node(x)
        throw(ArgumentError("IRDiff cannot generate code with a `$(nameof(typeof(x)))`"))
    end
    return x
end

# A node of the IR of Julia that may contain values, and that the functions that rewrite the generated code do not know:
# those of `try`/`catch`, which the structured IR does not have, or a node of a later version of Julia
function _is_unhandled_node(@nospecialize(x))::Bool
    T = typeof(x)
    return T.name.module === Core && endswith(String(nameof(T)), "Node") &&
           !(x isa Union{Core.GotoNode,QuoteNode,ReturnNode,PiNode,Core.PhiNode,
               Core.UpsilonNode,Core.NewvarNode,LineNumberNode})
end

# Under `@inbounds`, Julia keeps the checks of an inlined function with a test that is false: its code generation removes them. Left
# here, they put an exit in the middle of the loops. `--check-bounds=yes` asks for all of them.
function _remove_disabled_checks(ir::IRCode)::IRCode
    Base.JLOptions().check_bounds == 1 && return ir
    found = false
    for i in 1:length(ir.stmts)
        inst = ir[SSAValue(i)]
        stmt = inst[:stmt]
        if stmt isa Expr && stmt.head === :boundscheck && !isempty(stmt.args) &&
           stmt.args[1] === false
            inst[:stmt] = false
            found = true
        end
    end
    return found ? CC.compact!(ir, true) : ir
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
# No effect, no exception, and an end: a statement whose result is not used can be removed
const _IR_FLAGS_DISCARDABLE = UInt32(
    CC.IR_FLAG_EFFECT_FREE | CC.IR_FLAG_NOTHROW | CC.IR_FLAG_TERMINATES)
_inbounds_flag(inst) = (inst[:flag]::UInt32) & _IR_FLAG_INBOUNDS

function make_misty_closure(
        ir::IRCode,
        env...;
        verify::Bool = true,
        do_compile::Bool = true,
        optimize::Bool = true,
        narrow_return::Bool = false,
        world::UInt = get_world_counter(),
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

    ir_ci = _keep_invoked_methods!(CC.copy(ir), world)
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
    # A closure is inferred and runs in the world of the task that creates it, which may be older than that of the
    # captured code (a function defined by the caller, a plan asked for an explicit world)
    oc = _generate_closure(world, sig, rt_lb, rt, src, nargtypes - 1, do_compile, env...)
    invoke(_track_closure!, Tuple{Core.OpaqueClosure}, oc)
    # An eagerly compiled opaque closure whose type parameter declares a
    # return type that disagrees with the return type Julia infers for its code corrupts
    # memory when called through the generic (dynamic) dispatch path, for example a
    # forward plan whose return type is a non-concrete Union with an inactive tangent
    # (`f(x::Int) = x == 0 ? 0 : (x,)`).
    # Eager compilation bakes a return layout that disagrees with the closure's type
    # parameter; deferring compilation to the first call compiles consistently and
    # returns correct values through every call path. Detect the mismatch (only possible
    # when the declared return type is non-concrete, so concrete plans pay nothing) and
    # fall back to lazy compilation.
    # `generate_opaque_closure` is seen as `Any` by inference. Pin the method signature
    # with `invoke` so this compiler-part call remains statically dispatched (JET).
    if do_compile && !Base.isconcretetype(rt) &&
       !(invoke(_oc_return_consistent, Tuple{Core.OpaqueClosure,Type}, oc, sig)::Bool)
        oc = _generate_closure(world, sig, rt_lb, rt, src, nargtypes - 1, false, env...)
    end
    return _construct(MistyClosure, oc, Ref(ir))::MistyClosure
end

# Whether the eager compilation of `oc` agrees with the return type its own type
# parameter declares. `Base.return_types` re-runs inference on the closure's code; when
# it disagrees with the declared parameter, calls through the generic dispatch path read
# the return value with the wrong layout.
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

# IRStructurizer passes the variables of a loop to the loops nested in it as additional variables, at the end, and leaves
# them out of the type of the results. AD places its own results after the original ones, so their number must be right.
function _complete_loop_types!(sci::StructuredIRCode)::StructuredIRCode
    IRStructurizer.walk(sci) do inst, _
        op = _statement(inst)
        op isa Union{ForOp,WhileOp,LoopOp} || return
        args = op isa WhileOp ? op.before.args : op.body.args
        types = _output_types(_result_type(inst))
        length(types) < length(args) || return
        for k in (length(types) + 1):length(args)
            push!(types, widen_type(args[k].type))
        end
        inst.block.body[inst.ssa_idx] = (; type = _tuple_type(types))
        return nothing
    end
    return sci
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
    return _lower_global_assignments!(CC.IRCode(sci))
end

# The inference of an opaque closure does not accept the global of `_assigned_global` as a target in Julia 1.14
# ("Internal error: during type inference"). `setglobal!` does the same store.
function _lower_global_assignments!(ir::IRCode)::IRCode
    for i in eachindex(ir.stmts.stmt)
        ir.stmts.stmt[i] isa Expr || continue
        stmt = ir.stmts.stmt[i]::Expr
        g = _assigned_global(stmt)
        g === nothing && continue
        ir.stmts.stmt[i] = Expr(
            :call, Core.setglobal!, g.mod, QuoteNode(g.name), stmt.args[2], QuoteNode(:release))
    end
    return ir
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
    return (inst[:flag]::UInt32 & _IR_FLAGS_DISCARDABLE) == _IR_FLAGS_DISCARDABLE
end
