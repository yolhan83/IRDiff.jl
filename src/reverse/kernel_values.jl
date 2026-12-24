#=============================================================================
 What the reverse pass of a kernel computes again

 In a kernel, a record is a store and a load in the memory of the device, for each item. So all that follows from the arguments, the
 position of the item, the variables of the loops and the arrays that the kernel only reads is computed again, also outside of the
 indices: it is made of operations of the processor, never of a function such as `sin`.
=============================================================================#
_is_kernel(ctx::DiffContext)::Bool = ctx.config.overlay !== nothing
function _is_kernel_leaf(ctx::DiffContext, a::Operand)::Bool
    _raw(a) isa BlockArgument && return _id(a) in ctx.index.ivs
    if _raw(a) isa GlobalRef
        g = _raw(a)::GlobalRef
        return isconst(g.mod, g.name)
    end
    return !(_raw(a) isa Expr || _raw(a) isa PiNode || _is_undef(a))
end
function _is_boundscheck(ctx::DiffContext, id::Int)::Bool
    inst = IRStructurizer.def(ctx.index.defs, SSAValue(id))
    inst isa Instruction || return false
    stmt = _statement(inst)
    return stmt isa Expr && stmt.head === :boundscheck
end
@inline @generated _new_struct(::Type{T}, fields...) where {T} = Expr(
    :new, T, (:(getfield(fields, $i)) for i in 1:length(fields))...)
# An operation of the processor, which touches no memory
function _is_pure_intrinsic(f::FuncRef)::Bool
    f.f isa Core.IntrinsicFunction || return false
    name = _intrinsic_name(f)
    return !(startswith(name, "atomic") || startswith(name, "pointer") ||
             name in ("cglobal", "llvmcall", "arraylen"))
end
_intrinsic_name(f::FuncRef)::String = string(nameof(f.f::Core.IntrinsicFunction))::String
# The arithmetic of the indices in KernelAbstractions: numbers only, by instructions that neither call nor touch memory
function _is_pure_llvmcall(args::Vector{Operand})::Bool
    _raw(args[1]) isa String || return false
    code = _raw(args[1])::String
    return !any(w -> occursin(w, code),
        ("call", "load", "store", "atomic", "fence", "invoke"))
end
function _kernel_operation(ctx::DiffContext, id::Int)::Union{Nothing,_RematOp}
    inst = IRStructurizer.def(ctx.index.defs, SSAValue(id))
    inst isa Instruction || return nothing
    stmt, T = _statement(inst), TypeRef(widen_type(_result_type(inst).type))
    isbitstype(T.type) || return nothing
    stmt isa PiNode && return _RematOp(FuncRef(Base.identity), Operand[stmt.val], T)
    stmt isa Expr || return nothing
    if stmt.head === :new
        length(stmt.args) == fieldcount(T.type) + 1 || return nothing
        return _RematOp(FuncRef(_new_struct),
            Operand[Operand(QuoteNode(T.type)); _operands(stmt.args[2:end])], T)
    end
    stmt.head === :call || stmt.head === :invoke || return nothing
    (; fn, args) = _extract_call(stmt)
    if fn.f === Core.getfield
        length(args) >= 2 && !(_raw(args[2]) isa SSAValue) || return nothing
        source = _raw(args[1]) isa SSAValue ?
                 IRStructurizer.def(ctx.index.defs, SSAValue(_id(args[1]))) : nothing
        if source isa Instruction && _statement(source) isa ControlFlowOp
            op = _statement(source)
            return op isa IfOp && _raw(args[2]) isa Int ?
                   _known_choice(ctx, _id(args[1]), op, _int(args[2]), T) : nothing
        end
        return _RematOp(fn, args[1:2], T)
    end
    known = _is_pure_intrinsic(fn) || _among(fn.f, (Core.tuple, Core.ifelse, ===)) ||
            _is_kernel_view(fn) || _is_of_the_item(fn) ||
            fn.f === Core.Intrinsics.llvmcall && _is_pure_llvmcall(args) ||
            T.type <: Integer &&
            (_among(fn.f, _INTEGER_DIVISIONS) || _is_proven_pure(inst, fn)) ||
            fn.f === Base.getindex &&
            (_is_range(ctx, args[1]) || _is_only_read(ctx, args[1]))
    return known ? _RematOp(fn, copy(args), T) : nothing
end
# A function that Julia proves to give the same result again, without effect nor error, such as `isinteger`
function _is_proven_pure(inst::Instruction, fn::FuncRef)::Bool
    return fn.f isa Function && !(fn.f isa Core.Builtin) && _pure_terminating(inst) &&
           CC.has_flag(inst[:flag]::UInt32, CC.IR_FLAG_CONSISTENT)
end
const _INTEGER_DIVISIONS = (Base.div, Base.rem, Base.fld, Base.mod, Base.cld)
function _is_range(ctx::DiffContext, a::Operand)::Bool
    T = _orig_type(a, ctx.arg_types, ctx.ssa_types)
    return widen_type(T.type) <: AbstractRange
end
_is_kernel_view(fn::FuncRef)::Bool = fn.f === memory_slice || fn.f === Base.view
# Whether the array of a kernel comes from an argument in which the kernel never writes
function _is_only_read(ctx::DiffContext, a::Operand)::Bool
    _raw(a) isa Argument && return _id(a) in ctx.remat_safe_args
    _raw(a) isa SSAValue || return true
    _is_known!(ctx, a) && haskey(ctx.remat_ops, _id(a)) || return false
    return all(x -> _is_only_read(ctx, x), ctx.remat_ops[_id(a)].args)
end
# Whether a value can be computed where the program did not: a branch not taken may read out of an array, or divide by zero
function _is_total!(ctx::DiffContext, a::Operand, seen::Set{Int} = Set{Int}())::Bool
    _raw(a) isa SSAValue || return true
    id = _id(a)
    id in seen && return true
    push!(seen, id)
    _is_known!(ctx, a) || return false
    haskey(ctx.remat_ops, id) || return true
    op = ctx.remat_ops[id]
    op.fn.f in (Base.getindex, Base.view) && return false
    _among(op.fn.f, _INTEGER_DIVISIONS) && return false
    if op.fn.f isa Core.IntrinsicFunction
        name = _intrinsic_name(op.fn)
        (startswith(name, "checked") || occursin("div", name) && !occursin("float", name) ||
         occursin("rem", name) && !occursin("float", name)) && return false
    end
    return all(x -> _is_total!(ctx, x, seen), op.args)
end

"""
    _record_outside_loops!(ctx, sci)

In a loop, a value that also depends on numbers defined before the loop is computed again from these: they are recorded once, instead of
this value at each iteration.
"""
function _record_outside_loops!(ctx::DiffContext, block::Block,
        loop::Union{Nothing,ForOp,WhileOp,LoopOp} = nothing)
    if loop !== nothing
        needed = _compute_block_primal_needs(ctx, block, Set{Int}())[2]
        for id in needed
            a = Operand(SSAValue(id))
            _is_known!(ctx, a) && continue
            outside, chain = Operand[], Dict{Int,_RematOp}()
            _is_known_inside!(ctx, a, loop, outside, chain) || continue
            for (k, op) in chain
                ctx.remat_ops[k] = op
                ctx.known_sizes[k] = 1
            end
            for v in outside
                _raw(v) isa SSAValue ? push!(ctx.analysis.tbr_ssas, _id(v)) :
                push!(ctx.analysis.tbr_blockargs, _id(v))
            end
        end
    end
    for inst in instructions(block)
        op = _statement(inst)
        op isa ControlFlowOp || continue
        for b in _child_blocks(op)
            _record_outside_loops!(ctx, b, op isa IfOp ? loop : op)
        end
    end
    return nothing
end
function _is_known_inside!(ctx::DiffContext, a::Operand, loop::Union{ForOp,WhileOp,LoopOp},
        outside::Vector{Operand}, chain::Dict{Int,_RematOp})::Bool
    _is_known!(ctx, a) && return true
    _raw(a) isa Union{SSAValue,BlockArgument} || return false
    if IRStructurizer.is_defined_outside(_raw(a), loop)
        T = TypeRef(widen_type(_orig_type(a, ctx.arg_types, ctx.ssa_types).type))
        T.type <: Union{Base.IEEEFloat,Base.BitInteger,Bool} || return false
        push!(outside, a)
        return true
    end
    _raw(a) isa SSAValue || return false
    haskey(chain, _id(a)) && return true
    op = _kernel_operation(ctx, _id(a))
    op === nothing && return false
    all(x -> _is_known_inside!(ctx, x, loop, outside, chain), op.args) || return false
    chain[_id(a)] = op
    return true
end

"""
    _is_known_shadow!(ctx, id, T)::Bool

Whether the reverse pass of a kernel finds again the shadow of an array, or of a struct that holds some, from those of the arguments.
"""
function _is_known_shadow!(ctx::DiffContext, id::Int, T::TypeRef)::Bool
    _is_kernel(ctx) || return false
    haskey(ctx.remat_shadows, id) && return true
    _is_known!(ctx, Operand(SSAValue(id))) && haskey(ctx.remat_ops, id) || return false
    op = ctx.remat_ops[id]
    parts = op.fn.f === _new_struct ? op.args[2:end] :
            op.fn.f === Core.getfield || _is_kernel_view(op.fn) ? op.args[1:1] :
            return false
    any(p -> _has_shadow(_orig_activity(p, ctx.analysis)), parts) || return false
    all(parts) do p
        !_has_shadow(_orig_activity(p, ctx.analysis)) || _raw(p) isa Argument ||
            _raw(p) isa SSAValue &&
                (haskey(ctx.remat_shadows, _id(p)) || haskey(ctx.remat_getfield, _id(p)))
    end || return false
    ctx.remat_shadows[id] = T
    return true
end
function _remat_shadow!(ctx::DiffContext, b::SCIBuilder, block::Block, am::AdjointMap,
        a::Operand, loads::_RematLoads)::Operand
    _raw(a) isa SSAValue && !haskey(am.shadows, a) || return get_shadow(am, a)
    id = _id(a)
    haskey(ctx.remat_getfield, id) &&
        (_remat_getfield!(ctx, b, block, am, id); return get_shadow(am, a))
    haskey(ctx.remat_shadows, id) || return get_shadow(am, a)
    (; fn, args) = ctx.remat_ops[id]
    function shadow(x)
        _has_shadow(_orig_activity(x, ctx.analysis)) ?
        _remat_shadow!(ctx, b, block, am, x, loads) : Operand(nothing)
    end
    call = if fn.f === _new_struct
        parts = Operand[shadow(x) for x in args[2:end]]
        fields = emit!(b, block, Expr(:call, Core.tuple, _raws(parts)...),
            _builder_tuple_type(b, ctx, parts))
        Expr(:call, GlobalRef(IRDiff, :shadow_of_new),
            _raw(_remat_val!(ctx, b, block, am, a, loads)), fields,
            Val(_orig_activity(a, ctx.analysis)))
    else
        rest = Operand[_remat_val!(ctx, b, block, am, x, loads) for x in args[2:end]]
        parent = shadow(args[1])
        fn.f === Base.view ?
        Expr(:call, _view_shadow, _raw(parent),
            _raw(_remat_val!(ctx, b, block, am, a, loads)), _raws(rest)...) :
        Expr(:call, fn.f, _raw(parent), _raws(rest)...)
    end
    sh = Operand(emit!(b, block, call, ctx.remat_shadows[id]))
    am.shadows[a] = sh
    return sh
end
