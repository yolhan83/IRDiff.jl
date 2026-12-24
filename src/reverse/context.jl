#=============================================================================
 Forward + Reverse Block Differentiation Context
=============================================================================#

# A continue feeds the next iteration. A break feeds the enclosing expression,
# whose results can differ from the carries in both number and type.
struct _LoopAdjoints
    backedge::Vector{Operand}
    exits::Vector{Operand}
end

# How to compute a value again in the reverse pass instead of recording it
struct _RematGetfield
    obj::Operand                           # an `Argument`
    field::Operand                         # an `Int` or a `QuoteNode`
    type::TypeRef
    shadow_type::Union{Nothing,TypeRef}    # `nothing` without a shadow
end
struct _RematGetindex
    array::Operand                         # an `Argument` or an `SSAValue`
    indices::Vector{Operand}
    type::TypeRef
end
struct _RematOp                         # like `i + 1`
    fn::FuncRef
    args::Vector{Operand}
    type::TypeRef
end

struct DiffContext
    orig_sci::StructuredIRCode
    analysis::AnalysisResult
    arg_types::TypeList
    shadow_types::TypeList
    ssa_types::TypeMap
    config::IRDiffConfig
    world::UInt
    # Slots allocated per original SSA / BlockArg / ControlFlowOp
    tbr_slots::Dict{Int,TypedIndex}          # orig ssa_idx => (slot_id, eltype)
    barg_tbr_slots::Dict{Int,TypedIndex}     # orig barg_id => (slot_id, eltype)
    shadow_tbr_slots::Dict{Int,TypedIndex}   # orig ssa_idx => (slot_id, shadow_type)
    ow_shadow_slots::Dict{Int,TypedIndex}    # same, for the shadow of the overwritten element
    ow_slots::Dict{Int,TypedIndex}           # orig ssa_idx => (slot_id, eltype)
    cond_slots::Dict{Int,Int}                     # orig IfOp ssa_idx => slot_id
    for_slots::Dict{Int,Tuple{Int,Int,Int}}     # orig ForOp ssa_idx => (lo_slot, n_slot, st_slot), 0: known
    revolve_ckpt_slots::Dict{Int,TypedIndex} # orig ForOp ssa_idx => (ckpt_slot, state_t)
    while_slots::Dict{Int,Int}                    # orig WhileOp ssa_idx => k_slot
    loop_slots::Dict{Int,Tuple{Int,Int}}         # orig LoopOp ssa_idx => (cnt_slot, tag_slot)
    rule_tape_slots::Dict{Int,TypedIndex}    # orig ssa_idx => (slot_id, tape_type)
    sub_plan_cache::Dict{Int,CompiledADPlan}      # orig ssa_idx => CompiledADPlan
    task_order_slots::Dict{Int,Int}               # `@threads` loops: orig ssa_idx => slot_id
    # Read-only getindex rematerialization metadata
    index::_AnalysisIndex
    remat_safe_args::Set{Int}
    remat_getfield::Dict{Int,_RematGetfield}           # by orig ssa_idx
    remat_getindex::Dict{Int,_RematGetindex}
    remat_ops::Dict{Int,_RematOp}
    remat_shadows::Dict{Int,TypeRef}                   # in a kernel, see `_is_known_shadow!`
    known_sizes::Dict{Int,Int}                         # see `_is_known!`
    recomputed::Set{Int}                               # see `_choose_recomputed!`
    remat_seen::Vector{Int}  # scratch for a bounded walk of the expression DAG
    bc_arg_tuples::Set{Int}                            # tuples holding the arguments of a `Broadcasted`
    plain_broadcasts::Set{Int}                         # `Broadcasted` differentiated as ordinary structs
    rev_needed::Set{Int}                               # values needed by the reverse of their own block
    barg_shadow_slots::Dict{Int,TypedIndex}        # orig barg_id => (slot_id, shadow_type)
    constant_slots::Dict{Int,TypedIndex}               # orig ssa_idx => constant memory that it overwrites
    copy_slots::Dict{Int,Int}                          # orig `copyto!` ssa_idx => slot of the number of elements
end

function _collect_remat_safe_args(sci::StructuredIRCode, analysis::AnalysisResult,
        index::_AnalysisIndex, aliased::Bool)::Set{Int}
    n_args = length(sci.argtypes)
    escaped = index.memory.escaped
    # A write through another argument can invalidate an otherwise read-only load.
    aliased && any(_is_arg_key, analysis.written_roots) && return Set{Int}()
    safe = Set{Int}()
    for k in 1:n_args
        if !(_arg_key(k) in analysis.mutated_roots) &&
           !(_arg_key(k) in analysis.written_roots) && !(k in escaped)
            push!(safe, k)
        end
    end
    return safe
end

@inline function _is_remat_index(ctx::DiffContext, a::Operand)::Bool
    if _raw(a) isa BlockArgument
        return _id(a) in ctx.index.ivs
    elseif _raw(a) isa Argument
        return _id(a) in ctx.remat_safe_args
    elseif _raw(a) isa SSAValue
        return haskey(ctx.remat_ops, _id(a)) && ctx.remat_ops[_id(a)].type.type === Int
    elseif _raw(a) isa Expr || _raw(a) isa PiNode
        return false
    else
        # Literal constant (Int, CartesianIndex, etc.)
        return isbitstype(typeof(_raw(a)))
    end
end

@inline function _is_remat_getfield(
        ctx::DiffContext,
        obj::Operand,
        fld::Operand,
        obj_typ::TypeRef,
        typ::TypeRef,
        reshape_sh::Bool
)::Bool
    reshape_sh && return false
    _raw(obj) isa Argument || return false
    (_id(obj) in ctx.remat_safe_args) || return false
    (_raw(fld) isa Int || _raw(fld) isa QuoteNode) || return false
    ot = TypeRef(widen_type(obj_typ.type))
    (ot.type isa DataType && !ismutabletype(ot.type)) || return false
    return true
end

function _remat_getfield!(
        ctx::DiffContext, b::SCIBuilder, block::Block, am::AdjointMap, id::Int)
    orig = SSAValue(id)
    (; obj, field, type, shadow_type) = ctx.remat_getfield[id]
    if !haskey(am.val_map, orig)
        am.val_map[orig] = Operand(emit!(
            b, block, Expr(
                :call, Core.getfield, _raw(resolve_val(am, obj)), _raw(field)),
            type))
    end
    if shadow_type !== nothing && !haskey(am.shadows, orig)
        obj_sh = get_shadow(am, obj)
        if _raw(obj_sh) !== nothing
            am.shadows[orig] = Operand(emit!(
                b, block, Expr(:call, Core.getfield, _raw(obj_sh), _raw(field)),
                shadow_type))
        end
    end
    return am.val_map[orig]
end

@inline function _is_remat_getindex(
        ctx::DiffContext,
        fn::FuncRef,
        args::Vector{Operand},
        typ::TypeRef,
        act::ActivityKind
)::Bool
    fn.f === Base.getindex || return false
    length(args) >= 2 || return false
    act == ACT_ACTIVE || return false
    isbitstype(typ.type) || return false
    arr = args[1]
    ok_arr = (_raw(arr) isa Argument && (_id(arr) in ctx.remat_safe_args)) ||
             (_raw(arr) isa SSAValue && haskey(ctx.remat_getfield, _id(arr)))
    ok_arr || return false
    # Custom indexing can have effects even when no array is written.
    _orig_type(arr, ctx.arg_types, ctx.ssa_types).type <: Array || return false
    for k in 2:length(args)
        _orig_type(args[k], ctx.arg_types, ctx.ssa_types).type === Int || return false
        _is_remat_index(ctx, args[k]) || return false
    end
    return true
end
