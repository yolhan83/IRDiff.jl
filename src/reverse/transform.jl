#=============================================================================
 Top-Level Structured IR Differentiation Entry Point
=============================================================================#

"""
    differentiate_structured_ir(
        sci::StructuredIRCode,
        analysis::AnalysisResult,
        arg_activities::Vector{ActivityKind},
        arg_types::TypeList,
        shadow_types::TypeList,
        ret_type::Type,
        config::IRDiffConfig,
    ) -> (sci_fwd, sci_rev, tape_layout, has_overwrites)

Generate strictly type-stable forward (`sci_fwd`) and reverse (`sci_rev`) `StructuredIRCode`
along with the static `TapeLayout` and `has_overwrites` flag.
"""
function differentiate_structured_ir(
        sci::StructuredIRCode,
        analysis::AnalysisResult,
        arg_activities::Vector{ActivityKind},
        arg_types::TypeList,
        shadow_types::TypeList,
        ret_type::Type,
        config::IRDiffConfig;
        world::UInt = get_world_counter(), index::_AnalysisIndex = _analysis_index(sci),
        mutated_args::Dict{Int,Vector{Operand}} = Dict{Int,Vector{Operand}}(),
        closed_args::Dict{Int,Vector{Operand}} = Dict{Int,Vector{Operand}}()
)
    _check_index(index, sci)
    ctx = DiffContext(sci, analysis, arg_types, shadow_types, config, world, index)
    _check_lost_derivatives(sci, analysis, arg_activities, arg_types, ctx.ssa_types,
        mutated_args, closed_args)
    flow = _check_constant_writes(sci, arg_activities, arg_types, config, world, index)
    globals = _record_overwritten_globals!(analysis, sci, flow, config)

    # Both passes add slots to the same tape
    layout = TapeLayout()
    fwd, has_overwrites = _forward_pass(ctx, sci, arg_activities, layout)
    rev = _reverse_pass(ctx, sci, arg_activities, layout, globals)

    # Finalize concrete Tape type after all slots are allocated
    tape = TypeRef(tape_type(layout))
    dret = default_dret_type(TypeRef(ret_type), analysis.ret_activity)
    types = vcat(arg_types, shadow_types)
    append!(fwd.argtypes, Any[Tuple{}, tape.type, _raw_types(types)...])
    append!(rev.argtypes, Any[Tuple{}, tape.type, dret.type, _raw_types(types)...])
    _prune_ad!(fwd)
    _prune_ad!(rev)
    return (fwd, rev, layout, has_overwrites)
end

# The arguments of the original function are those of the new one after the first `n_before`, followed by their shadows
function _argument_map(activities::Vector{ActivityKind}, n_before::Int)::AdjointMap
    am, n = AdjointMap(), length(activities)
    for (k, act) in enumerate(activities)
        am.val_map[Argument(k)] = Operand(Argument(k + n_before))
        _has_shadow(act) &&
            (am.shadows[Argument(k)] = Operand(Argument(k + n_before + n)))
    end
    return am
end

# Calling convention: fwds_mc(tape, a1..aN, s1..sN)
function _forward_pass(ctx::DiffContext, sci::StructuredIRCode,
        activities::Vector{ActivityKind}, layout::TapeLayout)::Tuple{StructuredIRCode,Bool}
    _is_kernel(ctx) && _record_outside_loops!(ctx, sci.entry)
    # `Revolve` runs iterations again, from all that they read
    _is_kernel(ctx) || ctx.config.checkpointing isa Revolve ||
        _choose_recomputed!(
            ctx, sci.entry, _compute_block_primal_needs(ctx, sci.entry, Set{Int}())[2])
    # Pre-scan primal needs on entry block so TBR slots are complete
    _, extra_tbr = _compute_block_primal_needs(ctx, sci.entry, Set{Int}())
    _collect_rev_needed!(ctx, sci.entry)
    b, entry = SCIBuilder(layout, 2, length(activities)), Block()
    _differentiate_block_fwd!(
        _FwdRegion(ctx, b, _argument_map(activities, 2), entry, extra_tbr, true, 0,
            RegionOuts()), sci.entry)
    return StructuredIRCode(Any[], Any[], entry, b.next_ssa), b.has_overwrites
end

# Calling convention: rev_mc(tape, dret, a1..aN, s1..sN) -> Tuple{g1..gN}
function _reverse_pass(ctx::DiffContext, sci::StructuredIRCode,
        activities::Vector{ActivityKind}, layout::TapeLayout, globals::Vector{Operand})::StructuredIRCode
    b, entry = SCIBuilder(layout, 3, length(activities)), Block()
    am = _argument_map(activities, 3)
    _map_boundschecks!(am, sci.entry)
    # What the function leaves in the globals that the reverse pass puts back to earlier values
    final = isempty(globals) ? nothing :
            emit!(b, entry, Expr(:call, _save_memory, _raws(globals)...),
        TypeRef(widen_type(infer_return_type(FuncRef(_save_memory),
            Tuple{_raw_types(_map_types(
                x -> _orig_type(x, ctx.arg_types, ctx.ssa_types).type, globals))...},
            ctx.world))))
    term = terminator(sci.entry)
    if term isa ReturnNode && isdefined(term, :val)
        _seed_return!(ctx, b, entry, am, Operand(term.val))
    end
    _differentiate_block_rev!(
        _RevRegion(ctx, b, am, entry, Set{Int}(), nothing), sci.entry)

    final === nothing ||
        emit!(b, entry, Expr(:call, _restore_memory!, final), TypeRef(Nothing))

    # The cotangents of the arguments, `nothing` for those that have none
    grads, types = Operand[], TypeList()
    for (k, act) in enumerate(activities)
        T = ctx.arg_types[k]
        C = TypeRef(_has_cotangent(act) ? cotangent_type(T.type) : Nothing)
        g = _has_cotangent(act) ? get_adj(am, Operand(Argument(k))) : Operand(nothing)
        _has_cotangent(act) && _is_nothing(g) &&
            (g = Operand(_materialize_zero_val!(b, entry, T, C)))
        push!(grads, g)
        push!(types, C.type)
    end
    entry.terminator = ReturnNode(emit!(
        b, entry, Expr(:call, Core.tuple, _raws(grads)...), TypeRef(_tuple_type(types))))
    return StructuredIRCode(Any[], Any[], entry, b.next_ssa)
end
