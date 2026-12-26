"""
    analyze_structured_ir(sci::StructuredIRCode, arg_activities::Vector{ActivityKind})::AnalysisResult

Run the static analyses of reverse mode on a `StructuredIRCode`: memory of each value, activity (forward, then backward
from the result), values to record, and overwritten memory.
"""
function analyze_structured_ir(
        sci::StructuredIRCode,
        arg_activities::Vector{ActivityKind},
        @nospecialize(numbers::Type) = Union{};
        mutated_args::Dict{Int,Vector{Operand}} = Dict{Int,Vector{Operand}}(),
        returned_args::Dict{Int,Vector{Operand}} = Dict{Int,Vector{Operand}}(),
        closed_args::Dict{Int,Vector{Operand}} = Dict{Int,Vector{Operand}}(),
        aliased::Bool = false, restore_inputs::Bool = false,
        index::_AnalysisIndex = _analysis_index(sci)
)::AnalysisResult
    _check_index(index, sci)
    arg_acts = copy(arg_activities)
    while length(arg_acts) < length(sci.argtypes)
        push!(arg_acts, ACT_CONST)
    end

    work = _with_effect_users(index, returned_args, mutated_args)
    roots = _MemoryRoots(work, _collect_memory_ssas(index.types),
        _collect_memory_args(sci.argtypes), returned_args)
    _solve!(roots, sci.entry)

    _memory_dependencies!(roots, mutated_args)
    acts = _Activities(roots, arg_acts, TypeRef(numbers), mutated_args, closed_args,
        _map_types(widen_type, sci.argtypes))
    _solve!(acts, sci.entry)
    _check_new_opaque_closures(acts, index)

    useful = _Usefulness(acts)
    ret_activity = _mark_returns!(useful, sci.entry)
    _solve!(useful, sci.entry)
    _downgrade_unuseful!(useful)

    recorded = _RecordedValues(acts)
    _visit!(recorded, sci.entry)

    overwrites = _overwrites(sci, acts, recorded.ssas; aliased, restore_inputs)
    mutating_calls = Set{Int}(idx
    for (idx, targets) in mutated_args
    if any(t -> _known(acts, t) != ACT_CONST, targets))
    union!(mutating_calls, useful.record_calls)
    aliased_calls = Set{Int}()
    _collect_aliased_calls!(aliased_calls, sci.entry, acts, aliased)

    return AnalysisResult(
        arg_acts,
        acts.ssas,
        acts.variables,
        ret_activity,
        recorded.ssas,
        recorded.variables,
        overwrites.statements,
        overwrites.mutated_roots,
        index.dead,
        Set{Int}(keys(overwrites.restored_targets)),
        overwrites.restored_targets,
        mutating_calls,
        overwrites.constants,
        aliased_calls,
        overwrites.written_roots
    )
end
