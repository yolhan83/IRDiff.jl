# The groups of tests, balanced for CI (`.github/workflows/ReusableTest.yml`) and `julia test/parallel.jl`.
# Individual files are sized around <= 80 s so `julia +beta+opt test/files.jl jobs=8 ...` scales cleanly.
#
#     julia --project=test test/runtests.jl                         all the groups, one after the other
#     julia --project=test test/runtests.jl group=3                 the third group
#     julia --project=test test/runtests.jl solve_linear_first_order.jl   some files
#     julia --project=test test/runtests.jl main                    core IR & DI integration files
#     julia --project=test test/runtests.jl juliac                  the `juliac` binaries (`juliac.jl`, slow)
const GROUPS = [
    ["core_ir_and_rules.jl", "core_di_integration.jl", "solve_linear_first_order.jl",
        "solve_linear_second_order.jl", "factorizations_dense.jl", "static.jl", "aqua.jl"],
    ["containers_arrays_basic.jl", "containers_arrays_ops.jl",
        "containers_dicts_and_refs.jl", "containers_second_order.jl",
        "containers_mutations.jl", "dicts.jl", "bigfloat.jl"],
    ["shapes_first_order.jl", "shapes_second_order_control_flow.jl",
        "shapes_second_order_containers_linalg.jl", "matrix_products_and_views.jl",
        "closure_stability.jl", "static_prep.jl", "threads.jl"],
    ["structured_matrices_reverse.jl", "structured_matrices_forward.jl",
        "factorizations_qr_first_order.jl", "factorizations_qr_second_order_basic.jl",
        "factorizations_qr_second_order_advanced.jl", "factorizations_spectral.jl",
        "sparse.jl"],
    ["second_order_core.jl", "second_order_zeros_and_unions.jl",
        "second_order_reverse_over_reverse.jl", "second_order_nested_contexts.jl",
        "third_order_modes.jl", "third_order_nested.jl", "second_order_dit.jl"],
    ["forward_core.jl", "forward_dit.jl", "forward_batch.jl",
        "reverse.jl", "world_age.jl", "base_arrays_and_ranges.jl"],
    ["compiler_regressions.jl", "rules_dispatch.jl", "loops_and_complex.jl",
        "overwritten_constants.jl", "contracts.jl", "regions.jl",
        "find_rules.jl", "recomputed_values.jl", "number_types.jl"],
    ["silent_loss_stateful.jl", "silent_loss_closures.jl",
        "silent_loss_sparse_and_packages.jl", "silent_loss_gpu_and_symmetric.jl",
        "ohmythreads_maps_reductions.jl", "ohmythreads_captures_loops.jl",
        "ohmythreads_schedulers.jl"]]

const FILES = [t for g in GROUPS for t in g]

function selected_tests(args::Vector{String})::Vector{String}
    isempty(args) && return reduce(vcat, GROUPS)
    args == ["main"] && return ["core_ir_and_rules.jl", "core_di_integration.jl"]
    if length(args) == 1 && startswith(args[1], "group=")
        n = parse(Int, args[1][7:end])
        n in eachindex(GROUPS) ||
            error("there are $(length(GROUPS)) groups of tests, not $n")
        return GROUPS[n]
    end
    unknown = filter(a -> !(a in FILES), args)
    isempty(unknown) ||
        error("unknown tests: $(join(unknown, ", ")) (see `test/groups.jl`)")
    return args
end

# The matrix of the CI lists as many groups
function check_ci_groups()
    yml = joinpath(dirname(@__DIR__), ".github", "workflows", "ReusableTest.yml")
    isfile(yml) || return nothing
    m = match(r"group:\s*\[([0-9,\s]*)\]", read(yml, String))
    m === nothing && error("no `group: [...]` in the matrix of $yml")
    ci = parse.(Int, split(m[1], ','; keepempty = false))
    ci == collect(eachindex(GROUPS)) ||
        error("the CI runs the groups $ci, `test/groups.jl` defines $(length(GROUPS))")
    return nothing
end
