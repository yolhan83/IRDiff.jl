# The groups of tests, about five minutes each: the CI runs them at the same time (`.github/workflows/ReusableTest.yml`),
# and so does `julia test/parallel.jl` here. `modules` is the testset written in `runtests.jl` itself.
#
#     julia --project=test test/runtests.jl                  all the groups, one after the other
#     julia --project=test test/runtests.jl group=3          the third group
#     julia --project=test test/runtests.jl solve.jl         some files
#     julia --project=test test/runtests.jl main             `modules` alone
#     julia --project=test test/runtests.jl juliac           the `juliac` binaries (`juliac.jl`, slow)
const GROUPS = [
    ["modules", "solve.jl", "regions.jl", "static.jl", "aqua.jl", "ohmythreads.jl"],
    ["containers.jl"],
    ["matrix.jl", "closure_stability.jl", "static_prep.jl", "threads.jl"],
    ["structured.jl", "sparse.jl", "reverse.jl"],
    ["second_order.jl", "forward.jl", "world_age.jl"],
    ["forward_batch.jl", "dict_bigfloat.jl", "base_functions.jl"],
    ["overwritten_constants.jl", "audit_regressions.jl", "contracts.jl",
        "find_rules.jl", "recomputed_values.jl", "number_types.jl"],
    ["silent.jl"]]

const FILES = [t for g in GROUPS for t in g if t != "modules"]

function selected_tests(args::Vector{String})::Vector{String}
    isempty(args) && return reduce(vcat, GROUPS)
    args == ["main"] && return ["modules"]
    if length(args) == 1 && startswith(args[1], "group=")
        n = parse(Int, args[1][7:end])
        n in eachindex(GROUPS) ||
            error("there are $(length(GROUPS)) groups of tests, not $n")
        return GROUPS[n]
    end
    unknown = filter(a -> a != "modules" && !(a in FILES), args)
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
