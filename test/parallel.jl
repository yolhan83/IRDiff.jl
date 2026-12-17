# Runs the groups of `test/groups.jl` at the same time, each in its own process, as the CI does
#
#     julia test/parallel.jl            all the groups
#     julia test/parallel.jl 2 5        the groups 2 and 5
#
# Each group writes its output to a file of a temporary folder; the end of the file of a group that fails is printed.
include("groups.jl")
check_ci_groups()

const TEST = @__DIR__
const JULIA = Base.julia_cmd()
groups = isempty(ARGS) ? collect(eachindex(GROUPS)) : parse.(Int, ARGS)
threads = max(1, Sys.CPU_THREADS ÷ length(groups))
logs = mktempdir(; cleanup = false)

println("Precompiling...")
run(`$JULIA --project=$TEST -e 'import Pkg; Pkg.instantiate(); Pkg.precompile()'`)
println("$(length(groups)) groups, $threads threads each, outputs in $logs")

start = time()
tasks = map(groups) do g
    log = joinpath(logs, "group$g.log")
    # Bounds checked, as `Pkg.test` does in the CI
    cmd = `$JULIA --project=$TEST --check-bounds=yes -t $threads $(joinpath(TEST, "runtests.jl")) group=$g`
    @async begin
        ok = open(log, "w") do io
            success(run(pipeline(ignorestatus(cmd); stdout = io, stderr = io)))
        end
        println(rpad("group $g", 9), ok ? "passed" : "FAILED",
            " in ", round(Int, time() - start),
            " s: ", join(GROUPS[g], ", "))
        (g, ok, log)
    end
end
results = fetch.(tasks)

failed = filter(r -> !r[2], results)
for (g, _, log) in failed
    println("\n", "="^30, " group $g: end of ", log, " ", "="^30)
    lines = readlines(log)
    foreach(println, lines[max(1, end - 40):end])
end
println(
    isempty(failed) ? "\nAll the groups have passed" : "\nFailed groups: $(first.(failed))",
    " in ", round(Int, time() - start), " s")
exit(isempty(failed) ? 0 : 1)
