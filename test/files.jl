# Runs some files of tests at the same time, in a few processes that each run several files:
#
#     julia +beta+opt test/files.jl contracts reverse solve          4 processes at most
#     julia +beta+opt test/files.jl jobs=2 contracts reverse solve   2 processes at most
#     julia +beta+opt test/files.jl limit=60 contracts static        stops a file after 60 s (600 s by default)
#
# The names are those of `test/groups.jl`, with or without `.jl`. A process that has finished a file takes the next one
# of the list: give the longest files first. Each file writes its output to its own file of a temporary folder; the end
# of the output of a file that fails is printed, and the other files still run.
# The CI does not use this script: it runs the groups (see `test/groups.jl` and `test/parallel.jl`).
include("groups.jl")

const TEST = @__DIR__

# A process takes a file by creating its folder, which only one process can do
function take_file(logs::String, files::Vector{String})::Union{Nothing,String}
    for file in files
        try
            mkdir(joinpath(logs, file))
            write(joinpath(logs, file, "pid"), string(getpid()))
            return file
        catch e
            isdir(joinpath(logs, file)) || rethrow()
        end
    end
    return nothing
end

function run_worker(logs::String, files::Vector{String})
    first_file = true
    while (file = take_file(logs, files)) !== nothing
        start = time()
        ok = open(joinpath(logs, file, "output.log"), "w") do io
            redirect_stdio(; stdout = io, stderr = io) do
                try
                    if first_file
                        # `runtests.jl` also defines what the files share
                        copy!(ARGS, [file])
                        Base.include(Main, joinpath(TEST, "runtests.jl"))
                    else
                        Base.include(Main, joinpath(TEST, file))
                    end
                    true
                catch e
                    showerror(stdout, e, catch_backtrace())
                    println()
                    false
                end
            end
        end
        first_file = false
        write(joinpath(logs, file, ok ? "passed" : "failed"),
            string(round(Int, time() - start)))
    end
    return nothing
end

function print_end(path::String)
    println("\n", "="^30, " end of ", path, " ", "="^30)
    lines = isfile(path) ? readlines(path) : String[]
    foreach(println, lines[max(1, end - 40):end])
    return nothing
end

function option(args::Vector{String}, name::String, default::Int)
    given = filter(startswith(name * "="), args)
    n = isempty(given) ? default : parse(Int, last(given)[(length(name) + 2):end])
    n >= 1 || error("`$name` must be at least 1")
    return n
end

function has(logs, file, result)
    isfile(joinpath(logs, file, result)) && filesize(joinpath(logs, file, result)) > 0
end

function run_files(args::Vector{String})::Bool
    names = [endswith(a, ".jl") || a == "modules" ? a : a * ".jl"
             for a in args if !occursin('=', a)]
    isempty(names) && error("give the files of tests to run (see `test/groups.jl`)")
    # `modules` is written in `runtests.jl`: only the first file of a process can be this one
    files = sort(selected_tests(unique(names)); by = !=("modules"))
    jobs = min(option(args, "jobs", 4), length(files))
    limit = option(args, "limit", 600)
    threads = max(1, Sys.CPU_THREADS ÷ jobs)
    logs = mktempdir(; cleanup = false)

    # Bounds checked, as `Pkg.test` does in the CI
    julia = `$(Base.julia_cmd()) --project=$TEST --check-bounds=yes`
    println("Precompiling...")
    run(`$julia -e 'import Pkg; Pkg.instantiate(); Pkg.precompile()'`)
    println("$(length(files)) files, $jobs processes, $threads threads each, outputs in $logs")
    flush(stdout)

    start = time()
    command = `$julia -t $threads $(@__FILE__) worker $logs $files`
    function worker(i)
        run(
            pipeline(ignorestatus(command); stdin = devnull,
                stdout = joinpath(logs, "worker$i.log"), stderr = joinpath(
                    logs, "worker$i.log"));
            wait = false)
    end
    workers = [worker(i) for i in 1:jobs]
    left = copy(files)
    function report(file, result)
        println(rpad(file, 26), result)
        flush(stdout)  # visible at once, also when the output goes to a file
        filter!(!=(file), left)
    end
    try
        while !isempty(left)
            finished = all(process_exited, workers)
            for file in copy(left)
                if has(logs, file, "passed")
                    report(
                        file, "passed in $(read(joinpath(logs, file, "passed"), String)) s")
                elseif has(logs, file, "failed")
                    report(
                        file, "FAILED in $(read(joinpath(logs, file, "failed"), String)) s")
                elseif has(logs, file, "pid") &&
                       time() - mtime(joinpath(logs, file, "pid")) > limit
                    pid = parse(Int, read(joinpath(logs, file, "pid"), String))
                    i = findfirst(w -> process_running(w) && getpid(w) == pid, workers)
                    i === nothing && continue
                    # Where it was: Julia prints its stack on this signal
                    kill(workers[i], Sys.isbsd() ? 29 : 10)
                    sleep(3)
                    kill(workers[i], Base.SIGKILL)
                    report(file, "STOPPED after $limit s")
                    push!(workers, worker(length(workers) + 1))
                end
            end
            finished && break
            sleep(0.2)
        end
        foreach(wait, workers)
    finally
        foreach(w -> process_running(w) && kill(w, Base.SIGKILL), workers)
    end

    failed = filter(f -> !has(logs, f, "passed"), files)
    for file in failed
        # No result: the process stopped, or no process was left to run the file
        file in left && println(rpad(file, 26), "NOT FINISHED")
        print_end(joinpath(logs, file, "output.log"))
    end
    isempty(left) ||
        foreach(i -> print_end(joinpath(logs, "worker$i.log")), eachindex(workers))
    println("\n$(length(files) - length(failed)) files out of $(length(files)) passed in ",
        round(Int, time() - start), " s")
    return isempty(failed)
end

if !isempty(ARGS) && ARGS[1] == "worker"
    run_worker(ARGS[2], ARGS[3:end])
else
    exit(run_files(ARGS) ? 0 : 1)
end
