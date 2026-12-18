# Render at documentation build time so the timings also work offline and without JavaScript.
module Performance
using Printf

const BACKENDS = ("IRDiff", "Enzyme", "Mooncake", "ForwardDiff", "FD over IRDiff")
# The operation decides the mode of IRDiff, Enzyme and Mooncake (`REVERSE`, `FORWARD` and `SECOND` of
# `benchmark/compare.jl`): filter of the page and label of the row
const MODES = Dict(
    "Gradient" => ("Reverse", "Reverse"), "VJP" => ("Reverse", "Reverse"),
    "Batched VJP" => ("Reverse", "Reverse"), "In-place VJP" => ("Reverse", "Reverse"),
    "Derivative" => ("Forward", "Forward"), "JVP" => ("Forward", "Forward"),
    "Batched JVP" => ("Forward", "Forward"), "In-place JVP" => ("Forward", "Forward"),
    "Jacobian" => ("Forward", "Forward"),
    "HVP" => ("Second order", "Forward over reverse"),
    "Hessian" => ("Second order", "Forward over reverse"))
const TITLES = Dict("FD over IRDiff" => "ForwardDiff over IRDiff")
const HEADER = "operation,workload,n,precision,directions,backend,primal_ns,median_ns,min_ns,bytes,allocations,samples,evals,status"

function read_results(path)
    lines = readlines(path)
    first(lines) == HEADER || error("Unexpected benchmark CSV header")
    rows = Dict{NTuple{5,String},Dict{String,Vector{String}}}()
    order = NTuple{5,String}[]
    for line in lines[2:end]
        fields = String.(split(line, ','))
        length(fields) == 14 || error("Incomplete benchmark row")
        key = Tuple(fields[1:5])
        backend = fields[6]
        backend in BACKENDS || error("Unknown backend $backend")
        for label in (key..., fields[end])
            occursin(r"^[A-Za-z0-9 ._-]+$", label) || error("Unexpected label $label")
        end
        group = get!(rows, key) do
            push!(order, key)
            Dict{String,Vector{String}}()
        end
        haskey(group, backend) && error("Duplicate benchmark $key $backend")
        parse(Float64, fields[7]) > 0 || error("Invalid primal time")
        if fields[end] == "ok"
            all(s -> isfinite(parse(Float64, s)), fields[8:13]) ||
                error("Invalid measurement")
            0 < parse(Float64, fields[9]) <= parse(Float64, fields[8]) ||
                error("Invalid times")
        else
            all(isempty, fields[8:13]) || error("Unverified measurement")
        end
        group[backend] = fields
    end
    for (key, group) in rows
        expected = MODES[key[1]][1] == "Reverse" ? 3 :
                   MODES[key[1]][1] == "Second order" ? 5 : 4
        Set(keys(group)) == Set(BACKENDS[1:expected]) || error("Incomplete group $key")
        length(unique(v[7] for v in values(group))) == 1 ||
            error("Inconsistent primal $key")
    end
    return [(key, rows[key]) for key in order]
end

const RESULTS = read_results(joinpath(@__DIR__, "src", "assets", "performance.csv"))
function duration(ns)
    ns < 1000 && return @sprintf("%.1f ns", ns)
    ns < 1e6 && return @sprintf("%.2f μs", ns/1000)
    return @sprintf("%.2f ms", ns/1e6)
end

function table(; preview = false)
    io = IOBuffer()
    id = preview ? "perf-preview" : "perf-grid"
    backends = preview ? BACKENDS[1:3] : BACKENDS
    print(
        io, """<div id="$id" class="perf" data-perf><div class="perf-scroll" tabindex="0">
      <table aria-label="Prepared derivative benchmarks"><thead><tr>""")
    for title in ("Workload", "N", "Primal", backends...)
        print(io, "<th scope='col'>$(get(TITLES, title, title))</th>")
    end
    print(io, "</tr></thead><tbody>")
    for ((op, name, n, precision, k), group) in RESULTS
        if preview
            op == "Gradient" && precision == "Float64" && n == "1024" &&
                name in ("Loop", "Fused broadcast", "Rosenbrock", "Diffusion energy") ||
                continue
        end
        primal = group["IRDiff"][7]
        mode, mode_label = MODES[op]
        label = precision == "Float32" ? " · F32" :
                k == "1" ? "" :
                " · $k " * (op == "Batched VJP" ? "cotangents" : "directions")
        print(
            io, """<tr data-op="$op" data-name="$name" data-n="$n" data-type="$precision"
          data-mode="$mode">
          <th scope="row">$name$label<small>$op <span class="perf-mode">$mode_label</span></small></th><td>$n</td>
          <td data-time="$primal">$(duration(parse(Float64, primal)))</td>""")
        for backend in backends
            if !haskey(group, backend)
                print(io, "<td class='perf-na'>—</td>")
                continue
            end
            v = group[backend]
            # ForwardDiff has no reverse mode: the only column whose mode is not that of the row
            own = backend == "ForwardDiff" && mode == "Second order" ?
                  " data-own='Forward over forward'" : ""
            if v[end] != "ok"
                msg = v[end] == "mismatch" ? "Mismatch" : "Error"
                print(io, "<td class='perf-error'$own title='$(v[end])'>$msg</td>")
                continue
            end
            print(io,
                """<td$own data-time="$(v[8])" data-min="$(v[9])" data-bytes="$(v[10])"
          data-allocs="$(v[11])" title="$(v[10]) B · $(v[11]) allocations · $(v[12]) samples">
          $(duration(parse(Float64, v[8])))</td>""")
        end
        print(io, "</tr>")
    end
    print(io, "</tbody></table></div></div>")
    return Base.HTML(String(take!(io)))
end
end
