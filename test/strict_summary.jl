# Summary in Markdown of the report of the strict check (`IRDIFF_STRICT=report`, see `src/strict.jl`):
# julia test/strict_summary.jl report.tsv [title] >> $GITHUB_STEP_SUMMARY
path = ARGS[1]
title = length(ARGS) > 1 ? ARGS[2] : "Strict check of the generated code"
lines = isfile(path) ? filter(!isempty, readlines(path)) : String[]
rows = [split(l, '\t'; limit = 3) for l in lines]
# The function differentiated: first parameter of the signature, shortened
function func(sig)
    s = replace(sig, r"^Tuple\{" => "")
    depth = 0
    for (i, c) in pairs(s)
        c in "{(" && (depth += 1)
        c in "})" && (depth -= 1)
        if (c == ',' && depth == 0) || depth < 0
            return first(s[1:prevind(s, i)], 120)
        end
    end
    return first(s, 120)
end
function kindof(f)
    startswith(f, "dynamic call") ? "dynamic call" :
    startswith(f, "call resolved at run time") ? "invokelatest / forward_call" :
    startswith(f, "Any value") ? "Any value" :
    startswith(f, "boxed variable") ? "boxed variable" : "other"
end
println("## ", title, "\n")
if isempty(rows)
    println("No closure with a dynamic point.\n")
else
    plans = unique((r[1], r[2]) for r in rows)
    println(length(plans), " closures with a dynamic point, ", length(rows), " findings.\n")
    println("| Kind | Findings |\n| :--- | ---: |")
    for (k, n) in sort(
        collect(Dict(k => count(r -> kindof(r[3]) == k, rows)
        for k in unique(kindof.(getindex.(rows, 3)))));
        by = last,
        rev = true)
        println("| ", k, " | ", n, " |")
    end
    println("\n| Function | Plan | Findings |\n| :--- | :--- | ---: |")
    counts = Dict{Tuple{String,String},Int}()
    for r in rows
        key = (func(r[2]), r[1])
        counts[key] = get(counts, key, 0) + 1
    end
    for ((f, k), n) in sort(collect(counts); by = last, rev = true)[1:min(end, 60)]
        println("| `", replace(f, '|' => '/'), "` | ", k, " | ", n, " |")
    end
    println("\n<details><summary>All findings</summary>\n\n```")
    foreach(l -> println(first(l, 300)), unique(lines))
    println("```\n</details>\n")
end
