# Instantiate both benchmark projects once, then use a fresh process for each import:
# julia --project=benchmark benchmark/invalidations/run.jl mooncake
# julia --project=benchmark benchmark/invalidations/run.jl enzyme
push!(LOAD_PATH, @__DIR__)
using SnoopCompileCore
using IRDiff

backend = only(ARGS)
if backend == "mooncake"
    events = @snoop_invalidations import Mooncake
elseif backend == "enzyme"
    events = @snoop_invalidations import Enzyme
else
    error("Expected mooncake or enzyme")
end

# Load the analysis packages outside the measured interval.
using SnoopCompile, AbstractTrees

function report(trees)
    affected = Base.IdSet{Core.MethodInstance}()
    visits = 0
    for tree in trees
        roots = Iterators.flatten((tree.backedges, last.(tree.mt_backedges)))
        for root in roots
            n = 0
            callers = Set{Symbol}()
            for node in PreOrderDFS(root)
                mi = node.mi
                mi isa Core.MethodInstance && mi.def isa Method &&
                    parentmodule(mi.def) === IRDiff || continue
                push!(affected, mi)
                n += 1
                if !isdefined(node, :parent) || !(node.parent.mi.def isa Method) ||
                   parentmodule(node.parent.mi.def) !== IRDiff
                    push!(callers, mi.def.name)
                end
            end
            n == 0 && continue
            visits += n
            println(n, " via ", tree.method, "\n  root ", root.mi,
                "\n  IRDiff callers ", join(sort!(collect(callers)), ", "))
        end
    end
    println("Julia $VERSION, $backend, IRDiff instances=", length(affected),
        ", occurrences in trees=", visits)
end

report(invalidation_trees(events))
