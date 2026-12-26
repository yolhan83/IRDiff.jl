# Container matrix: dicts, refs, boxes, tuples, and control-flow containers (first order).
module ContainersDictsRefsTests
include("helpers/containers.jl")

@testset "Containers: dicts, refs, boxes, tuples, and control flow" begin
    run_container_subset(DICT_REF_KEYS)
end
end # module
