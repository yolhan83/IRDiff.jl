# Container matrix: vector mutations, views, broadcasts, sorting, filtering, and folds (first order).
module ContainersArraysOpsTests
include("helpers/containers.jl")

@testset "Containers: arrays (copyto, broadcast, filter, sort, fold)" begin
    run_container_subset(ARRAY_OPS_KEYS)
end
end # module
