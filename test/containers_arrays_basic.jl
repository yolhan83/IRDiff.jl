# Container matrix: vector construction, push/insert/append, slicing, and deepcopy (first order).
module ContainersArraysBasicTests
include("helpers/containers.jl")

@testset "Containers: arrays (construction, push, insert, deepcopy)" begin
    run_container_subset(ARRAY_BASIC_KEYS)
end
end # module
