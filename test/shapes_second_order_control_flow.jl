# Program shapes in second order (part 1: calls, broadcasts, loops, views, push!).
module ShapesSecondOrderControlFlowTests
include("helpers/shapes.jl")

@testset "Program shapes: second order (calls, broadcasts, loops, views)" begin
    @testset "$name" for (name, f) in SHAPES[1:17]
        H = fd_hessian(f, big.(X), big"1e-15")
        @testset "$mode" for (mode, backend) in SECOND
            @test DI.hessian(f, backend, X)≈H rtol=1e-8
        end
    end
end
end # module
