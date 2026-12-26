# Container matrix: second-order F/R Hessians across representative container kinds.
module ContainersSecondOrderTests
include("helpers/containers.jl")

@testset "Containers: second order (F/R)" begin
    @testset "second order, $c of $e" for (c, f) in CONTAINERS, e in (:FI, :AI, :F)
        c in SOME || continue
        t = Val(e)
        g = x -> f(t, x)
        x = [0.7, 1.3]
        H = jacobian(FDM, y -> DI.gradient(g, F, y), x)[1]
        @test DI.hessian(g, FR, x)≈H rtol=1e-6
    end
end
end # module
