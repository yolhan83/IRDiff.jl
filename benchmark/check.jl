# Independent checks for the hand-written references used by the benchmark runner.
using Test, LinearAlgebra
include("workloads.jl")
const W = Workloads
BLAS.set_num_threads(1)

@testset "Benchmark references" begin
    h = 1e-5
    for (name, f, g, sizes) in [W.LOSSES; W.THREADS]
        @testset "$name" begin
            n = first(sizes)
            x = W.input(n)
            @test all(isfinite, g(x))
            for i in 1:3
                v = W.direction(n, i)
                fd = (f(x .+ h .* v) - f(x .- h .* v)) / (2h)
                @test isapprox(dot(g(x), v), fd; rtol = 1e-6, atol = 1e-7)
            end
        end
    end
    for (f, jac) in ((W.softmax, W.softmax_jac), (W.diffusion, W.diffusion_jac))
        x, v = W.input(32), W.direction(32)
        @test jac(x) * v ≈ (f(x .+ h .* v) .- f(x .- h .* v)) ./ (2h)
    end
    for (name, f, vjp, sizes) in W.MAPS
        @testset "VJP of $name" begin
            x = W.input(first(sizes))
            y = f(x)
            for i in 1:3
                u, v = W.direction(length(x), i), W.direction(length(y), i + 3)
                fd = dot(v, f(x .+ h .* u) .- f(x .- h .* u)) / (2h)
                @test isapprox(dot(vjp(x, v), u), fd; rtol = 1e-6, atol = 1e-7)
            end
        end
    end
    for (f, g) in ((W.elementary, W.elementary_grad), (W.newton, W.newton_grad))
        @test g(1.5) ≈ (f(1.5 + h) - f(1.5 - h)) / (2h)
    end
end
