# First-order `A \ b` and `B / A` for dense matrices (square, tall, wide), plus errors and integer inputs.
module SolveLinearFirstOrderTests
include("helpers/solve.jl")

@testset "Linear solve: first order" begin
    @testset "$T, $m x $n, $columns columns, $unpack, $s" for (T, s, unpack, columns, m, n) in COMBINATIONS
        A, b = example(T, m, n, columns)
        x = start(unpack, A, b)
        f = Loss(s, unpack, A, b)
        ref = Loss(exact, unpack, big.(A), big.(b))
        g = fd_gradient(ref, big.(x))
        rtol = T === Float32 ? 1e-3 : 1e-9
        @test DI.gradient(f, R, x)≈g rtol=rtol
        @test DI.gradient(f, F, x)≈g rtol=rtol
    end
end

const A3, b3 = example(Float64, 3, 3, 0)
@testset "Linear solve: integers, right division, errors, no ChainRules" begin
    @testset "Integers" begin
        N = [4 1 0; 1 3 1; 0 1 5]
        @test DI.gradient(b -> sum(abs2, N \ b), R, b3) ≈
              DI.gradient(b -> sum(abs2, Float64.(N) \ b), F, b3)
        @test DI.gradient(A -> sum(abs2, A \ [1, 2, 3]), R, A3) ≈
              DI.gradient(A -> sum(abs2, A \ [1.0, 2, 3]), F, A3)
    end
    @testset "Division, $m x $n" for (m, n) in ((3, 3), (4, 2), (2, 4))
        A, B = example(Float64, m, n, 0)[1], randn(Xoshiro(1), 2, n)
        for (f, x) in ((A -> sum(sin, B / A), A), (B -> sum(sin, B / A), B),
            (A -> sum(sin, B / permutedims(A)'), A), (
                B -> sum(sin, permutedims(B)' / A), B))
            g = [(f(x + unit(x, i, 1e-5)) - f(x - unit(x, i, 1e-5))) / 2e-5
                 for i in eachindex(x)]
            @test vec(DI.gradient(f, R, x))≈g rtol=1e-7
        end
    end
    @testset "Errors" begin
        singular = [1.0 2; 2 4]
        deficient = [1.0 2; 2 4; 3 6]
        for backend in (R, F)
            @test_throws SingularException DI.gradient(
                A -> sum(A \ [1.0, 2]), backend, singular)
            @test_throws "full rank" DI.gradient(
                A -> sum(A \ [1.0, 2, 3]), backend, deficient)
            @test_throws DimensionMismatch DI.gradient(A -> sum(A \ [1.0, 2]), backend, A3)
        end
    end
    @testset "No ChainRules" begin
        # Its thunks have fields of type `Any`, which `juliac --trim` refuses
        own = AutoIRDiff(chainrules_fallback = false)
        @test DI.gradient(A -> sum(abs2, A \ b3), own, A3) ≈
              DI.gradient(A -> sum(abs2, A \ b3), F, A3)
    end
end
end # module
