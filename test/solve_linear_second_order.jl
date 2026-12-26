# Second-order `A \ b` Hessians (F/R, R/F, F/F) for dense matrices.
module SolveLinearSecondOrderTests
include("helpers/solve.jl")

@testset "Linear solve: second order" begin
    @testset "$T, $m x $n, $unpack, $s" for (T, s, unpack, columns, m, n) in COMBINATIONS
        (T === Float64 && columns == 0 && s in (solve, solve_overwritten)) || continue
        A, b = example(T, m, n, columns)
        x = start(unpack, A, b)
        length(x) <= 12 || continue
        f = Loss(s, unpack, A, b)
        ref = Loss(exact, unpack, big.(A), big.(b))
        H = fd_hessian(ref, big.(x))
        for backend in (FR, RF, F)
            @test DI.hessian(f, backend, x)≈H rtol=1e-8
        end
    end
end
end # module
