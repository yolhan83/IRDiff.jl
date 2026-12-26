# Native spectral derivatives (`eigen`, `svd`, `opnorm`, `exp`, `sqrt`), in-place factorizations (`lu!`, `cholesky!`), and double transposes.
module FactorizationsSpectralTests
include("helpers/structured.jl")

# The shadow of `(A')'` is the one of `A`
@testset "Double transpose shadows" begin
    M2, W2 = [1.0 2.0 -1.0; 0.3 0.4 0.7], [1.0 2.0 3.0; 4.0 5.0 6.0]
    for f in (A -> sum(sin.((A')') .* W2), A -> sum(sin.(transpose(A')) .* W2),
        A -> sum(sin.((view(A, :, 1:2)')') .* W2[:, 1:2]),
        A -> sum(sin.((reshape(A, 3, 2)')') .* W2'),
        A -> (C = copy(A); D = (C')'; D[1, 2] = 3 * A[2, 1]; sum(sin.(C) .* W2)))
        g = DI.gradient(f, AutoIRDiffForward(), M2)
        @test DI.gradient(f, AutoIRDiff(), M2) ≈ g
        h = [(f(M2 .+ d) - f(M2 .- d)) / 2e-6
             for d in (1e-6 .* (LinearIndices(M2) .== i) for i in eachindex(M2))]
        @test vec(g)≈h rtol=1e-7
    end
end

# Spectral losses are invariant under sign changes of the singular/eigenvectors.
_symmetric(A) = Symmetric(A' * A)
_svd_loss(A) = (F = svd(A); sum(F.U .^ 4) + sum(F.Vt .^ 4) + sum(F.S))
_spectral_cases = [
    "eigen" => A -> (E = eigen(_symmetric(A));
    sum(E.vectors[:, 1] .^ 4) +
    sum(abs2, E.values)),
    "eigvals" => A -> sum(abs2, eigvals(_symmetric(A))),
    "eigvals range" => A -> sum(eigvals(_symmetric(A), 1:2)),
    "eigvals Hermitian subset" => A -> sum(log, eigvals(Hermitian(A' * A), 2:2)),
    "svd tall" => _svd_loss,
    "svd wide" => A -> _svd_loss(permutedims(A)),
    "svdvals" => A -> sum(svdvals(A)),
    "opnorm" => A -> opnorm(A),
    "exp" => A -> sum(exp(A[1:2, :] ./ 5)),
    "sqrt" => A -> sum(sqrt(_symmetric(A)))]

@testset "Factorizations: native spectral derivatives" begin
    for T in (Float32, Float64), scale in (0.01, 1, 25)
        B = T[0.1 0.3; -0.5 0.2] .* T(scale)
        @test IRDiff._static_matrix_exp(B) ≈ exp(B)
        fexp(A) = sum(exp(A))
        r = static_prep(prepare_gradient(fexp, B))
        y, g = value_and_gradient(r, fexp, B)
        @test y ≈ fexp(B)
        @test g ≈ IRDiff.gradient(fexp, B)
    end
    deficient = [1.0 0.0; 0.0 0.0; 0.0 0.0]
    for b in (AutoIRDiff(chainrules_fallback = false), AutoIRDiffForward(chunksize = 1),
        AutoIRDiffForward(chunksize = 2))
        @test DI.gradient(A -> opnorm(A), b, deficient) ≈ deficient
    end
    x = [3.5 0.2; 0.5 4.0; 0.7 0.1]
    own = AutoIRDiff(chainrules_fallback = false)
    @testset "$name" for (name, f) in _spectral_cases
        g = vec(fd_matrix(f, x, 1e-5))
        for b in (own, AutoIRDiffForward(chunksize = 1), AutoIRDiffForward(chunksize = 2))
            @test vec(DI.gradient(f, b, x))≈g rtol=1e-6
        end
        p = IRDiff.prepare_gradient(f, x)
        @test isempty(IRDiff.strict_report(p.plan.fwds_mc.oc))
        @test isempty(IRDiff.strict_report(p.plan.rev_mc.oc))
        H = fd_matrix(y -> vec(fd_matrix(f, y, 1e-4)), x, 1e-4)
        @test DI.hessian(f, DI.SecondOrder(AutoIRDiffForward(), AutoIRDiff()), x)≈H rtol=1e-5 atol=1e-6
    end
end

@testset "Factorizations: in-place lu!, cholesky!, pivoted cholesky, and sqrt" begin
    REV = AutoIRDiff(chainrules_warn = false, boxes_warn = false)
    FWD = AutoIRDiffForward(chainrules_warn = false, boxes_warn = false)
    X = [0.6, 1.5, 2.0, -0.7]
    w = [1.0, 2.0, 3.0, 4.0]
    W = reshape(collect(1.0:16), 4, 4)
    function finite_differences(f, x)
        return map(eachindex(x)) do i
            h = zero(x)
            h[i] = 1e-3
            (8 * (f(x + h) - f(x - h)) - (f(x + 2h) - f(x - 2h))) / 12e-3
        end
    end
    function check(f, x = X)
        y, g = f(copy(x)), finite_differences(f, x)
        return all((REV, FWD)) do b
            z = copy(x)
            v, d = DI.value_and_gradient(f, b, z)
            isapprox(v, y; rtol = 1e-13) && isapprox(d, g; rtol = 1e-6, atol = 1e-7) &&
                z == x
        end
    end
    function check_hessian(f, x = X)
        H = map(eachindex(x)) do i
            h = 1e-5 .* (eachindex(x) .== i)
            (DI.gradient(f, FWD, x + h) - DI.gradient(f, FWD, x - h)) / 2e-5
        end
        return all((REV, FWD)) do b
            isapprox(DI.hessian(f, DI.SecondOrder(FWD, b), x), reduce(hcat, H); rtol = 1e-5)
        end
    end
    dense(x) = x * x' .+ [4.0 1 0 0; 0 5 1 0; 1 0 6 1; 0 0 1 7]
    positive(x) = x * x' + 3I
    solved(x) = (A = dense(x); b = x .^ 2; F = lu!(A); ldiv!(F, b); sum(w .* b))
    pivoted(x) = cholesky(positive(x), RowMaximum())
    for f in (solved, x -> sum(w .* (lu!(dense(x)) \ x)), x -> det(lu!(dense(x))),
        x -> (A = dense(x); lu!(A); sum(W .* A)),
        x -> sum(w .* (cholesky!(positive(x)) \ x)),
        x -> sum(W .* cholesky!(positive(x)).U), x -> logdet(cholesky!(positive(x))),
        x -> (A = positive(x);
        F = cholesky!(Symmetric(A, :L));
        sum(W .* F.L) + A[2, 1] + A[1, 2]),
        x -> sum(w .* (pivoted(x) \ x)), x -> sum(W .* (pivoted(x) \ (x * x'))),
        x -> sum(abs2, pivoted(x).U * w), x -> logdet(pivoted(x)),
        x -> sum(W .* sqrt(dense(x))), x -> sum(W .* sqrt(positive(x))),
        # A complex square root
        x -> sum(abs2, sqrt(dense(x) - 9I)))
        @test check(f)
    end
    for f in (solved, x -> sum(w .* (cholesky!(positive(x)) \ x)),
        x -> sum(w .* (pivoted(x) \ x)), x -> sum(W .* sqrt(dense(x))))
        @test check_hessian(f)
    end
    @test_throws SingularException DI.gradient(x -> det(lu!(x * x')), REV, [1.0, 0.0])
end
end # module
