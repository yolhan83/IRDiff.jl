# Native dense factorizations (`cholesky`, `lu`, `inv`, `logdet`, `qr \ range`), without ChainRules.
module FactorizationsDenseTests
include("helpers/solve.jl")

# `cholesky` of a dense real matrix: IRDiff's own rules in every mode, without ChainRules, and code without dynamic call
const NC = 3
spd(x) = (A = reshape(x, NC, NC); A * A' + NC * I)
const CHOLESKY = [
    "U" => x -> sum(cholesky(spd(x)).U), "L" => x -> sum(abs2, cholesky(spd(x)).L),
    "solve" => x -> sum(cholesky(spd(x)) \ collect(1.0:NC)), "solve range" => x -> sum(cholesky(spd(x)) \
                                                                                       (1:NC)),
    "logdet" => x -> logdet(cholesky(spd(x))), "det" => x -> det(cholesky(spd(x))),
    # LAPACK leaves the other triangle of `factors` as it was in the matrix
    "factors" => x -> sum(cholesky(spd(x)).factors), "NoPivot" => x -> sum(cholesky(
        spd(x), NoPivot()).U)]

@testset "Native dense factorizations: Cholesky" begin
    x = [0.9, -0.3, 0.4, 0.2, 1.1, -0.5, 0.6, 0.1, 0.8]
    own = AutoIRDiff(chainrules_fallback = false)
    @testset "$name" for (name, f) in CHOLESKY
        ref = Float64.(fd_gradient(f, big.(x)))
        for b in (R, own, F, AutoIRDiffForward(chunksize = 2))
            @test DI.gradient(f, b, x)≈ref rtol=1e-8
        end
        p = IRDiff.prepare_gradient(f, x)
        @test isempty(IRDiff.strict_report(p.plan.fwds_mc.oc))
        @test isempty(IRDiff.strict_report(p.plan.rev_mc.oc))
        # The second order of `sum(abs2, ::LowerTriangular)` goes through a rule of ChainRules that fails
        name == "L" && continue
        @test DI.hessian(f, FR, x)≈Float64.(fd_hessian(f, big.(x))) rtol=1e-6
    end
end

# The first two pivot swaps form a three-cycle. Applying p instead of invperm(p)
# in the pullback therefore changes the answer.
const LU_INPUT = [0.1 2.0 0.4; 0.2 0.3 3.0; 4.0 0.6 0.7]
@testset "Native dense factorizations: LU, inv, logdet" begin
    own = AutoIRDiff(chainrules_fallback = false)
    for (m, n) in ((3, 3), (3, 2), (2, 3))
        x = vec(LU_INPUT[1:m, 1:n])
        unpack = y -> reshape(y, m, n)
        cases = Pair{String,Function}[
            "packed" => A -> sum(abs2, lu(A).factors),
            "L" => A -> sum(lu(A).L),
            "U" => A -> sum(lu(A, RowMaximum()).U)]
        if m >= n
            push!(cases, "qr range" => A -> sum(qr(A) \ (1.0:3.0)))
        end
        if m == n
            append!(cases,
                [
                    "solve" => A -> sum(lu(A) \ (1:3)),
                    "inv" => A -> sum(abs2, inv(A)),
                    "logdet" => logdet])
        end
        @testset "$name $m x $n" for (name, loss) in cases
            f = loss ∘ unpack
            ref = Float64.(fd_gradient(f, big.(x)))
            for b in (R, own, F, AutoIRDiffForward(chunksize = 2))
                @test DI.gradient(f, b, x)≈ref rtol=1e-8
            end
            p = IRDiff.prepare_gradient(f, x)
            @test isempty(IRDiff.strict_report(p.plan.fwds_mc.oc))
            @test isempty(IRDiff.strict_report(p.plan.rev_mc.oc))
            @test DI.hessian(f, FR, x)≈Float64.(fd_hessian(f, big.(x))) rtol=1e-6
        end
    end
end
end # module
