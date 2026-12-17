# `A \ b` for dense matrices: square, tall (least squares) and wide (solution of least norm)
module SolveTests

using IRDiff, LinearAlgebra, Random, Test
import DifferentiationInterface as DI

const F, R = AutoIRDiffForward(), AutoIRDiff()
const FR, RF = DI.SecondOrder(F, R), DI.SecondOrder(R, F)

# Reference: the normal equations in `BigFloat`, with finite differences
function exact(A, b)
    m, n = size(A)
    return m == n ? lu(A) \ b : m > n ? (A'A) \ (A'b) : A' * ((A * A') \ b)
end
unit(x, i, h) = (e = zero(x); e[i] = h; e)
function fd_gradient(f, x)
    h = big"1e-25"
    return [(f(x + unit(x, i, h)) - f(x - unit(x, i, h))) / 2h for i in eachindex(x)]
end
function fd_hessian(f, x)
    h = big"1e-18"
    e(i) = unit(x, i, h)
    return [(f(x + e(i) + e(j)) - f(x + e(i) - e(j)) - f(x - e(i) + e(j)) +
             f(x - e(i) - e(j))) / 4h^2 for i in eachindex(x), j in eachindex(x)]
end

struct Loss{S,U,TA,TB}
    solve::S
    unpack::U
    A::TA
    b::TB
end
(l::Loss)(x) = (y = l.solve(l.unpack(x, l.A, l.b)...); sum(abs2, y) + sum(sin, y))
matrix(x, A, b) = (reshape(x, size(A)), b)
rhs(x, A, b) = (A, reshape(x, size(b)))
function both(x, A, b)
    n = length(A)
    return (reshape(x[1:n], size(A)), reshape(x[(n + 1):end], size(b)))
end
start(::typeof(matrix), A, b) = vec(copy(A))
start(::typeof(rhs), A, b) = vec(copy(b))
start(::typeof(both), A, b) = [vec(A); vec(b)]

solve(A, b) = A \ b
solve_adjoint(A, b) = permutedims(A)' \ b
solve_transpose(A, b) = transpose(permutedims(A)) \ b
solve_view(A, b) = view(A, :, :) \ view(b, axes(b)...)
function solve_overwritten(A, b)
    C, c = copy(A), copy(b)
    y = C \ c
    C .= 0
    c .= 0
    z = copy(y)
    y .= 0
    return z
end

function example(T, m, n, columns)
    rng = Xoshiro(10m + n)
    b = randn(rng, m, max(columns, 1))
    return T.(randn(rng, m, n) + 3 * Matrix(I, m, n)), T.(columns == 0 ? vec(b) : b)
end

const SIZES = ((3, 3), (5, 5), (4, 2), (2, 4), (1, 1))

# All the combinations for a vector, and the main ones for a matrix
const COMBINATIONS = [(T, s, unpack, columns, m, n)
                      for (T, solves) in (
    Float64 => (solve, solve_adjoint, solve_transpose,
        solve_view, solve_overwritten),
    Float32 => (solve,), BigFloat => (solve,))
                      for s in solves, unpack in (matrix, rhs, both), columns in (0, 2),
                      (m, n) in SIZES if columns == 0 || s === solve && m != 5]

@testset "Solve" begin
    @testset "$T, $m x $n, $columns columns, $unpack, $s" for (T, s, unpack, columns, m, n) in COMBINATIONS
        A, b = example(T, m, n, columns)
        x = start(unpack, A, b)
        f = Loss(s, unpack, A, b)
        ref = Loss(exact, unpack, big.(A), big.(b))
        g = fd_gradient(ref, big.(x))
        rtol = T === Float32 ? 1e-3 : 1e-9
        @test DI.gradient(f, R, x)≈g rtol=rtol
        @test DI.gradient(f, F, x)≈g rtol=rtol
        (T === Float64 && columns == 0 && length(x) <= 12 &&
         s in (solve, solve_overwritten)) || continue
        H = fd_hessian(ref, big.(x))
        for backend in (FR, RF, F)
            @test DI.hessian(f, backend, x)≈H rtol=1e-8
        end
    end
end

const A3, b3 = example(Float64, 3, 3, 0)
@testset "Solve, other cases" begin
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

@testset "Cholesky" begin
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
@testset "Native dense factorizations" begin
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
