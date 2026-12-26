# OhMyThreads shared chunks, post-call mutations, schedulers, and primal-once contract.
module OhMyThreadsSchedulersTests
include("helpers/ohmythreads.jl")

# Two chunks that add to the same derivative at the same time would lose a part of it. The arrays are long enough for this to
# happen at almost every run.
@testset "OhMyThreads: memory shared across chunks" begin
    x = repeat(X, 200)
    n = length(x)
    grad(f) = DI.gradient(f, REV, x)
    ntasks = 8
    twice(x) = (z = 2x; tmapreduce(t -> sum(abs2, t), +, [z for _ in 1:32]; ntasks))
    @test grad(twice) ≈ 256x
    overlapping(x) = tmapreduce(
        t -> sum(abs2, t), +, [view(x, i:(i + n - 32)) for i in 1:32]; ntasks)
    @test grad(overlapping) ≈
          [2 * count(i -> i <= k <= i + n - 32, 1:32) * x[k] for k in 1:n]
    @test grad(x -> tmapreduce(*, +, x, view(x, n:-1:1); ntasks)) ≈ 2reverse(x)
    @test grad(x -> tmapreduce(abs2, +, view(x, repeat(1:4, 600)); ntasks))[1:5] ≈
          [1200x[1:4]; 0]
    # A chunk that reads what it has written, through what the function captures
    @test check(
        x -> (y = zeros(eltype(x), 12);
        tmap!(i -> i in (1, 7) ? x[i] : y[i - 1] * x[i], y, 1:12; ntasks = 2);
        sum(y));
        second = true)
    @test check(x -> (Y = reshape(x, 3, 4) .^ 2;
    tforeach((j, c) -> (c .*= 2; c .= c .* Y[1, j]), 1:4, eachcol(Y));
    sum(vec(Y) .* W)))
end

@testset "OhMyThreads: post-call writes and nesting" begin
    # The program writes in the arrays that the function has read, and in the result
    @test check(x -> (z = 2x;
    y = tmap(i -> z[i]^2 * z[1], 1:12);
    z .= 0;
    y[1] *= 3;
    sum(y .* W)))
    @test check(x -> (s = zero(eltype(x));
    for k in 1:3
        y = tmap(t -> t^k, x)
        s += sum(y .* W)
    end;
    s))
    # The macro calls the same functions
    function with_macro(x)
        @tasks for i in 1:12
            @set reducer = (+)
            x[i] * x[1]
        end
    end
    @test check(with_macro)
    # A call inside another one
    @test check(x -> tmapreduce(i -> tmapreduce(t -> t * x[i], +, x), +, 1:12))
end

@testset "OhMyThreads: schedulers and chunks" begin
    for scheduler in (SerialScheduler(), StaticScheduler(), GreedyScheduler(),
        GreedyScheduler(; chunking = true, nchunks = 4), TeamScheduler())
        @test check(x -> tmapreduce(abs2, +, x; scheduler))
    end
    @test check(x -> tmapreduce(sin, +, x; ntasks = 3))
    # Arrays passed by value, views, wrappers
    @test check(x -> (v = SVector{4}(x[1], x[2], x[3], x[4]); tmapreduce(abs2, +, v)))
    @test check(x -> (v = SVector{4}(x[1], x[2], x[3], x[4]); sum(abs2, tmap(sin, v))))
    @test check(x -> sum(abs2, tmap(sin, view(x, 2:7))))
    @test check(x -> tmapreduce(abs2, +, reshape(x, 3, 4)'))
    @test check(x -> tmapreduce(abs2, +, Diagonal(x[1:4])))
    @test check(x -> tmapreduce(abs2, +, Symmetric(reshape(x[1:9], 3, 3))))
    @test check(x -> tmapreduce(sin, +, x; chunksize = 5, split = RoundRobin()))
    # One task per element. Julia does not know the type of `tmap(f, x; scheduler = :static)`, which reverse mode needs: a
    # scheduler, or the type of the elements, gives it.
    @test check(x -> sum(
        abs2, tmap(sin, x; scheduler = StaticScheduler(; chunking = false))))
    @test check(x -> sum(abs2, tmap(sin, eltype(x), x; scheduler = :static)))
    @test check(x -> tmapreduce(I -> sum(abs2, view(x, I)), +, index_chunks(x; n = 3)))
    @test check(x -> sum(abs2, tmap(I -> sum(x[I]), index_chunks(x; n = 3))))
    @test check(x -> tmapreduce(v -> sum(abs2, v)^2, +, chunks(x; n = 3)))
    @test check(x -> (A = reshape(x, 3, 4); tmapreduce(prod, +, eachcol(A))))
    @test check(x -> (A = reshape(x, 3, 4);
    tmapreduce(I -> A[I]^2 * I[1], +, CartesianIndices(A))))
end

@testset "OhMyThreads: primal semantics and exceptions" begin
    for backend in (FWD, REV)
        calls = Threads.Atomic{Int}(0)
        DI.value_and_gradient(
            x -> tmapreduce(t -> (Threads.atomic_add!(calls, 1); t^2), +, x), backend, X;) ==
        (sum(abs2, X), 2X)
        # Forward mode runs it once for each group of directions
        @test backend === REV ? calls[] == 12 : calls[] % 12 == 0
        # The derivative is that of the numbers drawn when the value was computed
        v, d = DI.value_and_derivative(
            a -> tmapreduce(_ -> a * rand(), +, 1:100), backend, 2.0)
        @test v ≈ 2d
        # The exceptions are those of OhMyThreads
        @test_throws TaskFailedException DI.gradient(
            x -> tmapreduce(t -> t > 1 ? error("too large") : t, +, x; ntasks = 4), backend, X)
        @test_throws "Greedy scheduler" DI.gradient(
            x -> sum(tmap(sin, x; scheduler = GreedyScheduler())), backend, X)
        @test_throws "indices" DI.gradient(
            x -> sum(tmap(*, x, x[1:3]; ntasks = 2)), backend, X)
    end
    # These rules do not need those of other packages
    alone = AutoIRDiff(enzyme_rules = false, chainrules_fallback = false)
    @test DI.gradient(x -> tmapreduce(abs2, +, x), alone, X) ≈ 2X
end
end # module
