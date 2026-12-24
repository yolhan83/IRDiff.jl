# The rules for OhMyThreads (`ext/IRDiffOhMyThreadsExt.jl`): `tmapreduce`, `tmap`, `tmap!`, `tforeach`, and those that call them. The reference
# is ForwardDiff, whose dual numbers go through OhMyThreads itself.

module OhMyThreadsTests
using IRDiff, LinearAlgebra, Test
import DifferentiationInterface as DI
import ForwardDiff
using StaticArrays: SVector
using OhMyThreads: OhMyThreads, tmap, tmap!, tmapreduce, treduce, treducemap, tcollect,
                   tforeach,
                   index_chunks, chunks, @tasks, WithTaskIndex, SerialScheduler,
                   StaticScheduler,
                   GreedyScheduler, RoundRobin, TeamScheduler

const FWD = AutoIRDiffForward(chainrules_warn = false, boxes_warn = false)
const REV = AutoIRDiff(chainrules_warn = false, boxes_warn = false)
const X = [0.3 + 0.1i + 0.01i^2 for i in 1:12]
const W = [1.0 + i / 7 for i in 1:12]

struct Model{T}
    scale::T
    weights::Vector{T}
    power::Int
end

function check(f; x = X, second = false)
    y, g = f(x), ForwardDiff.gradient(f, x)
    for backend in (FWD, REV)
        x0 = copy(x)
        v, d = DI.value_and_gradient(f, backend, x0)
        (v ≈ y && typeof(v) === typeof(y) && d ≈ g && x0 == x) || return false
    end
    second || return true
    return DI.hessian(f, DI.SecondOrder(FWD, REV), x) ≈ ForwardDiff.hessian(f, x)
end

@testset "Reductions" begin
    @test check(x -> tmapreduce(t -> sin(t) * t, +, x); second = true)
    @test check(x -> treduce(+, x)^2)
    @test check(x -> treducemap(+, t -> t^3, x))
    @test check(x -> tmapreduce((a, b, c) -> a * b + c, +, x, W, reverse(x)))
    # Any operation, with the tree of calls of OhMyThreads
    @test check(x -> tmapreduce(t -> 1 + t / 5, *, x); second = true)
    @test check(x -> tmapreduce(t -> t^2, max, x))
    @test check(x -> sum(abs2, tmapreduce(i -> [x[i], x[i]^2], vcat, 1:5)))
    # Arrays, and values that hold both numbers and arrays
    @test check(x -> sum(abs2, tmapreduce(i -> x .* x[i], +, 1:4)))
    @test check(x -> (r = tmapreduce(i -> (x[i], x[1:3] .* i),
        (a, b) -> (a[1] + b[1], a[2] .+ b[2]), 1:4);
    r[1] * sum(abs2, r[2])))
    # `init`
    @test check(x -> tmapreduce(abs2, +, x; init = 0.0))
    @test check(x -> tmapreduce(abs2, max, x; init = x[1] * 9))
    @test check(x -> tmapreduce(abs2, +, x[1:0]; init = x[2])^2)
end

@testset "Maps" begin
    @test check(x -> sum(tmap((a, b) -> a * b, x, reverse(x)) .* W))
    @test check(x -> sum(abs2, tmap(t -> t^2, eltype(x), x)))
    @test check(x -> sum(abs2, tcollect(t^2 for t in x)); second = true)
    @test check(x -> sum(tmap(t -> t^2, reshape(x, 3, 4)) .* reshape(W, 3, 4)))
    @test check(x -> sum(abs2, sum(tmap(i -> x .* i, 1:3))))
    @test check(x -> sum(t -> t[1] * sum(t[2]), tmap(i -> (x[i], x[1:i]), 1:4)))
    @test check(x -> (y = similar(x); tmap!(t -> t^3, y, x); sum(y .* W)); second = true)
    # The array written is the one that is read, or was used before
    @test check(x -> (y = copy(x); tmap!(t -> t^3, y, y); sum(y .* W)))
    @test check(x -> (y = x .^ 2; s = sum(abs2, y); tmap!(t -> t^3, y, x); s * sum(y)))
    @test tmap(sqrt, X) == DI.value_and_jacobian(x -> tmap(sqrt, x), REV, X)[1]
    @test DI.jacobian(x -> tmap(sqrt, x), REV, X) ≈ Diagonal(0.5 ./ sqrt.(X))
end

@testset "What the function captures" begin
    @test check(x -> tmapreduce(i -> x[i] * x[1] * W[i], +, 1:12); second = true)
    @test check(x -> (a = x[2]; tmapreduce(t -> a * t^2, +, x)))
    @test check(x -> (a = x[3]; sum(abs2, tmap(i -> a * x[i], 1:12))); second = true)
    @test check(x -> (m = Model(x[1], x[2:5], 3);
    tmapreduce(i -> m.scale * m.weights[i]^m.power, +, 1:4)))
    # A vector of vectors, read then written. Julia 1.14.0-rc1 crashed when the reverse pass put back undefined entries.
    @test check(x -> (v = [x[1:2], x[2:3]]; tmapreduce(i -> sum(abs2, v[i]), +, 1:2)))
    function with_buffers(x)
        buffers = [zeros(eltype(x), 4) for _ in 1:4]
        return tmapreduce(+, 1:4) do i
            b = buffers[i]
            b .= x[i] .* (1:4)
            sum(abs2, b)
        end
    end
    @test check(with_buffers)
    # The derivative goes on in the array that the function has written
    @test check(x -> (y = zeros(eltype(x), 12);
    tmap(i -> (y[i] = x[i]^2; x[i]), 1:12);
    sum(y .* W)))
    # An array that was used before the function writes in it
    @test check(x -> (y = x .^ 2;
    s = sum(abs2, y);
    tmap(i -> (y[i] = x[i]^3; 0.0), 1:12);
    s * sum(y)))
    # One buffer per task
    function with_task_index(x)
        buffers = [zeros(eltype(x), 4) for _ in 1:4]
        f = WithTaskIndex((task, i) -> (b = buffers[task]; b .= x[i] .* (1:4); sum(abs2, b)))
        return tmapreduce(f, +, 1:12; ntasks = 4)
    end
    @test check(with_task_index)
end

@testset "Loops without result" begin
    # Without a keyword argument, then with one
    function squares(x)
        y = zeros(eltype(x), 12)
        tforeach(i -> (y[i] = x[i]^2 * x[1]), 1:12)
        return sum(y .* W)
    end
    @test check(squares; second = true)
    for scheduler in (:serial, :static, :greedy)
        @test check(x -> (y = zeros(eltype(x), 12);
        tforeach(i -> (y[i] = x[i]^2 * x[1]), 1:12; scheduler);
        sum(y .* W)))
    end
    # Several arrays, and elements that the function writes in
    @test check(x -> (y = zeros(eltype(x), 12);
    tforeach((i, t) -> (y[i] = t^3), 1:12, x);
    sum(y .*
        W)))
    @test check(x -> (Y = reshape(x, 3, 4) .^ 2;
        tforeach(c -> (c .*= x[1]), eachcol(Y));
        sum(vec(Y) .* W)); second = true)
    @test check(x -> (y = x .^ 2;
    tforeach(v -> (v .*= x[1]), chunks(y; n = 3));
    sum(y .*
        W)))
    @test check(x -> (y = zeros(eltype(x), 12);
    tforeach(I -> foreach(i -> y[i] = x[i]^2, I), index_chunks(x; n = 3));
    sum(y .* W)))
    # Values used before the loop replaces them, and a loop over nothing
    @test check(x -> (y = x .^ 2;
    s = sum(abs2, y);
    tforeach(i -> (y[i] = x[i]^3), 1:12);
    s *
    sum(y)))
    @test check(x -> (y = x .^ 2; tforeach(i -> (y[i] = 0), 1:0); sum(y)))
    function buffer_per_task(x)
        buffers = [zeros(eltype(x), 2) for _ in 1:4]
        y = zeros(eltype(x), 12)
        f = WithTaskIndex((task, i) -> (b = buffers[task];
        b .= x[i] .* (1:2);
        y[i] = b[1] *
               b[2]))
        tforeach(f, 1:12; ntasks = 4)
        return sum(y .* W)
    end
    @test check(buffer_per_task)
    function macro_loop(x)
        y = zeros(eltype(x), 12)
        @tasks for i in 1:12
            @set ntasks = 3
            y[i] = x[i]^2 * x[1]
        end
        return sum(y .* W)
    end
    @test check(macro_loop)
end

# Two chunks that add to the same derivative at the same time would lose a part of it. The arrays are long enough for this to
# happen at almost every run.
@testset "Memory used by several chunks" begin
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

@testset "After the call" begin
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

@testset "Schedulers and chunks" begin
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

@testset "The program runs once, as it is" begin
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
end
