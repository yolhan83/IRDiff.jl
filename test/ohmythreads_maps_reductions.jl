# OhMyThreads reductions and maps (`tmapreduce`, `treduce`, `tmap`, `tmap!`, `tcollect`).
module OhMyThreadsMapsReductionsTests
include("helpers/ohmythreads.jl")

@testset "OhMyThreads: reductions" begin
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

@testset "OhMyThreads: maps" begin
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
end # module
