# `Dict` and `IdDict` of differentiated values, against finite differences.
module DictTests

using IRDiff, LinearAlgebra, Test
import DifferentiationInterface as DI
using DifferentiationInterface: SecondOrder

const R, F = AutoIRDiff(), AutoIRDiffForward()

struct Model
    params::Dict{Symbol,Float64}
    n::Int
end

const DICTS = [
    "read, write, get, haskey" => x -> begin
        d = Dict(:a => x[1], :b => x[2])
        haskey(d, :c) || (d[:c] = x[3] * d[:a])
        d[:a] = get(d, :b, 0.0) * get(() -> x[2]^2, d, :z)
        d[:a] += d[:c]
        d[:a] * d[:c]
    end,
    "tables rebuilt while filled" => x -> begin
        d = Dict{Int,Float64}()
        s = 0.0
        for k in 1:100
            d[7k] = x[1 + k % 3] * k
            s += d[7 * (1 + k ÷ 2)] * x[2]
        end
        s / 1e3 + sum(abs2, values(d)) / 1e5
    end,
    "delete!, pop!, get!, empty!" => x -> begin
        d = Dict(1 => x[1], 2 => x[2]^2, 3 => x[3])
        s = d[2] * pop!(d, 3)
        delete!(d, 2)
        d[2] = get!(d, 4, x[3] * x[1]) * pop!(d, 5, x[2])
        s += d[2] * d[1]
        empty!(d)
        d[1] = s
        d[1] * x[1]
    end,
    "merge, copy, iteration" => x -> begin
        d = merge(Dict(:a => x[1], :b => x[2]), Dict(:b => x[3]^2))
        e = copy(d)
        merge!(e, Dict(:c => x[1]))
        s = 0.0
        for (k, v) in e
            s += k === :b ? v^2 : v
        end
        s * d[:a]
    end,
    "constructors, struct" => x -> begin
        m = Model(Dict(zip((:a, :b, :c), x)), 2)
        d = Dict(i => x[i]^2 for i in 1:3)
        m.params[:d] = d[1] * d[3]
        sum(v^m.n for v in values(m.params))
    end,
    "arrays" => x -> begin
        d = Dict(1 => x .* 2, 2 => zeros(3))
        d[2][1] = x[2]^2
        d[1][3] *= x[1]
        s = sum(d[1])
        d[1] = x .^ 2
        delete!(d, 3)
        s * d[2][1] + sum(abs2, d[1])
    end,
    "tuples, nested" => x -> begin
        d = Dict(:p => Dict(:a => (x[1], x[2])))
        d[:p][:b] = (x[3], x[1]^2)
        d[:p][:a][2] * d[:p][:b][2] * d[:p][:b][1]
    end,
    "IdDict: read, write, get, pop!, empty!" => x -> begin
        d = IdDict(:a => x[1], :b => x[2]^2)
        haskey(d, :c) || (d[:c] = x[3] * d[:a])
        d[:a] = get(d, :b, 0.0) * get(() -> x[2]^2, d, :z) + d[:c]
        d[:e] = get!(d, :f, x[3] * x[1]) * pop!(d, :g, x[2])
        s = d[:e] * pop!(d, :a)
        delete!(d, :b)
        empty!(d)
        d[:a] = s
        d[:a] * x[1]
    end,
    "IdDict: filled, iteration, merge" => x -> begin
        d = IdDict{Int,Float64}()
        s = 0.0
        for k in 1:40
            d[7k] = x[1 + k % 3] * k
            s += d[7 * (1 + k ÷ 2)] * x[2]
        end
        e = mergewith!(*, merge!(copy(d), IdDict(7 => x[1])), IdDict(14 => x[3]^2))
        for (k, v) in e
            s += k == 7 ? v^2 : v
        end
        s / 1e3 + sum(abs2, values(d)) / 1e5
    end,
    "IdDict: arrays as keys and values" => x -> begin
        d = IdDict{Any,Vector{Float64}}()
        d[x] = x .^ 2
        d[:a] = x .* 2
        d[:a][1] *= x[3]
        sum(d[x] .* d[:a]) + sum(deepcopy(IdDict(:a => x .^ 3))[:a])
    end,
    "assigned in one branch only" => x -> begin
        local d
        b = x[1] > 0
        b && (d = Dict(1 => x[2]))
        y = x[1]^2
        b ? y + d[1]^2 : y
    end
]

function fd_gradient(f, x, h)
    [(f(x + h * e) - f(x - h * e)) / 2h for e in eachcol(Matrix(I, 3, 3))]
end
function fd_hessian(f, x, h)
    stack(
        (fd_gradient(f, x + h * e, h) - fd_gradient(f, x - h * e, h)) / 2h
    for e in eachcol(Matrix(I, 3, 3)))
end

@testset "Dict and IdDict" begin
    x = [0.3, 1.2, 0.7]
    @testset "$name" for (name, f) in DICTS
        g = fd_gradient(f, x, 1e-6)
        @test DI.gradient(f, F, x)≈g rtol=1e-6
        # The same buffers are used twice
        p = DI.prepare_gradient(f, R, x)
        @test DI.gradient(f, p, R, x)≈g rtol=1e-6
        @test DI.gradient(f, p, R, x .+ 0.1)≈fd_gradient(f, x .+ 0.1, 1e-6) rtol=1e-6
        @test DI.hessian(f, SecondOrder(F, R), x)≈fd_hessian(f, x, 1e-4) rtol=1e-4
    end
end

end # module
