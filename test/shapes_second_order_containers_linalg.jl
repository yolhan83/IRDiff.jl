# Program shapes in second order (part 2: dicts, structs, deepcopy, factorizations, undefined/loop ordering).
module ShapesSecondOrderContainersLinalgTests
include("helpers/shapes.jl")

@testset "Program shapes: second order (dicts, structs, deepcopy, linalg)" begin
    @testset "$name" for (name, f) in SHAPES[18:end]
        H = fd_hessian(f, big.(X), big"1e-15")
        @testset "$mode" for (mode, backend) in SECOND
            @test DI.hessian(f, backend, X)≈H rtol=1e-8
        end
    end
end

# The type of `w` is only known by a union: its static parameters are computed when the program runs
function undefined_union(x)
    local w
    for i in 1:3
        if i == 2
            w = x[1] > 0 ? [x[2]] : [1]
        elseif i == 3
            w = vcat(w, x[1])
        end
    end
    return sum(w) * x[1]
end
function undefined_array(x)
    local w
    for i in 1:3
        i == 1 && (w = x .* 2)
        i > 1 && (w = w .* x[i])
    end
    return sum(w)
end
function undefined_nested(x)
    vs = Vector{Vector{eltype(x)}}(undef, 2)
    for i in 1:2
        vs[i] = x .* i
    end
    push!(vs, vs[1] .* x[2])
    return sum(sum, vs)
end

@testset "Values initially undefined in loops" begin
    @testset "$f" for f in (undefined_union, undefined_array, undefined_nested)
        for (_, backend) in FIRST
            @test check_gradient(f, backend, X, 1e-9)
        end
        for (_, backend) in SECOND
            @test DI.hessian(f, backend, X)≈fd_hessian(f, big.(X), big"1e-15") rtol=1e-8
        end
    end
end

# The variables of these loops get a derivative one after the other, in any order
@testset "Loop variable dependency ordering" begin
    loops = (
        x -> (d = x[1];
        c = b = a = 0.0;
        while abs(a) < 5
            a += b
            b += c * x[2]
            c += d
        end;
        a + 10b + 100c + 1000d),
        x -> (a = b = c = 0.0;
        d = x[1];
        while abs(a) < 5
            a += b
            b += c * x[2]
            c += d
        end;
        a + 10b + 100c + 1000d),
        x -> (a = b = c = 0.0;
        d = x[1];
        for _ in 1:9
            a += b
            b += c * x[2]
            c += d
            c > 3 && break
        end;
        a + 10b + 100c + 1000d))
    x = [0.7, 1.3]
    for f in loops
        g = fd_gradient(f, x, 1e-6)
        H = reduce(hcat,
            [(DI.gradient(f, R, x + h) - DI.gradient(f, R, x - h)) / 2e-6
             for h in ([1e-6, 0], [0, 1e-6])])
        for (_, b) in FIRST
            @test DI.gradient(f, b, x)≈g rtol=1e-6
        end
        for (_, b) in SECOND
            @test DI.hessian(f, b, x)≈H rtol=1e-5
        end
    end
end
end # module
