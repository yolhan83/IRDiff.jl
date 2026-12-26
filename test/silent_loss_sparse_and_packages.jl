# Package arrays with state, static/GPU stores, sorting, random numbers, and sparse matrices.
module SilentLossSparsePackagesTests
include("helpers/silent.jl")

@testset "Arrays of packages and a function with a state" begin
    x = [0.4, 0.9, 1.3]
    # No dual number for `BigFloat`: the function has a plan of its own, here with a single active argument
    for backend in (REV, FWD)
        @test DI.gradient(x -> Float64(sum(sin.(big.(x)))), backend, x) ≈ cos.(x)
        @test check(x -> sum(sin.(Diagonal(big.(x)))), backend, x)
    end
    counted(x) = (n = MyRef(0); v -> (n.val += 1; n.val * v))
    @testset "$name" for (name, array) in (
        "sparse" => x -> sparse([1, 2, 3], [2, 1, 3], x),
        "Tridiagonal" => x -> Tridiagonal(x[1:2], x, x[2:3]),
        "Bidiagonal" => x -> Bidiagonal(x, x[1:2], :U), "MVector" => MVector{3},
        "SizedVector" => SizedVector{3}, "SVector" => SVector{3})
        in_place(x) = (y = zeros(size(array(x))); y .= counted(x).(array(x)); sum(abs2, y))
        for g in (x -> sum(abs2, counted(x).(array(x))), in_place), backend in (REV, FWD)
            @test check(g, backend, x)
        end
        for backend in (REV, FWD)
            y, dx = DI.value_and_gradient(
                x -> sum((v -> v * rand()).(array(x))), backend, x)
            @test y ≈ dx' * x
        end
    end
    @testset "adjoint" for wrap in (adjoint, transpose),
        array in (SVector{3}, sparse, identity),
        backend in (REV, FWD)

        @test check(x -> sum(abs2, counted(x).(wrap(array(x)))), backend, x)
        @test check(x -> sum(array(x) .* wrap(array(x))), backend, x)
    end
    @testset "GPU" for f in (x -> sum((v -> v * rand()).(x)), x -> sum(v -> v * rand(), x),
        x -> mapreduce(v -> v * rand(), +, x),
        x -> (y = similar(x); y .= (v -> v * rand()).(x); sum(y)))
        y, dx = DI.value_and_gradient(f, REV, JLArray(x))
        @test y ≈ Array(dx)' * x
        # Linear: the derivative along `x` is the value. A forward gradient would draw other numbers for each entry.
        y, dy = DI.value_and_pushforward(f, FWD, JLArray(x), (JLArray(x),))
        @test y ≈ only(dy)
    end
end

# The shadow of the destination is made with it, and an immutable array has none
@testset "Stores of static arrays, and new arrays of a GPU" begin
    @testset "static" for f in (
        x -> (y = zeros(3); y .= SVector{3}(x); sum(abs2, y)),
        x -> (y = ones(3); y .+= 2 .* SVector{3}(x); sum(abs2, y)),
        x -> (y = zeros(3, 2); y .= SVector{3}(x); sum(abs2, y)))
        @test check(f, REV)
        @test check(f, FWD)
    end
    @testset "GPU" for new in (similar, zero, x -> similar(x, 3), x -> typeof(x)(undef, 3)),
        backend in (REV, FWD)

        f(x) = (y = new(x); y .= 2 .* x; sum(abs2, y))
        @test Array(DI.gradient(f, backend, JLArray(X))) ≈ 8 .* X
    end
end

@testset "Sort" begin
    x = [-1.5 + 0.37 * mod(7i, 20) for i in 1:20]
    c = 1.0:20.0
    for f in (x -> dot(sort(x), c), x -> dot(sort(x; rev = true), c),
            x -> dot(sort(x; by = abs), c), x -> (y = copy(x); sort!(y); dot(y, c)),
            x -> (y = copy(x); sort!(view(y, 3:18)); dot(y, c)),
            x -> partialsort(x, 3), x -> (y = copy(x); dot(partialsort!(y, 3:6), 1:4)),
            x -> dot(sort(reshape(vcat(x, 2x), 20, 2); dims = 1), [c c])),
        b in (REV, FWD)

        @test check(f, b, x)
    end
end

@testset "Random numbers" begin
    x = [0.6, 1.5, 2.0]
    function sde(fill_random!, x)
        rng, dw, u = Xoshiro(1), zeros(3), copy(x)
        for _ in 1:3
            fill_random!(rng, dw)
            u .= 0.9 .* u .+ 0.3 .* u .* dw
        end
        return sum(abs2, u)
    end
    # The buffer has held differentiated numbers
    function reused(fill_random!, x)
        t = x .^ 2
        s = sum(t)
        fill_random!(Xoshiro(1), t)
        return s + dot(t, x)
    end
    for fill_random! in (randn!, rand!, randexp!), b in (REV, FWD)
        @test check(x -> sde(fill_random!, x), b, x)
        @test check(x -> reused(fill_random!, x), b, x)
    end
    f(x) = dot(x, randn(Xoshiro(3), 3))
    for b in (REV, FWD)
        y, g = DI.value_and_gradient(f, b, x)
        @test y == f(x) && g ≈ randn(Xoshiro(3), 3)
        @test check(x -> sum(x[1] .* rand(Xoshiro(1), 20)), b, x)
    end
    @test check(
        x -> sde(randn!, x), AutoIRDiff(checkpointing = Revolve(2)), x)
end

@testset "Sparse matrices made of active values" begin
    x = [0.6, 1.5, 2.0, 0.7, -1.2, 0.4]
    A(x) = sparse([1, 2, 3, 1], [1, 2, 3, 3], x[1:4])
    S = sparse([1.0 0 2; 0 3 0; 4 0 5])
    for f in (x -> sum(abs2, A(x) * x[4:6]), x -> sum(abs2, A(x)' * x[4:6]),
            x -> sum(abs2, A(x) * A(x)'), x -> sum(abs2, (x[1] * S + x[2] * I) * x[4:6]),
            x -> sum(A(x)) * x[1], x -> sum(abs2, view(A(x), :, 1:2) * x[1:2]),
            x -> sum(abs2, UpperTriangular(A(x)) * x[4:6]),
            x -> sum(abs2, Symmetric(A(x)) * x[4:6]),
            x -> sum(abs2, M * sparsevec([1, 3], x[1:2])),
            x -> (B = A(x); B[1, 3] = x[5]^2; B[2, 2] *= x[1]; sum(abs2, B * x[4:6]))),
        b in (REV, FWD)

        @test check(f, b, x)
    end
end

# Writes that change which entries are stored
@testset "New entries of a sparse array" begin
    x = [0.6, 1.5, 2.0, 0.7, -1.2, 0.4]
    A(x) = sparse([1, 2, 3, 1], [1, 2, 3, 3], x[1:4])
    q(B, x) = sum(abs2, B * x[4:6])
    function assembled(x)
        B, s = spzeros(3, 3), 0.0
        for i in 1:3, j in 1:3
            abs(i - j) <= 1 && (B[i, j] += x[i] * x[j + 3])
            i == j && (s += q(B, x))
        end
        return s
    end
    function used_before(x)
        B = A(x)
        s = q(B, x)
        B[2, 1] = x[5]
        B[3, 1] = x[6]^2
        B[2, 1] *= x[1]
        return s * q(B, x)
    end
    function in_vector(x)
        u = sparsevec([1], x[1:1], 3)
        u[3] = x[2]
        u[2] = x[3]
        return sum(abs2, u) + dot(u, x[4:6])
    end
    function into_constant(x)
        B = sparse([1.0 0 0; 0 2 0; 0 0 3])
        B[1, 2] = x[1]
        return q(B, x)
    end
    into(write!) = x -> (B = A(x); write!(B, x); q(B, x))
    writes = ((B, x) -> B[:, 1] = x[4:6], (B, x) -> B[2, :] = x[4:6],
        (B, x) -> B[1:2, 1:2] = x[1:2] * x[3:4]', (B, x) -> B[1:2, 2] .= x[5],
        (B, x) -> B[:, 1] .= x[4:6] .^ 2, (B, x) -> B[:, 1] .+= x[4:6],
        (B, x) -> B .= B .* x[5] .+ sparse(x[1:3] * x[4:6]'),
        (B, x) -> view(B, :, 1)[2] = x[5], (B, x) -> B[2] = x[5],
        (B, x) -> B[:, 1] = sparsevec([2], x[5:5], 3), (B, x) -> B[2, 1] = 5.0,
        # Through a transpose or a view of one
        (B, x) -> B'[3, 2] = x[5]^2, (B, x) -> transpose(B)[3, 2] = x[5]^2,
        (B, x) -> B'[4] = x[5], (B, x) -> B'[:, 1] = x[4:6],
        (B, x) -> B'[1:2, 2:3] = x[1:2] * x[3:4]', (B, x) -> B' .= x[1:3] .* x[4:6]',
        (B, x) -> B' .= x[5], (B, x) -> view(B', :, 2)[3] = x[5]^2,
        (B, x) -> view(B', :, 2) .= x[4:6], (B, x) -> view(B, :, 2:3)'[2, 2] = x[5]^2,
        (B, x) -> view(B, :, 2)[1:2] = x[4:5])
    for f in (assembled, used_before, in_vector, into_constant, map(into, writes)...),
        b in (REV, FWD)

        @test check(f, b, x)
    end
    # Complex numbers and vectors
    f1 = x -> (B = spzeros(ComplexF64, 2, 2);
    B'[1, 2] = Complex(x[1], x[2]);
    abs2(sum(B .* [1 2im; 3im 4]) + x[3]))
    f2 = x -> (v = sparsevec([1], x[1:1], 3); v'[1, 3] = x[2]^2; sum(abs2, v) * x[3])
    @test all(check(f, b) for f in (f1, f2), b in (REV, FWD))
    @test_throws DimensionMismatch DI.gradient(into((B, x) -> B'[:, 1] = x[4:5]), REV, x)
    for f in (assembled, used_before)
        @test DI.hessian(f, DI.SecondOrder(FWD, REV), x) ≈
              DI.hessian(f, DI.SecondOrder(FWD, FWD), x)
    end
end

end # module
