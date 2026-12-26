# Loop bounds, array-entry loops, constant-divisor loops, and complex-number derivatives.
module LoopsAndComplexTests
using Test
using IRDiff
using LinearAlgebra
using JLArrays
using FiniteDifferences
using ForwardDiff
using ChainRulesCore
using EnzymeCore
import DifferentiationInterface as DI

const _AUDIT_FDM = central_fdm(5, 1)
# These tests check rules of ChainRules on purpose: no warning for them
const _AUDIT_R = AutoIRDiff(chainrules_warn = false)
const _AUDIT_F = AutoIRDiffForward(chainrules_warn = false)

# The numerator of a division by a constant is not recorded on the tape: the rule must not read it
@testset "Division by a constant in a loop" begin
    over(x, c) = (s = zero(eltype(x));
    for i in 2:length(x)
        s += (x[i - 1] + 2 * x[i]) / c
    end;
    s)
    under(x, c) = (s = zero(eltype(x));
    for i in 2:length(x)
        s += c \ (x[i - 1] + 2 * x[i])
    end;
    s)
    x = [0.3, 0.7, -0.2]
    for f in (over, under)
        @test DI.gradient(x -> f(x, 4), AutoIRDiff(), x) ≈ [0.25, 0.75, 0.5]
        z = complex.(x, 1.0)
        @test DI.gradient(z -> real(f(z, 4.0 + 0im)), AutoIRDiff(), z) ≈ [0.25, 0.75, 0.5]
        # ForwardDiff over the reverse mode of IRDiff
        H = DI.hessian(
            x -> f(x, 4)^2, DI.SecondOrder(DI.AutoForwardDiff(), AutoIRDiff()), x)
        g = [0.25, 0.75, 0.5]
        @test H ≈ 2 .* g .* g'
    end
end

# A literal first index or step is not recorded on the tape, and the reverse pass reads `x` again without checking the
# bounds that the forward pass has checked
@testset "Loops with literal and variable bounds" begin
    term(x, i, j) = 3 * (x[i] - x[j]^2)^2 + x[j]
    function up(x, lo, st)
        s = zero(eltype(x))
        for i in lo:st:(length(x) - 1)
            s += term(x, i + 1, i)
        end
        return s
    end
    function down(x)
        s = zero(eltype(x))
        for i in (length(x) - 1):-1:1
            s += term(x, i + 1, i)
        end
        return s
    end
    function nested(x)
        s = zero(eltype(x))
        for j in 1:2:(length(x) - 1), i in 2:j
            s += term(x, i, j) * sin(s)
        end
        return s
    end
    function carried(x)
        s = one(eltype(x))
        for i in 2:3:length(x)
            s = sin(s) * x[i] + x[i - 1]
        end
        return s
    end
    x = [0.3, -0.7, 0.2, 0.9, -0.4, 0.6, 0.1]
    fs = (x -> up(x, 1, 1), x -> up(x, 2, 2), x -> up(x, 9, 1),
        x -> up(x, length(x) - 5, length(x) - 4),
        down, nested, carried)
    for f in fs
        g = ForwardDiff.gradient(f, x)
        @test DI.gradient(f, AutoIRDiff(), x) ≈ g
        @test DI.gradient(f, AutoIRDiff(checkpointing = Revolve(2)), x) ≈ g
        @test DI.hessian(f, AutoIRDiff(), x) ≈ ForwardDiff.hessian(f, x)
        @test DI.gradient(f, AutoIRDiff(), view([x; x], 1:7)) ≈ g
    end
    # The vector loses entries after the loop
    for shrink! in (x -> resize!(x, 1), empty!, pop!, popfirst!)
        @test DI.gradient(x -> (s = down(x); shrink!(x); s), AutoIRDiff(), copy(x)) ≈
              ForwardDiff.gradient(down, x)
    end
    @test_throws BoundsError DI.gradient(x -> up(x, 0, 1), AutoIRDiff(), x)
end

# `for v in x` over an array becomes a loop on the indices (`src/compiler/array_loops.jl`), unless the body may change the size
@testset "Loops over the entries of an array" begin
    simple(x) = (s = zero(eltype(x));
    for v in x
        s += v^3
    end;
    s)
    branch(x) = (s = zero(eltype(x));
    for v in x
        s += abs(v) < 0.5 ? v^2 : 3 * v
    end;
    s)
    stop(x) = (s = zero(eltype(x));
    for v in x
        v > 0.8 && break
        s += v^2
    end;
    s)
    skip(x) = (s = zero(eltype(x));
    for v in x
        v < 0 && continue
        s += v^2
    end;
    s)
    early(x) = (s = zero(eltype(x));
    for v in x
        v > 0.8 && return 2 * s
        s += v^2
    end;
    s)
    kept(x) = (l = x[1];
    s = zero(eltype(x));
    for v in x
        s += l * v
        l = v
    end;
    s * l)
    squares(x) = (s = zero(eltype(x));
    for v in x
        for w in x
            s += sin(v * w)
        end
        s *= v
    end;
    s)
    again(x) = (s = zero(eltype(x));
    for k in 1:3
        for v in x
            s = sin(s) + k * v
        end
    end;
    s)
    two(x) = (s = simple(x);
    for v in x
        s *= cos(v)
    end;
    s)
    ahead(x) = (y = copy(x);
    i = 1;
    s = zero(eltype(x));
    for v in y
        i < length(y) && (y[i + 1] *= v)
        i += 1
        s += v^2
    end;
    s)
    first_written(x) = (y = copy(x);
    s = zero(eltype(x));
    for v in y
        y[1] = v * s
        s += v^2
    end;
    s + y[1])
    grows(x) = (y = copy(x);
    s = zero(eltype(x));
    for v in y
        length(y) < 10 && push!(y, 2 * v)
        s += v^2
    end;
    s)
    shrinks(x) = (y = copy(x);
    s = zero(eltype(x));
    for v in y
        length(y) > 4 && pop!(y)
        s += v^2
    end;
    s)
    shrinks_in_call(x) = (y = copy(x);
    h = @noinline (y, n) -> (length(y) > n && pop!(y); nothing);
    s = zero(eltype(x));
    for v in y
        h(y, 4)
        s += v^2
    end;
    s)
    numbered(x) = (s = zero(eltype(x));
    for (i, v) in enumerate(x)
        s += i * v^2
    end;
    s)
    paired(x) = (s = zero(eltype(x));
    for (v, w) in zip(x, 2 .* x)
        s += v * w
    end;
    s)
    weights(x) = (s = zero(eltype(x));
    i = 0;
    for c in [1, 2, 3]
        i += 1
        s += c * x[i]^2
    end;
    s)
    nested_arrays(x) = (s = zero(eltype(x));
    for a in [x, 2 .* x]
        for v in a
            s += v^2
        end
    end;
    s)
    reduced(x) = foldl((a, b) -> a * 0.5 + b^2, x)
    x = [0.3, -0.7, 0.2, 0.9, -0.4, 0.6]
    for f in (simple, branch, stop, skip, early, kept, squares,
        again, two, ahead, first_written, grows, shrinks,
        shrinks_in_call, numbered, paired, weights, nested_arrays, reduced)
        g = ForwardDiff.gradient(f, x)
        @test DI.gradient(f, AutoIRDiff(), x) ≈ g
        @test DI.gradient(f, AutoIRDiff(checkpointing = Revolve(2)), x) ≈ g
        @test DI.hessian(f, AutoIRDiff(), x) ≈ ForwardDiff.hessian(f, x)
    end
    for f in (simple, branch, kept, squares, two)
        g = ForwardDiff.gradient(f, x)
        @test DI.gradient(f, AutoIRDiff(), reshape(x, 2, 3)) ≈ reshape(g, 2, 3)
        @test DI.gradient(f, AutoIRDiff(), reshape(x, 1, 2, 3)) ≈ reshape(g, 1, 2, 3)
        @test DI.gradient(f, AutoIRDiff(), view([x; x], 1:6)) ≈ g
        @test DI.gradient(f, AutoIRDiff(), Float32.(x))≈g rtol=1e-4
        @test DI.gradient(f, AutoIRDiff(), big.(x)) ≈ g
        @test DI.gradient(f, AutoIRDiff(), x[1:1]) ≈ ForwardDiff.gradient(f, x[1:1])
    end
    @test DI.gradient(simple, AutoIRDiff(), Float64[]) == Float64[]
    z = [1.0 + 2im, 0.5im]
    @test DI.gradient(z -> abs2(simple(z)), AutoIRDiff(), z) ≈
          2 .* simple(z) .* conj.(3 .* z .^ 2)
    # One record per iteration at most, as with the indices
    slots(f) = length(IRDiff.prepare_gradient(f, x).plan.tape_layout.slots)
    @test slots(simple) < slots(shrinks)
    by_index(x) = (s = zero(eltype(x));
    for i in eachindex(x)
        s += x[i]^3
    end;
    s)
    @test slots(simple) <= slots(by_index)
end

# Functions of complex numbers: on their own, broadcast, and with several directions
@testset "Functions of complex numbers" begin
    z = [1.0 + 2im, 0.2 + 0.5im, -0.3 + 0.1im]
    dz = [0.3 - 0.2im, 1.0 + 0.1im, -0.5 + 0.7im]
    dz2 = [1.0im, 0.4 + 0im, 0.2 - 0.3im]
    R, F = AutoIRDiff(), AutoIRDiffForward()
    inner(a, b) = sum(real.(conj.(a) .* b))
    function check(f, x, dx, dx2)
        loss(y) = real(y) + 2 * imag(y) + abs2(y)
        l1(x) = loss(sum(f.(x)))
        l2(x) = loss(sum(map(f, x)))
        l3(x) = loss(f(x[1]) + f(x[end]))
        for l in (l1, l2, l3)
            d, d2 = (_AUDIT_FDM(t -> l(x .+ t .* v), 0.0) for v in (dx, dx2))
            g = DI.gradient(l, R, x)
            @test eltype(g) == eltype(x)
            @test inner(g, dx)≈d rtol=1e-7 atol=1e-8
            @test DI.pushforward(l, F, x, (dx,))[1]≈d rtol=1e-7 atol=1e-8
            @test collect(DI.pushforward(l, F, x, (dx, dx2)))≈[d, d2] rtol=1e-7 atol=1e-8
        end
    end
    powers = (
        z -> z^3, z -> z^2, z -> z^1, z -> z^0, z -> z^-1, z -> z^-2, z -> z^Int32(3),
        z -> z^2.5, z -> z^2.0, z -> z^(1 // 2), z -> z^(1.5 + 0.5im), z -> z^z, z -> z^true)
    others = (exp, log, log2, log10, log1p, sqrt, inv, sin,
        tan, asin, acos, atan, asinh, acosh, atanh,
        sinpi, tanpi, sinc, cot, z -> 2.0^z, z -> (-2.0)^z,
        z -> (1.0 + 2im)^z, z -> ℯ^z, z -> z^real(z))
    for f in (powers..., others...)
        check(f, z, dz, dz2)
    end
    # Exponents that are real or integers: the derivative with respect to the exponent is kept
    for f in (z -> 2.0^z, z -> (1.0 + 2im)^z, z -> z^z), x in (3.0 + 0im, 2.5 + 0im)
        check(f, [x], [0.3 - 0.7im], [1.0 + 0im])
    end
    # A real number with a complex exponent
    for f in (x -> x^(1.5 + 0.5im), x -> x^complex(x, 1.0), x -> (1.0 + 2im)^x),
        x in (-2.0, 1.7)

        check(f, [x], [1.0], [-0.5])
    end
    for f in (z -> z^1, z -> z^2, z -> z^3, z -> z^2.0)
        check(f, [0.0im], [0.3 - 0.7im], [1.0 + 0im])
    end
    @test DI.gradient(z -> abs2(sum(z .^ 3)), R, ComplexF32.(z)) isa Vector{ComplexF32}

    @testset "Real Hessians with complex intermediates" begin
        x = [0.3, 0.7]
        function loop_cubes(x)
            s = 0.0im
            for i in eachindex(x)
                s += complex(x[i], 1.0)^3
            end
            return abs2(s)
        end
        for f in (x -> abs2(sum(complex.(x, 1.0) .^ 3)),
            x -> abs2(sum(exp.(im .* x))),
            x -> abs2(sum(map(t -> complex(t, 1.0)^3, x))), loop_cubes)
            H = ForwardDiff.hessian(f, x)
            for (outer, backend) in ((F, R), (F, F), (DI.AutoForwardDiff(), R),
                (AutoIRDiffForward(chunksize = 1), R))
                @test DI.hessian(f, DI.SecondOrder(outer, backend), x) ≈ H
            end
        end
    end
end
end # module
