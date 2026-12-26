# Forward mode (`AutoIRDiffForward`). Included by `runtests.jl`.

module ForwardModeTests

using Test, LinearAlgebra, Random
using IRDiff
import ADTypes, ChainRulesCore, EnzymeCore
import DifferentiationInterface as DI
import DifferentiationInterfaceTest as DIT
using FiniteDifferences, GPUArrays, JLArrays

const FDM = central_fdm(5, 1)
fd(f, x, dx) = FDM(t -> f(x .+ t .* dx), 0.0)

# Compare the value and the derivative with a primal run and central finite differences
function check(f, x, dx)
    y, dy = value_and_pushforward(f, copy(x), dx)
    return isapprox(y, f(copy(x))) &&
           isapprox(dy, fd(z -> f(copy(z)), x, dx); rtol = 1e-6, atol = 1e-7)
end

# --- Custom rules -----------------------------------------------------------

# The factor 100 tells a call of the rule from a differentiation of the body
enzyme_scalar(x) = x^3
function EnzymeCore.EnzymeRules.forward(
        config::EnzymeCore.EnzymeRules.FwdConfig, ::EnzymeCore.Const{typeof(enzyme_scalar)},
        ::Type, x::EnzymeCore.Duplicated)
    y, dy = x.val^3, 100 * x.dval
    EnzymeCore.EnzymeRules.needs_primal(config) || return dy
    return EnzymeCore.Duplicated(y, dy)
end

frule_scalar(x) = x^3
ChainRulesCore.frule((_, dx), ::typeof(frule_scalar), x) = (x^3, 100 * dx)

# --- Functions under test ---------------------------------------------------

struct Pair2{T}
    a::T
    b::T
end
mutable struct Accumulator
    total::Float64
    n::Int
end

branch(x) = x > 0 ? sin(x) * x : cos(x) + x * x
function while_loop(x)
    s, n = 1.0, 0
    while s < 50.0
        s = s * x + 1.0
        n += 1
    end
    return s + n
end
function loop_break(x)
    s = x
    for i in 1:100
        s *= 1.1
        s > 20 && break
    end
    return s
end
recursive(n, x) = n <= 1 ? x : recursive(n - 1, x) * 0.5 + recursive(n - 2, x)^2
structs(x) = (p = Pair2(x, 2x); q = Pair2(p.a * p.b, 1.0); q.a + q.b * p.a)
function reference(x)
    r = Ref(0.0)
    for i in 1:5
        r[] += x^i
    end
    return r[]
end
function special(x)
    rem(x, 0.7) + mod(x, 0.3) + x^2.5 + 2.0^x + hypot(x, 3.0) + atan(x, 2.0) +
    clamp(x, 0.0, 1.0) +
    max(x, 1) + sinpi(x) + log1p(x) + tanh(x) + cbrt(x) + abs(-x) +
    (@fastmath x * 2 + sqrt(x))
end
complex_number(x) = real(exp(complex(x, 2x)) * complex(1.0, x)) + abs(complex(x, 1.0))
closure(x) = (h = y -> y * x; sum(h.(1.0:3.0)))
splat(x, ys...) = x * sum(ys)
varargs(x) = splat(x, x, 2.0, x^2)
dictionary(x) = (d = Dict(1 => x); d[1] * 2)

const A = [5.0 1.0 -0.3 0.2; 0.4 6.0 0.1 -1.0; -0.2 0.7 4.0 0.5; 0.3 -0.6 0.8 7.0]
untyped_global = 2.0

function loop(x)
    s = 0.0
    for i in 1:length(x)
        s += x[i] * x[i] + sin(x[i])
    end
    return s
end
function nested_loops(x)
    s = 0.0
    for i in 1:3
        t = 0.0
        for j in 1:4
            t += x[j] * i
            t > 1 && (t *= 0.5)
        end
        s += t^2
    end
    return s
end
function fill_buffer(x)
    y = zeros(length(x))
    for i in eachindex(x)
        y[i] = x[i]^2
    end
    return sum(y) + y[1]
end
grow(x) = (v = Float64[];
for a in x
    push!(v, a * a)
end;
sum(v) * length(v))
function overwrite(x0)
    x = copy(x0)
    x[1:2] .= x[3:4]
    y = copy(x)
    y[2:3] .*= 2
    return sum(y .^ 3)
end
function mutable_struct(x)
    c = Accumulator(0.0, 0)
    for v in x
        c.total += v * v
        c.n += 1
    end
    return c.total / c.n
end
function views(x)
    y = copy(x)
    for k in 1:3
        @views y[2:end] .+= 0.1 .* y[1:(end - 1)]
    end
    return sum(y .^ 2)
end
function reductions(x)
    sum(abs2, x) + prod(x) + maximum(x) - minimum(x) + sum(x; init = 1.0) +
    sum(v -> v * x[1], x) +
    mapreduce(abs2, max, x) + sum(sum(reshape(x, 2, 2); dims = 1) .^ 2)
end
function maps(x)
    sum(map(v -> v > 0 ? v^3 : -v, x)) + sum(map((a, b) -> a * b, x, 2x)) +
    sum(v^2 + i for (i, v) in enumerate(x))
end
function broadcasts(x)
    sum(sin.(x) .+ 2.0 .* x .* x) + sum(ifelse.(x .> 0.5, x, 0.1)) +
    sum(abs2, exp.(complex.(x, 1.0)))
end
typed_kernel(x::Float64) = x * x + 1
broadcast_plan(x) = sum(typed_kernel.(x)) + sum(recursive.(5, x))
function linalg(x)
    sum((A * x) .^ 2) + x' * (A \ x) + dot(x, A, x) + norm(x) + norm(x, 1) + norm(x, 3) +
    norm(x, Inf) +
    sum(Symmetric(A) * x) + sum(Diagonal(x) * x) + sum(UpperTriangular(A) \ x)
end
determinants(x) = logdet(A'A + sum(abs2, x) * I) + det(A .+ x) + tr(inv(A .+ x))
function buffers(x)
    w = similar(x)
    mul!(w, A, x)
    w .= w .+ x
    return sum(abs2, vcat(w, x)) + sum(hcat(x, 2x) * [1.0, 2.0])
end
factor_lu(x) = (F = lu(A .+ x); sum(F \ x) + logdet(F))
function factor_lu_inplace(x)
    F = lu(A .* (2 + x[1]); check = false)
    y = copy(x)
    ldiv!(F, y)
    return sum(abs2, y)
end
factor_cholesky(x) = sum(cholesky(Symmetric(A'A .+ x .* x')) \ x)
function factor_cholesky_lower(x)
    (F = cholesky(Hermitian(A'A .+ x .* x', :L)); sum(abs2, F \ (x .* x')) + logdet(F))
end
function range_length(x)
    sum(abs2, range(x[1], x[2]; length = 5)) + sum(sin, range(0.0, x[2]; length = 11))
end
function range_step(x)
    sum((x[1]:x[2]:5.0) .^ 2) +
    sum(i * v for (i, v) in enumerate(range(x[1]; step = x[2], length = 7)))
end
function array_of_arrays(x)
    (b = Vector{Vector{Float64}}(); push!(b, x); push!(b, 2x); sum(b[1] .* b[2]))
end
function iterators(x)
    sum(t -> t[1] * t[2], zip(x, reverse(x))) + sum(sort(x) .* (1:4)) + sum(x[[1, 3]]) +
    sum(x[x .> 0])
end
unstable(x) = sum(x) * untyped_global
array_output(x) = sin.(x) .* sum(x)

function inplace!(y, x)
    for i in eachindex(x)
        y[i] = sin(x[i]) * x[1]
    end
    return nothing
end
view_inplace!(y, x) = (copyto!(view(y, 1:4), x); copyto!(view(y, 5:8), 2 .* x); nothing)
with_cache(x, c) = (c .= x .^ 2; sum(c) + c[1])
returns_cache(x, c) = (c .= x .^ 2; c)

# GPU programs that allocate and fill their own buffers
gpu_similar(x) = (w = similar(x, 2, 2); w .= reshape(x, 2, 2); sum(w * w))
gpu_fill(x) = (w = fill!(similar(x), 2.0); w .*= x; sum(view(w, 2:3)))
function gpu_overwrite(x)
    w = zero(x)
    w .+= x .* x
    w[1:2] .= x[3:4]
    return sum(w .^ 2)
end
function gpu_loop(x)
    w = copy(x)
    for i in 1:3
        w .= w .* x .+ 1
    end
    return sum(w)
end
gpu_copyto(x) = (w = similar(x); copyto!(w, x); copyto!(w, 1, x, 3, 2); sum(w .^ 3))
gpu_mul(x) = sum(abs2, mul!(similar(x, 2), reshape(x, 2, 2), x[1:2]))

@testset "Forward mode" begin
    x = [0.3, 1.2, -0.7, 0.9]
    dx = [0.1, -0.4, 0.5, 1.0]

    @testset "scalar: $f" for f in (
        sin, branch, while_loop, loop_break, structs, reference, special,
        complex_number, closure, varargs, dictionary, Base.Fix1(recursive, 6))
        @test check(f, 1.3, 0.7)
    end
    @test check(branch, -1.3, 0.7)

    @testset "array: $f" for f in (
        sum, norm, loop, nested_loops, fill_buffer, grow, overwrite,
        mutable_struct, views, reductions, maps, broadcasts, broadcast_plan, linalg, determinants,
        buffers, factor_lu, factor_lu_inplace, factor_cholesky, factor_cholesky_lower, range_length,
        range_step, array_of_arrays, iterators, unstable, array_output)
        @test check(f, x, dx)
    end

    @testset "Mapped sums of strided views" begin
        odds(z) = sum(abs2, view(z, 1:2:length(z)))
        backwards(z) = mapreduce(abs2, +, view(z, length(z):-3:1))
        b = AutoIRDiffForward()
        for T in (Float32, Float64), n in (0, 1, 17, 1024, 16384)
            z = T.(1:n) ./ max(n, 1)
            dz = reverse(z)
            for (f, idx) in ((odds, 1:2:n), (backwards, n:-3:1))
                p = DI.prepare_pushforward(f, b, z, (dz,))
                y, (dy,) = DI.value_and_pushforward(f, p, b, z, (dz,))
                @test y ≈ f(z)
                @test dy ≈ 2 * dot(z[idx], dz[idx])
            end
        end
    end

    @testset "Mapped sums with user functions" begin
        cube(t) = t * t * t
        poly(t) = t * (t + 1)
        cubes(z) = sum(cube, view(z, 1:2:length(z)))
        polys(z) = mapreduce(poly, +, view(z, length(z):-3:1))
        for T in (Float32, Float64)
            z = T.(range(-1, 2; length = 1025))
            dz = reverse(z)
            for (f, idx, df) in ((cubes, 1:2:length(z), t -> 3 * t^2),
                (polys, length(z):-3:1, t -> 2 * t + 1))
                y, dy = value_and_pushforward(f, z, dz)
                @test y ≈ f(z)
                @test dy ≈ dot(df.(z[idx]), dz[idx])
            end
        end
    end

    @testset "precision and matrices" begin
        y, dy = value_and_pushforward(v -> sum(Float32.(v)), x, dx)
        @test dy isa Float32 && dy ≈ sum(dx)
        M, dM = reshape(1.0:6.0, 2, 3) |> collect, ones(2, 3)
        @test pushforward(Z -> Z * Z', M, dM) ≈ dM * M' + M * dM'
        x32 = Float32.(x)
        @test @inferred(pushforward(prepare_pushforward(loop, x32), loop, x32, x32)) isa
              Float64
        @test eltype(pushforward(array_output, x32, x32)) === Float32
    end

    @testset "rules" begin
        # These tests check rules of ChainRules on purpose: no warning for them
        quiet = AutoIRDiffForward(chainrules_warn = false)
        @test value_and_pushforward(enzyme_scalar, 2.0, 1.0) == (8.0, 100.0)
        @test value_and_pushforward(z -> 2 * enzyme_scalar(z), 2.0, 1.0) == (16.0, 200.0)
        @test value_and_pushforward(frule_scalar, 2.0, 1.0; backend = quiet) == (8.0, 100.0)
        @test value_and_pushforward(z -> 2 * frule_scalar(z), 2.0, 1.0; backend = quiet) ==
              (16.0, 200.0)
        nofallback = AutoIRDiffForward(chainrules_fallback = false)
        @test pushforward(z -> 2 * frule_scalar(z), 2.0, 1.0; backend = nofallback) == 24.0
    end

    @testset "errors" begin
        @test_throws "boom" pushforward(z -> error("boom"), 1.0, 1.0)
        @test_throws DomainError pushforward(sqrt, -1.0, 1.0)
        storage = zeros(4)
        @test_throws "Cache" pushforward(z -> (storage .= z; sum(storage)), x, dx)
        @test_throws DimensionMismatch pushforward(sum, x, ones(3))
    end

    # Julia 1.13 corrupts the arguments of an `OpaqueClosure` when none of them, nor the result, is unboxed
    @testset "closures with only boxed arguments" begin
        run(p, f::F, args::Vararg{Any,N}) where {F,N} = value_and_pushforward(p, f, args...)
        keep_first(a, b) = a
        p = prepare_pushforward(unstable, x)
        @test run(p, unstable, x, dx)[2] ≈ 2 * sum(dx)
        p = prepare_pushforward_inplace(view_inplace!, zeros(8), x)
        @test run(p, view_inplace!, zeros(8), x, dx)[2] ≈ [dx; 2dx]
        # Same in reverse mode, with an empty tape
        rev(p, w, f::F, args::Vararg{Any,N}) where {F,N} = IRDiff.execute_ad!(
            p, w, f, args...)
        y, _, shadows = rev(
            IRDiff.prepare_ad(keep_first, x, dx), copy(dx), keep_first, x, dx)
        @test y == x && shadows[2] == dx && iszero(shadows[3])
    end

    @testset "inference and allocations" begin
        bytes(p, f::F, z, dz) where {F} = (value_and_pushforward(p, f, z, dz);
        @allocated value_and_pushforward(
            p, f, z, dz))
        for f in (branch, while_loop, structs, reference, Base.Fix1(recursive, 6))
            p = prepare_pushforward(f, 1.3)
            @inferred value_and_pushforward(p, f, 1.3, 0.7)
            @test bytes(p, f, 1.3, 0.7) == 0
        end
        for f in (loop, nested_loops, sum)
            p = prepare_pushforward(f, x)
            @inferred value_and_pushforward(p, f, x, dx)
            @test bytes(p, f, x, dx) == 0
        end
        # Broadcasts allocate their value and their derivative, and nothing else
        for (f, n) in (
            (z -> sin.(z), 1), (z -> sum(abs2, z), 0), (z -> sin.(z) .* sum(z), 1),
            (z -> sum(sin.(z) .+ 2.0 .* z .* z), 1))
            p = prepare_pushforward(f, x)
            @inferred value_and_pushforward(p, f, x, dx)
            @test bytes(p, f, x, dx) == 2n * @allocated(zeros(4))
        end
        bytes!(p, dy, f!::F, y, z, dz) where {F} = (value_and_pushforward!(
            p, dy, f!, y, z, dz);
        @allocated value_and_pushforward!(p, dy, f!, y, z, dz))
        y, dy = zeros(4), zeros(4)
        @test bytes!(prepare_pushforward_inplace(inplace!, y, x), dy, inplace!, y, x, dx) ==
              0
        @test dy ≈ fd(z -> (w = zeros(4); inplace!(w, z); w), x, dx)
    end

    @testset "GPU arrays" begin
        for f in (gpu_similar, gpu_fill, gpu_overwrite, gpu_loop,
            gpu_copyto, gpu_mul, broadcasts, array_output,
            v -> sum(abs2, v) + maximum(v), v -> sum(v .* 2 .+ v[2:3]' * v[2:3]),
            v -> sum(sum(reshape(v, 2, 2); dims = 1) .^ 2), v -> dot(v, v) + norm(v), v -> sum(recursive.(
                5, v)),
            v -> (w = similar(v); w .= sin.(getindex.(Ref(v), 1:4)); sum(abs2, w)), v -> sum(map!(
                sin, similar(v), v)))
            ref = value_and_pushforward(f, x, dx)
            y, dy = value_and_pushforward(f, jl(x), jl(dx))
            @test Array(collect(y)) ≈ collect(ref[1])
            @test Array(collect(dy)) ≈ collect(ref[2])
        end
    end

    @testset "DifferentiationInterface" begin
        backend = AutoIRDiffForward()
        @test ADTypes.mode(backend) == ADTypes.ForwardMode()
        @test DI.check_available(backend)
        @test DI.inplace_support(backend) == DI.InPlaceSupported()
        @test DI.pushforward_performance(backend) == DI.PushforwardFast()

        ref = pushforward(v -> with_cache(v, zeros(4)), x, dx)
        @test DI.pushforward(with_cache, backend, x, (dx,), DI.Cache(zeros(4)))[1] ≈ ref
        # A returned cache must not be shared by the tangents of one batch
        ty = DI.pushforward(returns_cache, backend, x, (dx, 2dx), DI.Cache(zeros(4)))
        @test ty[1] ≈ 2 .* x .* dx && ty[2] ≈ 4 .* x .* dx
        # Constant memory may receive values without derivative, one by one or in batches
        news = ((v, C) -> (C .= [1.0, 2.0, 3.0, 4.0]; sum(v .* C)),
            (v, C) -> (C .= [1.0, 2.0, 3.0, 4.0] .* 2 .+ v .* 0; sum(v .* C)),
            (v, C) -> (copyto!(C, [1.0, 2.0, 3.0, 4.0]); sum(v .* C)),
            (v, C) -> (copyto!(C, 2, [0.0, 1.0, 2.0], 2, 2); sum(v .* C)),
            (v, C) -> (w = [5.0]; C[1] = w[1]; fill!(view(C, 2:3), w[1]); sum(v .* C)))
        @testset "Value without derivative written into a `DI.Constant`" for f in news
            C = zeros(4)
            f(x, C)
            @test DI.pushforward(f, backend, x, (dx,), DI.Constant(zeros(4)))[1] ≈
                  dot(C, dx)
            @test DI.pushforward(f, backend, x, (dx, 2dx), DI.Constant(zeros(4)))[2] ≈
                  2dot(C, dx)
        end
        for t in ((dx,), (dx, dx)),
            f in ((v, C) -> (C .= v; sum(C)),
                (v, C) -> (copyto!(C, 2v); sum(C)), (v, C) -> (C[2] = v[1]; sum(C)))

            @test_throws "declared constant" DI.pushforward(
                f, backend, x, t, DI.Constant(zeros(4)))
        end

        p = DI.prepare_pushforward(loop, backend, x, (dx,))
        @inferred DI.value_and_pushforward(loop, p, backend, x, (dx,))
        bytes(p, t) = (DI.value_and_pushforward(loop, p, backend, x, t);
        @allocated DI.value_and_pushforward(loop, p, backend, x, t))
        @test bytes(p, (dx,)) == 0

        # The second order is forward over forward
        excluded = [:pullback]
        DIT.test_differentiation(
            backend,
            DIT.default_scenarios();
            excluded, logging = false)
        DIT.test_differentiation(backend, DIT.gpu_scenarios(); excluded, logging = false)
    end
end

@testset "Forward: integer inputs and tuple results" begin
    B1F = AutoIRDiffForward(chainrules_fallback = false)

    # Integers have no derivative: a clear error, whatever the result
    f_crash(x::Int) = x == 0 ? 0 : (x,)
    @test_throws ArgumentError DI.derivative(f_crash, B1F, 1)
    f_crash_nb(x::Int) = (x,)
    @test_throws ArgumentError DI.derivative(f_crash_nb, B1F, 0)
    # Same with Int32, Bool, a tuple of two numbers and a NamedTuple
    f_i32(x::Int32) = x == 0 ? 0 : (x,)
    @test_throws ArgumentError DI.derivative(f_i32, B1F, Int32(1))
    f_bool(x::Bool) = x == false ? 0 : (x,)
    @test_throws ArgumentError DI.derivative(f_bool, B1F, true)
    f_t2(x::Int) = x == 0 ? 0 : (x, x)
    @test_throws ArgumentError DI.derivative(f_t2, B1F, 1)
    f_nt(x::Int) = x == 0 ? 0 : (a = x,)
    @test_throws ArgumentError DI.derivative(f_nt, B1F, 1)

    # Active tuple (Float64): forward mode gives the tuple of the derivatives
    f_tout(x::Float64) = x == 0.0 ? 0.0 : (x,)
    @test DI.derivative(f_tout, B1F, 0.0) === 0.0
    @test DI.derivative(f_tout, B1F, 1.0) === (1.0,)
    f_tout2(x::Float64) = (x, 2.0 * x)
    @test DI.derivative(f_tout2, B1F, 1.0) === (1.0, 2.0)

    f_int(x::Int) = x == 1 ? 0 : 2 * (x - 1)
    @test_throws "integers have no derivative" DI.derivative(f_int, B1F, 1)
    @test_throws "integers have no derivative" DI.gradient(sum, B1F, [1, 2])
    @test DI.gradient((x, n) -> n * sum(x), B1F, [1.0, 2.0], DI.Constant(3)) == [3.0, 3.0]
    # Integer literals
    f_lit(x) = x == 1 ? 0 : 2 * (x - 1)
    @test DI.derivative(f_lit, B1F, 1.0) == 0
    # Int or Float64 result
    f_mix(x) = x == 1.0 ? 0 : 2.0 * (x - 1.0)
    @test DI.derivative(f_mix, B1F, 1.0) == 0

    # Inactive result that is not a number: a clear error, never a silent result
    f_str(x::Float64) = "abc"
    @test_throws ArgumentError DI.derivative(f_str, B1F, 1.0)
    f_itup(x::Float64) = (1, 2)
    @test_throws ArgumentError DI.derivative(f_itup, B1F, 1.0)
end

end # module

module TangentSums
using IRDiff, LinearAlgebra, Test
import DifferentiationInterface as DI
const F, R = AutoIRDiffForward(), AutoIRDiff()

function rosenbrock(x)
    s = zero(eltype(x))
    for i in 1:(length(x) - 1)
        s += 100 * (x[i + 1] - x[i]^2)^2 + (1 - x[i])^2
    end
    return s
end
function two_terms(x)
    s = one(eltype(x))
    for i in eachindex(x)
        s = (s - x[i]^2) + tanh(x[i])
    end
    return s
end
# The sum is also read by the terms: their order matters
function feedback(x)
    s = zero(eltype(x))
    for v in x
        s += v * s / 100 + v
    end
    return s
end
function minus_sum(x)
    s = zero(eltype(x))
    for v in x
        s = v^2 - s
    end
    return s
end
function nested(x)
    s = zero(eltype(x))
    for v in x, w in x
        s += v^2 * w
    end
    return s
end

# The tangents of a sum are added in any order. The value keeps the order of the program, to the last bit.
@testset "Sums of tangents in loops: $T" for T in (Float16, Float32, Float64)
    x, v = T.(cos.(1:67) ./ 2), T.(sin.(3 .* (1:67)))
    h = big"1e-20"
    for f in (rosenbrock, two_terms, feedback, minus_sum, nested)
        d = T((f(big.(x) + h * big.(v)) - f(big.(x) - h * big.(v))) / 2h)
        # Rounding of a sum: relative to its terms, which may cancel each other
        tol = 2000 * eps(T) * (1 + maximum(abs, x)^2)
        y, (dy,) = DI.value_and_pushforward(f, F, x, (v,))
        @test y === f(x)
        @test dy isa T && isapprox(dy, d; atol = tol * (1 + abs(d)))
        @test isapprox(DI.pushforward(f, F, x, (v,))[1], d; atol = tol * (1 + abs(d)))
        for bad in (T(NaN), T(Inf), -T(Inf))
            z = copy(x)
            z[7] = bad
            @test DI.value_and_pushforward(f, F, z, (v,))[1] === f(z)
            @test !isfinite(DI.pushforward(f, F, z, (v,))[1])
            w = copy(v)
            w[7] = bad
            @test !isfinite(DI.pushforward(f, F, x, (w,))[1])
        end
        T === Float64 || continue
        H = DI.hessian(f, DI.SecondOrder(F, R), x)
        @test DI.hessian(f, DI.SecondOrder(F, F), x) ≈ H
        @test DI.hessian(f, DI.SecondOrder(R, F), x) ≈ H
    end
end

@noinline product(a, b) = a * sin(b)
@noinline checked(x, i) = x[i]^2
@noinline swap(a, b) = (b, a)
function calls(x)
    s = zero(eltype(x))
    for i in 1:(length(x) - 1)
        a, b = swap(x[i], x[i + 1])
        s += product(a, b) + checked(x, i)
    end
    return s
end
inbounds_call(x) = @inbounds checked(x, 4)

# The derivative of a short function is copied where it is called
@testset "Short derivatives copied into the caller" begin
    x = [0.3, 1.2, -0.7]
    g = [2x[1] + x[2] * cos(x[1]), sin(x[1]) + 2x[2] + x[3] * cos(x[2]), sin(x[2])]
    H = [2-x[2] * sin(x[1]) cos(x[1]) 0; cos(x[1]) 2-x[3] * sin(x[2]) cos(x[2]);
         0 cos(x[2]) 0]
    @test DI.gradient(calls, F, x) ≈ g
    @test DI.gradient(calls, R, x) ≈ g
    for b in (DI.SecondOrder(F, R), DI.SecondOrder(F, F), DI.SecondOrder(R, F))
        @test DI.hessian(calls, b, x) ≈ H
    end
    # `@inbounds` does not reach the code of a function that is not inlined
    @test_throws BoundsError DI.pushforward(inbounds_call, F, x, (x,))
end
end # module

module StoredMemory
using IRDiff, Test
import DifferentiationInterface as DI

# A variable that a closure assigns: the read of its tangent has a type, and stays an operation on the box of the value
@testset "variables kept in a box" begin
    total(x) = (s = 0.0; foreach(v -> (s += sin(v)), x); s)
    mixed(x) = (s = 0; foreach(v -> (s = v > 0.5 ? v * s + v : 1), x); s * x[1])
    arrays(x) = (a = zeros(2); foreach(v -> (a = a .+ v .* [1.0, 2.0]), x); sum(abs2, a))
    x = [0.3, 0.7, 0.55]
    backend = AutoIRDiffForward()
    for f in (total, mixed, arrays)
        reference = map(eachindex(x)) do i
            h = 1e-6 .* (eachindex(x) .== i)
            (f(x + h) - f(x - h)) / 2e-6
        end
        @test DI.gradient(f, backend, x)≈reference atol=1e-7
        for i in eachindex(x)
            dx = Float64.(eachindex(x) .== i)
            @test DI.pushforward(f, backend, x, (dx,))[1]≈reference[i] atol=1e-7
        end
    end
    plan = IRDiff._forward_plan(Tuple{typeof(total),Vector{Float64}}, (false, true),
        IRDiff.IRDiffConfig(forward = true, width = 8))
    code = split(string(IRDiff.closure_source(getfield(plan.closure, 1))), '\n')
    reads = filter(contains("tangent_getfield_batch"), code)
    @test !isempty(reads)
    @test all(endswith("TangentBatch{8, Float64}"), rstrip.(reads))
    # The constant buffer that the variable holds is still seen as constant
    buffer(x, c) = (b = c; g = () -> (b = b; b .= x .^ 2; nothing); g(); sum(c))
    @test_throws "constant" DI.gradient(
        buffer, AutoIRDiffForward(), x, DI.Constant(zeros(3)))
end

# A constant buffer stored in an object that has a derivative: the tangent of the object holds a copy of the buffer, so
# what is written there would be lost for a read of the buffer itself
mutable struct Work
    buffer::Vector{Float64}
    t::Float64
end
struct FixedWork
    buffer::Vector{Float64}
    t::Float64
end
struct Branch
    v::Vector{Float64}
    next::Vector{Branch}
end
@noinline fill_squares!(w, x) = (w.buffer .= x .^ 2; nothing)
@noinline make_work(c, x) = Work(c, x[1])
@noinline fill_work!(c, x) = fill_squares!(Work(c, x[1]), x)
total_of(b, x) = sum(b.v .* x) + sum(total_of(n, x) for n in b.next; init = 0.0)
const GLOBAL_BUFFER = zeros(2)

@testset "constant buffer stored in an object" begin
    x = [0.3, 0.7]
    gradient_of(f, context) = DI.gradient(f, AutoIRDiffForward(), x, context)
    lost = (
        (x, c) -> (w = Work(c, x[1]); fill_squares!(w, x); sum(c)),
        (x, c) -> (w = FixedWork(c, x[1]); fill_squares!(w, x); sum(c)),
        (x, c) -> (w = make_work(c, x); fill_squares!(w, x); sum(c)),
        (x, c) -> (fill_work!(c, x); sum(c)),
        (x, c) -> (w = Work(zeros(2), x[1]); w.buffer = c; fill_squares!(w, x); sum(c)),
        (x, c) -> (t = (c, 2x); i = x[1] > 0 ? 1 : 2; t[i] .= x .^ 2; sum(c)),
        (x, c) -> (a = x[1] > 0 ? c : 2x; a .= x .^ 2; sum(c)),
        (x, c) -> (v = [c, 2x]; v[1] .= x .^ 2; sum(c)),
        (x, c) -> (d = Dict(1 => c, 2 => 2x); d[1] .= x .^ 2; sum(c)))
    for f in lost
        @test_throws "without derivative" gradient_of(f, DI.Constant(zeros(2)))
        @test gradient_of(f, DI.Cache(zeros(2))) ≈ 2x
    end
    @test_throws "a global or captured object" DI.gradient(
        x -> (w = Work(GLOBAL_BUFFER, x[1]); fill_squares!(w, x); sum(GLOBAL_BUFFER)),
        AutoIRDiffForward(), x)
    # Nothing is lost: the buffer is only read, receives constants, or is a copy
    c = [2.0, 3.0]
    @test gradient_of((x, c) -> (w = Work(c, x[1]); sum(w.buffer) * w.t), DI.Constant(c)) ≈
          [5, 0]
    @test gradient_of(
        (x, c) -> (w = Work(c, x[1]); w.buffer .= 3.0; sum(c) * w.t), DI.Constant(copy(c))) ≈
          [6, 0]
    @test gradient_of(
        (x, c) -> (w = Work(copy(c), x[1]); fill_squares!(w, x); sum(w.buffer) + w.t),
        DI.Constant(c)) ≈ 2x .+ [1, 0]
    # Written directly, a value whose derivative is zero is seen as such when the code runs
    @test gradient_of((x, c) -> (c .= 0 .* x .+ 4; sum(c) * x[1]), DI.Constant(copy(c))) ≈
          [8, 0]
    # The code of a recursive function is not read again for each call
    @test gradient_of(
        (x, c) -> total_of(Branch(c, [Branch(c, Branch[])]), x), DI.Constant(c)) ≈ 2c
end

# Each test has its own function: a variable gives a single warning in a session
module OtherPackage
own_box(x) = (z = 0.0; foreach(v -> (z += v), x); z)
end
@testset "warning for the variables kept in a box" begin
    x = [0.3, 0.7]
    forward, reverse = AutoIRDiffForward(), AutoIRDiff()
    in_forward(x) = (s = 0.0; foreach(v -> (s += v^2), x); s)
    in_reverse(x) = (s = 0.0; foreach(v -> (s += v^2), x); s)
    @test_logs (:warn, r"`s`.*forward\.jl:\d+.*box.*boxes_warn = false") DI.gradient(
        in_forward, forward, x)
    @test_logs (:warn, r"`s`.*forward\.jl:\d+.*box.*boxes_warn = false") DI.gradient(
        in_reverse, reverse, x)
    # In a function that is called
    inner(x) = (t = 0.0; foreach(v -> (t += v), x); t)
    @test_logs (:warn, r"`t`") DI.gradient(x -> 2 * inner(x), reverse, x)
    # Nothing without a box, nor when the user asks for it
    with_ref(x) = (s = Ref(0.0); foreach(v -> (s[] += v^2), x); s[])
    quiet(x) = (s = 0.0; foreach(v -> (s += v^3), x); s)
    @test_logs DI.gradient(with_ref, reverse, x)
    @test_logs DI.gradient(with_ref, forward, x)
    @test_logs DI.gradient(quiet, AutoIRDiff(boxes_warn = false), x)
    @test_logs DI.gradient(quiet, AutoIRDiffForward(boxes_warn = false), x)
    # The user cannot change the code of a package
    modules = IRDiff._user_modules()
    code(f) = IRDiff.capture_structured_ir_by_type(Tuple{typeof(f),Vector{Float64}})
    push!(modules, IRDiff)
    @test_logs code(OtherPackage.own_box)
    pop!(modules)
    push!(modules, OtherPackage)
    @test_logs (:warn, r"`z`") code(OtherPackage.own_box)
    pop!(modules)
    @test isempty(modules)
end
end # module

function _rec_det_minor(M::AbstractMatrix{T}) where {T}
    n = size(M, 1)
    n == 1 && return M[1, 1]
    n == 2 && return M[1, 1] * M[2, 2] - M[1, 2] * M[2, 1]
    s = zero(T)
    for col in 1:n
        sub = M[2:n, [1:(col - 1); (col + 1):n]]
        s += (-1)^(1 + col) * M[1, col] * _rec_det_minor(sub)
    end
    return s
end

@testset "Recursive forward plan with loop sum (_RecursiveClosure)" begin
    # Regression: `_reorder_sums` (active at `width == 1`) copies `StructuredIRCode` before
    # `_compile_forward_plan` fills `rec.closure`; `deepcopy_internal` must keep the same cell.
    A = [2.0 0.3 -0.1 0.2;
         -0.2 1.8 0.4 -0.3;
         0.1 -0.5 2.2 0.1;
         0.3 0.2 -0.2 1.9]
    d = det(A)
    ref = d * inv(A)'
    for cs in (1, 2, 4)
        bk = AutoIRDiffForward(; chunksize = cs)
        prep = DI.prepare_gradient(_rec_det_minor, bk, A)
        @test DI.gradient(_rec_det_minor, prep, bk, A) ≈ ref
        y, g = DI.value_and_gradient(_rec_det_minor, prep, bk, A)
        @test y ≈ d
        @test g ≈ ref
    end
    # Direct single-direction pushforward (`width == 1`)
    dA = ones(size(A))
    y, dy = IRDiff.value_and_pushforward(_rec_det_minor, A, dA)
    @test y ≈ d
    @test dy ≈ sum(ref .* dA)
end
