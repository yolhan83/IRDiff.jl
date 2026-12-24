# The kernels of KernelInterface and KernelAbstractions (`ext/IRDiffKernelInterfaceExt.jl`, `ext/IRDiffKernelAbstractionsExt.jl`).
#
#     julia --project=test/kernels test/kernels/runtests.jl
#
# An environment of its own, as `test/jet`: `DifferentiationInterfaceTest`, in that of the other tests, keeps an older JLArrays,
# whose kernels do not go through KernelInterface. No GPU is needed: the kernels on a `JLArray`, and on an `Array`, are compiled by
# the same tools as for a GPU, and run by POCL on the processor. The references are finite differences of the kernels themselves.
module KernelTests

using IRDiff, Test
import Adapt, Aqua, Atomix, JET
import DifferentiationInterface as DI
using JLArrays: JLArray
using KernelAbstractions: KernelAbstractions, @kernel, @index, @Const, @private, @localmem,
                          @synchronize, @atomic, @ndrange, @groupsize
import KernelInterface as KI

const FWD = AutoIRDiffForward()
const REV = AutoIRDiff()
const N = 12
const X = [0.3 + 0.1i + 0.01i^2 for i in 1:N]
const ARRAYS = (Array, JLArray)

zeros_like(x, n...) = fill!(similar(x, n...), 0)
function run!(k, y, args...; ndrange = size(y), kw...)
    k(KI.get_backend(y))(
        y, args...; ndrange, kw...)
end

function differences(f, x; h = 1e-6)
    return map(eachindex(x)) do i
        up, down = copy(x), copy(x)
        up[i] += h
        down[i] -= h
        (f(up) - f(down)) / 2h
    end
end
# The value and the gradient of `f` in both modes, on the two kinds of arrays, and in one direction. `hessian`: second derivatives
# too, forward over reverse. `modes`: what the kernel supports.
function check(f; x = X, hessian = false, modes = (FWD, REV))
    return all(ARRAYS) do A
        g, reference = f ∘ A, differences(f ∘ A, x)
        gradients = all(modes) do mode
            v, d = DI.value_and_gradient(f, mode, A(x))
            v ≈ g(x) && isapprox(Array(d), reference; rtol = 1e-6)
        end
        one_way = DI.derivative(t -> f(A(x) .* t), FWD, 1.0)
        gradients && isapprox(one_way, sum(reference .* x); rtol = 1e-6) || return false
        hessian || return true
        H = Array(DI.hessian(f, DI.SecondOrder(FWD, REV), A(x)))
        columns = map(1:length(x)) do i
            e = [k == i ? 1e-5 : 0.0 for k in eachindex(x)]
            (Array(DI.gradient(f, FWD, A(x + e))) - Array(DI.gradient(f, FWD, A(x - e)))) /
            2e-5
        end
        return isapprox(H, reduce(hcat, columns); rtol = 1e-5, atol = 1e-6)
    end
end

@testset "Versions" begin
    # Before, the kernels of KernelAbstractions did not go through KernelInterface: these tests would show nothing
    @test pkgversion(KernelAbstractions) >= v"0.10.9"
    @test KI.get_backend(JLArray(X)) isa KI.Backend
    for ext in (:IRDiffKernelInterfaceExt, :IRDiffKernelAbstractionsExt)
        @test Base.get_extension(IRDiff, ext) !== nothing
    end
end

@kernel function loop!(y, @Const(x), n)
    i = @index(Global)
    s = zero(eltype(y))
    for j in 1:n
        @inbounds s += x[j] * x[i]
    end
    if s > 1
        s = sqrt(s)
    else
        s = -s
    end
    @inbounds y[i] = s
end
@kernel function matrix!(C, @Const(A), @Const(b))
    i, j = @index(Global, NTuple)
    @inbounds C[i, j] = A[i, j] * b[j] + A[j, i]
end
@kernel function square!(y, @Const(x))
    I = @index(Global, Cartesian)
    y[I] = x[I]^2
end
@kernel inbounds=true function twice!(y)
    i = @index(Global)
    y[i] = y[i]^2 + y[i]
end
@noinline helper(t, n) = (s = t;
for k in 1:n
    s = sin(s) * t + k
end;
s)
@kernel function calls!(y, @Const(x), f)
    i = @index(Global)
    @inbounds y[i] = f(helper(x[i], 3))
end
struct Numbers{T}
    a::T
    p::Int
end
struct Weights{V}
    w::V
    b::Float64
end
Adapt.@adapt_structure Weights
@kernel function structs!(y, @Const(x), a, m, v)
    i = @index(Global)
    @inbounds y[i] = a * x[i]^m.p * m.a + v.w[i] * x[i] + v.b
end

@testset "Kernels of KernelAbstractions" begin
    @test check(x -> (y = zeros_like(x, N); run!(loop!, y, x, 5); sum(y)))
    @test check(x -> (C = zeros_like(x, 3, 3);
    run!(matrix!, C, reshape(x[1:9], 3, 3), x[10:12]);
    sum(abs2, C)))
    @test check(x -> (C = zeros_like(x, 3, 4); run!(square!, C, reshape(x, 3, 4)); sum(C)))
    # A kernel that reads what it, or another one, has written
    @test check(x -> (y = 2x; run!(twice!, y); run!(twice!, y); sum(y)))
    # Functions, numbers and structs as arguments
    @test check(x -> (a = sum(x);
    y = zeros_like(x, N);
    run!(calls!, y, x, t -> a * t^2);
    sum(y)))
    @test check(x -> (s = sum(x);
    y = zeros_like(x, N);
    run!(structs!, y, x, s, Numbers(s^2, 2), Weights(x .^ 2, 1.0));
    sum(y)))
    # Arrays seen in another way
    @test check(x -> (y = zeros_like(x, 5); run!(square!, y, view(x, 3:7)); sum(y)))
    @test check(x -> (y = zeros_like(x, 5); run!(square!, y, view(x, 2:2:10)); sum(y)))
    @test check(x -> (C = zeros_like(x, 4, 3);
    run!(square!, C, reshape(x, 3, 4)');
    sum(abs2, C)))
    # The groups that the program asks, and no item at all
    @test check(x -> (y = zeros_like(x, N);
    loop!(KI.get_backend(y), 4)(y, x, 3; ndrange = N);
    sum(y)))
    @test check(x -> (y = zeros_like(x, N);
    run!(square!, y, x; ndrange = 0);
    sum(y) + sum(x)))
    # A function that writes in its first argument, and buffers
    for A in ARRAYS
        dx = A(ones(N))
        f!(y, x) = (run!(square!, y, x); nothing)
        @test Array(DI.pushforward(f!, zeros_like(A(X)), FWD, A(X), (dx,))[1]) ≈ 2X
        cached(x, y) = (run!(square!, y, x); sum(y))
        @test Array(DI.gradient(cached, FWD, A(X), DI.Cache(zeros_like(A(X))))) ≈ 2X
        x32 = A(Float32.(X))
        d = DI.gradient(x -> (y = zeros_like(x); run!(square!, y, x); sum(y)), FWD, x32)
        @test eltype(d) === Float32 && Array(d) ≈ 2Float32.(X)
    end
end

function item!(y, x)
    i = KI.get_global_id().x
    i <= length(y) && (@inbounds y[i] = x[i]^2 * sin(x[i]))
    return nothing
end
@testset "Kernels of KernelInterface" begin
    @test check(x -> (y = zeros_like(x, N);
    KI.@launch KI.get_backend(y) ndrange=N item!(y, x);
    sum(y)))
    @test check(x -> (y = zeros_like(x, N);
    KI.@launch KI.get_backend(y) numgroups=3 workgroupsize=4 item!(y, x);
    sum(y)))
    # A function that captures an array with a derivative
    @test check(x -> begin
        y, w = zeros_like(x, N), 2x
        function kernel()
            i = KI.get_global_id().x
            i <= N && (@inbounds y[i] = w[i]^2)
            return nothing
        end
        KI.@launch KI.get_backend(y) ndrange=N kernel()
        sum(y)
    end)
end

@kernel function private!(y, @Const(x))
    i = @index(Global)
    a = @private eltype(y) (2,)
    b = @private eltype(y) (2,)
    for k in 1:3
        @inbounds a[1] = x[i] * k
        @inbounds b[1] = a[1]^2
        @inbounds a[2] = 3b[1]
        @inbounds b[2] = a[1] * a[2]
        @inbounds y[i] += b[2] + a[2]
    end
end
@kernel function neighbours!(y, @Const(x))
    i, l = @index(Global), @index(Local)
    @inbounds y[i] = 2x[i]
    @synchronize
    @inbounds l == 1 && (y[i] += y[i + 1] * x[i])
end
@kernel function sizes!(y, @Const(x))
    i = @index(Global)
    n, m = @groupsize()[1], length(@ndrange())
    @inbounds y[i] = x[i]^2 * n * m
end
function sub_groups!(y, x)
    i = KI.get_global_id().x
    @inbounds y[i] = x[i]^2
    KI.sub_group_barrier()
    @inbounds y[i] *= x[i]
    return nothing
end
@kernel function sums!(y, count, @Const(x))
    i = @index(Global)
    @inbounds @atomic y[1] += x[i]^2
    @inbounds @atomic y[2] -= x[i]
    @inbounds @atomic count[1] += Int32(1)
end

@testset "Memory of an item, barriers and atomic sums" begin
    # Each direction has a private memory of its own: an `Array` has several directions at once
    @test check(x -> (y = zeros_like(x, N); run!(private!, y, x); sum(y)); modes = (FWD,))
    # Each item of a group reads what another one has written before the barrier
    @test check(
        x -> (y = zeros_like(x, N);
        neighbours!(KI.get_backend(y), 2)(y, x; ndrange = N);
        sum(abs2, y)); modes = (FWD,))
    @test check(
        x -> (y = zeros_like(x, N);
        KI.@launch KI.get_backend(y) numgroups=3 workgroupsize=4 sub_groups!(y, x);
        sum(y));
        modes = (FWD,))
    @test check(x -> (y = zeros_like(x, N);
    sizes!(KI.get_backend(y), 4)(y, x; ndrange = N);
    sum(y)))
    @test check(x -> begin
        y, count = zeros_like(x, 2), zeros_like(x, Int32, 1)
        run!(sums!, y, count, x; ndrange = N)
        y[1:1] .* y[2:2] .* count |> sum
    end)
end

@noinline read_square(x, i) = @inbounds x[i]^2
@noinline write_twice!(y, v, i) = (@inbounds y[i] = 2v; nothing)
@noinline choose(x, w, i) = isodd(i) ? x : w
@noinline step(s, t) = s * sin(t) + t
@kernel function functions!(y, @Const(x))
    i = @index(Global)
    write_twice!(y, read_square(x, i) * read_square(x, 1), i)
end
@kernel function views!(y, @Const(x))
    i = @index(Global)
    v, w = view(x, 1:3), view(y, i:i)
    s = zero(eltype(y))
    for k in 1:3
        @inbounds s += v[k]^2 * x[i]
    end
    @inbounds w[1] = s
    @inbounds w[1] *= w[1]
end
@kernel function choices!(y, @Const(x), @Const(w))
    i = @index(Global)
    a = i > 2 ? x : w
    b = choose(x, w, i)
    @inbounds y[i] = a[i]^3 * b[i]
end
@kernel function loops!(y, @Const(x), n)
    i = @index(Global)
    s = @inbounds x[i]
    while s < 20
        s = s * s + 1
    end
    for k in 1:n
        @inbounds y[i] = s + x[i] * k
        @inbounds s += tanh(step(y[i], x[1]))
        k == 3 && i > 2 && break
    end
    @inbounds y[i] += s
end
@kernel function add_square!(y, @Const(x))
    i = @index(Global)
    @inbounds y[i] = x[i]^2 + y[i]
end
@kernel function indirect!(y, @Const(x), @Const(I))
    i = @index(Global)
    @inbounds y[i] = x[I[i]]^2 * x[i]
end
@kernel function products!(y, @Const(x))
    i = @index(Global)
    @inbounds y[i] = x[i] * x[1]
end
@kernel function no_keyword!(y, @Const(x))
    i = @index(Global)
    @inbounds y[i] = x[i]^2
end

@testset "What the reverse pass needs" begin
    x4 = [1.1, 0.7, 1.6, 2.0]
    @test check(x -> (y = zeros_like(x); run!(functions!, y, x); sum(abs2, y));
        x = x4, hessian = true)
    @test check(
        x -> (y = zeros_like(x); run!(views!, y, x); sum(y)); x = x4, hessian = true)
    @test check(x -> (y = zeros_like(x); run!(choices!, y, x, x .* x); sum(y));
        x = x4, hessian = true)
    # Loops whose number of iterations is not known, with a different one for each item
    @test check(
        x -> (y = zeros_like(x); run!(loops!, y, x, 5); sum(y)); x = x4, hessian = true)
    # The content that a kernel overwrites, needed by what was computed before
    @test check(
        x -> (y = x .* x;
        s = sum(abs2, y);
        run!(add_square!, y, x);
        run!(
            add_square!, y, x);
        s * sum(y));
        x = x4, hessian = true)
    # The program writes in the arrays that the kernel has read
    @test check(x -> (z = 2x;
    y = zeros_like(x);
    run!(square!, y, z);
    fill!(z, 0);
    sum(
        abs2, y)))
    # Arguments that share their memory
    @test check(x -> (w = 2x; run!(add_square!, view(w, 1:6), view(w, 7:12)); sum(abs2, w)))
    @test check(x -> (w = 2x; run!(add_square!, view(w, 1:3), view(w, 1:3)); sum(abs2, w)))
    # An array of indices, a kernel in a loop, a launch without keyword argument
    @test check(x -> (y = zeros_like(x);
    I = copyto!(similar(x, Int), repeat([1, 2, 1], 4));
    run!(indirect!, y, x, I);
    sum(abs2, y)))
    @test check(x -> (y = zeros_like(x);
    for k in 1:3
        run!(add_square!, y, k .* x)
    end;
    sum(abs2, y)))
    @test check(x -> (y = zeros_like(x); no_keyword!(KI.get_backend(x), 4, N)(y, x); sum(y)))
    # The parts of an element are added one by one. The broadcast that makes the numbers does not work on a `JLArray`.
    f(x) = (c = complex.(x, 2 .* x); y = similar(c); run!(products!, y, c); sum(abs2, y))
    @test DI.gradient(f, REV, x4)≈differences(f, x4) rtol=1e-6
    # Several cotangents, and a preparation used again
    g(x) = (y = zeros_like(x); run!(loop!, y, x, 2); y)
    for A in ARRAYS
        @test Array(DI.jacobian(g, REV, A(x4))) ≈ Array(DI.jacobian(g, FWD, A(x4)))
        function h(x)
            (y = zeros_like(x);
            sum(x) > 5 ? run!(square!, y, x) :
            run!(add_square!, y, 2 .* x);
            sum(y))
        end
        prep = DI.prepare_gradient(h, REV, A(x4))
        @test Array(DI.gradient(h, prep, REV, A(x4))) ≈ 2x4
        @test Array(DI.gradient(h, prep, REV, A(x4 ./ 3))) ≈ 8x4 ./ 3
    end
end

@kernel function shared!(y, @Const(x), n)
    i = @index(Global)
    s = zero(eltype(y))
    for j in 1:n
        @inbounds s += sin(x[j] * x[i])
    end
    @inbounds y[i] = s
end
# All the items add to the derivative of the same entries: without atomic sums, a part would be lost at almost every run
@testset "Entries read by many items" begin
    n, m = 20_000, 50
    x = [0.5 + mod(i, 97) / 97 for i in 1:n]
    reference = [sum(x[1:m] .* cos.(x[1:m] .* x[i])) for i in 1:n]
    reference[1:m] .+= [sum(x .* cos.(x[j] .* x)) for j in 1:m]
    f(x) = (y = zeros_like(x); run!(shared!, y, x, m); sum(y))
    for A in ARRAYS
        @test Array(DI.gradient(f, REV, A(x))) ≈ reference
    end
end

@testset "Second derivatives" begin
    backend = DI.SecondOrder(FWD, FWD)
    with_kernel(x) = (y = zeros_like(x);
    copyto!(y, x);
    run!(twice!, y);
    run!(twice!, y);
    sum(y))
    with_launch(x) = (y = zeros_like(x);
    KI.@launch KI.get_backend(y) ndrange=length(y) item!(y, x);
    sum(y))
    for A in ARRAYS
        x = X[1:4]
        H = Array(DI.hessian(with_kernel, backend, A(x)))
        second(t) = 2(2t + 1)^2 + 4(t^2 + t) + 2
        @test H ≈ [i == j ? second(x[i]) : 0 for i in 1:4, j in 1:4]
        for b in (backend, DI.SecondOrder(FWD, REV))
            h = Array(DI.hvp(with_launch, b, A(x), (A(ones(4)),))[1])
            @test h ≈ @. 2sin(x) + 4x * cos(x) - x^2 * sin(x)
        end
    end
end

@kernel function local!(y, @Const(x))
    i, l = @index(Global), @index(Local)
    t = @localmem eltype(y) (4,)
    @inbounds t[l] = x[i]
    @synchronize
    @inbounds y[i] = t[1] * x[i]
end
@kernel function largest!(y, @Const(x))
    i = @index(Global)
    @inbounds @atomic y[1] max x[i]
end
function reduce_group!(y, x)
    i = KI.get_global_id().x
    @inbounds y[i] = KI.sub_group_reduce(+, x[i])
    return nothing
end
const GLOBAL_BUFFER = zeros(N)

@testset "Clear errors, never a wrong derivative" begin
    for A in ARRAYS
        for mode in (FWD, REV)
            gradient(f, args...) = DI.gradient(f, mode, A(X), args...)
            @test_throws "localmemory" gradient(x -> (y = zeros_like(x);
            local!(KI.get_backend(y), 4)(y, x; ndrange = N);
            sum(y)))
            @test_throws "`@atomic` with `max`" gradient(x -> (y = zeros_like(x, 1);
            run!(largest!, y, x; ndrange = N);
            sum(y)))
            @test_throws "sub_group_reduce" gradient(x -> (y = zeros_like(x);
            KI.@launch KI.get_backend(y) ndrange=N reduce_group!(y, x);
            sum(y)))
            # The derivative would be lost in an array without derivative
            @test_throws "DI.Cache" gradient(
                (x, y) -> (run!(square!, y, x); sum(y)), DI.Constant(zeros_like(A(X))))
            # Reading such an array is right
            @test Array(gradient(
                (x, c) -> (y = zeros_like(x); run!(square!, y, c); sum(y .* x)),
                DI.Constant(A(X)))) ≈ X .^ 2
        end
        # In reverse mode only
        for (what, f) in (
            "private_array" => x -> (y = zeros_like(x); run!(private!, y, x); sum(y)),
            "barrier" => x -> (y = zeros_like(x);
            neighbours!(KI.get_backend(y), 2)(y, x; ndrange = N);
            sum(y)))
            @test_throws "in reverse mode yet: it calls `$what`" DI.gradient(f, REV, A(X))
        end
    end
    function captured(x)
        y, a = zeros_like(x), sum(x)
        kernel() = (i = KI.get_global_id().x; i <= N && (@inbounds y[i] = a); nothing)
        KI.@launch KI.get_backend(y) ndrange=N kernel()
        return sum(y)
    end
    @test_throws "Pass this number as an argument" DI.gradient(captured, REV, X)
    for mode in (FWD, REV)
        @test_throws "DI.Cache" DI.gradient(
            x -> (run!(square!, GLOBAL_BUFFER, x); sum(GLOBAL_BUFFER)), mode, X)
    end
end

@testset "A function defined again" begin
    @eval changing(t) = t^2
    @eval @kernel function follows!(y, @Const(x))
        i = @index(Global)
        @inbounds y[i] = changing(x[i])
    end
    f(x) = (y = zeros_like(x); run!(follows!, y, x); sum(y))
    @test all(m -> Base.invokelatest(DI.gradient, f, m, X) ≈ 2X, (FWD, REV))
    @eval changing(t) = t^3
    @test all(m -> Base.invokelatest(DI.gradient, f, m, X) ≈ 3X .^ 2, (FWD, REV))
end

include("../jet/extensions.jl")
@testset "Quality of the extensions" begin
    rules = [IRDiff.forward_rule, IRDiff.reverse_rule, IRDiff.augmented_rule,
        IRDiff.modifies, IRDiff.is_opaque, IRDiff.behaves_like]
    for (name, own) in (
        :IRDiffKernelInterfaceExt => [rules; IRDiff.device_derivative; IRDiff.device_passes;
                                      IRDiff.device_array; IRDiff.device_atomic_add!;
                                      IRDiff.classify_type;
                                      IRDiff.is_inactive_type; IRDiff.KernelArray],
        :IRDiffKernelAbstractionsExt => [rules; IRDiff._is_ignored_rule;
                                         IRDiff.private_array; IRDiff.zero_component])
        ext = Base.get_extension(IRDiff, name)
        Aqua.test_piracies(ext; treat_as_own = own)
        Aqua.test_ambiguities(ext)
        (; reports, checked) = extension_reports(name, KI, KernelAbstractions, Atomix)
        # `@private` only has a method on a device
        filter!(r -> !occursin("Scratchpad", string(r)), reports)
        foreach(r -> println(name, ": ", r), reports)
        @test checked > 5
        @test isempty(reports)
    end
end

end # module
