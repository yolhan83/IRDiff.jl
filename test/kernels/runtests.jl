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
# The value and the gradient of `f`, on the two kinds of arrays, and in one direction
function check(f; x = X)
    return all(ARRAYS) do A
        g, reference = f ∘ A, differences(f ∘ A, x)
        v, d = DI.value_and_gradient(f, FWD, A(x))
        one_way = DI.derivative(t -> f(A(x) .* t), FWD, 1.0)
        v ≈ g(x) && isapprox(Array(d), reference; rtol = 1e-6) &&
            isapprox(one_way, sum(reference .* x); rtol = 1e-6)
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
    @test check(x -> (y = zeros_like(x, N); run!(private!, y, x); sum(y)))
    # Each item of a group reads what another one has written before the barrier
    @test check(x -> (y = zeros_like(x, N);
    neighbours!(KI.get_backend(y), 2)(y, x; ndrange = N);
    sum(abs2, y)))
    @test check(x -> (y = zeros_like(x, N);
    KI.@launch KI.get_backend(y) numgroups=3 workgroupsize=4 sub_groups!(y, x);
    sum(y)))
    @test check(x -> (y = zeros_like(x, N);
    sizes!(KI.get_backend(y), 4)(y, x; ndrange = N);
    sum(y)))
    @test check(x -> begin
        y, count = zeros_like(x, 2), zeros_like(x, Int32, 1)
        run!(sums!, y, count, x; ndrange = N)
        y[1:1] .* y[2:2] .* count |> sum
    end)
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
        h = Array(DI.hvp(with_launch, backend, A(x), (A(ones(4)),))[1])
        @test h ≈ @. 2sin(x) + 4x * cos(x) - x^2 * sin(x)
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
        gradient(f, args...) = DI.gradient(f, FWD, A(X), args...)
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
        # Reverse mode
        for f in (x -> (y = zeros_like(x); run!(square!, y, x); sum(y)),
            x -> (y = zeros_like(x);
            KI.@launch KI.get_backend(y) ndrange=N item!(y, x);
            sum(y)))
            @test_throws "reverse mode does not differentiate kernels yet" DI.gradient(
                f, AutoIRDiff(), A(X))
        end
    end
    @test_throws "DI.Cache" DI.gradient(
        x -> (run!(square!, GLOBAL_BUFFER, x); sum(GLOBAL_BUFFER)), FWD, X)
end

@testset "A function defined again" begin
    @eval changing(t) = t^2
    @eval @kernel function follows!(y, @Const(x))
        i = @index(Global)
        @inbounds y[i] = changing(x[i])
    end
    f(x) = (y = zeros_like(x); run!(follows!, y, x); sum(y))
    @test Base.invokelatest(DI.gradient, f, FWD, X) ≈ 2X
    @eval changing(t) = t^3
    @test Base.invokelatest(DI.gradient, f, FWD, X) ≈ 3X .^ 2
end

include("../jet/extensions.jl")
@testset "Quality of the extensions" begin
    rules = [IRDiff.forward_rule, IRDiff.reverse_rule, IRDiff.augmented_rule,
        IRDiff.modifies, IRDiff.is_opaque]
    for (name, own) in (
        :IRDiffKernelInterfaceExt => [rules; IRDiff.device_derivative;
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
