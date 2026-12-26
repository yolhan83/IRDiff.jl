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
                          @uniform,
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
    @test check(x -> (y = zeros_like(x, N); run!(private!, y, x); sum(y)))
    # Each item of a group reads what another one has written before the barrier
    @test check(
        x -> (y = zeros_like(x, N);
    neighbours!(KI.get_backend(y), 2)(y, x; ndrange = N);
    sum(abs2, y)))
    @test check(
        x -> (y = zeros_like(x, N);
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

# Every item reads the same entries, through a view: these sums must be atomic too
@kernel function through_view!(y, x)
    i = @index(Global)
    s = zero(eltype(y))
    for j in axes(x, 1)
        @inbounds s += x[j, 1] * x[1, 2]
    end
    @inbounds y[i] = s * i
end
@kernel function gather!(y, @Const(x), @Const(idx), ids, ::Val{P}) where {P}
    i = @index(Global)
    j, k = divrem(i - 1, length(ids))
    @inbounds y[i] = x[ids[k + 1], Tuple(idx[j + 1])...]^P
end
@testset "Views, and mixed indices" begin
    x, n, powers = collect(1.0:8) ./ 8, 20_000, [2]
    views = (x -> reshape(view(x, 2:7), 3, 2), x -> transpose(reshape(view(x, 2:7), 2, 3)),
        x -> view(reshape(x, 4, 2), 2:4, :))
    for v in views, A in ARRAYS
        f(x) = (y = zeros_like(x, n); run!(through_view!, y, v(x)); sum(y) / n)
        @test Array(DI.gradient(f, REV, A(x))) ≈ Array(DI.gradient(f, FWD, A(x)))
        @test Array(DI.gradient(f, REV, A(x)))≈differences(f ∘ A, x) rtol=1e-6
    end
    for A in ARRAYS
        idx, ids = A([2, 1, 2]), CartesianIndices((4,))
        # The parameter of `Val` is only known when the program runs
        f(x) = (y = zeros_like(x, 12);
        run!(gather!, y, reshape(x, 4, 2), idx, ids, Val(powers[1]));
        sum(abs2, y))
        @test Array(DI.gradient(f, REV, A(x)))≈differences(f ∘ A, x) rtol=1e-6
        @test Array(DI.gradient(f, FWD, A(x)))≈differences(f ∘ A, x) rtol=1e-6
    end
end

# With `unsafe_indices=true`, the items that complete the last group work too: here, the last one of each group writes
@kernel inbounds=true unsafe_indices=true function group_sums!(y, @Const(x))
    g, l = @index(Group, Linear), @index(Local, Linear)
    n = prod(@groupsize())
    if l == n
        s = zero(eltype(y))
        for j in 1:n
            k = (g - 1) * n + j
            k <= length(x) && (s += x[k]^2)
        end
        y[g] = s
    end
end
@kernel unsafe_indices=true function group_items!(y, @Const(x))
    g, l = @index(Group, Linear), @index(Local, Linear)
    i = (g - 1) * prod(@groupsize()) + l
    if i <= length(x)
        @inbounds y[i] = x[i]^3 * x[1]
    end
end
# The rule of `x[idx]` launches a kernel. `test/contracts.jl` checks it with the older versions of these packages.
@testset "Reads of an array with repeated indices" begin
    X = [0.3 0.7 1.1; 0.9 0.4 1.3]
    @test IRDiff.has_scatter(JLArray(X), JLArray(X))
    for inds in (
        ([6, 1, 1],), (:, [3, 3]), ([1, 1], :), ([1, 1], [3, 3, 1]), (2:-1:1, [1, 1]))
        on = map(i -> i isa Vector ? JLArray(i) : i, inds)
        cubes(x) = sum(x[on...] .^ 3)
        expected = zero(X)
        foreach(p -> expected[p] += 3X[p]^2, LinearIndices(X)[inds...])
        @test Array(DI.gradient(cubes, REV, JLArray(X))) ≈ expected
        t = JLArray(one.(X))
        expected = zero(X)
        foreach(p -> expected[p] += 6X[p], LinearIndices(X)[inds...])
        @test Array(DI.hvp(cubes, DI.SecondOrder(FWD, REV), JLArray(X), (t,))[1]) ≈
              expected
        dZ, dW = JLArray(zeros(ComplexF64, 2, 3)), zeros(ComplexF64, 2, 3)
        dy = (1 + 2im) .* X[inds...]
        IRDiff.gpu_getindex_gather_rev!(dZ, JLArray(dy), on...)
        IRDiff.gpu_getindex_gather_rev!(dW, dy, inds...)
        @test Array(dZ) ≈ dW
    end
end

@testset "Options of a kernel" begin
    x10 = X[1:10]
    @test check(x -> (y = zeros_like(x, 3);
        group_sums!(KI.get_backend(x), 4)(y, x; ndrange = 10);
        sum(y .^ 3)); x = x10)
    @test check(x -> (y = zeros_like(x);
        group_items!(KI.get_backend(x), 4)(y, x; ndrange = 10);
        sum(y .^ 3)); x = x10)
end

@kernel function product!(y, @Const(x), @Const(w))
    i = @index(Global)
    @inbounds y[i] = x[i] * w[end + 1 - i] * sin(x[i])
end
# It reads again what it wrote, and writes in both arrays
@kernel function mixed!(y, x)
    i = @index(Global)
    @inbounds y[i] = x[i]^2
    @inbounds y[i] = y[i] * x[i]
    @inbounds x[i] = y[i]^2 + x[i]
end
# The reads of the second loop depend on a number that the first one computes
@kernel function deviation!(y, @Const(x))
    j = @index(Global)
    n, m, v = size(x, 1), zero(eltype(y)), zero(eltype(y))
    @inbounds for i in 1:n
        m += x[i, j]
    end
    m /= n
    @inbounds for i in 1:n
        v += (x[i, j] - m)^2
    end
    @inbounds y[j] = sqrt(v / n)
end
# The barrier is in the loop, and each iteration reads what another item wrote during the one before
@kernel function relay!(y, @Const(x))
    i, l = @index(Global, Linear), @index(Local, Linear)
    t = @localmem eltype(x) (4,)
    @inbounds t[l] = x[i]
    @synchronize
    for k in 1:3
        @inbounds v = t[1 + l % 4] * x[i]
        @synchronize
        @inbounds t[l] = v + x[i]^k
        @synchronize
    end
    @inbounds y[i] = t[l]
end
@testset "What the reverse pass computes again" begin
    # The program changes the arrays after the kernel
    @test check(x -> begin
        y, w = zeros_like(x), 2x
        run!(product!, y, x, w)
        fill!(w, 0)
        s = sum(abs2, y)
        w .= x
        s + sum(w)
    end)
    @test check(x -> begin
        y, z, u = zeros_like(x), zeros_like(x), copy(x)
        run!(product!, y, u, x)
        u .*= 3
        run!(product!, z, u, y)
        sum(z)
    end)
    @test check(x -> (y = zeros_like(x); u = copy(x); run!(mixed!, y, u); sum(y .* u)))
    @test check(x -> (y = zeros_like(x, 3);
    run!(deviation!, y, reshape(x, 4, 3));
    sum(y .^
        3)))
    @test check(x -> (y = zeros_like(x);
    relay!(KI.get_backend(x), 4)(y, x; ndrange = N);
    sum(abs2, y)))
    # The arrays of the caller are left as the function leaves them
    for A in ARRAYS
        x, y = A(X), zeros_like(A(X))
        run!(product!, y, x, x)
        kept = Array(y)
        fill!(y, 7)
        DI.pullback((y, x) -> (run!(product!, y, x, x); nothing), y, REV, x, (A(ones(N)),))
        @test Array(y) ≈ kept && Array(x) == X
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

# The sum of each group, by halves
@kernel function reduce!(out, @Const(x))
    i, l, g = @index(Global, Linear), @index(Local, Linear), @index(Group, Linear)
    @uniform n = prod(@groupsize())
    cache = @localmem eltype(x) (n,)
    @inbounds cache[l] = i <= length(x) ? x[i] : zero(eltype(x))
    @synchronize
    stride = n ÷ 2
    while stride > 0
        if l <= stride
            @inbounds cache[l] += cache[l + stride]
        end
        @synchronize
        stride ÷= 2
    end
    if l == 1
        @inbounds out[g] = cache[1]
    end
end
# Two memories, of which an item reads what another one wrote. The last group is not full.
@kernel function mirror!(y, @Const(x), a, ::Type{T}) where {T}
    i, l = @index(Global, Linear), @index(Local, Linear)
    t = @localmem T (4,)
    u = @localmem T (2, 2)
    @inbounds t[l] = a * x[i]^2
    @inbounds u[l] = sin(x[i])
    @synchronize
    @inbounds y[i] = i <= 8 ? t[5 - l] * u[1 + (l - 1) % 2, 1 + (l - 1) ÷ 2] : t[l]
end
# The same memory written at each iteration, in a loop that must be replayed backwards
@kernel function rounds!(y, @Const(x))
    i, l = @index(Global, Linear), @index(Local, Linear)
    t = @localmem eltype(x) (4,)
    s = @private eltype(x) (1,)
    @inbounds s[1] = x[i]
    @synchronize
    for k in 1:3
        @inbounds t[l] = s[1]^2 + k
        @synchronize
        @inbounds s[1] += t[1 + l % 4] * x[i] / 10
        @synchronize
    end
    @inbounds y[i] = s[1]
end
# The memory is made by a function that the kernel calls
@noinline function other_cube(x, i, l)
    t = KI.localmemory(Float64, Val((4,)))
    @inbounds t[l] = x[i]^3
    KI.barrier()
    return @inbounds t[5 - l]
end
function cubes!(y, x)
    i, l = KI.get_global_id().x, KI.get_local_id().x
    @inbounds y[i] = other_cube(x, i, l) * x[i]
    return nothing
end

struct Pair64
    a::Float64
    b::Float64
end
# The same call takes the same memory at each iteration, of numbers with a derivative or not
@inline function permuted(v, l)
    t, p = KI.localmemory(Pair64, Val((4,))), KI.localmemory(Int32, Val((4,)))
    @inbounds t[l] = Pair64(v, v^2)
    @inbounds p[l] = Int32(1 + l % 4)
    KI.barrier()
    q = @inbounds t[p[l]]
    KI.barrier()
    return q.a * q.b
end
function iterated!(y, x)
    i, l = KI.get_global_id().x, KI.get_local_id().x
    v = @inbounds x[i]
    for k in 1:3
        v = permuted(v, l) / 2 + sin(v)
    end
    @inbounds y[i] = v
    return nothing
end
# The size of the groups is left to the back end
@kernel function own_memory!(y, @Const(x))
    i = @index(Global, Linear)
    p = @private eltype(x) (2,)
    @inbounds p[1] = x[i]
    @inbounds p[2] = 2x[i]
    @synchronize
    @inbounds y[i] = p[1] * p[2]
end

@testset "Memory of a group" begin
    in_groups(kernel, x, n, args...) = (y = zeros_like(x);
    kernel(KI.get_backend(x), n)(y, x, args...; ndrange = length(x));
    sum(abs2, y))
    @test check(x -> in_groups(reduce!, x, 4); hessian = true)
    x10, sizes = X[1:10], [4]
    @test check(x -> in_groups(mirror!, x, 4, 1.5, Float64); x = x10, hessian = true)
    # The size of the groups is only known when the program runs
    @test check(x -> in_groups(mirror!, x, sizes[1], 1.5, Float64); x = x10)
    @test check(x -> in_groups(rounds!, x, 4); x = X[1:8], hessian = true)
    @test check(x -> (y = zeros_like(x);
    KI.@launch KI.get_backend(x) numgroups=3 workgroupsize=4 iterated!(y, x);
    sum(y)))
    @test check(x -> (y = zeros_like(x); run!(own_memory!, y, x); sum(y)))
    @test check(
        x -> (y = zeros_like(x);
        KI.@launch KI.get_backend(x) numgroups=3 workgroupsize=4 name="cubes" cubes!(y, x);
        sum(abs2, y));
        hessian = true)
end

@inline lane() = Int(KI.get_sub_group_local_id())
@inline lanes() = Int(KI.get_sub_group_size())
# Several items read the same one, and a neighbour that may not exist is read, but not used
@kernel function shuffles!(y, @Const(x))
    i = @index(Global, Linear)
    @inbounds v = x[i]
    a = KI.shfl(v^2, 1 + (lane() ÷ 2) % lanes())
    b = KI.shfl_down(sin(v), 1)
    c = KI.shfl_up((v, 2v^2), 1)
    d = KI.shfl_xor(v^3, 0)
    b = lane() < lanes() ? b : one(b)
    @inbounds y[i] = a * v + b * d + c[1] * c[2]
end
@kernel function collectives!(y, @Const(x))
    i = @index(Global, Linear)
    @inbounds v = x[i]
    s = KI.sub_group_reduce(+, v^2) * v + KI.sub_group_reduce(max, v)
    s += KI.sub_group_scan(+, v^2) + KI.sub_group_exclusive_scan(*, v, 1.5)
    s += KI.sub_group_reduce(*, v, 2) + KI.shfl(v, 2, 2)^2
    @inbounds y[i] = KI.sub_group_any(v > 1) ? s : 2s
end
function lane_sum!(y, x)
    i = KI.get_global_id().x
    @inbounds y[i] = KI.sub_group_reduce(+, x[i]^2)
    return nothing
end
@testset "Functions of a group" begin
    # Long to compile at second order
    for (kernel, hessian) in ((shuffles!, true), (collectives!, false))
        @test check(
            x -> (y = zeros_like(x);
            kernel(KI.get_backend(x), 4)(y, x; ndrange = length(x));
            sum(abs2, y)); hessian)
    end
    # The width of the sub-groups that the program asks
    for width in (2, 4)
        @test check(x -> (y = zeros_like(x);
        KI.@launch KI.get_backend(x) numgroups=3 workgroupsize=4 sub_group_size=width lane_sum!(
            y, x);
        sum(abs2, y)))
    end
end

@kernel function largest!(y, @Const(x))
    i = @index(Global)
    @inbounds @atomic y[1] max x[i]
end
const GLOBAL_BUFFER = zeros(N)

@testset "Clear errors, never a wrong derivative" begin
    for A in ARRAYS
        for mode in (FWD, REV)
            gradient(f, args...) = DI.gradient(f, mode, A(X), args...)
            @test_throws "`@atomic` with `max`" gradient(x -> (y = zeros_like(x, 1);
            run!(largest!, y, x; ndrange = N);
            sum(y)))
            # The derivative would be lost in an array without derivative
            @test_throws "DI.Cache" gradient(
                (x, y) -> (run!(square!, y, x); sum(y)), DI.Constant(zeros_like(A(X))))
            # Reading such an array is right
            @test Array(gradient(
                (x, c) -> (y = zeros_like(x); run!(square!, y, c); sum(y .* x)),
                DI.Constant(A(X)))) ≈ X .^ 2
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

@kernel function growing_loop!(y, @Const(x), n)
    i = @index(Global)
    @inbounds begin
        s = y[i]
        for k in 1:n
            s = sin(s) + x[i] * k
        end
        y[i] = s
    end
end

@testset "Shared overflow flag for single and bulk writes" begin
    n = 256
    counts = zeros(Int32, n + 1)
    stack = IRDiff.KernelStack(zeros(n), counts, 0, n + 1, 0, n, 1)
    for bulk in (false, true)
        fill!(counts, 0)
        Threads.@threads for i in 1:n
            item = IRDiff._of_item(stack, i)
            if bulk
                IRDiff._advance_tape!(item, 2)
            else
                IRDiff._write_entry!(item, 2, 1.0)
            end
        end
        @test counts[end] == 1
        @test all(iszero, stack.data)
    end
end

@testset "Speculative tape capacity and pool reuse" begin
    # Speculative single-pass forward must hit on repeated launches, roll back cleanly when loop bounds grow,
    # and stay exact on subsequent smaller launches and second derivatives (with pooled tape/tangent workspaces).
    v = [(-1.0)^i * 0.25 for i in 1:N]
    for A in ARRAYS
        xA, vA = A(X), A(v)
        for n in (2, 2, 6, 6, 3)
            f(z) = (y = copy(z); run!(growing_loop!, y, z, n); sum(y))
            @test isapprox(
                Array(DI.gradient(f, REV, xA)), Array(DI.gradient(f, FWD, xA)); rtol = 1e-6)
        end
        for n in (2, 5, 3)
            f(z) = (y = copy(z); run!(growing_loop!, y, z, n); sum(y))
            hv = Array(DI.hvp(f, DI.SecondOrder(FWD, REV), xA, (vA,))[1])
            h = 1e-5
            ref = (Array(DI.gradient(f, FWD, A(X .+ h .* v))) .-
                   Array(DI.gradient(f, FWD, A(X .- h .* v)))) ./ 2h
            @test isapprox(hv, ref; rtol = 1e-5, atol = 1e-6)
        end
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
        IRDiff.modifies, IRDiff.is_opaque, IRDiff.behaves_like,
        IRDiff.depends_on_groups, IRDiff.is_of_the_item, IRDiff.reads_back]
    for (name, own) in (
        :IRDiffKernelInterfaceExt => [rules; IRDiff.device_derivative; IRDiff.device_passes;
                                      IRDiff.device_array; IRDiff.device_atomic_add!;
                                      IRDiff.device_overflow!; IRDiff.device_item;
                                      IRDiff.device_group;
                                      IRDiff.classify_type;
                                      IRDiff.is_inactive_type; IRDiff.KernelArray],
        :IRDiffKernelAbstractionsExt => [rules; IRDiff._is_ignored_rule;
                                         IRDiff.is_inactive_type],
        :IRDiffScatterExt => [IRDiff.scatter!, IRDiff.has_scatter])
        ext = Base.get_extension(IRDiff, name)
        Aqua.test_piracies(ext; treat_as_own = own)
        Aqua.test_ambiguities(ext)
        (; reports, checked) = extension_reports(name, KI, KernelAbstractions, Atomix)
        # Functions that only have a method on a device
        filter!(r -> !occursin("get_sub_group_", string(r)), reports)
        foreach(r -> println(name, ": ", r), reports)
        @test checked > 5
        @test isempty(reports)
    end
end

end # module
