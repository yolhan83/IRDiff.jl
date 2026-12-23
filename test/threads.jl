module ThreadsTests

# `Threads.@threads` in both modes, and what is refused. The loops have a wrong derivative, or a race, only when
# several tasks run at the same time: start Julia with several threads. Each check is repeated.

using IRDiff, Test
using Base.Threads
import DifferentiationInterface as DI

const FWD = AutoIRDiffForward()
const REV = AutoIRDiff()

function shared_read(x)
    y = similar(x)
    @threads for i in eachindex(x)
        y[i] = x[i] * x[1]
    end
    return sum(y)
end
function shared_read_serial(x)
    sum(x[i] * x[1] for i in eachindex(x))
end
function in_place(x)
    y = copy(x)
    @threads for i in eachindex(y)
        y[i] = y[i]^2 * x[1]
    end
    return sum(y)
end
function captured_numbers(x)
    a, b, y = x[1]^2, (x[2], x[3]), zeros(length(x))
    @threads for i in eachindex(x)
        y[i] = a * b[1] * b[2] * x[i]
    end
    return sum(y)
end
function static_schedule(x)
    y = similar(x)
    @threads :static for i in eachindex(x)
        y[i] = sin(x[i]) * x[1]
    end
    return sum(y)
end
function greedy_schedule(x)
    y = similar(x)
    @threads :greedy for i in eachindex(x)
        y[i] = sin(x[i]) * x[1]
    end
    return sum(y)
end
function nested_loops(x)
    y = zeros(4, length(x) ÷ 4)
    @threads for j in axes(y, 2)
        @threads for i in 1:4
            y[i, j] = x[4 * (j - 1) + i]^2
        end
    end
    return sum(y)
end
function reduction(x)
    parts = Iterators.partition(eachindex(x), cld(length(x), nthreads()))
    res = zeros(length(parts))
    @threads for (k, part) in collect(enumerate(parts))
        s = 0.0
        for i in part
            s += x[i]^3
        end
        res[k] = s
    end
    return sum(res)
end
function buffers(x)
    y, w = zeros(length(x)), [zeros(2) for _ in x]
    @threads for i in eachindex(x)
        w[i][1] = x[i]
        w[i][2] = x[1]
        y[i] = prod(w[i])
    end
    return sum(y)
end
function views(x)
    y = zeros(3, length(x))
    @threads for i in eachindex(x)
        v = view(y, :, i)
        v .= x[i] .* (1:3)
    end
    return sum(abs2, y)
end
function under_a_lock(x)
    r, l = Ref(1.0), SpinLock()
    @threads for i in eachindex(x)
        lock(l)
        r[] *= x[i]
        unlock(l)
    end
    return r[]
end
# `a` is a box, which the loop only reads
function read_variable(x)
    a, y = 1.0, similar(x)
    if x[1] > 0
        a = x[2]
    end
    @threads for i in eachindex(x)
        y[i] = a * x[i]
    end
    return sum(y)
end
# `s` is a box, but each iteration has its own
function variable_of_an_iteration(x)
    y = similar(x)
    @threads for i in eachindex(x)
        s = 0.0
        foreach(j -> (s += x[j]), 1:i)
        y[i] = s
    end
    return sum(y)
end
function recursive(x, n)
    n == 0 && return sum(abs2, x)
    y = similar(x)
    @threads for i in eachindex(x)
        y[i] = 2 * x[i]
    end
    return recursive(y, n - 1)
end
# The type of the loop is only known when the program runs
function unknown_body(x)
    y = similar(x)
    body = Ref{Any}(tid -> (tid == 1 && (y .= x .^ 2); nothing))
    Threads.threading_run(body[], false)
    return sum(y)
end
function negative_throws(x)
    y = similar(x)
    @threads for i in eachindex(x)
        x[i] > 0 || error("negative")
        y[i] = x[i] * x[1]
    end
    return sum(y)
end

function empty_loop(x)
    z = Float64[]
    @threads for i in eachindex(z)
        z[i] = x[1]
    end
    return x[1]^2 + sum(z)
end

# Memory that the tasks of a thread use in turn: the reverse pass depends on their order
function sums_by_thread(x)
    t = zeros(Threads.maxthreadid())
    @threads for i in eachindex(x)
        t[threadid()] += x[i]^2
    end
    return sum(t)
end
function products_by_thread(x)
    t = ones(Threads.maxthreadid())
    @threads for i in eachindex(x)
        t[threadid()] *= x[i]
    end
    return prod(t)
end
function buffers_by_thread(x)
    w, y = [zeros(2) for _ in 1:Threads.maxthreadid()], similar(x)
    @threads for i in eachindex(x)
        b = w[threadid()]
        b[1] = x[i]
        b[2] = x[1]
        y[i] = sum(abs2, b)
    end
    return sum(y)
end
function two_loops(x)
    y = copy(x)
    for _ in 1:3
        @threads for i in eachindex(y)
            y[i] = y[i] * x[i]
        end
    end
    return sum(y)
end
function products!(y, x)
    @threads for i in eachindex(x)
        y[i] = x[i] * x[1]
    end
    return nothing
end
@noinline function multiply_under_a_lock!(l, r, v)
    lock(l)
    r[] *= v
    unlock(l)
    return nothing
end
function lock_in_a_function(x)
    r, l = Ref(1.0), SpinLock()
    @threads for i in eachindex(x)
        multiply_under_a_lock!(l, r, x[i])
    end
    return r[]
end
function reentrant_lock(x)
    r, l = Ref(1.0), ReentrantLock()
    @threads for i in eachindex(x)
        multiply_under_a_lock!(l, r, x[i])
    end
    return r[]
end
# The lock is not an argument of the loop, nor of a call with a number
const GLOBAL_LOCK = SpinLock()
@noinline take_global_lock() = (lock(GLOBAL_LOCK); nothing)
@noinline leave_global_lock() = (unlock(GLOBAL_LOCK); nothing)
function hidden_lock(x)
    r = Ref(1.0)
    @threads for i in eachindex(x)
        take_global_lock()
        r[] *= x[i]
        leave_global_lock()
    end
    return r[]
end
function waits_for_its_turn(x)
    turn, r = Atomic{Int}(1), Ref(1.0)
    @threads for i in eachindex(x)
        while turn[] != i
        end
        r[] *= x[i]
        atomic_add!(turn, 1)
    end
    return r[]
end
const BY_THREAD = Base.OncePerThread{Vector{Float64}}(() -> zeros(2))
function buffers_once_per_thread(x)
    y = similar(x)
    @threads for i in eachindex(x)
        b = BY_THREAD()
        b[1] = i
        b[2] = 2i
        y[i] = x[i] * sum(abs2, b)
    end
    return sum(y)
end
struct NumberAndArray
    a::Float64
    v::Vector{Float64}
end
function captured_struct(x)
    p, y = NumberAndArray(x[1], 2 .* x), similar(x)
    @threads for i in eachindex(x)
        y[i] = p.a * p.v[i]
    end
    return sum(y)
end
function overwritten_after(x)
    y, z = similar(x), copy(x)
    @threads for i in eachindex(x)
        y[i] = z[i]^2
    end
    z .= 0
    return sum(y) + sum(z)
end
function growing_vectors(x)
    y = similar(x)
    @threads for i in eachindex(x)
        v = Float64[]
        for k in 1:i
            push!(v, x[k])
        end
        y[i] = prod(v)
    end
    return sum(y)
end
const GLOBAL_ARRAY = zeros(12)
function writes_global(x)
    @threads for i in eachindex(x)
        GLOBAL_ARRAY[i] = x[i]^2
    end
    return sum(GLOBAL_ARRAY)
end
# The reverse pass of these loops runs in parallel only when no two tasks add to the same element
function own_entries(x)
    A, y = reshape(copy(x), 3, 4), zeros(3)
    @threads for i in 1:3
        for j in 1:4
            y[i] += A[i, j]^2
        end
    end
    return sum(abs2, y)
end
@noinline scale_entry!(y, x, i) = (y[i] = y[i] * x[i]; nothing)
function entries_in_calls(x)
    y = copy(x)
    @threads for i in eachindex(x)
        scale_entry!(y, x, i)
    end
    return sum(abs2, y)
end
function shifted_reads(x)
    y = copy(x)
    @threads for i in 1:6
        y[i] = y[i + 6] * y[i]
    end
    return sum(y)
end
function two_writers(x)
    y, z = zeros(12), zeros(12)
    @threads for k in 1:12
        y[k] = x[k]^2
        z[13 - k] = x[13 - k] * k
    end
    return sum(y) + sum(z)
end
function same_memory(x)
    a = copy(x)
    b, y = reshape(a, 12), similar(x)
    @threads for i in 1:12
        y[i] = a[i] * b[13 - i]
    end
    return sum(y)
end
function linear_and_cartesian(x)
    A, y = reshape(copy(x), 3, 4), zeros(3)
    @threads for i in 1:3
        for j in 1:4
            y[i] += A[i, j] * A[i]
        end
    end
    return sum(abs2, y)
end
function slices(x)
    y = zeros(4)
    @threads for k in 1:4
        y[k] = sum(abs2, x[(3k - 2):(3k)]) * sum(x)
    end
    return sum(abs2, y)
end
function skipped_write(x)
    y, r = copy(x), zeros(3)
    @threads for k in 1:3
        for i in 1:12
            a = x[i] * k
            r[k] += a^2
            i % 3 == k - 1 || continue
            y[i] = a
        end
    end
    return sum(y) + sum(r)
end
# The tasks write their part of `p`, and must not put back that of the others
function constant_entries(x)
    p, y = collect(1:length(x)), similar(x)
    @threads for i in eachindex(x)
        y[i] = sum(view(x, i:i) .* view(p, i:i))
        p[i] = 0
    end
    return sum(y)
end
# All the tasks write the same flag: its index proves nothing for `x[1]`
function common_flag(x)
    found, y = zeros(1), similar(x)
    @threads for i in eachindex(x)
        found[1] = 1.0
        y[i] = x[1] * i
    end
    return sum(y) + x[2]
end
# Nothing that has a derivative is written
function only_flags(x)
    large = fill(false, length(x))
    @threads for i in eachindex(x)
        large[i] = x[i] > 0.8
    end
    return sum(abs2, x[large])
end
function copied_constants(x)
    p, y = collect(1:12), zeros(4)
    @threads for k in 1:4
        part = (3k - 2):(3k)
        s = 0.0
        for i in part
            s += x[i]^2 * p[i]
        end
        copyto!(p, 3k - 2, [1, 1, 1], 1, 3)
        for i in part
            s += x[i]^p[i]
        end
        y[k] = s
    end
    return sum(y)
end
function heavy_reduction(x)
    parts = collect(Iterators.partition(eachindex(x), 1000))
    r = zeros(length(parts))
    @threads for k in eachindex(parts)
        s = 0.0
        for i in parts[k]
            s += sin(x[i]) * exp(x[i])
        end
        r[k] = s
    end
    return sum(r)
end
function constant_loop(x)
    y = zeros(length(x))
    @threads for i in eachindex(y)
        y[i] = i
    end
    return sum(y) * x[1]
end

const CALLS = Atomic{Int}(0)
function counted(x)
    y = similar(x)
    @threads for i in eachindex(x)
        atomic_add!(CALLS, 1)
        y[i] = x[i]^2
    end
    return sum(y)
end

function assigned_variable(x)
    s = 0.0
    @threads for i in eachindex(x)
        s += x[i]^2
    end
    return s
end
function spawned(x)
    t = @spawn x[1]^2
    return fetch(t)::Float64 + x[2]
end

mutable struct AtomicNumber
    @atomic v::Float64
    @atomic n::Int
end
function atomic_sum(x)
    r = Atomic{Float64}(0.0)
    atomic_add!(r, x[1]^2)
    return r[]
end
function atomic_field(x)
    a = AtomicNumber(0.0, 0)
    @atomic a.v += x[1]^2
    return @atomic a.v
end
function atomic_swap(x)
    a = AtomicNumber(1.0, 0)
    old = @atomicswap a.v = x[1]^2
    return old * @atomic a.v
end
function atomic_replace(x)
    a = AtomicNumber(1.0, 0)
    @atomicreplace a.v 1.0=>x[1]^2
    return @atomic a.v
end
# The update is in a function that is called, or in the loop
@noinline add_atomically!(a, v) = (atomic_add!(a, v); nothing)
function atomic_sum_in_a_call(x)
    r = Atomic{Float64}(0.0)
    add_atomically!(r, x[1]^2)
    return r[]
end
function atomic_sum_in_a_loop(x)
    r = Atomic{Float64}(0.0)
    @threads for i in eachindex(x)
        atomic_add!(r, x[i]^2)
    end
    return r[]
end
function atomic_field_in_a_loop(x)
    a = AtomicNumber(0.0, 0)
    @threads for i in eachindex(x)
        @atomic a.v += x[i]^2
    end
    return @atomic a.v
end
function atomic_counter(x)
    a, y = AtomicNumber(0.0, 0), similar(x)
    for i in eachindex(x)
        @atomic a.n += 1
        y[i] = x[i]^2
    end
    return sum(y) * @atomic a.n
end

function differences(f, x)
    map(eachindex(x)) do i
        h = zero(x)
        h[i] = 1e-6
        (f(x .+ h) - f(x .- h)) / 2e-6
    end
end
function thrown(f)
    try
        f()
    catch e
        return e
    end
    return nothing
end

@testset "`Threads.@threads`" begin
    x = [0.5 + 0.07 * i for i in 1:12]
    @testset "forward mode: $f" for f in (
        shared_read, in_place, captured_numbers, static_schedule, greedy_schedule,
        nested_loops, reduction, buffers, views, under_a_lock, read_variable,
        variable_of_an_iteration, x -> recursive(x, 3), unknown_body, negative_throws)
        g = differences(f, x)
        prep = DI.prepare_gradient(f, FWD, x)
        @test all(_ -> isapprox(DI.gradient(f, prep, FWD, x), g; rtol = 1e-6), 1:50)
        y, (dy,) = DI.value_and_pushforward(f, FWD, x, (x,))
        @test y ≈ f(x) && isapprox(dy, sum(g .* x); rtol = 1e-6)
    end

    @testset "reverse mode: $f" for f in (
        shared_read, in_place, captured_numbers, static_schedule, nested_loops, reduction,
        buffers, unknown_body, negative_throws, two_loops, sums_by_thread,
        products_by_thread, buffers_by_thread, constant_loop,
        captured_struct, overwritten_after, growing_vectors, own_entries, entries_in_calls,
        shifted_reads, two_writers, same_memory, linear_and_cartesian, slices,
        skipped_write, constant_entries, common_flag, copied_constants, only_flags)
        g = differences(f, x)
        prep = DI.prepare_gradient(f, REV, x)
        @test all(_ -> isapprox(DI.gradient(f, prep, REV, x), g; rtol = 1e-6), 1:50)
        y, dy = DI.value_and_gradient(f, prep, REV, x)
        @test y ≈ f(x) && isapprox(dy, g; rtol = 1e-6)
    end
    # A race does not always change the result: the decision is checked too
    @testset "which tasks share a shadow in reverse mode" begin
        function kinds(f)
            layout = DI.prepare_gradient(f, REV, x).adprep.plan.tape_layout
            slot = only(filter(s -> s.kind === :task_order, layout.slots))
            return first(slot.eltype.type.parameters)
        end
        used(f) = filter(!=(:none), [kinds(f)...])
        @test used(shared_read) == [:private, :shared]
        for f in (own_entries, entries_in_calls)
            @test all(==(:shared), used(f))
        end
        # Two tasks may read `x[1]`, or the same `x[k]` and `x[13 - k]`
        for f in (in_place, two_writers)
            @test first(used(f)) === :private
        end
        @test :private in used(linear_and_cartesian) && :private in used(slices)
        @test :private in used(common_flag)
        @test count(==(:private), used(skipped_write)) == 1
        # Read by a task and written by another one, seen through a view, or buffers used in turn
        for f in (shifted_reads, constant_entries, copied_constants, buffers_by_thread,
            sums_by_thread)
            @test kinds(f) === nothing
        end
    end
    @testset "reverse mode, large arrays" begin
        z = [sin(i) for i in 1:100_000]
        g = fill(z[1], length(z))
        g[1] += sum(z)
        prep = DI.prepare_gradient(shared_read, REV, z)
        @test all(
            _ -> isapprox(DI.gradient(shared_read, prep, REV, z), g; rtol = 1e-10), 1:20)
        prep = DI.prepare_gradient(heavy_reduction, REV, z)
        g = @. exp(z) * (sin(z) + cos(z))
        first_result = DI.gradient(heavy_reduction, prep, REV, z)
        @test first_result ≈ g
        # Rounded in the same way each time
        @test all(_ -> DI.gradient(heavy_reduction, prep, REV, z) == first_result, 1:20)
    end
    @testset "reverse mode, function in place" begin
        @test DI.jacobian(products!, zeros(12), REV, x) ≈
              DI.jacobian(products!, zeros(12), FWD, x)
    end

    @testset "fewer iterations than threads, and none: $(nameof(typeof(backend)))" for backend in (
        FWD, REV)
        @test DI.gradient(shared_read, backend, [3.0]) ≈ [6.0]
        @test DI.gradient(empty_loop, backend, [3.0]) ≈ [6.0]
    end

    @testset "second order" begin
        backend = DI.SecondOrder(FWD, FWD)
        @test DI.hessian(shared_read, backend, x) ≈
              DI.hessian(shared_read_serial, backend, x)
        @testset "forward over reverse: $f" for f in (
            shared_read, in_place, captured_numbers, buffers, nested_loops)
            mixed = DI.SecondOrder(FWD, REV)
            h, v = DI.hessian(f, backend, x), collect(1.0:12.0)
            @test DI.hessian(f, mixed, x) ≈ h
            @test only(DI.hvp(f, mixed, x, (v,))) ≈ h * v
        end
        @test_throws "reverse mode over forward mode" DI.hessian(
            shared_read, DI.SecondOrder(REV, FWD), x)
    end

    @testset "each iteration runs once" begin
        prep = DI.prepare_pushforward(counted, FWD, x, (x,))
        CALLS[] = 0
        @test only(DI.pushforward(counted, prep, FWD, x, (x,))) ≈ 2 * sum(abs2, x)
        @test CALLS[] == length(x)
        prep = DI.prepare_gradient(counted, REV, x)
        CALLS[] = 0
        @test DI.gradient(counted, prep, REV, x) ≈ 2 .* x
        @test CALLS[] == length(x)
    end

    @testset "exceptions" begin
        bad = [-1.0; x]
        prep = DI.prepare_pushforward(negative_throws, FWD, bad, (bad,))
        e = thrown(() -> DI.pushforward(negative_throws, prep, FWD, bad, (bad,)))
        @test typeof(e) === typeof(thrown(() -> negative_throws(bad)))
        @test occursin("negative", sprint(showerror, e))
        # The preparation is still good
        good = [1.0; x]
        @test only(DI.pushforward(negative_throws, prep, FWD, good, (good,))) ≈
              2 * negative_throws(good)

        prep = DI.prepare_gradient(negative_throws, REV, good)
        g = DI.gradient(negative_throws, prep, REV, good)
        e = thrown(() -> DI.gradient(negative_throws, prep, REV, bad))
        @test typeof(e) === typeof(thrown(() -> negative_throws(bad)))
        @test occursin("negative", sprint(showerror, e))
        @test DI.gradient(negative_throws, prep, REV, good) == g
    end

    @testset "a redefined function" begin
        m = Module()
        Core.eval(m, :(g(a) = a^2))
        Core.eval(m,
            quote
                function f(x)
                    y = similar(x)
                    Threads.@threads for i in eachindex(x)
                        y[i] = g(x[i])
                    end
                    return sum(y)
                end
            end)
        gradient(backend) = Base.invokelatest(DI.gradient, Core.eval(m, :f), backend, x)
        @test gradient(FWD) ≈ 2 .* x
        @test gradient(REV) ≈ 2 .* x
        Core.eval(m, :(g(a) = a^3))
        @test gradient(FWD) ≈ 3 .* x .^ 2
        @test gradient(REV) ≈ 3 .* x .^ 2
    end

    @testset "refused" begin
        @test_throws "assigns `s`" DI.gradient(assigned_variable, FWD, x)
        @test_throws ArgumentError DI.gradient(spawned, FWD, x)
        @test_throws "assigns `s`" DI.gradient(assigned_variable, REV, x)
        @test_throws "a task" DI.gradient(spawned, REV, x)
        # The reverse pass would need the order of the tasks
        for f in (under_a_lock, lock_in_a_function, hidden_lock)
            @test_throws "uses a `SpinLock`" DI.gradient(f, REV, x)
        end
        @test_throws "ReentrantLock" DI.gradient(reentrant_lock, REV, x)
        @test_throws "atomic read" DI.gradient(waits_for_its_turn, REV, x)
        @test_throws "uses a `OncePerThread`" DI.gradient(
            buffers_once_per_thread, REV, x)
        @test_throws "memory without derivative" DI.gradient(writes_global, REV, x)
        @test_throws ":greedy" DI.gradient(greedy_schedule, REV, x)
    end

    # Their derivative was lost: Julia does not write these updates as ordinary calls
    @testset "atomic updates: $(nameof(typeof(backend)))" for backend in (FWD, REV)
        @testset "$f" for f in (
            atomic_sum, atomic_field, atomic_swap, atomic_replace, atomic_sum_in_a_call,
            atomic_sum_in_a_loop, atomic_field_in_a_loop)
            @test_throws "atomic update" DI.gradient(f, backend, x)
        end
        @test DI.gradient(atomic_counter, backend, x) ≈ 2 * length(x) .* x
    end
end

end
