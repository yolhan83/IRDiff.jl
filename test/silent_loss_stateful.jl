# No silent loss of derivatives: foreign calls, stateful broadcasts, structured matrices, and pointer writes.
module SilentLossStatefulTests
include("helpers/silent.jl")

@testset "No silent loss of a derivative" begin
    @testset "Foreign calls: $f" for f in (foreign_number, foreign_pointer,
        foreign_shifted_pointer, foreign_array, llvm_array, bits)
        @test_throws ArgumentError DI.gradient(f, REV, copy(X))
        @test_throws ArgumentError DI.gradient(f, FWD, copy(X))
    end
    @testset "Rules of the user are found, even for small functions" begin
        for b in (REV, FWD)
            @test DI.derivative(x -> c_sin(x)^2, b, 0.5) ≈ 2 * sin(0.5) * cos(0.5)
        end
        @test DI.gradient(total_cube, REV, [1.0, 2.0]) ≈ [3.0, 12.0]
    end
    @testset "Foreign calls on constants" begin
        for f in (x -> (t = time(); sum(abs2, x) + 0 * t),
                x -> sum(M \ x), x -> sum(inv(M) * x),
                x -> logdet(cholesky(Symmetric(M))) * x[1]),
            b in (REV, FWD)

            @test check(f, b)
        end
    end
    @testset "Factorizations" begin
        both = (x -> logdet(cholesky(Symmetric(spd(x)))), x -> logdet(cholesky(spd(x))),
            x -> sum(cholesky(Symmetric(spd(x))).U), x -> sum(cholesky(Symmetric(spd(x))).L),
            x -> sum(cholesky(Symmetric(spd(x))) \ x), x -> det(cholesky(spd(x))),
            x -> sum(abs2, lu(spd(x)).U), x -> sum(abs2, lu(gaps(x) .+ M) \ x),
            x -> sum(abs2, lu(gaps(x) .+ M) \ (x * x')),
            x -> sum(abs2, ldiv!(lu(gaps(x) .+ M), 2 .* x)),
            x -> sum(abs2, ldiv!(cholesky(spd(x)), 2 .* x)))
        for f in both, b in (REV, FWD)
            @test check(f, b)
        end
        for f in (x -> sum(abs2, svdvals(gaps(x))),
                x -> sum(abs2, eigvals(Symmetric(gaps(x)))),
                x -> sum(abs2, eigen(Symmetric(gaps(x))).values), x -> logdet(lu(spd(x))),
                x -> abs2(eigen(Symmetric(gaps(x))).vectors[1, 2])),
            b in (REV, FWD)

            @test check(f, b)
        end
        @test check(x -> sum(svd(gaps(x)).S), REV)
    end
    @testset "Recursive types" begin
        for f in (tree, list), b in (REV, FWD)
            @test check(f, b)
        end
    end
    @testset "Accumulation in immutable structs" begin
        d = Pair2(zeros(2), ones(2))
        accumulate_tangent!(d, Pair2([1.0, 2.0], [3.0, 4.0]))
        @test d.a == [1, 2] && d.b == [4, 5]
        accumulate_tangent!(d, IRDiff.ChainRulesCore.Tangent{typeof(d)}(; b = [1.0, 1.0]))
        @test d.a == [1, 2] && d.b == [5, 6]
    end
    @testset "Buffer inside another object, used by each call" begin
        for b in (REV, FWD), w in (() -> [zeros(3)], () -> (zeros(3),))
            @test check(x -> with_buffer(through_buffer!, w(), x), b)
            @test check(x -> with_buffer(broadcast_buffer!, w(), x), b)
        end
    end
    @testset "Broadcasts over tuples" begin
        for f in TUPLE_BROADCASTS, b in (REV, FWD)
            @test check(f, b)
        end
    end
    @testset "Memory that a called function writes" begin
        for f in KNOWN_WRITES, b in (REV, FWD)
            @test check(written_by(f), b)
        end
        for f in RAW_WRITES
            @test_throws "cannot differentiate" DI.gradient(written_by(f), REV, X)
        end
        for f in FOREIGN_READS
            @test check(f, REV)
        end
    end
    @testset "Functions and arguments known when the program runs" begin
        for f in HIDDEN
            @test check(f, FWD)
            @test_throws "only known when the program runs" DI.gradient(f, REV, X)
        end
    end
    @testset "Rules of ChainRules that modify their arguments" begin
        for f in GIVEN_AWAY
            RULE_CALLS[] = 0
            @test check(f, REV) && RULE_CALLS[] > 0
        end
        for f in USED_ELSEWHERE
            RULE_CALLS[] = 0
            @test check(f, REV) && RULE_CALLS[] == 0
        end
        # One direction, then several from the same first values
        for f in (GIVEN_AWAY..., USED_ELSEWHERE..., x -> sum(square!(x .* 2) .* X),
            x -> (y = x .* 2; square!(y); sum(y .* X)), OVERWRITTEN_MATRICES...)
            @test check(f, FWD)
            @test DI.derivative(t -> f(X .+ t), FWD, 0.0)≈sum(finite_differences(f, X)) atol=1e-4
        end
        @test check(x -> sum(abs2, eigenvalues!(gaps(x))), REV)
        @test_throws "foreign call" DI.gradient(
            x -> (A = gaps(x); s = sum(abs2, A); s + sum(eigenvalues!(A))), REV, X)
        @test check(
            x -> (A = gaps(x); sum(product!(zeros(3, 3), A, A)) + sum(abs2, A)), REV)
        b = AutoIRDiff()
        @test_logs (:warn, r"uses the `rrule`.*@ignore_rules.*chainrules_warn = false") DI.gradient(
            only_result(warned!), b, X)
        @test_logs (
            :warn, r"does not use the `rrule`.*@ignore_rules.*chainrules_warn = false") DI.gradient(
            read_again(warned!), b, X)
        @test_logs DI.gradient(only_result(ignored!), b, X)
        @test_logs DI.gradient(read_again(ignored!), b, X)
        @test_logs DI.gradient(only_result(imported!), b, X)
    end
    @testset "Values kept by the task, in an `IdDict`" begin
        kept(x) = (task_local_storage(:silent_a, x[1]);
        task_local_storage(:silent_a)::Float64 *
        x[2])
        scoped(x) = task_local_storage(
            () -> 2 * task_local_storage(:silent_b)::Float64, :silent_b, x[1])
        for b in (REV, FWD), f in (kept, scoped)
            @test_throws ArgumentError DI.gradient(f, b, X)
        end
    end
    @testset "Values whose type is lost" begin
        @testset "Numbers in a `Vector{Any}`" for f in (
            x -> (v = Any[x[1], 2.0]; (v[1]::Float64)^2),
            x -> (v = Any[x[1], x[2]]; (v[2]::Float64)^2),
            x -> (v = Any[x[1], 3]; x[2] * (v[2]::Int)),
            x -> (v = Any[x[1], 2.0]; a = v[1]::Float64; v[1] = x[2]; a * (v[1]::Float64)))
            @test check(f, REV)
            @test check(f, FWD)
        end
        # The result of `ldiv!` is not used: Julia forgets its type
        @test check(x -> (y = x .* 2; ldiv!(lu(SPD), y); sum(abs2, y)), REV)
        @test check(
            x -> (y = x .* 2; ldiv!(cholesky(Symmetric(SPD)), y); sum(abs2, y)), REV)
        # A global that is not constant, read by the reverse pass too
        @test check(x -> sum(abs2, scale * x[1] .* x), REV)
        @test check(x -> sum(x) * (untyped::Float64), REV)
        @test_throws "Declare it `const`" DI.gradient(x -> sum(untyped_matrix * x), REV, X)
        @test_throws "concrete fields" DI.gradient(
            x -> (v = Any[x]; sum(v[1]::Vector{Float64})), REV, X)
        # The numbers of a mutable object have no cotangent of their own: they are lost with its shadow
        @testset "Mutable objects in untyped containers" for f in (
            x -> (v = Any[Ref(x[1]^2)]; (v[1]::Base.RefValue{Float64})[]),
            x -> (v = Any[(x[1], Ref(x[1]^2))];
            t = v[1]::Tuple{Float64,Base.RefValue{Float64}};
            t[1] + t[2][]),
            x -> (d = Dict{Symbol,Any}(:a => Ref(x[1]^2));
            (d[:a]::Base.RefValue{Float64})[]))
            @test_throws "concrete fields" DI.gradient(f, REV, X)
            @test check(f, FWD)
        end
        @test check(x -> (v = [Ref(x[1]^2)]; v[1][]), REV)
    end
    @testset "Atomic fields" for f in (
        x -> (a = Threads.Atomic{Float64}(0.0); a[] = x[1]; a[]^2),
        x -> (a = Threads.Atomic{Float64}(0.0); a[] = x[1]; s = a[]; a[] = x[2]; s * a[]),
        x -> (a = AtomicCounter(0.0); @atomic(a.v=x[1]); @atomic(a.v)^2))
        @test check(f, REV)
        @test check(f, FWD)
    end
end

mutable struct CountingCall
    n::Int
end
(c::CountingCall)(v) = (c.n += 1; c.n * v)
const CALL_COUNTER = Ref(0)
const GLOBAL_WEIGHTS = [1.0, 2.0, 3.0]

# The reverse pass must not call again a function with a state: it would use other numbers than the primal
@testset "Broadcast of a function with a state" begin
    x = [0.1, 0.2, 0.3]
    counters = [
        "Ref" => () -> (n = Ref(0); v -> (n[] += 1; n[] * v)),
        "mutable struct" => () -> (n = MyRef(0); v -> (n.val += 1; n.val * v)),
        "callable object" => () -> CountingCall(0),
        "array" => () -> (n = [0]; v -> (n[1] += 1; n[1] * v)),
        "global" => () -> (CALL_COUNTER[] = 0;
        v -> (CALL_COUNTER[] += 1;
        CALL_COUNTER[] *
        v))]
    @testset "$name" for (name, counter) in counters,
        backend in (AutoIRDiff(), AutoIRDiffForward())

        for f in (
            x -> sum(counter().(x)), x -> (y = similar(x); y .= counter().(x); sum(y)),
            x -> sum(counter().((x[1], x[2], x[3]))), x -> sum(broadcast(counter(), x)))
            y, g = DI.value_and_gradient(f, backend, x)
            @test y ≈ 1.4
            @test g ≈ [1.0, 2.0, 3.0]
        end
        @test DI.gradient(x -> sum(2 .* counter().(x) .+ x), backend, x) ≈ [3.0, 5.0, 7.0]
    end
    # Linear in `x`: the gradient must use the random numbers of the primal
    @testset "random numbers" for backend in (AutoIRDiff(), AutoIRDiffForward())
        for f in (x -> sum((v -> v * rand()).(x)), x -> sum(x .* rand.()),
            x -> (y = similar(x); y .= (v -> v * randn()).(x); sum(y)),
            x -> sum((v -> v * rand()).(@view x[1:2])))
            y, g = DI.value_and_gradient(f, backend, x)
            @test y ≈ g' * x
        end
    end
    @testset "global array overwritten after the broadcast" for backend in (
        AutoIRDiff(), AutoIRDiffForward())
        GLOBAL_WEIGHTS .= [1.0, 2.0, 3.0]
        f(x) = (y = ((v, i) -> v * GLOBAL_WEIGHTS[i]).(x, 1:3); GLOBAL_WEIGHTS .= 7; sum(y))
        @test DI.gradient(f, backend, x) ≈ [1.0, 2.0, 3.0]
    end
end

@testset "Structured matrices and a function with a state" begin
    x, u = [0.1, 0.2, 0.3], [1.0 1.0 1.0]
    counted() = (n = MyRef(0); v -> (n.val += 1; n.val * v))
    @testset "$name" for (name, matrix) in (
        "Diagonal" => Diagonal, "Symmetric" => x -> Symmetric(x * u),
        "Hermitian" => x -> Hermitian(x * u), "UpperTriangular" => x -> UpperTriangular(x *
                                                                                        u),
        "UnitLowerTriangular" => x -> UnitLowerTriangular(x * u))
        f(x) = sum(abs2, counted().(matrix(x)))
        in_place(x) = (y = x * u; y .= counted().(matrix(x)); sum(abs2, y))
        function dense(x)
            (n = MyRef(0); sum(abs2, (v -> (n.val += 1; n.val * (v + 1))).(matrix(x))))
        end
        in_same(x) = (y = matrix(copy(x)); y .= counted().(matrix(x)); sum(abs2, y))
        # Base refuses to store such values in the others, and in a `Symmetric` before Julia 1.14
        stores = matrix(x) isa Union{Diagonal,UpperTriangular} ||
                 matrix(x) isa Symmetric && VERSION >= v"1.14-"
        if !stores && matrix(x) isa Symmetric
            @test_throws ArgumentError in_same(x)
            for backend in (REV, FWD)
                @test_throws ArgumentError DI.gradient(in_same, backend, x)
            end
        end
        programs = stores ? (f, dense, in_place, in_same) : (f, dense, in_place)
        for g in programs, backend in (REV, FWD)
            y, dx = DI.value_and_gradient(g, backend, x)
            @test y ≈ g(x)
            @test dx≈finite_differences(g, x) atol=1e-5
        end
        # A full matrix, although each part is symmetric
        random(x) = sum((v -> v * rand()).(matrix(x)) .- (v -> v * 0.0).(matrix(x)))
        name == "UnitLowerTriangular" && continue
        for backend in (REV, FWD)
            y, dx = DI.value_and_gradient(random, backend, x)
            @test y ≈ dx' * x
        end
    end
end

@testset "Objects made without a value" begin
    fill_later!(s, v) = (s.v = v; nothing)
    for f in (x -> (s = Unset(); s.v = x[1]^2; (s.v::Float64) * x[2]),
        x -> (s = Unset();
        s.v = 0.0;
        for v in x
            s.v = (s.v::Float64) + v^2
        end;
        s.v::Float64),
        x -> (s = Unset(); s.v = x[1]^2; y = s.v::Float64; s.v = 3; y * (s.v::Int)),
        x -> (s = Unset();
        fill_later!(s, x[1]^2);
        y = s.v::Float64;
        fill_later!(s, x[2]);
        y * (s.v::Float64)),
        x -> (a::Float64 = 1.0; a = a + x[1]; sum(map(v -> v * a, x))),
        x -> (n::Int = 0; sum(map(v -> (n += 1; n * v), x))))
        @test check(f, REV)
        @test check(f, FWD)
    end
end

# Its result has no derivative, what it writes does
write_square!(i, y, x) = (y[i] = x[i]^2; nothing)
@testset "Functions called for what they write: $(typeof(backend))" for backend in (
    REV, FWD)
    @testset "result $r" for r in (nothing, 1, true)
        into(call) = x -> (y = zeros(3); call(i -> (y[i] = x[i]^2; r)); sum(abs2, y))
        for call in (
            g -> map(g, 1:3), g -> foreach(g, 1:3), g -> g.(1:3), g -> map(g, (1, 2, 3)),
            g -> map(g, [1 2; 3 1]), g -> map(g, 1:1:3))
            @test check(into(call), backend)
        end
        r === nothing && continue
        for call in (g -> sum(g, 1:3), g -> sum(g, [1, 2, 3]), g -> sum(g, 1:1:3),
            g -> maximum(g, 1:3), g -> count(i -> g(i) == 1, 1:3),
            g -> map!(g, zeros(Int, 3), 1:3), g -> (zeros(Int, 3) .= g.(1:3)))
            @test check(into(call), backend)
        end
    end
    @test check(x -> (y = zeros(3); write_square!.(1:3, Ref(y), Ref(x)); sum(y)), backend)
end

@testset "Sums of functions that give arrays" for f in (
    x -> sum(abs2, sum(v -> [v, v * x[1]], x)), x -> sum(abs2, sum(i -> [x[i], 1.0], 1:3)),
    x -> sum(abs2, sum(v -> [v v^2], x)),
    x -> sum(abs2, sum(v -> [v, v * x[1]], x; init = zeros(2))))
    @test check(f, REV)
    @test check(f, FWD)
end

# What a called function modifies
in_loop!(a, b) = (for i in 1:3
    a[1] += 1
    a = i == 1 ? b : a
end;
nothing)
in_list!(a, b) = (l = [a, b];
for v in l
    v[1] = 0
end;
nothing)
in_copy!(a, b) = (l = copy([a]); l[1][1] = 0; nothing)
in_dict!(a, b) = (d = Dict(1 => a); d[2] = b; d[2][1] = 0; nothing)
in_task!(a, b) = (wait(Threads.@spawn (a[1] = 0.0)); nothing)
only_reads(a, b) = (s = copy(a);
for i in 1:3
    s[i] += b[i]
    s = 2 .* s
end;
s)
reads_in_task(a, b) = fetch(Threads.@spawn sum(a))
@testset "Arguments that a function modifies" begin
    modified(f) = IRDiff._call_params(
        IRDiff.TypeRef(Tuple{typeof(f),Vector{Float64},Vector{Float64}}),
        IRDiff.IRDiffConfig(), Base.get_world_counter()).mutated
    @test modified(in_loop!) == [2, 3]
    @test modified(in_list!) == [2, 3]
    @test 2 in modified(in_copy!)
    @test 3 in modified(in_dict!)
    @test 2 in modified(in_task!)
    @test isempty(modified(only_reads))
    @test isempty(modified(reads_in_task))
end

@noinline copy_first!(r) = (r[1] = r[2]; nothing)
@testset "Writes through pointers and bits" begin
    # A constant buffer that the reverse of an earlier statement reads
    function written_buffer(write!, x)
        b, s = [1.0, 2.0, 3.0], 0.0
        for t in 1:3
            write!(b, t)
            s += dot(x, b)
        end
        return s
    end
    by_store!(b, t) = GC.@preserve b unsafe_store!(pointer(b), Float64(t))
    by_copy!(b, t) = unsafe_copyto!(b, 1, [t, 2.0t, 3.0], 1, 3)
    by_read!(b, t) = read!(IOBuffer(collect(reinterpret(UInt8, [t, 2.0t, 3.0]))), b)
    for write! in (by_store!, by_copy!, by_read!), b in (REV, FWD)
        @test check(x -> written_buffer(write!, x), b)
    end
    for f in (x -> (y = copy(x); r = reinterpret(Int64, y); r[1] = r[2]; sum(y)),
            x -> (y = copy(x); copy_first!(reinterpret(Int64, y)); sum(y))),
        b in (REV, FWD)

        @test_throws "through their bits" DI.gradient(f, b, X)
    end
    @test check(x -> sum(x) * (sum(reinterpret(UInt64, x)) > 0), REV)
    for b in (REV, FWD)
        @test_throws ArgumentError DI.gradient(
            x -> sum(fetch.([Threads.@spawn x[i]^2 for i in 1:3])), b, X)
    end
end

end # module
