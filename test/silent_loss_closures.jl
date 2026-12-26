# Boxed closure variables, union returns, mutable return values, and loop exits.
module SilentLossClosuresTests
include("helpers/silent.jl")

@noinline boxed_counter() = (n = 0; v -> (n += 1; n * v))
sum_of_calls(f, x) = (s = 0.0;
for v in x
    s += f(v)
end;
s)
mutable struct WithContents
    contents::Float64
end
# Julia does not know the type of a variable that a closure assigns: IRDiff finds it (`boxes.jl`)
@testset "Variables that a closure assigns" begin
    @testset "$name" for (name, f) in (
            "counter" => x -> (n = 0; sum(map(v -> (n += 1; n * v), x))),
            "counter, broadcast" => x -> (n = 0; sum((v -> (n += 1; n * v)).(x))),
            "counter, in place" => x -> (n = 0; y = zero(x); y .= (v -> (n += 1; n * v)).(x); sum(y)),
            "counter, Diagonal" => x -> (n = 0;
            sum(
                abs2, (v -> (n += 1; n * v)).(Diagonal(x)))),
            "sum" => x -> (s = 0.0; foreach(v -> (s += v^2), x); s),
            "sum in a sum" => x -> (c = 0.0; t = sum(v -> (c += v; c * v), x); t + c),
            "assigned before the closure" => x -> (a = 1.0;
            a = a + x[1];
            sum(map(
                v -> v * a, x))),
            "assigned in a branch" => x -> (a = x[1];
            if a < 1
                a = 2a
            end;
            sum(map(v -> v * a, x))),
            "same name outside" => x -> (r = map(v -> (s = v^2; s * 2), x); s = sum(r); s),
            "Int then Float64" => x -> (s = 0; foreach(v -> (s += v^2), x); s),
            "nothing then Float64" => x -> (m = nothing;
            foreach(v -> (m = m === nothing ? v : m * v), x);
            m::Float64),
            "array" => x -> (u = copy(x); g = () -> (u = 2 .* u); g(); g(); sum(abs2, u)),
            "tuple" => x -> (p = (0.0, 0);
            foreach(v -> (p = (p[1] + v^2, p[2] + 1)), x);
            p[1] *
            p[2]),
            "nested closures" => x -> (s = 0.0;
            foreach(
                v -> foreach(w -> (s += v * w), x), x);
            s),
            "variables that depend on each other" => x -> (a = x[1];
            b = 1.0;
            c = 1.0;
            f = () -> (a = a * 2);
            g = () -> (b = a + 1);
            h = () -> (c = b * a);
            f();
            g();
            h();
            f();
            g();
            h();
            c),
            "made by another function" => x -> sum_of_calls(boxed_counter(), x),
            "a field with the same name" => x -> (n = 0;
            m = WithContents(2.0);
            foreach(v -> (n += 1), x);
            Core.setfield!(m, :contents, x[1]^2);
            Core.getfield(m, :contents) * n),
            # A new type at each call: the search stops
            "types without end" => x -> (n = 1;
            g = () -> (n = (n, 1));
            g();
            g();
            g();
            sum(x) * (n isa Tuple ? 2.0 : 1.0)),
            "elements that write" => x -> (dU = zeros(3);
            s = 0.0;
            map(1:3) do e
                f = x[e]^2
                s = max(s, f)
                dU[e] += f
                dU[mod1(e + 1, 3)] -= f / 2
                nothing
            end;
            sum(abs2, dU) + s)), backend in (REV, FWD)
        y, dx = DI.value_and_gradient(f, backend, copy(X))
        @test y ≈ f(X)
        @test dx≈finite_differences(f, X) atol=1e-5
    end
    # Julia computes all the elements when it does not know their type
    @testset "boxed counter and captured number, $(typeof(array(X)))" for array in (
            x -> Bidiagonal(x, x[1:2], :U), x -> UpperTriangular(x * x'), x -> Symmetric(x *
                                                                                         x')),
        backend in (REV, FWD)

        f(x) = (n = 0; a = x[1]; sum((v -> (n += 1; n * v * a)).(array(x))))
        y, dx = DI.value_and_gradient(f, backend, X)
        @test y ≈ f(X)
        @test dx≈finite_differences(f, X) atol=1e-5
    end
    # A counter and a derivative of its own
    @testset "forward, counter and captured number, $(typeof(array(X)))" for array in (
        Diagonal, x -> Bidiagonal(x, x[1:2], :U), x -> UpperTriangular(x * x'))
        f(x) = (n = Ref(0); a = x[1]; sum((v -> (n[] += 1; n[] * v * a)).(array(x))))
        y, dx = DI.value_and_gradient(f, FWD, X)
        @test y ≈ f(X)
        @test dx≈finite_differences(f, X) atol=1e-5
    end
    # In reverse mode, the loop over all the elements would not make the calls of Julia
    @testset "refused, counter and captured number, $(typeof(array(X)))" for array in (
        Diagonal, x -> Bidiagonal(x, x[1:2], :U), x -> UpperTriangular(x * x'))
        for f in (
            x -> (n = Ref(0); a = x[1]; sum((v -> (n[] += 1; n[] * v * a)).(array(x)))),
            x -> (n = Ref(0);
            a = x[1];
            y = copy(array(x));
            y .= (v -> (n[] += 1;
            n[] * v *
            a)).(y);
            sum(y)))
            err = @test_throws ArgumentError DI.gradient(f, REV, X)
            @test occursin("modifies memory, such as a counter", err.value.msg)
        end
        # Without a counter, nothing is refused
        @test check(x -> (a = x[1]; sum((v -> v * a).(array(x)))), REV)
    end
    @testset "forward, counter, in place, $(typeof(array(X)))" for array in (
        Diagonal, x -> Bidiagonal(x, x[1:2], :U), x -> UpperTriangular(x * x'),
        x -> MVector{3}(x[1], x[2], x[3]))
        @test check(
            x -> (n = Ref(0);
            a = x[1];
            y = copy(array(x));
            y .= (v -> (n[] += 1;
            n[] * v *
            a)).(array(x));
            sum(y)),
            FWD)
    end
    @testset "refused, counter, sparse matrix" for backend in (REV, FWD),
        apply in (
            (g, A) -> sum(g.(A)), (g, A) -> sum(g, A), (g, A) -> mapreduce(g, +, A),
            (g, A) -> sum(abs2, sum(g, A; dims = 1)), (g, A) -> maximum(g, A), (g, A) -> prod(
                g, A))

        function f(x)
            (n = Ref(0);
            a = x[1];
            apply(
                v -> (n[] += 1; n[] * v * a), sparse([1, 2, 3], [2, 1, 3], x)))
        end
        @test_throws ArgumentError DI.gradient(f, backend, X)
    end
    # Base calls the function before the reduction. The products are large: the tolerance is relative.
    close_to_differences(f, backend) = isapprox(
        DI.gradient(f, backend, copy(X)), finite_differences(f, X); rtol = 1e-6)
    @testset "counter, reduction over `dims`" for backend in (REV, FWD),
        reduce in (sum, prod, maximum, minimum), d in (1, 2, (1, 2))

        @test close_to_differences(
            x -> (n = Ref(0);
            sum(abs2,
                reduce(v -> (n[] += 1; n[] * v),
                    [x[1] x[2] x[3]; x[2]^2 x[1] 2x[1]]; dims = d))),
            backend)
    end
    # LinearAlgebra reduces the parent of a transposed matrix, in the order of its elements
    @testset "counter, transposed matrix" for backend in (REV, FWD),
        reduce in (sum, prod, maximum, minimum),
        flip in (adjoint, transpose, A -> A isa Vector ? A : PermutedDimsArray(A, (2, 1)))

        m(x) = flip([x[1] x[2] x[3]; x[2]^2 x[1] 2x[1]])
        counter() = (n = Ref(0); v -> (n[] += 1; n[] * v))
        @test close_to_differences(x -> reduce(counter(), m(x)), backend)
        for d in (1, 2, (1, 2), 3)
            @test close_to_differences(
                x -> sum(abs2, reduce(counter(), m(x); dims = d)), backend)
        end
        @test close_to_differences(
            x -> sum(abs2, reduce(counter(), flip(x .^ 2); dims = 2)), backend)
    end
    @testset "transposed complex matrix" for backend in (REV, FWD),
        flip in (adjoint, transpose)

        function z(x)
            flip([complex(x[1], x[2]) complex(x[3], x[1]);
                  complex(x[2], 1.0) complex(x[1], x[3])])
        end
        @test close_to_differences(x -> mapreduce(v -> real(v) * imag(v), +, z(x)), backend)
        counted(x) = (n = Ref(0); sum(v -> (n[] += 1; n[] * (real(v) + 2imag(v))), z(x)))
        @test close_to_differences(counted, backend)
    end
    @testset "counter, several arrays with a structure" begin
        two(x) = (n = Ref(0);
        D = Diagonal(x);
        y = copy(D);
        map!(
            (v, w) -> (n[] += 1; n[] * v * w), y, D, D);
        sum(y))
        @test check(two, REV)
        @test_throws ArgumentError DI.gradient(two, FWD, X)
        one(x) = (n = Ref(0);
        sum(map(
            v -> (n[] += 1; n[] * v), sparse([1, 2, 3], [2, 1, 3], x))))
        @test_throws ArgumentError DI.gradient(one, REV, X)
        @test check(one, FWD)
    end
    # Not all the writes are known: forward mode still works, and reverse mode must not give another result
    hidden(x) = (n = 0; g = v -> (n = v * 1.0; n); Any[g][1](x[1]); n + x[2])
    @test check(hidden, FWD)
    @test_throws ArgumentError DI.gradient(hidden, REV, X)
    never(x) = (n = 1.0; g = () -> (n = "a"); n += x[1]; sum(map(v -> v * n, x)))
    @test check(never, FWD)
    @test_throws ArgumentError DI.gradient(never, REV, X)
end

@testset "a number or an array" begin
    choose(k) = k == 1 ? (:) : k == 2 ? 2 : k == 3 ? (1:2) : [1, 3]
    pick = Ref(1)
    @testset "index of type $(typeof(choose(k)))" for k in 1:4, backend in (REV, FWD)
        pick[] = k
        @test check(x -> sum(x[choose(pick[])]) * x[1], backend)
        @test check(
            x -> (i = pick[] == k ? choose(pick[]) : 1; sum(abs2, (x * x')[i, 1])), backend)
    end
    pick[] = 2
    @test check(x -> (i = pick[] == 1 ? (:) : 2; sum(x[i])), REV)
    @test check(x -> (s = 0.0;
        for k in 1:3
            i = k == 2 ? (:) : k
            s += k * sum(x[i])^2
        end;
        s), REV)
    # Base chooses the index of the first slice this way
    @test check(x -> sum(abs2, mapslices(sum, x * x'; dims = 1)), REV)
    @test check(x -> (a = x[2]; sum(abs2, mapslices(v -> v[1] * a, x * x'; dims = 2))), REV)
end

# Only the caller uses the object: the function that creates it takes back the cotangents of its numbers
mutable struct Mutable
    a::Float64
    b::NTuple{2,Float64}
end
@noinline new_ref(x) = Ref(2x[1])
@noinline new_mutable(x) = Mutable(x[1] * x[2], (3x[2], x[3]^2))
@noinline new_static(x) = MVector{3}(2x[1], x[2]^2, x[3])
@noinline new_either(x) = x[1] > 0 ? Ref(x[1] * x[2]) : Ref(x[3])
@testset "mutable object returned by a function" begin
    for f in (x -> new_ref(x)[]^2, x -> (m = new_mutable(x); m.a * m.b[1] + m.b[2]),
        x -> sum(abs2, new_static(x)),
        x -> sum(abs2, map(v -> 2v, MVector{3}(x[1], x[2], x[3]))), x -> new_either(x)[]^2,
        x -> (s = 0.0;
        for _ in 1:3
            r = new_ref(x)
            r[] *= x[2]
            s += r[]
        end;
        s))
        @test check(f, REV)
        @test check(f, FWD)
    end
end

# A `break` inside an `if` that other code of the iteration follows: the reverse pass used to run this code for the last
# iteration too
const COLUMNS = [1, 2, 3, 5]
function break_in_if(x)
    s = 0.0
    for c in 1:3
        k = COLUMNS[c]
        while true
            if k < 99
                k < COLUMNS[c + 1] || break
                v = x[k]
            else
                v = 2x[k]
            end
            k += 1
            s += v^2
        end
    end
    return s
end
function break_and_continue(x)
    s, k = 0.0, 0
    while true
        k += 1
        if isodd(k)
            k > 4 && break
            x[k] > 1.9 && continue
            v = x[k]
        else
            k > 4 && break
            v = 2x[k]
        end
        s += v^2
    end
    return s
end
function break_with_mutation(x)
    y, k = copy(x), 0
    while true
        k += 1
        if k > 1
            if k == 4
                y[1] *= 2
                break
            end
            y[k] *= y[k - 1]
        end
        y[k] = y[k]^2
    end
    return sum(y)
end
function return_in_loop(x)
    s, n = x[1], 0
    while true
        n += 1
        if s < 3
            n > 6 && break
            s = s * 1.5 + x[3]
        elseif s < 50
            s = s * s
        else
            return s * x[4]
        end
        s += sin(x[4])
    end
    return s^2
end
@testset "Exit from a loop inside an if" begin
    x = [0.6, 1.5, 2.0, 0.7]
    for f in (break_in_if, break_and_continue, break_with_mutation, return_in_loop),
        b in (REV, FWD)

        @test check(f, b, x)
    end
    for f in (break_in_if, break_and_continue)
        H = DI.hessian(f, DI.SecondOrder(FWD, REV), x)
        @test H ≈ DI.hessian(f, DI.SecondOrder(FWD, FWD), x)
    end
end

# Julia sorts numbers as integers with the same bits from 11 elements on
end # module
