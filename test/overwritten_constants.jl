# The reverse of `y = x .* c` reads the constant array `c`: the program may have overwritten it in the meantime
module OverwrittenConstantTests

using IRDiff, LinearAlgebra, Test
import DifferentiationInterface as DI

const F, R = AutoIRDiffForward(), AutoIRDiff()

struct W{K,T}
    k::K
    c::T
end
(q::W)(x) = sum(abs2, q.k(x, copy(q.c)))
struct V{K,T}
    k::K
    c::T
end
(q::V)(x) = sum(abs2, q.k(x, q.c))
@noinline broadcast_copy(a, b) = (c = b .+ 0; y = a .* c; c .= 0; y)
inlined_copy(a, b) = (c = b .+ 0; y = a .* c; c .= 0; y)
const C = [1.0, 2.0]
@noinline copy_then_broadcast(a, b) = (c = copy(b); y = a .* c; c .= 0; y)
@noinline copy_then_fill(a, b) = (c = copy(b); y = a .* c; fill!(c, 0.0); y)
@noinline zap!(c) = (c .= 0; nothing)
@noinline mulzap!(x, c) = (y = x .* c; c .+= 1; y)
mutable struct St
    a::Float64
    v::Vector{Float64}
end
@noinline usest(x, s) = x .* s.v .* s.a

# Globals
const K, PAIR, IDX = zeros(2), (zeros(2), zeros(2)), zeros(Int, 2)
typed::Vector{Float64} = zeros(2)
factor::Float64 = 0.0
@noinline zap_global!() = (K .= 2.0; nothing)
@noinline the_global() = K
@noinline read_then_add!(x, a) = (s = sum(K .* x); K .+= a; s)
@noinline read_global(x) = sum(K .* x .^ 2)
@noinline fill_and_read(x, i) = (K .= i; sum(K .* x .^ 2))
@noinline pick(x, i) = sum(abs2, x[i])
@noinline order!(i, x) = (sortperm!(i, x; rev = true); nothing)
const CASES = ["copy in a function" => V(broadcast_copy, C),
    "copy in an inlined function" => V(inlined_copy, C),
    "`copy`" => V(copy_then_broadcast, C), "`copy`, `fill!`" => V(copy_then_fill, C),
    "fillbc" => x -> (c = C .+ 0; y = x .* c; c .= 0; sum(abs2, y)),
    "fill!" => x -> (c = C .+ 0; y = x .* c; fill!(c, 0.0); sum(abs2, y)),
    "loopset" => x -> (c = C .+ 0;
    y = x .* c;
    for i in 1:2
        c[i] = 0
    end;
    sum(abs2, y)),
    "c.*=2" => x -> (c = C .+ 0; y = x .* c; c .*= 2; sum(abs2, y .* c)),
    "scalar" => x -> (c = C .+ 0;
    s = 0.0;
    for i in 1:2
        s += x[i] * c[i]
    end;
    c .= 0;
    s^2),
    "copyto" => x -> (c = C .+ 0; y = x .* c; copyto!(c, [7.0, 7]); sum(abs2, y .* c)),
    "outer" => x -> (c = C .+ 0; A = x * c'; c .= 0; sum(abs2, A)),
    "matmul" => x -> (A = [1.0 2; 3 4] .+ 0; y = A * x; A .= 0; sum(abs2, y)),
    "mul!" => x -> (A = [1.0 2; 3 4] .+ 0;
    B = A .+ 0;
    y = A * x;
    mul!(A, B, B);
    z = A * y;
    sum(
        abs2, z)),
    "inloop" => x -> (c = zeros(2);
    s = 0.0;
    for k in 1:3
        c .= k
        s += sum(abs2, x .* c)
    end;
    s),
    "inloop2" => x -> (c = zeros(2);
    y = x;
    for k in 1:3
        for i in 1:2
            c[i] = k + i
        end
        y = y .* c
    end;
    sum(abs2, y)),
    "while" => x -> (c = ones(2);
    y = x;
    while y[1] < 50
        c .+= 1
        y = y .* c
    end;
    sum(abs2, y)),
    "branch" => x -> (c = ones(2);
    y = x .* c;
    if x[1] > 0
        c .= 5
    end;
    z = y .* c;
    sum(abs2, z)),
    "call" => x -> (c = C .+ 0; y = x .* c; zap!(c); sum(abs2, y)),
    "callact" => x -> (c = C .+ 0; y = mulzap!(x, c); z = y .* c; c .= 0; sum(abs2, z)),
    "view" => x -> (c = [1.0, 2, 3, 4]; y = x .* view(c, 2:3); c[2:3] .= 0; sum(abs2, y)),
    "push" => x -> (c = [1.0, 2];
    y = x .* c;
    push!(c, 3.0);
    pop!(c);
    pop!(c);
    push!(
        c, 9.0);
    sum(abs2, y .* c)),
    "resize" => x -> (c = [1.0, 2];
    y = x .* c;
    empty!(c);
    append!(c, [5.0, 6]);
    sum(
        abs2, y .* c)),
    "int" => x -> (p = [2, 1]; y = x[p]; p .= 1; z = x[p]; sum(abs2, y .* z)),
    "struct" => x -> (s = St(2.0, [1.0, 2]);
    y = usest(x, s);
    s.a = 0.0;
    s.v[1] = 7;
    z = usest(
        y, s);
    s.a = 3.0;
    sum(abs2, z .+ y)),
    "vecvec" => x -> (vs = [[1.0, 2], [3.0, 4]];
    y = x .* vs[1];
    vs[1] .= 0;
    vs[2] = [
        1.0, 1];
    sum(abs2, y .* vs[2])),
    "vecvec, then an active value" => x -> (vs = [[1.0, 2], [3.0, 4]];
    y = x .* vs[1];
    vs[1] .= 0;
    vs[1][2] = x[1];
    vs[2] = [1.0, 1];
    sum(abs2, y .* vs[2] .* vs[1])),
    "struct, then an active value" => x -> (s = St(2.0, [1.0, 2]);
    y = usest(x, s);
    s.a = x[2];
    s.v[1] = x[1];
    sum(abs2, usest(y, s) .+ y)),
    "capture" => W((x, b) -> (y = x .* b; b .= 0; y), C),
    "solve" => x -> (A = [3.0 1; 1 4] .+ 0; y = A \ x; A .= 0; sum(abs2, y)),
    "big" => x -> (c = big.(C); y = x .* c; c .= 0; Float64(sum(abs2, y))),
    "element that becomes active" => x -> (c = [1.0, 2];
    y = x .* c;
    c[1] = 0;
    c[2] = x[1];
    sum(
        abs2, y .* c)),
    "dict" => x -> (d = Dict(1 => 2.0); y = x .* d[1]; d[1] = 5.0; sum(abs2, y .* d[1])),
    "power" => x -> (p = [2, 3]; y = x .^ p; p .= 1; sum(y)),
    "global" => x -> (K .= 0.5; s = sum(K .* x .^ 2); K .= 2.0; s),
    "global, one element" => x -> (K .= 0.5; s = sum(K .* x .^ 2); K[2] = 7.0; s),
    "global, in a loop" => x -> (s = 0.0;
    for i in 1:3
        K .= i
        s += sum(K .* x .^ 2)
    end;
    s),
    "global, in a tuple" => x -> (PAIR[1] .= 0.5;
    s = sum(PAIR[1] .* x .^ 2);
    PAIR[1] .= 2.0;
    s),
    "global, written by a function" => x -> (K .= 0.5; s = sum(K .* x .^ 2); zap_global!(); s),
    "global, read by a function" => x -> (K .= 0.5; s = read_global(x); K .= 2.0; s),
    "global, returned by a function" => x -> (K .= 0.5;
    s = sum(the_global() .* x .^ 2);
    k = the_global();
    k .= 2.0;
    s),
    "global, read and written by a function" => x -> fill_and_read(x, 1) *
                                                     fill_and_read(x, 3),
    "global with a type" => x -> (typed .= 0.5;
    s = sum(typed .* x .^ 2);
    typed .= 2.0;
    s),
    "number in a global" => x -> (global factor = 0.5;
    s = factor * sum(abs2, x);
    global factor = 2.0;
    s),
    "global indices" => x -> (IDX .= (2, 1);
    s = sum(abs2, x[IDX] .* (1.0, 3.0));
    IDX .= 1;
    s),
    "view by global indices" => x -> (IDX .= (2, 1);
    s = sum(abs2, view(x, IDX) .* (1.0, 3.0));
    IDX .= 1;
    s),
    "write at global indices" => x -> (IDX .= (2, 1);
    z = zeros(2);
    z[IDX] = x;
    s = sum(abs2, z .* (1.0, 3.0));
    IDX .= 1;
    s),
    "global, multiplied by a number" => x -> (K .= 0.5;
    s = sum(K .* x .^ 2);
    K .= K .* 0.5;
    s * sum(K .* x)),
    "indices, written by a function" => x -> (i = [2, 1]; s = pick(x, i) * x[1]; zap!(i); s),
    "indices, sorted by a function" => x -> (i = [1, 2];
    order!(i, x);
    s = sum(abs2, x[i] .* (1.0, 3.0));
    zap!(i);
    s)]

@testset "Constant memory overwritten after its use" begin
    x = [1.0, 2.0]
    @testset "$name" for (name, f) in CASES
        g = DI.gradient(f, F, x)
        @test DI.gradient(f, R, x) ≈ g
        @test DI.gradient(f, AutoIRDiff(checkpointing = Revolve(2)), x) ≈ g
        # Two reverse passes for one forward pass
        @test DI.jacobian(z -> [f(z), 2f(z)], R, x) ≈ [g'; 2g']
        H = DI.hessian(f, F, x)
        @test DI.hessian(f, DI.SecondOrder(F, R), x)≈H atol=1e-10
        # Two directions at once
        @test stack(DI.hvp(f, DI.SecondOrder(F, R), x, ([1.0, 0.0], [0.0, 1.0])))≈H atol=1e-10
    end
    @testset "The globals are left as the function leaves them" begin
        f(x) = (K .= 0.5; s = sum(K .* x); K .= 2.0; s)
        @test DI.gradient(f, R, x) ≈ [0.5, 0.5]
        @test K == [2.0, 2.0]
        g(x) = (K .= 0.5; read_then_add!(x, 3.0))
        @test DI.gradient(g, R, x) ≈ [0.5, 0.5]
        @test K == [3.5, 3.5]
        # A broadcast of constants on a global that the reverse does not read
        h(x) = (K .= K .* 0.5; sum(x))
        K .= 1.0
        @test DI.gradient(h, R, x) ≈ [1.0, 1.0]
        @test K == [0.5, 0.5]
    end
    @testset "Indices in a `DI.Cache`" begin
        f(x, i) = (i .= (2, 1); s = sum(abs2, x[i] .* (1.0, 3.0)); i .= 1; s)
        @test DI.gradient(f, R, x, DI.Cache([0, 0])) ≈ [18.0, 4.0]
    end
end

end # module
