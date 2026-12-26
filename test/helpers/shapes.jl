# Shared setup for program-shape matrix tests (every shape × mode × number type).
using IRDiff, LinearAlgebra, Test
import DifferentiationInterface as DI
using DifferentiationInterface: SecondOrder

const R, F = AutoIRDiff(), AutoIRDiffForward()
const FIRST = ["reverse" => R, "forward" => F]
const SECOND = ["forward over reverse" => SecondOrder(F, R),
    "reverse over forward" => SecondOrder(R, F),
    "forward over forward" => SecondOrder(F, F)]
const X = [0.3, 1.2, 0.7]

@noinline squares(x) = x .^ 2
@noinline fill_squares!(y, x) = (for i in eachindex(y)
    y[i] = x[i]^2
end;
y)
@noinline itself(x) = x
@noinline constant(x) = 3
@noinline next_value(x, i = 1) = i > length(x) ? nothing : (x[i], i + 1)
@noinline maybe_twice(x) = (
    x[1] > 5 ? nothing : (x[1]^2, 2), x[2] > 5 ? nothing : (x[2]^2, 3))
@noinline variadic(a, bs...) = a * bs[1] + length(bs)
struct Point{T}
    a::T
    v::Vector{T}
end

mutable struct Shared{T}
    a::T
    v::Vector{T}
    w::Vector{T}
end

const SHAPES = [
    "vector of a number and a constant" => x -> (v = [x[1], 1]; v[1] * v[2] * x[2]^2),
    "tuple of a number and a constant" => x -> (t = (x[1], 1); (t[1]^2 + t[2]) * x[3]),
    "matrix with constants" => x -> sum(abs2, [x[1] 1; 2 x[2]]) * x[3],
    "ifelse" => x -> ifelse(x[1] > 0, x[2]^2 * x[1], x[3]) +
                     ifelse(x[1] > 1, x[1], 2) * x[3],
    "call whose result is ignored" => x -> (y = similar(x);
    fill_squares!(y, x);
    y[1] * y[2] + y[3]),
    "call that returns its argument" => x -> (y = itself(x); y[1] * x[2] * y[3]),
    "call that returns a constant" => x -> constant(x) * x[1]^2 * x[2],
    "variable number of arguments" => x -> variadic(x[1], x[2]^2, x[3], 1),
    "broadcast of tuples with integers" => x -> sum((x[1], 1) .* (x[2]^2, 2)) * x[3],
    "broadcast" => x -> sum(tanh.(x .* x[1]) .* x .+ 1),
    "broadcast in place" => x -> (y = copy(x); y .*= x[1]; y .+= x .^ 2; sum(abs2, y)),
    "loop with a carried array" => x -> (y = x;
    for i in 1:2
        y = y .* x[i]
    end;
    sum(y)),
    "while" => x -> (y = x[1];
    while y < 10
        y = 2y + x[2]^2
    end;
    y * x[3]),
    "break" => x -> (s = zero(x[1]);
    for v in x
        v > 1 && break
        s += v^3
    end;
    s * x[2]),
    "views of views" => x -> (w = [x; squares(x)];
    v = view(view(w, 2:6), 2:4);
    v .*= x[1];
    v[1] * w[4] + sum(w)),
    "growing vector" => x -> (v = [x[1]];
    for i in 1:5
        push!(v, v[i] * x[2])
    end;
    pop!(v) * v[2]),
    "nested arrays" => x -> (v = [x .* 2]; push!(v, v[1] .* x[1]); sum(sum, v)),
    "function that returns `nothing` or a tuple" => x -> (s = zero(x[1]);
    n = next_value(x);
    while n !== nothing
        s += n[1]^2 * x[1]
        n = next_value(x, n[2])
    end;
    s),
    "Dict" => x -> (d = Dict(1 => x[1], 2 => x[2]);
    d[3] = d[1] * x[3];
    d[1] = d[3]^2;
    sum(values(d)) * d[2]),
    "Dict of arrays" => x -> (d = Dict(:a => x .* 2);
    d[:b] = d[:a] .* x[1];
    sum(sum, values(d))),
    "mergewith" => x -> (d = mergewith(*, Dict(1 => x[1], 2 => x[2]), Dict(1 => x[3]^2));
    mergewith!(+, d, Dict(2 => x[1]^2));
    d[1] * d[2]),
    "struct" => x -> (p = Point(x[1]^2, x .* x[2]); p.a * p.v[3] + p.v[1]),
    "closure" => x -> (a = x[1]; sum(map(t -> t^2 * a, x))),
    "assigned in one branch" => x -> (b = x[1] > 0;
    b && (w = (x[1] * x[2], 1));
    b ? w[1]^2 : x[3]),
    "deepcopy" => x -> (y = deepcopy(x .* x[1]); y[1] *= 2; sum(abs2, y)),
    "deepcopy of shared arrays" => x -> (v = x .^ 2;
    w = deepcopy([v, v]);
    w[1][1] *= x[2];
    sum(w[2]) * w[1][1] + v[1]),
    "deepcopy of a mutable struct" => x -> (v = x .^ 2;
    c = deepcopy(Shared(x[1], v, v));
    c.v[1] *= 3;
    c.a *= 2;
    c.a * c.w[1] + sum(c.v) + v[1]),
    "concatenation of numbers and arrays" => x -> sum(abs2, vcat(x, 2, x[1])) +
                                                  sum(hcat(x[2], [x[3] 1]) .^ 3),
    "broadcast of several functions" => x -> sum(sin.(x) .* exp.(x) .+ x .^ 2),
    "indices computed from the loop" => x -> (s = zero(x[1]);
    for i in 1:(length(x) - 1)
        @inbounds s += 100 * (x[i + 1] - x[i]^2)^2 + (1 - x[i])^2
    end;
    s),
    "loop with a step, nested" => x -> (y = copy(x);
    for i in 3:-2:1, j in 1:2
        y[i] = sin(y[i]) * x[j]
    end;
    sum(abs2, y)),
    "cholesky" => x -> (C = cholesky(Symmetric(x * x' + I));
    logdet(C) + sum(C \ x) + sum(abs2, C.L \ x)),
    "lu" => x -> (L = lu(x * x' + I + [0 1 0; 0 0 1; 0 0 0]);
    det(L) * sum(L \ x) + sum(L' \ x)),
    "mod and rem" => x -> mod(3x[1]^2, 2) * x[2] + rem(7x[3]^2, x[2])
]

function fd_gradient(f, x, h)
    map(eachindex(x)) do i
        e = zero(x)
        e[i] = h
        (f(x + e) - f(x - e)) / 2h
    end
end
function fd_hessian(f, x, h)
    stack(map(eachindex(x)) do i
        e = zero(x)
        e[i] = h
        (fd_gradient(f, x + e, h) - fd_gradient(f, x - e, h)) / 2h
    end)
end

# The same buffers are used twice, at two points
function check_gradient(f, backend, x, tol)
    prep = DI.prepare_gradient(f, backend, x)
    for y in (x, x .+ 1 // 16)
        g = DI.gradient(f, prep, backend, y)
        eltype(g) === eltype(x) || return false
        isapprox(g, fd_gradient(f, big.(y), big"1e-20"); rtol = tol) || return false
    end
    return true
end
