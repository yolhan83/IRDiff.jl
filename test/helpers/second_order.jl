
using IRDiff, ForwardDiff, LinearAlgebra, Test
import DifferentiationInterface as DI
using DifferentiationInterface: SecondOrder, AutoForwardDiff

const A = [1.0 2 3 4; 0 1 5 1; 2 2 1 0; 1 1 1 3]
const X = [0.3, 1.2, 0.7, 0.9]
const V = [1.0, -1.0, 0.5, 2.0]

function in_place(x)
    y = similar(x)
    for i in eachindex(x)
        y[i] = x[i]^2 * x[end]
    end
    return sum(y)
end
function while_loop(x)
    y = x[1]
    while y < 10
        y = y * 1.5 + x[2]^2
    end
    return y * x[3]
end
function iterated(x)
    s = x
    for _ in 1:5
        s = sin(s) * x
    end
    return s
end

const FUNCTIONS = [
    "broadcast" => x -> sum(sin.(x) .* x) + x[1] * x[2],
    "loop" => x -> (s = 0.0;
    for i in eachindex(x)
        s += x[i]^3 * x[1]
    end;
    s),
    "branch" => x -> x[1] > 0 ? exp(x[1] * x[2]) : sum(abs2, x),
    "linear algebra" => x -> dot(x, A * x) * sum(x),
    "in place" => in_place,
    "logsumexp" => x -> log(sum(exp.(x))),
    "while" => while_loop,
    "nested arrays, push!" => x -> (v = [x .* 2]; push!(v, v[1] .* x[1]); sum(sum, v))
]

const F, R, D = AutoIRDiffForward(), AutoIRDiff(), AutoForwardDiff()
const BACKENDS = [
    "reverse" => R, "forward" => F,
    "forward over reverse" => SecondOrder(F, R), "forward over forward" => SecondOrder(F, F),
    "reverse over forward" => SecondOrder(R, F),
    "ForwardDiff over reverse" => SecondOrder(D, R), "ForwardDiff over forward" => SecondOrder(
        D, F),
    "forward over ForwardDiff" => SecondOrder(F, D), "reverse over ForwardDiff" => SecondOrder(
        R, D)
]

# A derivative inside a loss, as in physics-informed networks
network(t, w) = sum(w[1:2] .* tanh.(w[3:4] .* t))
function residual(w, derivative)
    s = 0.0
    for t in (0.1, 0.5, 0.9)
        s += (derivative(t -> network(t, w), t) + network(t, w))^2
    end
    return s
end

# One function that adds a term per function of `fs`: compiling one Hessian per function takes minutes. `term(f, i)` is
# the expression of the term, which only reads `x[i]` and the weight `x[end]`: the diagonal has one second derivative each.
function sum_of_terms(term, fs)
    @eval x -> $(Expr(:call, :+, (term(f, i) for (i, f) in enumerate(fs))...))
end
