# Standalone binaries (`juliac --trim=safe`)

```@setup juliac
using IRDiff
```

IRDiff's compiler cannot run inside a trimmed binary (no new code can be compiled at run time), and
`juliac --trim=safe` refuses calls to `Core.OpaqueClosure`. A derivative prepared **while the binary is built** can
nevertheless run in a trimmed executable: [`static_prep`](@ref) converts the closures of an [`ADPrep`](@ref) or
[`ForwardADPrep`](@ref) into ordinary `@generated`-backed functions ([`StaticADPlan`](@ref) /
[`StaticForwardADPlan`](@ref)), and `juliac` trims IRDiff's compiler away.

## Usage

Prepare the derivative in a `const` binding at the top level of your module and call [`static_prep`](@ref) on it. Inside
`@main`, use the returned preparation with [`value_and_gradient`](@ref), [`value_and_gradient!`](@ref),
[`value_and_pushforward`](@ref), or any of their variants, just like a regular preparation.

### Reverse mode

```julia
module App

using IRDiff

h(x) = sum(sin.(x) .* x .+ 1.0)

const P = static_prep(prepare_gradient(h, [1.0, 2.0]))

function (@main)(args::Vector{String})::Cint
    y, g = value_and_gradient(P, h, [1.0, 2.0])
    foreach(v -> println(Core.stdout, v), (y, g[1], g[2]))
    return 0
end

end
using .App: main
```

### Forward mode

```julia
module App

using IRDiff

h(x) = sum(sin.(x) .* x .+ 1.0)

const P = static_prep(prepare_pushforward(h, [1.0, 2.0]))

function (@main)(args::Vector{String})::Cint
    y, dy = value_and_pushforward(P, h, [1.0, 2.0], [1.0, 0.0])
    foreach(v -> println(Core.stdout, v), (y, dy))
    return 0
end

end
using .App: main
```

`static_prep` also runs in a regular Julia session (useful to check that a preparation is accepted before invoking
`juliac`):

```@example juliac
h(x) = sum(sin.(x) .* x .+ 1.0)
p_rev = static_prep(prepare_gradient(h, [1.0, 2.0]))
value_and_gradient(p_rev, h, [1.0, 2.0])
```

```@example juliac
p_fwd = static_prep(prepare_pushforward(h, [1.0, 2.0]))
value_and_pushforward(p_fwd, h, [1.0, 2.0], [1.0, 0.0])
```

### Second derivatives

Differentiate the gradient in forward mode. The preparation of the gradient holds buffers that the derivative writes into,
so pass it as an argument of the function (a context). Converting the outer preparation also converts its inner
reverse plan. Pass the original preparation at execution so the generated code can reuse its buffers.

```@example juliac
grad(x, P) = value_and_gradient(P, h, x)[2]
x0 = [1.0, 2.0]
P = prepare_gradient(h, x0)
Q = static_prep(prepare_pushforward(grad, x0, P))
value_and_pushforward(Q, grad, x0, [1.0, 0.0], P)      # gradient, and Hessian times [1, 0]
```

With `width = 2`, [`value_and_pushforward_batch`](@ref) computes two columns of the Hessian in one pass.

### DifferentiationInterface

For Hessians and Hessian-vector products, `static_prep` accepts either an existing preparation or a preparation
function and its arguments. The second form converts each inner preparation as it is built.

```@example juliac
import DifferentiationInterface as DI
backend = AutoIRDiff()
Pg = static_prep(DI.prepare_gradient(h, backend, x0))
Ph = static_prep(DI.prepare_hessian, h, backend, x0)
DI.gradient(h, Pg, backend, x0), DI.hessian(h, Ph, backend, x0)
```

For a real scalar input and a scalar result, pass `DI.prepare_second_derivative` to `static_prep` with
`AutoIRDiff()`. This prepares the inner derivative once. Additional arguments can be passed as `DI.Constant`.

```@example juliac
scalar(t) = sin(t)^2
Ps = static_prep(DI.prepare_second_derivative, scalar, backend, 0.3)
DI.value_derivative_and_second_derivative(scalar, Ps, backend, 0.7)
```

## ChainRules workaround

`IRDiff` depends on `ChainRules`, which loads the `Distributed` standard library (only for two `@non_differentiable`
declarations). Loading `Distributed` alone is enough for `juliac --trim=safe` to fail on `Base.errormonitor`, even if
`IRDiff` is never called.

**No modified version of `ChainRules` is published.** To build a trimmed executable, create a local copy of
`ChainRules` (never edit `~/.julia/packages`), remove the `Distributed` dependency from that copy, and `Pkg.develop` it
in the build environment:

```julia
using Pkg

# 1. Locate the installed ChainRules sources (tested with ChainRules 1.74.15)
cr_src = only(filter(p -> p.name == "ChainRules", collect(values(Pkg.dependencies())))).source

# 2. Copy to a local directory and strip Distributed
cr_local = joinpath(pwd(), "ChainRules_nodist")
cp(cr_src, cr_local)
run(`chmod -R u+w $cr_local`)
for (file, drop) in (
    ("src/ChainRules.jl", r"^(using Distributed|include\(\"rulesets/Distributed/.*)$"),
    ("Project.toml", r"^Distributed = "),
)
    path = joinpath(cr_local, file)
    lines = filter(l -> !occursin(drop, l), readlines(path))
    write(path, join(lines, "\n") * "\n")
end

# 3. Create the build environment using IRDiff and the local ChainRules copy
env = joinpath(pwd(), "trim_env")
Pkg.activate(env)
Pkg.develop([PackageSpec(path = path_to_IRDiff), PackageSpec(path = cr_local)])
```

Then build the executable with `juliac` (from the `JuliaC` package):

```bash
juliac --output-exe app --project trim_env --experimental --trim=safe app.jl
```

The resulting executables are around 2 to 3 MB (they still link dynamically against `libjulia`).

## Tested cases and limitations

### Tested in `juliac --experimental --trim=safe` binaries

Verified by `test/juliac.jl` (run `julia --project=test test/juliac.jl` or `julia --project=test test/runtests.jl juliac`
with `juliac` installed):

| Program | Reverse | Forward |
| :--- | :--- | :--- |
| Scalar arithmetic (`sin(x[1]) * x[2]`) | ok | ok |
| Matrix-vector product (`sum(abs2, A * x)`) | ok | ok |
| `while` loop | ok | ok |
| Array allocation and mutation | ok | ok |
| Call to a `@noinline` function | ok | ok |
| Broadcast (`sum(sin.(x) .* x .+ 1.0)`) | ok | ok |
| `det` | ok | ok |
| Dense real `cholesky(A).U`, `lu(A).U`, `inv(A)` and `logdet(A)` | ok | ok |
| Thin `svd(A).S`, `opnorm(A)` and `eigen(Symmetric(A' * A)).values` | ok | ok |
| Matrix `exp(A)` and `sqrt(Symmetric(A' * A))` for full-rank real inputs | ok | ok |
| `Dict` | ok | ok |
| Linear solve (`A \ x`, `B / A`), least squares | ok | ok |

| Other programs | |
| :--- | :--- |
| Hessian-vector product (broadcast, loop, `A \ x`) | ok |
| Hessian, two columns per pass | ok |
| `Revolve` checkpointing | ok |
| In-place functions `f!(y, x)`, reverse and forward | ok |
| `Threads.@threads`, overwritten constants, `Float32` | ok |
| DifferentiationInterface: `gradient`, `second_derivative`, `jacobian`, `hvp`, `hessian` (including `Dict`) | ok |

Each binary gives exactly the same output as the same static preparation in a Julia session.
For a dense real matrix exponential, a static plan uses a degree-13 Padé approximation with scaling and squaring.
This avoids a variadic error path in Julia 1.13's `exp!`. Ordinary plans call `LinearAlgebra` directly, so roundoff
can differ. The static algorithm requires a finite matrix 1-norm and does not balance the matrix before scaling.

### Speed

On the machine of the benchmarks, a binary ran the gradient of a loop and of a broadcast over 1000 numbers, the one of a
3 x 3 solve, and a Hessian-vector product in 3 % to 21 % more time than the same static preparations in a session
(5.3 against 5.0 μs for the loop).

### Rejected at build time by `static_prep`

All call types must be known when the preparation is built. `static_prep` throws an `ArgumentError` if the
differentiated code:

- relies on runtime dispatch or dynamic compilation (`forward_call`, `_call_opaque`, `_run_opaque`, or compiler entry points);
- uses a recursive forward-mode closure (`_RecursiveClosure`): rewrite the recursion as a loop or define a rule;
- creates an `OpaqueClosure` at run time, captures variables in an `OpaqueClosure`, or exceeds 64 lowered closure
  arguments.

### Rejected by `juliac --trim=safe`

- **Some functions whose reverse rule comes from ChainRules**: those whose pullback chooses methods at run time. Use forward mode,
  or define an `EnzymeRules` rule with concrete types.

### Not tested in trimmed binaries

- GPU arrays;
- `setprecision` and `BigFloat`;
- reverse mode over forward mode, reverse mode over reverse mode, and forward mode over forward mode.
