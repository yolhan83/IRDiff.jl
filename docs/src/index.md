# IRDiff.jl

IRDiff differentiates Julia functions by transforming their compiled code. It has a reverse mode, [`AutoIRDiff`](@ref),
and a forward mode, [`AutoIRDiffForward`](@ref), and both are backends of
[DifferentiationInterface](https://github.com/JuliaDiff/DifferentiationInterface.jl).

```@example index
using IRDiff
import DifferentiationInterface as DI

f(x) = sum(sin.(x) .* x)
DI.value_and_gradient(f, AutoIRDiff(), [1.0, 2.0, 3.0])
```

- **Plain code.** Loops, branches, mutation, structs, closures, broadcasts, views and linear algebra.
- **No allocation.** Once prepared, the derivative of a loop does not allocate.
- **Rules are reused.** Those of `EnzymeCore.EnzymeRules` and of `ChainRulesCore` both work.
- **Right or an error.** A construct that IRDiff cannot differentiate throws, see [Limitations](@ref).

IRDiff needs Julia 1.13: it works on the internals of the compiler.

## Benchmarks

Median time for a prepared reverse gradient on 1,024 Float64 values. The primal column
times the original function. The fastest measured derivative in each row is highlighted.

```@example
Main.Performance.table(preview = true) # hide
```

[Explore all measurements and download the CSV](performance.md). Compare gradients,
vector-Jacobian and Jacobian-vector products, Jacobians, Hessian-vector products and Hessians by input size,
precision, runtime and memory allocation.

## First call

As with any code in Julia, the first derivative of a function has to be compiled. These latency measurements
use a fresh process for each mode and import order, through DifferentiationInterface
(`benchmark/first_call.jl`, a function of 10 numbers, at `3c04011`).

| | IRDiff alone | Mooncake and Enzyme loaded after IRDiff |
| :--- | :--- | :--- |
| first reverse gradient | 0.74 s | 4.70 s |
| reverse gradient of another function | 0.44 s | 0.45 s |
| first forward gradient | 0.52 s | 4.30 s |
| forward gradient of another function | 0.38 s | 0.38 s |
| first Hessian | 4.41 s | 8.22 s |
| Hessian of another function | 2.78 s | 2.79 s |

Mooncake and Enzyme, like IRDiff, extend the compiler of Julia for their own interpreter: loading one of them makes
Julia compile again part of the compiler, which the first derivative pays. With several threads, IRDiff compiles that
part in parallel. With both packages loaded, the first reverse gradient took 2.64 to 3.18 s
across three fresh processes with four Julia threads each.
