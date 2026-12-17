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

Time of a derivative, in brackets relative to the function itself. The scripts are in `benchmark/`.

Julia 1.13.5 on an Apple processor (`aarch64`), Enzyme 0.13.223 and Mooncake 0.5.75, all through
DifferentiationInterface.

| Reverse mode | Function | IRDiff | Enzyme | Mooncake |
| :--- | :--- | :--- | :--- | :--- |
| Scalar: sin(x)*x + exp(x) | 5.6 ns | 14.9 ns (2.67x, 0B) | 9.2 ns (1.66x, 0B) | 15.6 ns (2.79x, 0B) |
| ForOp loop (N=1000) | 2.71 μs | 5.54 μs (2.04x, 0B) | 5.60 μs (2.06x, 0B) | 13.92 μs (5.13x, 0B) |
| ForOp loop (N=10000) | 26.92 μs | 58.23 μs (2.16x, 0B) | 64.38 μs (2.39x, 0B) | 159.42 μs (5.92x, 0B) |
| In-place f!(y,x) pb! (N=1000) | 2.53 μs | 5.66 μs (2.23x, 0B) | 5.36 μs (2.12x, 0B) | 15.17 μs (5.99x, 8KB) |
| CPU fused broadcast (N=10000) | 26.08 μs | 96.12 μs (3.69x, 160KB) | 71.25 μs (2.73x, 160KB) | 171.42 μs (6.57x, 160KB) |
| LinearAlgebra 128x128 | 1.90 μs | 3.86 μs (2.03x, 2KB) | 3.92 μs (2.06x, 2KB) | 7.77 μs (4.08x, 4KB) |
| ForOp 500-step loop | 4.35 μs | 5.64 μs (1.30x, 0B) | 5.88 μs (1.35x, 0B) | 6.56 μs (1.51x, 0B) |
| GPU JLArray bcast (4096, F32) | 27.38 μs | 59.12 μs (2.16x, 33KB) | error | error |

| Forward mode | Function | IRDiff | Enzyme | Mooncake |
| :--- | :--- | :--- | :--- | :--- |
| Scalar: sin(x)*x + exp(x) | 5.6 ns | 10.2 ns (1.81x, 0B) | 9.2 ns (1.64x, 0B) | 47.6 ns (8.45x, 80B) |
| Loop (N=1000) | 2.38 μs | 4.17 μs (1.75x, 0B) | 5.35 μs (2.25x, 0B) | 4.30 μs (1.81x, 80B) |
| Loop (N=10000) | 23.83 μs | 41.71 μs (1.75x, 0B) | 68.79 μs (2.89x, 0B) | 41.96 μs (1.76x, 80B) |
| In-place f!(y,x) (N=1000) | 2.54 μs | 4.42 μs (1.74x, 0B) | 5.58 μs (2.19x, 0B) | 4.47 μs (1.76x, 0B) |
| CPU fused broadcast (N=10000) | 24.83 μs | 51.75 μs (2.08x, 160KB) | 70.29 μs (2.83x, 160KB) | 49.71 μs (2.00x, 160KB) |
| LinearAlgebra 128x128 | 1.89 μs | 3.71 μs (1.96x, 2KB) | 3.83 μs (2.02x, 2KB) | 6.01 μs (3.18x, 2KB) |
| 500-step time loop | 4.14 μs | 7.09 μs (1.71x, 0B) | 8.12 μs (1.96x, 0B) | 7.19 μs (1.73x, 80B) |
| While loop (Newton sqrt) | 3.3 ns | 6.8 ns (2.02x, 0B) | 6.7 ns (2.01x, 0B) | 70.8 ns (21.23x, 80B) |
| Jacobian 32x32 | 83.3 ns | 1.85 μs (22.21x, 12KB) | 1.46 μs (17.56x, 19KB) | 7.78 μs (93.42x, 42KB) |
| GPU JLArray bcast (4096, F32) | 27.08 μs | 54.75 μs (2.02x, 34KB) | error | error |

| Second order | IRDiff F/R | FwdDiff/IRDiff | Enzyme F/R | Mooncake F/R |
| :--- | :--- | :--- | :--- | :--- |
| loop, hvp, N=1000 | 5.40 μs (0B) | 12.88 μs (0B) | 1.05 μs (0B) | 1.85 ms (1529KB) |
| broadcast, hvp, N=1000 | 19.67 μs (32KB) | 33.50 μs (32KB) | 17.67 μs (24KB) | 2.55 ms (2738KB) |
| mutation, hvp, N=1000 | 22.12 μs (32KB) | 16.08 μs (32KB) | 14.71 μs (32KB) | 4.54 ms (3890KB) |
| logistic, BLAS, hvp, N=200 | 6.18 μs (4KB) | 7.66 μs (4KB) | 10.58 μs (4KB) | error |
| loop, Hessian, N=50 | 6.84 μs (0B) | 10.17 μs (0B) | 2.75 μs (0B) | 4.55 ms (3664KB) |
| broadcast, Hessian, N=50 | 17.67 μs (52KB) | 22.12 μs (51KB) | 6.58 μs (26KB) | 6.67 ms (6877KB) |
| logistic, BLAS, Hessian, N=200 | 464.00 μs (1371KB) | 506.27 μs (412KB) | 4.59 ms (401KB) | error |

## First call

As with any code in Julia, the first derivative of a function has to be compiled. On the machine of the benchmarks, in
a new process each time, through DifferentiationInterface (`benchmark/first_call.jl`, a function of 10 numbers):

| | IRDiff alone | Mooncake and Enzyme loaded after IRDiff |
| :--- | :--- | :--- |
| first reverse gradient | 0.63 s | 4.2 s |
| reverse gradient of another function | 0.34 s | 0.37 s |
| first forward gradient | 0.45 s | 3.9 s |
| forward gradient of another function | 0.32 s | 0.34 s |
| first Hessian | 4.4 s | 7.9 s |
| Hessian of another function | 2.9 s | 3.0 s |

Mooncake and Enzyme, like IRDiff, extend the compiler of Julia for their own interpreter: loading one of them makes
Julia compile again part of the compiler, which the first derivative pays. With several threads, IRDiff compiles that
part in parallel (first reverse gradient: 2.5 to 3.1 s with 4 threads).
