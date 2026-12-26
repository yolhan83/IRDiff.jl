# Second order and sparsity

```@setup so
using IRDiff
import DifferentiationInterface as DI
import ForwardDiff, ADTypes
```

## Hessians

With `AutoIRDiff()`, second derivatives are those of the forward mode over the reverse mode.

```@example so
f(x) = sum(x .^ 3) + x[1] * x[2]
x = [1.0, 2.0, 3.0]
DI.hessian(f, AutoIRDiff(), x)
```

A product with a vector does not build the matrix:

```@example so
DI.hvp(f, AutoIRDiff(), x, ([1.0, 0.0, 0.0],))
```

## Combinations

`DI.SecondOrder(outer, inner)` chooses the two backends.

| Outer | Inner | |
| :--- | :--- | :--- |
| `AutoIRDiffForward()` | `AutoIRDiff()` | default of `AutoIRDiff()`, batched columns for Hessians and fast HVP |
| `AutoIRDiffForward()` | `AutoIRDiffForward()` | for few inputs |
| `AutoIRDiff()` | `AutoIRDiffForward()` | supported |
| `AutoForwardDiff()` | `AutoIRDiff()` | alternative when the function accepts dual numbers |
| `AutoIRDiff()` | `AutoForwardDiff()` | supported |
| Enzyme or Mooncake | IRDiff | fails with an error of these packages |
| IRDiff | Enzyme or Mooncake | refused with an error |
| `AutoIRDiff()` | `AutoIRDiff()` | supported (except `@threads` and OhMyThreads); `AutoIRDiff()` alone (`SecondOrder(AutoIRDiffForward(), AutoIRDiff())`) is usually faster for Hessians and HVPs |

```@example so
DI.hessian(f, DI.SecondOrder(ADTypes.AutoForwardDiff(), AutoIRDiff()), x)
```

`AutoIRDiffForward()` propagates several directions per pass (chunks of up to 12 by default, configurable via
`AutoIRDiffForward(; chunksize = ...)`), so `AutoIRDiff()` alone computes whole Hessians at comparable speed to
`AutoForwardDiff()` over `AutoIRDiff()` on loops and BLAS workloads, without requiring the function to accept dual
numbers.

When differentiating a forward-mode Jacobian or Hessian through an outer reverse pass (for example, the gradient with
respect to parameters of a Laplacian or Hessian trace), use `AutoIRDiffForward(; chunksize = 1)` (or single-direction
`DI.hvp` calls) and keep the inner preparation in a `const` binding: differentiating a wide `TangentBatch` in reverse
mode inflates compile time and tape size without improving runtime.

## Sparse matrices

`AutoSparse` finds which entries may differ from zero, and computes several columns at once.

```@example so
using SparseConnectivityTracer, SparseMatrixColorings
import ADTypes

backend = ADTypes.AutoSparse(AutoIRDiff(); sparsity_detector = TracerSparsityDetector(),
    coloring_algorithm = GreedyColoringAlgorithm())
g(x) = sum(abs2, diff(x))
DI.hessian(g, backend, collect(1.0:6.0))
```
