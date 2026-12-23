# Performance

Compare prepared derivatives on the same inputs. **Lower is better** for every metric.
Choose a mode or an operation, or search for a workload. Select a column heading to sort.

**The label of each row gives the mode, which is the same for IRDiff, Enzyme and Mooncake**: *reverse*, *forward*,
or *forward over reverse* for second derivatives. ForwardDiff only has a forward mode: its second derivatives are
*forward over forward*, written in the cell.

The highlight marks the lowest measured value in the row, including ties.

[Download the measurements as CSV](assets/performance.csv) · [Benchmark source](https://github.com/yolhan83/IRDiff.jl/tree/main/benchmark)

```@example
Main.Performance.table() # hide
```

## Reading the numbers

- **N** counts input values. Rows use Float64 unless marked F32. For a batched JVP or VJP the time covers all indicated directions or cotangents together.
- **Primal** is the median time for the original function. **Time / primal** compares a derivative with that function. **Time / IRDiff** divides each backend's median by IRDiff's median. A value of 2× means the backend took twice as long as IRDiff on that row.
- **Allocated memory** and **allocations** describe Julia heap traffic per evaluation. They exclude preparation and preallocated output buffers. The CSV includes raw nanoseconds, bytes, allocation counts, sample counts and evaluations per sample.
- **—** means a combination was outside the comparison. **Error** means the call raised an exception. **Mismatch** means it failed a numerical check. The CSV records each status. Neither failure contributes a timing or a highlight.

Small differences can change between runs. Compare rows with the same operation, input size, precision and direction count. In particular, a full Hessian produces an N × N matrix while an HVP produces a single vector.

## Coverage

The published CSV covers every operation and workload below: 171 cases and 640 comparisons.
615 have a timing and 25 raised an exception: Enzyme on the JVP of the dense solve and on the
second order of the tanh network, Mooncake on the second order of the logistic regression and
of the tanh network, and on the gradient of the 18 cases with `Threads.@threads`.

[Earlier JLArray results](https://github.com/yolhan83/IRDiff.jl/blob/5734e13/docs/src/index.md#benchmarks)
use a different protocol.

## What is timed

| Operation | Mode | DifferentiationInterface call | Output |
| :--- | :--- | :--- | :--- |
| Derivative | Forward | `derivative` | One scalar derivative |
| Gradient | Reverse | `gradient!` | Reverse gradient in a reusable buffer |
| VJP and batched VJP | Reverse | `pullback!` | One vector-Jacobian product per cotangent |
| JVP and batched JVP | Forward | `pushforward` | One directional derivative per seed |
| In-place VJP | Reverse | `pullback!` | One vector-Jacobian product through a mutating map |
| In-place JVP | Forward | `pushforward!` | One Jacobian-vector product through that map |
| Jacobian | Forward | `jacobian!` | Dense matrix with a reusable output |
| HVP | Forward over reverse | `hvp!` | Hessian times one direction |
| Hessian | Forward over reverse | `hessian!` | Full dense matrix |

For second order, IRDiff, Enzyme and Mooncake each use their own forward mode over
reverse mode. ForwardDiff uses forward over forward. **ForwardDiff over IRDiff** differentiates
an IRDiff reverse gradient with ForwardDiff.

## Workloads

| Family | Computation |
| :--- | :--- |
| Scalar | A product with sine and an exponential, and a Newton iteration for the square root |
| Reductions | A sum of squares and sines, fused exponential broadcast, piecewise Huber loss and adjacent Rosenbrock terms |
| Mutation and indexing | A buffer written twice, a strided view and an in-place map of each input to its product with its sine |
| Time and space | A recurrent state driven by a sequence, a three-point diffusion stencil with fixed endpoints and its squared norm |
| Linear algebra | A 64 × 64 linear solve with an active right-hand side and the squared Frobenius norm of a 64 × 64 Gram matrix |
| Threads | `Threads.@threads` loops: an element-wise map, two maps in place, one entry read by all the tasks, a diffusion step, 20 diffusion steps, a reduction by groups of iterations, the same with views, a dense 512 × 512 layer, all pairs of 512 points and a Newton iteration per element |
| Statistical models | Logistic loss with 256 observations and 64 weights, softmax, a dense 64 → 128 layer and a dense 64 → 128 → 16 network with tanh activation |

## Measurement protocol

Measurements from 22 December 2026 use IRDiff at `2e89780`, DifferentiationInterface 0.7.22, Enzyme 0.13.224,
Mooncake 0.5.75, ForwardDiff 1.5.1 and BenchmarkTools 1.8.0 with Julia 1.13.5 on Apple M1 (aarch64), with one Julia thread and one
OpenBLAS thread. The Jacobian rows were measured again for every backend on 23 December 2026 with IRDiff at `622a63e`,
in the same environment. The *Threads* rows were measured on the same day and the same machine for every backend, with
four Julia threads and the version of IRDiff that added them: the primal also uses the four threads, so do not compare these
rows with the others. Inputs and directions come from fixed seeds. Each implementation uses
a separate copy. Preparation, compilation, two numerical checks and BenchmarkTools tuning
happen outside the timed samples. The measurement budget is 0.35 seconds per trial with
up to 10,000 samples.

First-order checks use analytic derivatives. Second-order checks use centered differences
of an analytic gradient with step 10⁻⁵. Both absolute and relative tolerances are 10⁻⁶ for
Float64 and 3 × 10⁻⁴ for Float32. The benchmarks run on the CPU. The standalone scripts
also cover JLArrays for testing array compatibility.

See [First call](@ref) for compilation latency. The [benchmark guide](https://github.com/yolhan83/IRDiff.jl/blob/main/benchmark/README.md)
explains how to reproduce the measurements and how pull requests are compared with `main`.
