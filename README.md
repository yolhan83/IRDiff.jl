# IRDiff

[![Stable Documentation](https://img.shields.io/badge/docs-stable-blue.svg)](https://yolhan83.github.io/IRDiff.jl/stable)
[![Development documentation](https://img.shields.io/badge/docs-dev-blue.svg)](https://yolhan83.github.io/IRDiff.jl/dev)
[![Test workflow status](https://github.com/yolhan83/IRDiff.jl/actions/workflows/Test.yml/badge.svg?branch=main)](https://github.com/yolhan83/IRDiff.jl/actions/workflows/Test.yml?query=branch%3Amain)
[![Lint workflow Status](https://github.com/yolhan83/IRDiff.jl/actions/workflows/Lint.yml/badge.svg?branch=main)](https://github.com/yolhan83/IRDiff.jl/actions/workflows/Lint.yml?query=branch%3Amain)
[![Docs workflow Status](https://github.com/yolhan83/IRDiff.jl/actions/workflows/Docs.yml/badge.svg?branch=main)](https://github.com/yolhan83/IRDiff.jl/actions/workflows/Docs.yml?query=branch%3Amain)
[![BestieTemplate](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/JuliaBesties/BestieTemplate.jl/main/docs/src/assets/badge.json)](https://github.com/JuliaBesties/BestieTemplate.jl)

IRDiff differentiates Julia functions by transforming their compiled code. It has a reverse mode, `AutoIRDiff`, and a
forward mode, `AutoIRDiffForward`, and both are backends of
[DifferentiationInterface](https://github.com/JuliaDiff/DifferentiationInterface.jl).

```julia
using IRDiff
import DifferentiationInterface as DI

f(x) = sum(sin.(x) .* x)
DI.value_and_gradient(f, AutoIRDiff(), [1.0, 2.0, 3.0])
```

- **Plain code.** Loops, branches, mutation, structs, closures, broadcasts, views and linear algebra.
- **No allocation.** Once prepared, the derivative of a type-stable loop over numbers does not allocate, unless the function itself does. **Prepare with the size that you will run:** with another size, the buffers are built again.
- **Rules are reused.** Those of `EnzymeCore.EnzymeRules` and of `ChainRulesCore` both work.
- **Right or an error.** A construct that IRDiff cannot differentiate throws, see the
  [limitations](https://yolhan83.github.io/IRDiff.jl/dev/explanation/limitations/).
- **Standalone binaries.** Prepared derivatives compile with `juliac --trim=safe`.

IRDiff needs Julia 1.13: it works on the internals of the compiler.

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/yolhan83/IRDiff.jl")
```

## Benchmarks

[Explore the performance tables](https://yolhan83.github.io/IRDiff.jl/dev/performance/) for IRDiff, Enzyme,
Mooncake and ForwardDiff. See [the benchmark guide](benchmark/README.md) to reproduce them. Each pull request is benchmarked against `main` with
[AirspeedVelocity](https://github.com/MilesCranmer/AirspeedVelocity.jl) (`benchmark/suite.jl`).
