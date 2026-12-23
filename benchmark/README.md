# Performance measurements

Run from the repository root with Julia 1.13. The benchmark environment uses the local checkout of IRDiff.

```sh
julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no benchmark/check.jl
julia --threads=1 --project=benchmark benchmark/compare.jl results.csv
```

The last command overwrites its output file. For a shorter run, pass one or more operation names.

```sh
julia --threads=1 --project=benchmark benchmark/compare.jl quick.csv Gradient "Batched JVP"
```

The `Threads.@threads` loops are measured apart, with several Julia threads. Their rows go at the end of the same table.

```sh
julia --threads=4 --project=benchmark benchmark/compare.jl threads.csv Threads
```

Other operations are `VJP`, `Batched VJP`, `In-place VJP`, `JVP`, `In-place JVP`, `Jacobian`, `HVP`, `Hessian` and `Derivative`.
Set `BENCH_SECONDS` to change the default 0.35 seconds per trial. Compilation can take several minutes.
Run on an idle machine when collecting numbers for publication. Keep the printed package versions with the results.

## Updating the documentation

Each CSV row represents a backend on one workload, size, precision and direction count.
Timings use nanoseconds per evaluation. Each backend receives fresh inputs, prepares once and
must pass two checks against a reference before timing. A mismatch or exception leaves the six
measurement fields empty. Inspect all statuses before replacing the published CSV.

```sh
awk -F, 'NR > 1 && $NF != "ok"' results.csv
cp results.csv docs/src/assets/performance.csv
tail -n +2 threads.csv >> docs/src/assets/performance.csv
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
```

Update the snapshot details in `docs/src/performance.md` when changing versions or coverage.
The documentation renders both tables from the CSV. It validates backend coverage within each
row and rejects duplicates and incomplete measurements. The original standalone scripts
`benchmarks.jl`, `forward.jl` and `second_order.jl` remain available for the earlier protocol.
Use `first_call.jl` and `latency.jl` in fresh processes to investigate compilation.

## Pull requests

AirspeedVelocity compares the PR against the default branch using the same workload definitions
for both revisions. The job summary reports time and memory. The suite uses fixed inputs and
one BLAS thread. It measures IRDiff only, so changing another backend cannot affect the comparison.

```sh
julia --project=benchmark -e 'include("benchmark/suite.jl"); tune!(SUITE); run(SUITE; verbose=true)'
```
