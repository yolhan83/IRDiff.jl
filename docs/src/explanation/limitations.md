# Limitations

```@setup limits
using IRDiff
import DifferentiationInterface as DI
import ADTypes
message(f, backend, x) =
    try
        DI.gradient(f, backend, x)
        error("this should throw")
    catch e
        Text(first(split(sprint(showerror, e), "\n\n")))
    end
```

IRDiff aims at a right derivative or an error. This page lists what throws, then the few cases that are up to you.
One silent exception is detailed in [Redundant branches](redundant_branches.md): a branch the primal pass cannot
prove redundant keeps its path-wise derivative at the branch point, without any error.

| Construct | Reverse | Forward | Instead |
| :--- | :--- | :--- | :--- |
| `try`/`catch`/`finally` | error | error | a branch, or a rule |
| Tasks, `Threads.@spawn`, `Threads.@threads` | error | error | parallelize around the differentiation |
| `ccall` and `llvmcall` on active values, LAPACK without rule (`schur`, `qr` with pivots) | error | error | a rule |
| `qr` of a matrix with more columns than rows, last columns of its square `Q` | error | error | `Matrix(F.Q)` |
| Number rebuilt from its bits (`reinterpret`) | error | error | a rule |
| Memory accessed through a pointer | error | yes | the array itself |
| Values whose type is not inferred (`Any`, boxed variables, globals that are not `const`) | error | yes, slower | `@code_warntype` |
| `Dict` whose keys are active | error | yes | active values, not keys |
| `IdDict` whose type of values is not concrete, iteration on one whose keys may be active | error | error | `IdDict{Symbol,Float64}()` |
| Function only known when the program runs (`Ref{Any}`, arguments splatted from an `Any`), kernels of KernelAbstractions | error | yes, kernels excepted | an argument or a `const` |
| Recursive functions | error | yes | a loop, or a rule |
| `Base.invokelatest`, `eval` | error | error | call the function itself |
| `setprecision(f, n)` whose result has a type that is not inferred | error | error | a result of a single type |
| `deepcopy` of an immutable object that holds numbers | error | yes | `copy` of its arrays |
| Array or `Dict` whose values hold both numbers and arrays (a struct with a `Float64` and a `Vector{Float64}`) | error | yes | one array for the numbers, another one for the arrays |
| Array of structs with a field of abstract type, built by a comprehension | error | yes | a concrete type of field |
| `sum(f, v)` over structs, with `SecondOrder(AutoIRDiff(), AutoIRDiffForward())` | error | yes | `AutoIRDiff()` alone, or a loop |
| `A \ b` where `A` has more rows than columns, or fewer, and not a full rank | error | error | a full rank |
| Reverse mode inside reverse mode | error | | `AutoIRDiff()` alone, see [Combinations](@ref) |

`Dict`s and `IdDict`s of active values, `BigFloat` with all its digits, `setprecision(f, n)`, `deepcopy`, lists and trees, `@goto`, comprehensions, generators, `while`, keyword arguments, `sort`,
arrays and dictionaries of structs or of arrays, vectors whose length changes (`push!`, `pop!`, `append!`, `insert!`, `filter!`...), complex numbers, and
the factorizations `cholesky`, `lu`, `qr`, thin `svd`, and `eigen` and `eigvals` of symmetric matrices work.

IRDiff has native rules for dense real `Float32` and `Float64` matrices for thin `svd`, `svdvals`, the spectral
norm (`opnorm(A)`), and the matrix exponential. Use a real `Symmetric` or `Hermitian` wrapper for `eigen` and
`eigvals`, and a positive definite matrix in such a wrapper for the principal matrix square root. The derivatives
of LU assume that the pivot choices stay fixed. For singular vectors, use full-rank inputs with distinct singular
values. Only the leading singular value needs to be simple and nonzero for the first derivative of the spectral norm.

## Foreign calls

The code behind a `ccall` is unknown, so it is refused as soon as it may read or write an active value, even through a
pointer. The calls that only see constants are kept.

```@example limits
c_sin(x) = ccall(:sin, Float64, (Float64,), x[1])
message(c_sin, AutoIRDiff(), [0.5])
```

See [Rules](../tutorials/rules.md).

## Exceptions

```@example limits
safe_log(x) = try
    log(x[1])
catch
    0.0
end
message(safe_log, AutoIRDiff(), [0.5])
```

Functions that may *throw* are fine: only catching is not supported.

## Types that are not inferred

A variable captured and modified by a closure is the usual cause:

```@example limits
function boxed(x)
    s = 0.0
    foreach(v -> (s += v^2), x)
    return s
end
message(boxed, AutoIRDiff(), [1.0, 2.0])
```

A `Ref` keeps the type:

```@example limits
function with_ref(x)
    s = Ref(0.0)
    foreach(v -> (s[] += v^2), x)
    return s[]
end
DI.gradient(with_ref, AutoIRDiff(), [1.0, 2.0])
```

## What does not throw

- **A redundant branch the pass cannot prove** stays in place, silently: the primal is unchanged, but the derivative
  at the branch point can be the one of the taken side, even where the function is smooth. See
  [Redundant branches](redundant_branches.md) for the exact contract, what is proved, and what is deliberately not.
- **A function that modifies its argument** is evaluated once per pass. Forward mode makes several for a gradient, each on
  the already modified argument. Copy the argument inside the function.
- **A mutable global or a cache** hidden in a function is not an argument: pass it as `DI.Cache`.
- **Points without derivative** give the one of a side, or zero, as most tools do: `abs(0.0)`, `max(x, x)`.
- **Vectors of `eigen` and `svd`** have no derivative when eigenvalues or singular values are equal. Results can be
  nonfinite or depend on the basis chosen by the factorization.
- **A wrong rule** gives a wrong derivative.
- **A prepared object** holds memory that is reused: do not share it between tasks. Plain arrays returned by
  [`value_and_gradient`](@ref) are copied (use [`value_and_gradient!`](@ref) to avoid allocating), but mutable fields
  inside a hybrid ([`Mixed`](@ref)) struct gradient alias the preparation's shadow memory and are overwritten by the
  next call.
