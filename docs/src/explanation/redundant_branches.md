# Redundant branches on the primal

IRDiff differentiates the code it captures, branch by branch. When a branch is *redundant* — both sides compute the
same value — the derivative should not depend on which side happens to be taken. A conservative pass on the captured
primal removes the branches it can *prove* redundant, before the forward or reverse plan is built. This page describes
what that pass guarantees, what it deliberately does not do, and what you see as a user.

```@setup rb
using IRDiff
import DifferentiationInterface as DI
const FWD = AutoIRDiffForward(chainrules_fallback = false)
const REV = AutoIRDiff(chainrules_fallback = false)
f_plain(x) = x == 1.0 ? 0.0 : 2.0 * (x - 1.0)
f_g(x) = x == 1.0 ? 5.0 : 2.0 * (x - 1.0)
f_nonzero(x) = x == 2.0 ? 4.0 : x * 2.0
relu_if(x) = x > 0 ? x : zero(x)
relu_max(x) = max(x, zero(x))
both(f, x) = (DI.derivative(f, FWD, x), DI.derivative(f, REV, x))
```

## Why this pass exists

```julia
f_plain(x) = x == 1.0 ? 0.0 : 2.0 * (x - 1.0)
```

This function is everywhere equal to `2 * (x - 1.0)`, so its derivative is `2` everywhere, including at `x = 1`.
Without the pass, the derivative at `x = 1` is the one of the *taken* branch: the condition is true there, the
then-arm is the constant `0.0`, and a path-wise reading gives `0`. The pass proves the two arms bit-identical on the
region where the condition selects between them and removes the branch, so both modes return `2`:

```@example rb
for x in (prevfloat(1.0), 1.0, nextfloat(1.0))
    df, dr = both(f_plain, x)
    println("x = ", x, "  forward = ", df, "  reverse = ", dr,
            "  primal = ", f_plain(x))
end
```

The primal is preserved bit for bit: through the prepared plans it is `===` to the direct call, signed zeros and NaN
payloads included.

## The contract

- **Primal preserved bit for bit.** A branch is removed only when the two arms are proven *bit-identical* (`===` on
  the bits, not `==`) on the whole runtime region where the condition chooses between them — not at a single runtime
  point. Signed zero and NaN payloads are part of the comparison.
- **Effects are never removed.** If the condition, or the dropped arm, can print, throw, mutate, allocate or call
  foreign code, the branch stays. A condition whose evaluation has effects is still executed, ahead of the kept arm.
- **Otherwise the branch stays exactly as it was.** A miss is conservative: no warning, no error, no partial rewrite.
- **Execution contract: round-to-nearest (RNE).** The zero patterns the pass relies on (`a - a = +0.0`,
  `a + (-a) = +0.0`) hold under the default rounding mode of the supported targets. Executing a prepared plan under a
  different rounding mode is outside the contract.
- **No dependence on the build machine.** The pass evaluates *no* floating-point arithmetic on the host — no native
  intrinsics, no `BigFloat`/MPFR — so the rewrite decision and the rewritten code are identical whatever the build
  machine's architecture, FP rounding mode, FTZ setting or FMA contraction. This was verified by capturing and
  rewriting the same corpus on aarch64 natively and on x86_64, under four build-time rounding modes (RNE, RDN, RU,
  RZ): the number of remaining branches and a SHA-256 of the rewritten IR are identical in every combination. A plan
  prepared under a non-default build mode and executed under RNE gives the same result as an RNE-prepared plan.

## What is covered

The pass works on the structured IR (branches with their regions, yields and returns), in forward and reverse mode
alike, with `chainrules_fallback = false`. Concretely, it proves redundancy when:

- under the condition, a value known equal to a constant can be substituted in the other arm, and the resulting
  expressions reduce through **exact zero patterns** — `a - a` and `a + (-a)` give `+0.0` (RNE contract),
  `a + a` and `a - (-a)` keep the sign of `a` when `a` is `±0.0`, `x * ±0.0` gives a zero whose sign is the XOR of
  the signs — or through **bit selections** (`neg`, `abs`, `copysign`) computed as fixed-width bit operations;
- every operand is finite and non-subnormal (infinities, NaNs and subnormals are refused: their bits are not
  portable across targets);
- the arms are small, effect-free scalar computations, so speculating the kept arm cannot change semantics or cost.

Ternaries, early-return forms, branches whose value is used after the `if`, and branches inside nested captured
calls are all handled. For example, each term of a sum of 100 such redundant branches is rewritten, and the
derivative is the smooth one everywhere.

## What is not fixed

These are **assumed differences**, not preserved parity: the pass is deliberately narrower than a general algebraic
simplifier, and every refusal below is conservative (the branch stays, the primal is unchanged).

| Example | At the branch point | Away from it | Reason |
| :--- | :--- | :--- | :--- |
| `f_g(x) = x == 1.0 ? 5.0 : 2.0 * (x - 1.0)` | primal `5.0`, derivative `0.0` (fwd and rev) | derivative `2.0` | the arms differ (`5.0` vs `0.0`): not redundant |
| `f_nonzero(x) = x == 2.0 ? 4.0 : x * 2.0` | primal `4.0`, derivative `0.0` | derivative `2.0` | proving redundancy needs a *nonzero* float fold (`2.0 * 2.0 = 4.0`), which the pass refuses |
| `x == 1.0 ? 0.0 : (x + eps()) * (x - eps()) - 1.0` | derivative `0.0` | derivative `4.0` at `x = 2` | the fold would be inexact (rounding-dependent) |
| `x == 2.0 ? 0.5 : 1.0 / x`, `fma`, `muladd`, conversions, `sqrt_llvm` and other `*_llvm` intrinsics | branch kept | unchanged | division, FMA and target intrinsics are not folded: their bits or traps are not portable across targets |
| `x == 0 ? 0 : Core.Intrinsics.sdiv_int(6, x)` (integers) | branch kept | unchanged | integer division/remainder traps differ across architectures (e.g. division by zero) |
| `min`/`max` as constant folds inside a branch proof | branch kept | unchanged | signed-zero lowering audit pending; see below for the AD rules, which are unaffected |
| NaN, subnormal or unproven signed-zero operands | branch kept | unchanged | bits are not portable across targets |
| user calls, loops, `try`, non-eligible IR forms | branch kept | unchanged | out of scope of the proof engine |

```@example rb
for (f, x) in ((f_g, 1.0), (f_g, 2.0), (f_nonzero, 2.0), (f_nonzero, 3.0))
    df, dr = both(f, x)
    println(f, "(", x, ")  primal = ", f(x), "  forward = ", df, "  reverse = ", dr)
end
```

## What you see

A conservative miss is **silent**: no warning, no error. The primal is exactly what you wrote; only the derivative at
the branch point can be the one of the taken side — possibly `0` at a point where the function is actually smooth.
Away from branch points, the behavior is generally unchanged. Genuine non-differentiable points keep the documented
path-wise semantics: the derivative of the side that is taken, or a conventional subgradient for the native rules.

## `abs`, `min`, `max` and ReLU: fold refusal is not rule removal

Refusing `min`/`max` as *constant folds inside the branch proof* says nothing about the dedicated AD rules for
`abs`, `min` and `max`, which are independent of this pass and unchanged:

```@example rb
println("abs:  ", [(x, both(abs, x)) for x in (-2.0, 0.0, 2.0)])
println("max([2,1]):  ", DI.gradient(v -> max(v[1], v[2]), FWD, [2.0, 1.0]),
        "  ", DI.gradient(v -> max(v[1], v[2]), REV, [2.0, 1.0]))
println("max([1,1]):  ", DI.gradient(v -> max(v[1], v[2]), FWD, [1.0, 1.0]))
println("min([1,1]):  ", DI.gradient(v -> min(v[1], v[2]), REV, [1.0, 1.0]))
println("max(x,x) at 1:  ", both(x -> max(x, x), 1.0))
```

Away from a tie, `min`/`max` give the derivative of the selected arm; at a tie, IRDiff conventionally splits the
subgradient `0.5 / 0.5`; `abs(0)` gives `0`. The two ways of writing a ReLU show the two conventions side by side —
neither is a bug, and the classical derivative does not exist at `0`:

```@example rb
for x in (-1.0, 0.0, 1.0)
    println("x = ", x,
            "  relu_if (manual if, path-wise) = ", both(relu_if, x),
            "  relu_max (native max rule) = ", both(relu_max, x))
end
```

The manual `if` keeps its branch — its arms are not bit-identical over their whole region, so the pass must not
remove it — and gives the derivative of the taken side (`0` at `x = 0`). The native `max` rule applies its tie
convention (`0.5` at `x = 0`).

## Recommendations

- Test your derivatives **at the branch points**, not only between them.
- When a branch is mathematically redundant, prefer writing the smooth form directly (`2 * (x - 1.0)` rather than
  the ternary) — do not rely on the pass for correctness.
- If a branch is redundant but the pass cannot prove it, provide a rule for the function, or restructure the code.
- Do not use a runtime equality of the two arms at a point to justify borrowing the other side's tangent: at a kink
  the two primals can agree while the derivative does not exist.

## Comparison with other AD tools

Short and factual, on the MWE above (Julia 1.13.5, `chainrules_fallback = false` for IRDiff):

- **Enzyme** returns `2.0` with the primal preserved, but not because its AD IR handles the branch: Julia's LLVM
  pipeline removes it *before* Enzyme sees the function (`SimplifyCFG` turns the diamond into a `select`, then
  `InstCombine` substitutes `x := 1.0` under the constraint of the comparison, folds the constants and compares the
  arms bit-exactly). `code_llvm(f_plain)` contains no branch at all, while `code_llvm(f_g)` keeps its
  `fcmp` + `select` and Enzyme returns `0.0` for `f_g`. This pass is the structured-IR counterpart of that
  pre-AD simplification, with a narrower and explicitly conservative fold policy; the limits listed above are
  differences from Enzyme that we assume, not parity we preserve.
- **Mooncake** (0.5.75, 0.5.78) preserves the primal and returns `0.0` on the MWE.
- **ForwardDiff** (1.5.1) returns `2.0` on the MWE incidentally — the `Dual` comparison takes the other branch — but
  it does not preserve the primal in general (`f_g`'s primal changes from `5.0` to `0.0` under a `Dual`), so it is
  not a reference for this behavior.

## Standalone binaries (`static_prep` / JuliaC)

With [`static_prep`](@ref) and JuliaC, the derivative is prepared **while the binary is built**, and the compiler is
trimmed away: the pass runs at build time, on the build machine. Because the rewrite decision evaluates no host
floating-point arithmetic, the prepared code does not depend on the build machine's architecture or FP rounding mode,
and nothing in the prepared plan needs `BigFloat`/MPFR at build time or at run time. A binary built under a
non-default rounding mode and executed under the default RNE mode gives the same result as one built under RNE.
Executing under a non-default rounding mode remains outside the contract, and GPU or other non-CPU targets have not
been validated with this pass.

### Known limit: `static_prep` refuses some scalar plans (pre-existing bug, extended by this pass)

`static_prep` currently refuses **scalar preparations whose forward pass records nothing on the tape** (an empty
tape), in Float64, Float32 and Float16 alike. The mechanism: the "primal result not demanded" variant of the forward
plan ends in a literal constant `ReturnNode`, and Julia's eager opaque-closure compilation encodes that constant into
the closure's `captures`, which `static_prep` refuses to convert.

- **The bug is pre-existing and reproducible without this pass**: a branchless scalar function whose forward pass
  needs no tape save, e.g. `x -> x * x`, already fails `static_prep` on versions without the redundant-branch pass.
- **This pass extends the affected set**: rewriting a branch can empty the tape (the MWE above loses the tape saves
  of its branch condition). Before the pass, JuliaC could build the MWE — the branch was kept and the tape
  non-empty — but the derivative at the branch point was the path-wise `0.0`. After the pass, `static_prep` refuses
  the preparation explicitly instead of silently producing that one-sided derivative.
- **The derivative itself is correct**: ordinary `prepare`/execute gives `2.0` at `x = 1` (forward and reverse,
  `chainrules_fallback = false`, primal bit-exact). Only the `static_prep`/JuliaC preparation is refused, and this
  page does not claim JuliaC is validated for such plans. Plans whose forward pass writes the tape (kept branches,
  most vector programs) are unaffected. A separate fix is needed.
