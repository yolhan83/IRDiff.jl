# Conservative elimination of redundant branches on the primal, at the structured IR level.
#
# ## Problem
#
# IRDiff differentiates the structured IR it captures, before any LLVM optimization. When a
# branch is redundant on the primal — both arms compute the same bits wherever the condition
# holds — the branch still selects the tangent at run time, so the derivative at the branching
# point is the one of the taken arm instead of the one of the underlying smooth computation:
#
#     f(x) = x == 1.0 ? 0.0 : 2.0 * (x - 1.0)      # everywhere equal to 2.0 * (x - 1.0)
#
# gives derivative 0 at x = 1 instead of 2. LLVM removes such branches before Enzyme sees them
# (SimplifyCFG + InstCombine); IRDiff must do the equivalent at its own, structured level.
#
# ## Mechanism (general, StructuredIRCode only — no LLVM anywhere)
#
# For an `IfOp` with condition `c`, the pass may replace the whole form by one arm `K`
# (executed unconditionally) when it proves, statically and for the WHOLE region where the
# other arm `D` used to run, that `D` and `K` produce bit-identical results:
#
#   1. Symbolic execution of both arms under the path constraint extracted from `c`
#      (equality predicates only, see `_RB_EQ_PREDICATES`), with constant folding under
#      the v5 fold policy below (`_rb_fold`, deny by default) and structural comparison of
#      the remaining pure expression trees. Results compare with `===` (bit-exact: signed
#      zero and NaN payloads included), never with `==` or `isequal`. Float arithmetic is
#      NEVER evaluated on the host: it folds only by IEEE-754-specified zero patterns
#      (`_rb_float_zero_fold`), so no build-machine property (architecture, FPCR rounding
#      mode, FTZ, FMA contraction, subnormal/NaN handling) can influence the proof.
#   2. Guards on C, A and B (the condition, the dropped arm and the kept arm): every
#      statement must carry the capture-time inference flags CONSISTENT | EFFECT_FREE |
#      NOTHROW | TERMINATES | NOUB, which excludes effects, throws, non-termination,
#      mutation, allocation and memory reads (a load through mutable memory is not
#      CONSISTENT). No new inference is run: the pass is a pure function of the captured
#      `sci`, needs no world and creates no code dependency.
#   3. Cheapness bound: arms are flat (no control flow inside) and at most
#      `_RB_MAX_STMTS` statements, so the speculated arm stays a small bounded computation.
#
# Shapes handled: both arms `ReturnNode` (terminal if), both arms `YieldOp` (value if, with
# `getfield` projections of a possibly multi-slot result), and the early-return form (one arm
# returns, the other falls through to a continuation that ends in `ReturnNode`) — but only
# when the yielding arm yields NO value that is projected: the slot-bounds check requires
# every projected slot to exist in BOTH arms, and the returning arm yields nothing, so any
# early-return if whose result is projected (e.g. `y = if c return a else b end; ... y ...`)
# is refused (conservative miss, behavior identical to no pass). Loops
# (`ForOp`/`WhileOp`/`LoopOp`) and `TryOp` subtrees, regions with `BlockArgument`s, and any
# other terminator are left strictly unchanged, as is anything that fails a guard or the
# proof. The pass runs in `capture_structured_ir_by_type` before `_lift_nested_returns!`, so
# it sees the raw region shapes (the lift's flag machinery does not exist yet) and it covers
# forward, reverse, nested and effect-analysis captures identically (it does not depend on
# `config.forward`).
#
# ## Soundness notes
#
# - Bit-exactness: two folded constants compare with `===` (bitwise for floats: `+0.0` and
#   `-0.0` differ, NaN payloads differ). Substitution from a condition is only allowed when
#   the predicate implies bitwise equality on its true (resp. false) region: `===`/`eq_int`
#   always; `==`/`eq_float`/`ne_float` only when the constant is neither `±0.0` nor NaN
#   (IEEE equality implies bitwise equality only there), and only when the host literal has
#   exactly the IR type of the constrained variable (`typeof(c) === Tv`: substituting an
#   Int64 literal for an Int32 variable could change narrow-integer semantics). `isequal`
#   is never used: it equates NaNs with different payloads.
# - Fold policy (v5 "passe minimale", user arbitration; R1 of review §10.3 + reviewer
#   §17 + §18 Tier 1): deny by default, with ZERO dependence on the build machine and NO
#   native intrinsic evaluation anywhere. See `_rb_fold` and the sets `_RB_FLOAT_ARITH` /
#   `_RB_BITSELECT`:
#   * Float arithmetic (`add_float`/`sub_float`/`mul_float`) is NEVER evaluated on the
#     host — not natively (the host FPU reads the FPCR rounding mode, FTZ and contracts
#     FMA), not via MPFR/BigFloat. It folds ONLY to an exact zero whose sign is specified
#     by IEEE 754 §6.3, via the pure pattern matcher `_rb_float_zero_fold` (finite,
#     non-subnormal isbits-float operands; cancellation and zero-operand forms). Any
#     nonzero float result, underflow, overflow, NaN or subnormal is REFUSED.
#   * The bit selections neg/abs/copysign fold by BIT MANIPULATION on the reinterpreted
#     unsigned bits (`_rb_bitselect_fold`), finite non-subnormal operands only.
#   * EVERYTHING else is REFUSED initially (reviewer §18 Tier 1): float comparisons, ALL
#     native integer folds (breaker cross-arch blocker: `sdiv_int(6,0)` returns 0 on
#     aarch64 but throws DivideError on x86_64 — the try/catch and the rewrite decision
#     themselves depended on the host; native NaN payloads also differ cross-arch),
#     integer division/remainder, wrapping ops, conversions, `flipsign_int`,
#     `min_float`/`max_float` (signed-zero lowering audit pending) and `fpiseq`
#     (NaN-payload semantics differ from `===`) — re-admission only op-by-op later with
#     a portability proof and cross-arch tests, never silently.
#   * Everything else (`div_float`, `fma_float`, `muladd_float`, float conversions, every
#     `*_llvm` lowering, the `_fast` variants, pointer/atomic/`llvmcall`/…, the
#     `checked_*` family) is NEVER evaluated on the host (R1: the previous name-based
#     heuristic let mode-dependent `*_llvm` lowerings such as `sqrt_llvm`/`rint_llvm`
#     through). Refused folds become "unknown", which cannot prove equality. A throw
#     during a native fold aborts the proof (defensive: the kept native set is total on
#     well-typed IR, so this cannot fire).
#   * Assumed generality loss (documented, reviewer §17.5): any proof requiring a nonzero
#     float fold — e.g. `x == 2.0 ? 4.0 : x * 2.0` at x = 2 — is a conservative miss: the
#     branch stays and the derivative at the branch point remains the taken arm's. This is
#     an assumed difference with LLVM's pre-AD InstCombine (which folds such constants via
#     its software APFloat), not a preserved parity.
#
# ## Rounding-mode contract (explicit, not silent)
#
# EXECUTION contract (unchanged): generated plans assume the DEFAULT round-to-nearest-even
# (RNE) mode at run time — the mode under which Julia/LLVM compiled code is specified to
# run (LLVM IR carries no rounding-mode operand; Julia's optimizer assumes RNE). Executing
# a plan under a non-default rounding mode (e.g. RDN/RU/RZ via `fesetround`) is OUT OF
# CONTRACT: there, cancellation-zero folds (`sub_float(a,a)`, `add_float(a,-a)` —
# including `sub_float(1.0,1.0)` of the MWE) may yield a zero of the opposite sign versus
# the original branch (IEEE 754 §6.3: `+0` in RNE/RU/RZ, `-0` in RDN). This is the same
# assumption every LLVM-compiled Julia code makes; the runtime mode of a generated plan
# remains the execution context's responsibility.
#
# COMPILE-TIME independence (v5): the pass reads NO machine state — no rounding mode, no
# FP flags, no FPCR — and evaluates NO float arithmetic (fold policy above), so the
# rewrite decision and the produced bits are identical on every build machine and under
# every build-time rounding mode. This covers the static_prep/JuliaC path too: the pass
# runs at build time and its output is baked into the binary; nothing machine-dependent is
# baked in. Verified by cross-arch/cross-mode tests (aarch64 and x86_64, build modes
# RNE/RDN/RU/RZ via `fesetround`: identical rewritten-IR hashes).
# - Sign rules used by the pattern folds (IEEE 754 §6.3, specified): cancellation zeros
#   (`sub(a,a)`, `add(a,-a)`) are `+0` under the RNE contract (`-0` in RDN — out of
#   contract at execution); the `x+x` / `x-(-x)` zero forms and zero-operand products keep
#   their sign (XOR for products) in EVERY rounding mode.
# - Refused outright: non-foldable intrinsics (R1 + reviewer §17 + breaker: `div`/`fma`/
#   `muladd`, float conversions, every `*_llvm` lowering, `_fast` variants, ALL integer
#   native folds incl. division/remainder, `flipsign_int`, `min_float`/`max_float`,
#   `fpiseq`), non-finite or subnormal operands, NaN/subnormal results, any nonzero float
#   arithmetic result, underflow and overflow.
# - The whole condition chain C keeps executing, and its effects/throws cannot invalidate
#   the proof. Two invariants guarantee this. (1) Nothing at or before the if's position is
#   ever deleted or moved: every apply path only replaces the IfOp statement itself, deletes
#   projections of its result and (early-return, kept-returning arm) the continuation —
#   all strictly AFTER the if — and replaces the block terminator; by SSA dominance the
#   whole def chain of the condition sits before the if, so it stays in place and still
#   executes (effects and throws included) exactly as before. (2) The proof is conditional
#   on the RUNTIME region: a constraint `v ≡ k` extracted from the predicate means "on the
#   executions where the branch was taken, `v` has these bits" — a value fact, not a fact
#   about how `v` was computed. Statements feeding the condition may be effectful, throwing
#   or memory-reading (only the final predicate instruction must carry the pure flags); they
#   still run, still select the region, and the substitution is only used inside that
#   region, where it holds bit-exactly. The arms themselves must be CONSISTENT (deterministic
#   functions of their inputs), which is what the arm flags guarantee.
# - The condition's defining statement is never deleted: it stays in place (dead but still
#   executed), so its evaluation is preserved; the guard additionally requires it to be pure.
# - Non-eligible code is never mutated: all checks run before the single splice/edit, and
#   the structured invariants are re-validated (`_verify_structured_ir`) once after all the
#   rewrites of the pass (per-rewrite validation costs more than the rest of the pass on
#   if-heavy code; the capture's own verification and `lower_to_ir` re-validate downstream).
# - Compile-time: the scan resumes at the current position after a rewrite (no restart
#   from 1 — statements before it were already scanned), ifs whose proof failed are not
#   re-attempted (`ctx.failed`), and BOTH maps are maintained incrementally across
#   rewrites (use map: `_rb_note_splice!`/`_rb_note_terminator!` and the apply paths;
#   def index: `_rb_forget_defs!`), so no O(size of IR) rebuild happens per rewrite and
#   the pass scales linearly in the number of rewrites. `_RB_CHECK_MAPS` (enabled by the
#   test suite) verifies the incremental maps against a full rebuild after every rewrite.
#
# ## Static analysis
#
# Static analysis: the entry point is called through `_eliminate_redundant_branches` in the
# open-code boundary of `static.jl`, so `test/jet` does not traverse this file. The open fields
# of `_RBEntry` and the symbolic values remain documented in `test/static.jl`.

# ---------------------------------------------------------------------------
# Symbolic values used by the proof
# ---------------------------------------------------------------------------

"""A compile-time constant, compared bit-exactly with `===`."""
struct _RBConst
    v::Any
end

"""An opaque pure call tree: same callee and pairwise-equal arguments imply equal results
(the callee is certified CONSISTENT by the statement flags)."""
struct _RBSym
    f::Any
    args::Vector{Any}
end

"""An opaque input value (function argument or SSA defined outside the executed region)."""
struct _RBAtom
    key::IRKey
end

struct _RBUnknown end
const _RB_UNKNOWN = _RBUnknown()

"""An entry of a block body, moved between blocks with its SSA index, type and flags."""
struct _RBEntry
    idx::Int
    stmt::Any
    typ::Any
    flag::UInt32
end

"""The owner of a use: the statement `idx` of `block`, or its terminator (`:terminator`)."""
struct _RBOwner
    block::Block
    idx::Union{Int,Symbol}
end

# ---------------------------------------------------------------------------
# Registries and bounds
# ---------------------------------------------------------------------------

# Required capture-time inference flags on every statement of the condition and of both
# arms: no effect, no throw, termination, no undefined behavior, and a result that depends
# only on the argument values (which excludes loads through mutable memory).
const _RB_REQUIRED_FLAGS = UInt32(
    CC.IR_FLAG_CONSISTENT | CC.IR_FLAG_EFFECT_FREE | CC.IR_FLAG_NOTHROW |
    CC.IR_FLAG_TERMINATES | CC.IR_FLAG_NOUB)

# Bound on the number of statements of an arm (and of a speculated continuation).
const _RB_MAX_STMTS = 8

# Equality predicates usable as path constraints, as `predicate => (true_region, false_region)`
# where each entry is `:bits` (the region implies the operands are bitwise identical),
# `:value` (IEEE/value equality, bitwise only away from ±0.0 and NaN — guarded at the use
# site), or `:none` (no constraint available on that region).
const _RB_EQ_PREDICATES = Dict{Any,Tuple{Symbol,Symbol}}(
    Core.:(===) => (:bits, :none),
    Base.:(==) => (:value, :none),
    Core.Intrinsics.eq_float => (:value, :none),
    Core.Intrinsics.eq_int => (:bits, :none),
    Core.Intrinsics.ne_float => (:none, :value),
    Core.Intrinsics.ne_int => (:none, :bits)
)

# R1 (review §10.3) + v5 "passe minimale" (user arbitration) + reviewer §18 Tier 1:
# EXPLICIT fold policy, deny by default, with ZERO dependence on the build machine and
# NO native intrinsic evaluation of any kind. Every intrinsic NOT foldable under this
# policy is refused (folds to "unknown", which cannot prove equality): all `_fast`
# variants, `div_float`, `fma_float`, `muladd_float`, `fpext`, `fptrunc`, `fptosi`,
# `fptoui`, `sitofp`, `uitofp`, every `*_llvm` lowering (`sqrt_llvm`, `rint_llvm`,
# `ceil_llvm`, `floor_llvm`, `trunc_llvm`), shifts, pointer/atomic/`cglobal`/`llvmcall`/
# `have_fma`, the `checked_*` family, float conversions, `min_float`/`max_float`
# (signed-zero lowering audit pending, reviewer §17.2), `fpiseq` (NaN-payload semantics
# differ from `===`), `flipsign_int`, and ALL native integer folds (breaker cross-arch
# blocker: `sdiv_int(6,0)` returns 0 on aarch64 but throws DivideError on x86_64, and
# `sdiv_int(typemin,-1)` wraps on arm64 but traps on x86 — so a try/catch and the rewrite
# decision themselves depended on the host; a binary prepared on ARM and executed on x86
# could change semantics/trap: exactly the JuliaC case the user refuses). Native NaN
# production also differs cross-arch (`sub(Inf,Inf)`: payload 0x7ff8… on ARM vs 0xfff8…
# on x86), so no native evaluation on non-finite operands may serve as a proof.
#
# Two fold classes, both free of any native intrinsic evaluation:
# - `_RB_FLOAT_ARITH` (`add_float`/`sub_float`/`mul_float`): NEVER evaluated — not
#   natively (the host FPU reads the FPCR rounding mode, FTZ and contracts FMA), not via
#   MPFR/BigFloat (excluded by the user's zero-build-machine-dependence constraint).
#   They fold ONLY to an exact zero whose sign is specified by IEEE 754 §6.3, via the
#   pure pattern matcher `_rb_float_zero_fold`. Any nonzero float result is refused
#   (conservative miss, documented).
# - `_RB_BITSELECT` (`neg_float`/`abs_float`/`copysign_float`): folded by BIT
#   MANIPULATION on the reinterpreted unsigned bits (`_rb_bitselect_fold`, reviewer §18
#   Tier 1 "bit manipulation or refusal") — fixed-width unsigned ops are total and
#   specified identically on every architecture. Finite, non-subnormal isbits-float
#   operands only.
# EVERYTHING else — including float comparisons (eq/ne/lt/le_float) and all integer
# intrinsics — is REFUSED initially (reviewer §18 Tier 1); re-admission only op-by-op
# later, with a portability proof and cross-arch tests, never silently.
const _RB_BITSELECT = Set{Any}(getfield(Core.Intrinsics, n)
for n in (:neg_float, :abs_float, :copysign_float))

const _RB_FLOAT_ARITH = Set{Any}(getfield(Core.Intrinsics, n)
for n in (:add_float, :sub_float, :mul_float))

# Unsigned bit representation of an isbits float (reinterpret is a specified bit cast,
# identical on every architecture) and its sign-bit mask.
_rb_bits(x::Float64) = reinterpret(UInt64, x)
_rb_bits(x::Float32) = reinterpret(UInt32, x)
_rb_bits(x::Float16) = reinterpret(UInt16, x)
_rb_signmask(::Type{Float64}) = UInt64(0x8000000000000000)
_rb_signmask(::Type{Float32}) = UInt32(0x80000000)
_rb_signmask(::Type{Float16}) = UInt16(0x8000)

# Exact zero of float type `T` with a chosen sign bit (v6, breaker Float32 regression,
# reviewer §20.2): `zero(T)` is the all-bits-zero constant and `-zero(T)` its exact
# sign-bit flip (IEEE 754 negate) — specified constant constructions, not arithmetic
# evaluation, identical on every architecture and rounding mode. The proof compares
# constants with `===`, which is type-exact, so the zero must be built in the exact
# operand type.
function _rb_zero(::Type{T}, negative::Bool) where {T<:Union{Float16,Float32,Float64}}
    negative ? -zero(T) : zero(T)
end

"""
    _rb_bitselect_fold(f, constants) -> Union{Nothing,Any}

Bit-manipulation fold of `neg_float`/`abs_float`/`copysign_float` (reviewer §18 Tier 1):
pure fixed-width unsigned bit operations on the reinterpreted operand bits — specified,
total, and identical on every architecture (no FPU, no rounding mode, no NaN production).
Guards: isbits-float operands (Float16/32/64), finite and non-subnormal (reviewer §17.1 +
breaker: no native NaN evaluation may serve as a proof; non-finite operands refused).
`copysign_float` requires both operands of the same float type (as in typed IR).
"""
function _rb_bitselect_fold(
        f::Core.IntrinsicFunction, constants::Vector{Any})::Union{Nothing,Any}
    x = constants[1]
    x isa Union{Float16,Float32,Float64} || return nothing
    (isfinite(x) && !_rb_is_subnormal(x)) || return nothing
    T = typeof(x)
    bx = _rb_bits(x)
    sm = _rb_signmask(T)
    if f === Core.Intrinsics.neg_float
        length(constants) == 1 || return nothing
        return reinterpret(T, bx ⊻ sm)
    elseif f === Core.Intrinsics.abs_float
        length(constants) == 1 || return nothing
        return reinterpret(T, bx & ~sm)
    else  # copysign_float: magnitude bits of x, sign bit of y
        length(constants) == 2 || return nothing
        y = constants[2]
        (y isa T && isfinite(y) && !_rb_is_subnormal(y)) || return nothing
        return reinterpret(T, (bx & ~sm) | (_rb_bits(y) & sm))
    end
end

"""
    _rb_fold(f, constants) -> Union{Nothing,Any}

The v5 fold policy (header "Fold policy — zero build-machine dependence"), reviewer §18
Tier 1: returns the folded constant, or `nothing` when the fold is refused (the caller
marks the value "unknown", which cannot prove equality). DENY by default, with NO native
intrinsic evaluation anywhere in the pass:
- `add_float`/`sub_float`/`mul_float` (`_RB_FLOAT_ARITH`): pattern-only fold to an exact
  zero with an IEEE-754-§6.3-specified sign via `_rb_float_zero_fold`. Any nonzero
  result is refused.
- `neg_float`/`abs_float`/`copysign_float` (`_RB_BITSELECT`): bit-manipulation fold via
  `_rb_bitselect_fold` (fixed-width unsigned ops on the reinterpreted bits).
- anything else — float comparisons, every integer intrinsic, `min_float`/`max_float`,
  `fpiseq`, divisions/rests, conversions, every `*_llvm` lowering, …: `nothing` WITHOUT
  being evaluated (R1 + reviewer §18: refused initially, re-admission only op-by-op with
  proof + cross-arch tests).
The function is total by construction (pure queries and fixed-width bit ops only); the
caller nevertheless wraps it in try/catch defensively.
"""
function _rb_fold(f::Core.IntrinsicFunction, constants::Vector{Any})::Union{Nothing,Any}
    if f in _RB_FLOAT_ARITH
        return _rb_float_zero_fold(f, constants)
    elseif f in _RB_BITSELECT
        return _rb_bitselect_fold(f, constants)
    end
    return nothing
end

"""
    _rb_float_zero_fold(f, constants) -> Union{Nothing,Any}

Pattern-only fold of `add_float`/`sub_float`/`mul_float` on literal constants to an
EXACT ZERO whose sign is specified by IEEE 754 §6.3 — with NO host evaluation of any
kind (no native FPU, no MPFR/BigFloat). The pass's output is therefore independent of
the build machine's architecture, FPCR/rounding mode, FTZ, FMA contraction, subnormal
handling and NaN payloads (user constraint: zero build-machine dependence; reviewer §17).

Guards — pure bit/pattern queries, no computation (reviewer §17.1):
- operands must be isbits floats (Float16/32/64) — BigFloat constants never reach a
  float intrinsic in typed IR, and excluding them keeps every query a pure bit operation;
- both operands must have the SAME type, and the folded zero is built in that exact
  type (v6, breaker Float32 regression, reviewer §20.2: the proof compares constants
  with `===`, which is type-exact — a Float64 zero never proves equality with a
  Float32/Float16 literal arm; typed IR gives both operands one type, anything else
  is refused, mixed-type `mul_float` included);
- every operand must be FINITE: `sub(Inf,Inf)`, `mul(Inf,0)`, `mul(NaN,0)`,
  `add(Inf,-Inf)` and analogues are REFUSED (their result is NaN, whose payload is
  target-dependent);
- subnormal operands are refused (flush-to-zero targets would compute different bits).

Patterns (bitwise queries only; the sign rules are specified by IEEE 754 §6.3, hence
identical on every machine and every rounding mode unless noted):
- `sub_float(a, a)` — cancellation, any finite `a`: exact zero; sign `+0` under the RNE
  execution contract (+0 in RNE/RU/RZ, -0 in RDN; RDN execution is out of contract).
- `add_float(a, -a)` — cancellation, any finite `a`: same → `+0` under the contract.
  (`-b` is the specified exact sign-bit flip — IEEE 754 negate — the same operation
  class as the whitelisted `neg_float`; no rounding is ever performed.)
- `add_float(a, a)` with `a = ±0` (the `x+x` form; `2a` is zero only for `a = ±0`):
  sign of `a`, retained in EVERY rounding mode.
- `sub_float(a, -a)` with `a = ±0` (the `x-(-x)` form): sign of `a`, retained in EVERY
  rounding mode.
- `mul_float(x, ±0)` (a zero operand, finite `x`): exact zero, sign = XOR of the operand
  signs, retained in EVERY rounding mode. Underflow (no zero operand) is not
  pattern-provable → refused.
Any other pattern — in particular ANY nonzero result — is refused (conservative miss,
documented): a zero sum/difference of two floats is always an exact cancellation (a
nonzero exact sum of two doubles is a multiple of 2^-1074 and can never round to zero),
so the patterns above are complete for zero results.
Returns the folded zero **in the exact operand type** (`±0` as Float16/Float32/Float64,
built by `_rb_zero`), or `nothing` when no pattern applies.
"""
function _rb_float_zero_fold(
        f::Core.IntrinsicFunction, constants::Vector{Any})::Union{
        Nothing,Float16,Float32,Float64}
    length(constants) == 2 || return nothing
    a = constants[1]
    b = constants[2]
    (a isa Union{Float16,Float32,Float64} && b isa Union{Float16,Float32,Float64}) ||
        return nothing
    # v6 (breaker Float32 regression): the zero must be built in the exact operand type —
    # `===` is type-exact, so a Float64 zero cannot prove equality with a Float32/Float16
    # literal arm. Typed IR gives both operands the same type; anything else is refused.
    typeof(a) === typeof(b) || return nothing
    T = typeof(a)
    # Reviewer §17.1: explicit finite guards — isfinite refuses NaN and Inf operands
    # (sub(Inf,Inf), mul(Inf,0), mul(NaN,0), add(Inf,-Inf) …) without any computation.
    (isfinite(a) && isfinite(b)) || return nothing
    (_rb_is_subnormal(a) || _rb_is_subnormal(b)) && return nothing
    sm = _rb_signmask(T)
    if f === Core.Intrinsics.sub_float
        a === b && return _rb_zero(T, false)     # cancellation → +0 (RNE contract)
        # x-(-x) form: 2a is zero only for a=±0, then b=-a is ∓0 (opposite sign bit).
        if iszero(a) && iszero(b) && (signbit(a) ⊻ signbit(b))
            return _rb_zero(T, signbit(a))
        end
        return nothing
    elseif f === Core.Intrinsics.add_float
        if a === b
            # x+x form: 2a is zero only for a=±0; sign of a retained in every mode.
            iszero(a) || return nothing
            return _rb_zero(T, signbit(a))
        end
        # cancellation a + (-a) → +0 (RNE contract); pure bit check of the sign-bit
        # flip, so no host float negation is ever performed.
        _rb_bits(a) == (_rb_bits(b) ⊻ sm) && return _rb_zero(T, false)
        return nothing
    else  # mul_float
        # Exact zero product needs a zero operand; underflow is refused (not provable).
        (iszero(a) || iszero(b)) || return nothing
        return _rb_zero(T, signbit(a) ⊻ signbit(b))
    end
end

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

# The entries of a block body, with their SSA indices, types and flags preserved so that
# moved statements keep their inference flags (liveness/hoisting rely on them downstream).
function _rb_entries(b::Block)::Vector{_RBEntry}
    m = b.body
    return [_RBEntry(m.ssa_idxes[j], m.stmts[j], m.types[j], m.flags[j])
            for j in 1:length(m.ssa_idxes)]
end

# Replace the statement `at_idx` of `b` by `entries` (in place, preserving every field).
function _rb_splice!(b::Block, at_idx::Int, entries::Vector{_RBEntry})
    m = b.body
    pos = m.pos_by_idx[at_idx]
    n = length(m.ssa_idxes)
    idxes = Int[m.ssa_idxes[j] for j in 1:(pos - 1)]
    stmts = Any[m.stmts[j] for j in 1:(pos - 1)]
    types = Any[m.types[j] for j in 1:(pos - 1)]
    flags = UInt32[m.flags[j] for j in 1:(pos - 1)]
    for e in entries
        push!(idxes, e.idx)
        push!(stmts, e.stmt)
        push!(types, e.typ)
        push!(flags, e.flag)
    end
    for j in (pos + 1):n
        push!(idxes, m.ssa_idxes[j])
        push!(stmts, m.stmts[j])
        push!(types, m.types[j])
        push!(flags, m.flags[j])
    end
    pos_by_idx = Dict{Int,Int}()
    for (j, i) in enumerate(idxes)
        pos_by_idx[i] = j
    end
    b.body = IRStructurizer.SSAMap(idxes, stmts, types, flags, pos_by_idx)
    return nothing
end

# Callee and operand values of a `:call` / `:invoke` statement, raw (no `Operand` wrapper).
function _rb_call_parts(stmt::Expr)
    if stmt.head === :call && !isempty(stmt.args)
        return _resolve_fn_obj(stmt.args[1]), stmt.args[2:end]
    elseif stmt.head === :invoke && length(stmt.args) >= 2
        return _resolve_fn_obj(stmt.args[2]), stmt.args[3:end]
    end
    return FuncRef(nothing), Any[]
end

# The flags of an instruction, as `UInt32` (same pattern as `_pure_terminating`).
_rb_flags(inst::Instruction)::UInt32 = inst[:flag]::UInt32

# Every statement of `entries` must be a flat, flag-certified pure call.
function _rb_region_ok(entries::Vector{_RBEntry})::Bool
    length(entries) <= _RB_MAX_STMTS || return false
    for e in entries
        stmt = e.stmt
        stmt isa Expr || return false
        (stmt.head === :call || stmt.head === :invoke) || return false
        (e.flag & _RB_REQUIRED_FLAGS) == _RB_REQUIRED_FLAGS || return false
        fn, _ = _rb_call_parts(stmt)
        fn.f === nothing && return false
    end
    return true
end

# ---------------------------------------------------------------------------
# Use collection with owner context
# ---------------------------------------------------------------------------

# Visit every operand value of `x`, calling `f(value)`.
function _rb_each_operand(f::Function, @nospecialize(x))
    if x isa Expr
        for a in x.args
            _rb_each_operand(f, a)
        end
    elseif x isa ReturnNode
        isdefined(x, :val) && f(x.val)
    elseif x isa Union{YieldOp,ContinueOp,BreakOp,LeaveOp}
        for v in x.values
            f(v)
        end
    elseif x isa ConditionOp
        f(x.condition)
        for v in x.args
            f(v)
        end
    elseif x isa PiNode
        f(x.val)
    elseif x isa Core.UpsilonNode
        isdefined(x, :val) && f(x.val)
    elseif x isa IfOp
        f(x.condition)
    elseif x isa ForOp
        f(x.lower)
        f(x.upper)
        f(x.step)
        for v in x.init_values
            f(v)
        end
    elseif x isa Union{WhileOp,LoopOp}
        for v in x.init_values
            f(v)
        end
    elseif x isa TryOp
        isdefined(x, :scope) && f(x.scope)
    elseif x isa Union{SSAValue,BlockArgument,Argument,Core.SlotNumber}
        f(x)
    end
    return nothing
end

"""
    _rb_collect_uses!(uses, b)

Record in `uses` every use of an SSA value in `b` and its subtrees (including loop and try
subtrees: a use anywhere of a deleted statement would dangle). Owners are `_RBOwner`s.
"""
function _rb_collect_uses!(uses::Dict{Int,Vector{_RBOwner}}, b::Block)
    m = b.body
    for j in 1:length(m.ssa_idxes)
        stmt = m.stmts[j]
        owner = _RBOwner(b, m.ssa_idxes[j])
        _rb_each_operand(stmt) do v
            v isa SSAValue && push!(get!(Vector{_RBOwner}, uses, v.id), owner)
        end
        if stmt isa ControlFlowOp
            for cb in _child_blocks(stmt)
                _rb_collect_uses!(uses, cb)
            end
        end
    end
    _rb_each_operand(b.terminator) do v
        v isa SSAValue &&
            push!(get!(Vector{_RBOwner}, uses, v.id), _RBOwner(b, :terminator))
    end
    return nothing
end

function _rb_collect_uses(sci::StructuredIRCode)::Dict{Int,Vector{_RBOwner}}
    uses = Dict{Int,Vector{_RBOwner}}()
    _rb_collect_uses!(uses, sci.entry)
    return uses
end

# Whether every use of every id in `ids` has an owner accepted by `ok`.
function _rb_uses_within(uses::Dict{Int,Vector{_RBOwner}}, ids, ok::Function)::Bool
    for id in ids
        for owner in get(uses, id, _RBOwner[])
            ok(owner) || return false
        end
    end
    return true
end

# ---------------------------------------------------------------------------
# Condition analysis: guard C + path constraints
# ---------------------------------------------------------------------------

# The type of a value, for the isbits guards. `nothing` when unknown.
function _rb_value_type(sci::StructuredIRCode, @nospecialize(v))
    T = IRStructurizer.argextype(sci, v)
    T === nothing && return nothing
    T isa Core.Const && return typeof(T.val)
    T isa Type && return T
    return nothing
end

_rb_is_const_literal(@nospecialize(c))::Bool = !(c isa SSAValue || c isa Argument ||
                                                 c isa BlockArgument || c isa GlobalRef ||
                                                 c isa QuoteNode || c isa Expr ||
                                                 c isa PiNode || c isa Undef) && isbits(c)

# The constraint kinds of the predicate call defining the boolean `inst`, or `nothing` when
# it is not a registered predicate. Looks through `not_int` (which swaps the true and false
# regions), so that `!c` and `!=` conditions are handled by the same registry. Every level
# looked through must carry the required flags. `defs` is the O(1) definition index (a
# linear `IRStructurizer.def(sci, ...)` scan per attempt would make the pass quadratic).
function _rb_pred_kinds(
        defs::IRStructurizer.DefIndex, inst)::Union{Nothing,Tuple{Symbol,Symbol}}
    stmt = inst[:stmt]
    stmt isa Expr || return nothing
    (stmt.head === :call || stmt.head === :invoke) || return nothing
    (_rb_flags(inst) & _RB_REQUIRED_FLAGS) == _RB_REQUIRED_FLAGS || return nothing
    fn, args = _rb_call_parts(stmt)
    f = fn.f
    f === nothing && return nothing
    if f === Core.Intrinsics.not_int && length(args) == 1 && args[1] isa SSAValue
        inner = IRStructurizer.def(defs, args[1])
        inner === nothing && return nothing
        kinds = _rb_pred_kinds(defs, inner)
        kinds === nothing && return nothing
        return (kinds[2], kinds[1])
    end
    return get(_RB_EQ_PREDICATES, f, nothing)
end

# The operand values of the predicate call behind the condition, looking through `not_int`.
function _rb_pred_call(defs::IRStructurizer.DefIndex, inst)
    stmt = inst[:stmt]
    fn, args = _rb_call_parts(stmt)
    while fn.f === Core.Intrinsics.not_int && length(args) == 1 && args[1] isa SSAValue
        inner = IRStructurizer.def(defs, args[1])
        inner === nothing && return nothing
        stmt = inner[:stmt]
        fn, args = _rb_call_parts(stmt)
    end
    return args
end

"""
    _rb_analyze_condition(sci, defs, op) -> Union{Nothing, NamedTuple}

Guard the condition (C) and extract the path constraints. Returns `nothing` when the
condition cannot be certified (the caller then skips the if). The constraints map an
`IRKey` to the constant bits the value has on the region.
"""
function _rb_analyze_condition(
        sci::StructuredIRCode, defs::IRStructurizer.DefIndex, op::IfOp)
    cond = op.condition
    if cond isa Argument
        # A plain value read: nothing to certify, no constraint extractable.
        return (ctrue = Dict{IRKey,Any}(), cfalse = Dict{IRKey,Any}())
    elseif cond isa SSAValue
        inst = IRStructurizer.def(defs, cond)
        inst === nothing && return nothing
        stmt = inst[:stmt]
        stmt isa Expr || return nothing
        (stmt.head === :call || stmt.head === :invoke) || return nothing
        # Guard C: the condition's computation must be pure and safe.
        (_rb_flags(inst) & _RB_REQUIRED_FLAGS) == _RB_REQUIRED_FLAGS || return nothing
        kinds = _rb_pred_kinds(defs, inst)
        ctrue = Dict{IRKey,Any}()
        cfalse = Dict{IRKey,Any}()
        if kinds !== nothing
            args = _rb_pred_call(defs, inst)
            args === nothing && return (ctrue = ctrue, cfalse = cfalse)
            if length(args) == 2
                for column in (1, 2)
                    kind = column == 1 ? kinds[1] : kinds[2]
                    kind === :none && continue
                    dest = column == 1 ? ctrue : cfalse
                    for (var, c) in ((args[1], args[2]), (args[2], args[1]))
                        isempty(dest) || break
                        _rb_is_const_literal(c) || continue
                        (var isa Argument || var isa SSAValue) || continue
                        Tv = _rb_value_type(sci, var)
                        Tv === nothing && continue
                        (Tv isa Type && Base.isbitstype(Tv)) || continue
                        # The host literal must have exactly the IR type of the constrained
                        # variable: substituting a literal of a different type (e.g. an
                        # Int64 literal for an Int32 variable) could change the semantics
                        # of narrow integer contexts (div/rem/shift).
                        typeof(c) === Tv || continue
                        if kind === :value && c isa AbstractFloat
                            # IEEE equality: bitwise only away from ±0.0 and NaN.
                            (iszero(c) || isnan(c)) && continue
                        end
                        # `:bits` needs no further guard (`===` and integer equality are bitwise).
                        dest[_ir_key(var)] = c
                    end
                end
            end
        end
        return (ctrue = ctrue, cfalse = cfalse)
    end
    # Constant, GlobalRef or computed condition: not certified, skip.
    return nothing
end

# ---------------------------------------------------------------------------
# Symbolic execution of an arm under a path constraint
# ---------------------------------------------------------------------------

# Resolve an operand to a symbolic value. `syms` holds the values computed so far in the
# executed region; `env` holds the path constraints.
function _rb_sym(@nospecialize(v), env::Dict{IRKey,Any}, syms::Dict{Int,Any})
    if v isa SSAValue
        haskey(syms, v.id) && return syms[v.id]
        k = _ssa_key(v.id)
        haskey(env, k) && return _RBConst(env[k])
        return _RBAtom(k)
    elseif v isa Argument
        k = _arg_key(v.n)
        haskey(env, k) && return _RBConst(env[k])
        return _RBAtom(k)
    elseif _rb_is_const_literal(v)
        return _RBConst(v)
    end
    # GlobalRef, QuoteNode, nested Expr, BlockArgument, Undef...: opaque, never proves equality.
    return _RB_UNKNOWN
end

# Subnormal guard for host folding, by bits: flush-to-zero targets would change the bits.
# `BigFloat` and non-floats have no IEEE subnormals.
function _rb_is_subnormal(x::Float16)
    (reinterpret(UInt16, x) & 0x7c00) == 0 && (reinterpret(UInt16, x) & 0x03ff) != 0
end
function _rb_is_subnormal(x::Float32)
    (reinterpret(UInt32, x) & 0x7f800000) == 0 && (reinterpret(UInt32, x) & 0x007fffff) != 0
end
function _rb_is_subnormal(x::Float64)
    (reinterpret(UInt64, x) & 0x7ff0000000000000) == 0 &&
        (reinterpret(UInt64, x) & 0x000fffffffffffff) != 0
end
_rb_is_subnormal(@nospecialize(x)) = false

"""
    _rb_exec_entries(entries, env, syms, proj_slot, yield_syms) -> Bool

Symbolically execute `entries` into `syms`. `proj_slot` maps the SSA index of a `getfield`
projection of the eliminated if to its slot, resolved to `yield_syms[slot]`. Returns `false`
to abort the proof (a host evaluation threw, or an unsupported statement appeared).
"""
function _rb_exec_entries(entries::Vector{_RBEntry}, env::Dict{IRKey,Any},
        syms::Dict{Int,Any}, proj_slot::Dict{Int,Int}, yield_syms::Vector{Any})::Bool
    for e in entries
        if haskey(proj_slot, e.idx)
            syms[e.idx] = yield_syms[proj_slot[e.idx]]
            continue
        end
        fn, args = _rb_call_parts(e.stmt)
        f = fn.f
        f === nothing && return false
        argsyms = Any[_rb_sym(a, env, syms) for a in args]
        if all(a -> a isa _RBConst, argsyms) && f isa Core.IntrinsicFunction &&
           (f in _RB_FLOAT_ARITH || f in _RB_BITSELECT)
            constants = Any[a.v for a in argsyms]
            # v5 fold policy (header "Fold policy — zero build-machine dependence",
            # reviewer §18 Tier 1): pattern queries and fixed-width bit manipulation
            # only — NO native intrinsic evaluation. A refused fold marks the value
            # unknown; the try/catch is defensive (_rb_fold is total by construction).
            r = try
                _rb_fold(f, constants)
            catch
                return false
            end
            if r === nothing
                syms[e.idx] = _RB_UNKNOWN
                continue
            end
            syms[e.idx] = _RBConst(r)
        else
            syms[e.idx] = _RBSym(f, argsyms)
        end
    end
    return true
end

# Bit-exact comparison of symbolic values. `===` on constants: signed zero and NaN payloads
# included. Structural comparison of pure call trees. Unknown never proves equality.
function _rb_equiv(@nospecialize(a), @nospecialize(b))::Bool
    if a isa _RBConst && b isa _RBConst
        return isbits(a.v) && isbits(b.v) && a.v === b.v
    elseif a isa _RBSym && b isa _RBSym
        a.f === b.f || return false
        length(a.args) == length(b.args) || return false
        return all(_rb_equiv(x, y) for (x, y) in zip(a.args, b.args))
    elseif a isa _RBAtom && b isa _RBAtom
        return a.key == b.key
    end
    return false
end

_rb_results_equiv(a::Vector, b::Vector)::Bool = length(a) == length(b) &&
                                                all(_rb_equiv(x, y) for (x, y) in zip(a, b))
_rb_results_equiv(@nospecialize(a), @nospecialize(b))::Bool = _rb_equiv(a, b)

# ---------------------------------------------------------------------------
# Shape classification and per-shape path results
# ---------------------------------------------------------------------------

_rb_is_ret(@nospecialize(t))::Bool = t isa ReturnNode && isdefined(t, :val)
_rb_is_yield(@nospecialize(t))::Bool = t isa YieldOp

"""
    _rb_path_result(sci, env, shape, side, op, B, proj_slot, rest_entries)

Symbolically execute one side (`:then` or `:else`) under `env` and return its result: a
single symbolic value for returning arms, a vector of symbolic values for yielding arms.
`nothing` aborts the proof.
"""
function _rb_path_result(sci::StructuredIRCode, env::Dict{IRKey,Any}, shape::Symbol,
        side::Symbol, op::IfOp, B::Block, proj_slot::Dict{Int,Int},
        rest_entries::Vector{_RBEntry})
    region = side === :then ? op.then_region : op.else_region
    syms = Dict{Int,Any}()
    _rb_exec_entries(_rb_entries(region), env, syms, Dict{Int,Int}(), Any[]) ||
        return nothing
    term = region.terminator
    if _rb_is_ret(term)
        return _rb_sym(term.val, env, syms)
    elseif shape === :YY
        return Any[_rb_sym(v, env, syms) for v in term.values]
    else
        # Early-return shape, yielding side: the path continues through the projections and
        # the rest of the block, and ends at the block's `ReturnNode`.
        yield_syms = Any[_rb_sym(v, env, syms) for v in term.values]
        _rb_exec_entries(rest_entries, env, syms, proj_slot, yield_syms) ||
            return nothing
        return _rb_sym(B.terminator.val, env, syms)
    end
end

# ---------------------------------------------------------------------------
# The rewrite of one IfOp
# ---------------------------------------------------------------------------

# Mutable pass state. BOTH maps are maintained incrementally across rewrites (see
# `_rb_note_splice!`, `_rb_note_terminator!` and the apply paths of
# `_rb_try_rewrite_if!`), so no O(size of IR) rebuild happens per rewrite. Extra stale
# entries are harmless (they only make checks more conservative); a MISSING use would be
# unsound, which is why `_RB_CHECK_MAPS` can verify the incremental maps against a full
# rebuild after every rewrite (enabled by the test suite).
# `failed` records the ifs whose proof already failed: re-attempting them after every
# restart of the block scan would make the pass quadratic. Skipping them can only miss a
# rewrite that a later sibling rewrite would have enabled (a conservative miss: the branch
# simply stays), never an unsound one.
mutable struct _RBCtx
    uses::Dict{Int,Vector{_RBOwner}}
    defs::IRStructurizer.DefIndex
    failed::Set{Int}
end

# Forget the definitions of removed statements in the O(1) def index instead of
# rebuilding it (O(size of the IR)) after every rewrite. Moved statements keep their
# stale entries on purpose: the splice copies them into the parent block and the region
# keeps its own copy, so reading the stale `Instruction` (which reads through its block)
# still yields the same statement, type and flags. Forgetting too much is safe (a missing
# def skips the if conservatively); forgetting too little would crash on a stale read, so
# every deletion path forgets its ids.
function _rb_forget_defs!(ctx::_RBCtx, ids::Vector{Int})
    for id in ids
        delete!(ctx.defs.map, id)
    end
    return nothing
end

# --- Incremental use-map maintenance -------------------------------------------
#
# Invariant: after every rewrite, every USE that exists in the live IR is listed in
# `ctx.uses`. Extra stale entries (owners in detached regions, moved statements' old
# owners) are allowed — they only make the pre-mutation checks more conservative. The
# updates below cover every mutation path of the apply step:
# - the splice removes the IfOp statement (its condition use) and moves the kept entries
#   into `B` (their operand uses move with them);
# - projections are deleted after `replace_uses!` redirected all their uses to the kept
#   yields (those redirected uses are re-attributed to the kept yield);
# - early-return continuations are deleted (their operand uses disappear);
# - the block terminator may be replaced (old value use removed, new value use added).

function _rb_add_owner!(uses::Dict{Int,Vector{_RBOwner}}, id::Int, owner::_RBOwner)
    push!(get!(Vector{_RBOwner}, uses, id), owner)
    return nothing
end

function _rb_remove_owner!(uses::Dict{Int,Vector{_RBOwner}}, id::Int, owner::_RBOwner)
    lst = get(uses, id, nothing)
    lst === nothing && return nothing
    filter!(!=(owner), lst)
    isempty(lst) && delete!(uses, id)
    return nothing
end

# Map updates for `_rb_splice!(B, if_idx, kept_entries)`: the IfOp statement disappears
# (its condition use goes away, and the if's own result id is forgotten) and the kept
# entries move into `B` (their operand uses are re-attributed to their new owners).
function _rb_note_splice!(ctx::_RBCtx, B::Block, if_idx::Int, op::IfOp,
        kept_entries::Vector{_RBEntry})
    uses = ctx.uses
    if op.condition isa SSAValue
        _rb_remove_owner!(uses, op.condition.id, _RBOwner(B, if_idx))
    end
    for e in kept_entries
        owner = _RBOwner(B, e.idx)
        _rb_each_operand(v -> v isa SSAValue && _rb_add_owner!(uses, v.id, owner), e.stmt)
    end
    delete!(uses, if_idx)
    return nothing
end

# Remove the operand uses of a deleted statement from the use map. Named helper rather
# than an inline closure at the call site: a closure capturing a local that is assigned
# at several sites in the caller would force that local into a `Core.Box`, turning every
# use-map access of the whole caller into a dynamic dispatch.
function _rb_remove_stmt_owners!(uses::Dict{Int,Vector{_RBOwner}}, owner::_RBOwner, stmt)
    _rb_each_operand(v -> v isa SSAValue && _rb_remove_owner!(uses, v.id, owner), stmt)
    return nothing
end

# Map updates for replacing the terminator of `B`: the old returned value loses the
# terminator owner, the new one gains it. `old_term` may be `nothing`.
function _rb_note_terminator!(ctx::_RBCtx, B::Block, old_term, new_val)
    uses = ctx.uses
    if old_term isa ReturnNode && isdefined(old_term, :val) && old_term.val isa SSAValue
        _rb_remove_owner!(uses, old_term.val.id, _RBOwner(B, :terminator))
    end
    new_val isa SSAValue && _rb_add_owner!(uses, new_val.id, _RBOwner(B, :terminator))
    return nothing
end

# Verification hook (test-only): after each rewrite, rebuild both maps from scratch and
# check the incremental ones against them. For uses, every use in the fresh rebuild must
# be present incrementally (extra stale entries are allowed). For defs, every live def
# must be present with identical statement/flags when read (a stale read that crashes or
# diverges is a bug). On success the ctx is reset to the rebuilt maps. Enabled by setting
# `_RB_CHECK_MAPS[] = true` (the regression suite does).
const _RB_CHECK_MAPS = Ref(false)

function _rb_verify_maps!(sci::StructuredIRCode, ctx::_RBCtx)
    rebuilt_uses = _rb_collect_uses(sci)
    for (id, owners) in rebuilt_uses
        have = get(ctx.uses, id, _RBOwner[])
        for o in owners
            o in have || error("_rb: incremental use map missing a use of SSA %$id")
        end
    end
    rebuilt_defs = IRStructurizer.defs(sci)
    for (id, inst) in rebuilt_defs.map
        inc = get(ctx.defs.map, id, nothing)
        inc === nothing && error("_rb: incremental def map missing live def SSA %$id")
        local s1, f1
        try
            s1 = inc[:stmt]
            f1 = inc[:flag]
        catch
            error("_rb: stale def read crashed for SSA %$id")
        end
        (s1 == inst[:stmt] && f1 == inst[:flag]) ||
            error("_rb: incremental def data diverged for SSA %$id")
    end
    ctx.uses = rebuilt_uses
    ctx.defs = rebuilt_defs
    return nothing
end

"""
    _rb_try_rewrite_if!(sci, B, if_idx, op, ctx) -> Bool

Attempt to eliminate the `IfOp` stored at `if_idx` in block `B`. All checks run before any
mutation; returns whether the if was rewritten.
"""
function _rb_try_rewrite_if!(sci::StructuredIRCode, B::Block, if_idx::Int, op::IfOp,
        ctx::_RBCtx)::Bool
    then_r, else_r = op.then_region, op.else_region
    tt, et = then_r.terminator, else_r.terminator
    m = B.body
    pos = m.pos_by_idx[if_idx]
    last = pos == length(m.ssa_idxes)
    uses = ctx.uses

    # --- Shape classification -------------------------------------------------
    local shape::Symbol
    if _rb_is_ret(tt) && _rb_is_ret(et)
        # Terminal if: nothing may follow it (that code would be dead and become live).
        (last && B.terminator === nothing) || return false
        shape = :RR
    elseif _rb_is_yield(tt) && _rb_is_yield(et)
        shape = :YY
    elseif _rb_is_ret(tt) && _rb_is_yield(et)
        shape = :RY
    elseif _rb_is_yield(tt) && _rb_is_ret(et)
        shape = :YR
    else
        # ContinueOp/BreakOp/LeaveOp/ConditionOp/nothing or valueless ReturnNode: skip.
        return false
    end
    if shape in (:RY, :YR)
        # Early return: a continuation must exist and end in a value return.
        (!last && B.terminator isa ReturnNode && isdefined(B.terminator, :val)) ||
            return false
    end

    # --- Structural guards ----------------------------------------------------
    # No block arguments anywhere involved (phi-structured regions are left unchanged).
    isempty(then_r.args) && isempty(else_r.args) && isempty(B.args) || return false
    then_entries = _rb_entries(then_r)
    else_entries = _rb_entries(else_r)
    # Both arms must be flat, flag-certified pure calls (guards A and B: the dropped arm's
    # execution disappears, the kept arm's execution becomes unconditional).
    _rb_region_ok(then_entries) || return false
    _rb_region_ok(else_entries) || return false

    # Continuation of an early-return shape: the statements after the if in `B`.
    rest_entries = _RBEntry[]
    if shape in (:RY, :YR)
        for j in (pos + 1):length(m.ssa_idxes)
            push!(
                rest_entries, _RBEntry(m.ssa_idxes[j], m.stmts[j], m.types[j], m.flags[j]))
        end
    end

    # --- Guard C and path constraints ------------------------------------------
    cond = _rb_analyze_condition(sci, ctx.defs, op)
    cond === nothing && return false

    # --- Uses of the if's own result -------------------------------------------
    # RR: the if produces nothing, so it must be unused. YY/RY/YR: every use must be a
    # two-argument `getfield` projection with a literal slot (three-argument forms with a
    # bounds check could throw and are left unchanged).
    proj_slot = Dict{Int,Int}()   # projection SSA index => slot
    proj_owner = Dict{Int,_RBOwner}()
    if shape === :RR
        isempty(get(uses, if_idx, _RBOwner[])) || return false
    else
        for owner in get(uses, if_idx, _RBOwner[])
            owner.idx === :terminator && return false
            pidx = owner.idx::Int
            entry = get(owner.block.body, pidx, nothing)
            entry === nothing && return false
            s = entry.stmt
            s isa Expr || return false
            s.head === :call || return false
            length(s.args) == 3 || return false
            _is_getfield_callee(s.args[1]) || return false
            s.args[2] === SSAValue(if_idx) || return false
            slot = s.args[3]
            slot isa Int || return false
            proj_slot[pidx] = slot
            proj_owner[pidx] = owner
        end
        # Slot bounds against both arms (either may be kept): checked before any mutation.
        n_then = _rb_is_yield(tt) ? length(tt.values) : 0
        n_else = _rb_is_yield(et) ? length(et.values) : 0
        for (_, slot) in proj_slot
            (1 <= slot <= n_then && 1 <= slot <= n_else) || return false
        end
    end

    # The continuation of an early-return shape must be flat certified code too (it is
    # speculated when the yielding arm is kept, dropped when the returning arm is kept).
    # Projection statements are excluded: they are substituted or deleted, never speculated.
    rest_code = [e for e in rest_entries if !haskey(proj_slot, e.idx)]
    if shape in (:RY, :YR)
        _rb_region_ok(rest_code) || return false
    end

    # --- Try both directions ----------------------------------------------------
    for keep in (:else, :then)
        drop = keep === :else ? :then : :else
        env = keep === :else ? cond.ctrue : cond.cfalse
        kept_entries = keep === :then ? then_entries : else_entries
        drop_entries = keep === :then ? else_entries : then_entries
        keep_region = keep === :then ? then_r : else_r
        drop_region = keep === :then ? else_r : then_r
        # For an early-return shape, whether the kept arm is the yielding one (its path
        # continues through the rest of the block).
        kept_yielding = shape in (:RY, :YR) && ((keep === :then) == (shape === :YR))
        # Cheapness: the speculated side is the kept arm, plus the continuation when the
        # kept arm is the yielding one of an early-return shape.
        if kept_yielding
            length(kept_entries) + length(rest_code) <= _RB_MAX_STMTS || continue
        end
        res_drop = _rb_path_result(sci, env, shape, drop, op, B, proj_slot, rest_entries)
        res_drop === nothing && continue
        res_keep = _rb_path_result(sci, env, shape, keep, op, B, proj_slot, rest_entries)
        res_keep === nothing && continue
        _rb_results_equiv(res_drop, res_keep) || continue

        # --- Use checks before any mutation ------------------------------------
        drop_ids = Set{Int}(e.idx for e in drop_entries)
        if shape in (:RY, :YR) && !kept_yielding
            # The returning arm is kept: the yielding arm, the continuation and the
            # projections are all dropped.
            for e in rest_entries
                push!(drop_ids, e.idx)
            end
            ok = owner -> (owner.block === drop_region) ||
                (owner.block === B && (owner.idx === :terminator ||
                                       owner.idx in drop_ids))
        else
            ok = owner -> owner.block === drop_region
        end
        _rb_uses_within(uses, drop_ids, ok) || continue
        # The kept arm's statements move into `B`: nothing outside the kept region may
        # reference them yet (after the splice they dominate their old use sites).
        keep_ids = Set{Int}(e.idx for e in kept_entries)
        _rb_uses_within(uses, keep_ids, owner -> owner.block === keep_region) || continue

        # --- Apply (with incremental use/def map maintenance) --------------------
        if shape === :RR
            _rb_splice!(B, if_idx, kept_entries)
            _rb_note_splice!(ctx, B, if_idx, op, kept_entries)
            old_term = B.terminator
            B.terminator = ReturnNode(keep_region.terminator.val)
            _rb_note_terminator!(ctx, B, old_term, keep_region.terminator.val)
            _rb_forget_defs!(ctx, [if_idx])
        elseif shape === :YY || kept_yielding
            # Value if, or early return keeping the yielding arm: splice the kept arm in
            # and redirect the projections to its yielded values.
            _rb_splice!(B, if_idx, kept_entries)
            _rb_note_splice!(ctx, B, if_idx, op, kept_entries)
            kept_yields = keep_region.terminator.values
            umap = ctx.uses
            for (p_idx, slot) in proj_slot
                owner = proj_owner[p_idx]
                ky = kept_yields[slot]
                # Uses of the projection, before the redirect (the map is complete).
                owners = copy(get(umap, p_idx, _RBOwner[]))
                IRStructurizer.replace_uses!(sci.entry, SSAValue(p_idx), ky)
                delete!(owner.block.body, p_idx)
                # The projection is gone and all its uses now point at the kept yield.
                delete!(umap, p_idx)
                _rb_remove_owner!(umap, if_idx, owner)
                if ky isa SSAValue
                    append!(get!(Vector{_RBOwner}, umap, ky.id), owners)
                end
            end
            _rb_forget_defs!(ctx, [if_idx; collect(keys(proj_slot))])
        else
            # Early return keeping the returning arm: drop the yielding arm, the
            # continuation and the projections, and return the kept arm's value.
            umap = ctx.uses
            for e in rest_entries
                owner = _RBOwner(B, e.idx)
                _rb_remove_stmt_owners!(umap, owner, e.stmt)
                delete!(B.body, e.idx)
                # Its users are all in the deleted set or the replaced terminator
                # (verified by the use checks above).
                delete!(umap, e.idx)
            end
            _rb_splice!(B, if_idx, kept_entries)
            _rb_note_splice!(ctx, B, if_idx, op, kept_entries)
            old_term = B.terminator
            B.terminator = ReturnNode(keep_region.terminator.val)
            _rb_note_terminator!(ctx, B, old_term, keep_region.terminator.val)
            _rb_forget_defs!(ctx,
                [if_idx; collect(keys(proj_slot)); [e.idx for e in rest_entries]])
        end
        return true
    end
    return false
end

# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

# Cheap pre-filter: the driver only descends into `IfOp` regions, so it can rewrite
# something exactly when the entry block holds a top-level `IfOp` (loop and try subtrees
# are not entered).
function _rb_has_if(b::Block)::Bool
    for j in 1:length(b.body.ssa_idxes)
        b.body.stmts[j] isa IfOp && return true
    end
    return false
end

function _rb_rewrite_block!(sci::StructuredIRCode, b::Block, ctx::_RBCtx)::Bool
    changed = false
    i = 1
    while i <= length(b.body.ssa_idxes)
        idx = b.body.ssa_idxes[i]
        stmt = b.body.stmts[i]
        if stmt isa IfOp && !(idx in ctx.failed)
            # Nested ifs first (post-order), so outer proofs see the rewritten regions.
            changed |= _rb_rewrite_block!(sci, stmt.then_region, ctx)
            changed |= _rb_rewrite_block!(sci, stmt.else_region, ctx)
            if _rb_try_rewrite_if!(sci, b, idx, stmt, ctx)
                changed = true
                # The apply step maintained both maps incrementally (no O(n) rebuild).
                # In check mode, verify them against a full rebuild after every rewrite.
                _RB_CHECK_MAPS[] && _rb_verify_maps!(sci, ctx)
                # Resume the scan at the CURRENT position: it now holds the first spliced
                # entry (a flat certified call, never an IfOp), and every statement before
                # it was already scanned (their ifs are rewritten or in `ctx.failed`).
                # Restarting from 1 would make the scan quadratic in the number of
                # rewrites for no semantic gain.
                continue
            end
            push!(ctx.failed, idx)
        end
        # ForOp/WhileOp/LoopOp/TryOp subtrees are deliberately not entered (v1 limitation).
        i += 1
    end
    return changed
end

"""
    _eliminate_redundant_branches!(sci, verify) -> sci

Remove the `IfOp`s whose two arms provably compute bit-identical primal results on the whole
region where the dropped arm used to run (see the header of this file). Pure function of the
captured `sci`: no inference is run, no world is needed, no code dependency is created, and
the result is identical for `config.forward` true and false. Non-eligible code is left
strictly unchanged.
"""
function _eliminate_redundant_branches!(
        sci::StructuredIRCode, verify::Bool)::StructuredIRCode
    _rb_has_if(sci.entry) || return sci
    ctx = _RBCtx(_rb_collect_uses(sci), IRStructurizer.defs(sci), Set{Int}())
    changed = _rb_rewrite_block!(sci, sci.entry, ctx)
    # Re-validate the structured invariants once after all the rewrites of the pass.
    (changed && verify) && _verify_structured_ir(sci)
    return sci
end
