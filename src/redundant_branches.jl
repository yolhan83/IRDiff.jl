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
#      (equality predicates only, see `_RB_EQ_PREDICATES`), with constant folding by host
#      evaluation of rounding-mode-independent intrinsics (see `_rb_fold_allowed`) and
#      structural comparison of the remaining pure expression trees. Results compare with
#      `===` (bit-exact: signed zero and NaN payloads included), never with `==` or `isequal`.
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
# - Host folding evaluates `Core.IntrinsicFunction` calls on literal constants only, and
#   only when the folded bits are INDEPENDENT of the target's rounding mode and FP
#   environment (see `_rb_fold_allowed`): integer/bits intrinsics are two's-complement
#   modular; float comparisons return Bool; float selections (`neg`/`abs`/`min`/`max`/
#   `copysign`) return exactly an operand; `add`/`sub`/`mul` fold only when the exact real
#   result is representable, cross-checked against BigFloat at 65536 bits (which represents
#   the exact dyadic result of one IEEE operation exactly, so the check has no false
#   positives) — a representable result is identical under every rounding mode. Every other
#   float intrinsic (`div`, `fma`, `muladd`, `fpext`, `fptrunc`, `fptosi`, `fptoui`, the
#   `_fast` variants) can round or is target-dependent and is NEVER folded. Additionally
#   refused: state-reading/target-dependent intrinsics (`_RB_NOFOLD`), subnormal operands
#   (flush-to-zero on some targets), NaN or subnormal results (target-dependent bits); those
#   fold to "unknown" instead, which cannot prove equality. No FMA contraction is assumed:
#   Julia emits none without the `_fast` variants. A throw during folding aborts the proof
#   (speculating a trapping computation would change the semantics). Consequence: folds
#   whose exact result is not representable (e.g. `(1+eps)*(1-eps)`) are refused, so such
#   branches stay as they are — a conservative miss accepted for rounding-mode soundness.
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
# - Compile-time bounds: the scan resumes at the current position after a rewrite (no
#   restart from 1 — statements before it were already scanned), ifs whose proof failed are
#   not re-attempted (`ctx.failed`), the def index is maintained incrementally (removed
#   statements are forgotten, moved statements keep readable stale entries — see
#   `_rb_forget_defs!`), and the number of rewrites per pass is capped by
#   `_RB_MAX_REWRITES` (each rewrite still rebuilds the use map, O(size of IR)); beyond
#   the cap the remaining ifs are left untouched (conservative miss).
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

# Bound on the number of rewrites per pass invocation. Each rewrite rebuilds the use/def
# maps (O(size of the IR)), so without a bound the compile-time cost would grow
# quadratically in the number of rewrites on if-heavy code. Beyond the bound the remaining
# ifs are left untouched (a conservative miss, never an unsound rewrite).
const _RB_MAX_REWRITES = 64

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

# Intrinsics never evaluated on the host: state readers, atomics, raw llvmcall, target
# feature queries, and the fast-math variants (target-dependent semantics).
const _RB_NOFOLD_PATTERNS = (
    "pointer", "atomic", "cglobal", "llvmcall", "have_fma", "_fast",
    "array", "memory")
const _RB_NOFOLD = let
    s = Set{Any}()
    for n in names(Core.Intrinsics; all = true)
        sn = string(n)
        if any(p -> occursin(p, sn), _RB_NOFOLD_PATTERNS)
            try
                push!(s, getfield(Core.Intrinsics, n))
            catch
            end
        end
    end
    s
end

# Host-folding policy (rounding-mode independence, see the header "Soundness notes").
# Float comparisons return Bool: no rounding is involved.
const _RB_FLOAT_CMP = Set{Any}(getfield(Core.Intrinsics, n)
for n in (:eq_float, :ne_float, :lt_float, :le_float, :fpiseq))
# Float operations whose result is exactly an operand (or its sign flip): cannot round.
const _RB_FLOAT_EXACT_OPS = Set{Any}(getfield(Core.Intrinsics, n)
for n in (:neg_float, :abs_float, :min_float, :max_float,
    :copysign_float))
# Float arithmetic folded only when the exact real result is representable, cross-checked
# against BigFloat (`_rb_float_exact`): then every rounding mode produces the same bits.
const _RB_FLOAT_CHECKED_OPS = Set{Any}(getfield(Core.Intrinsics, n)
for n in (:add_float, :sub_float, :mul_float))

"""
    _rb_fold_allowed(f, constants, r) -> Bool

Whether folding `f(constants...)` on the host (result `r`) computes bits that are
independent of the target's rounding mode and FP environment. Integer and bits intrinsics
are two's-complement modular (no rounding mode exists for them) and fold freely. Float
comparisons return Bool and the exact selections cannot round. `add`/`sub`/`mul` fold only
when exact. Every other float-flavoured intrinsic (`div`, `fma`, `muladd`, `fpext`,
`fptrunc`, `fptosi`, `fptoui`, …) can round or is target-dependent: refused (the value
becomes "unknown", which cannot prove equality).
"""
function _rb_fold_allowed(
        f::Core.IntrinsicFunction, constants::Vector{Any}, @nospecialize(r))::Bool
    f in _RB_FLOAT_CMP && return true
    f in _RB_FLOAT_EXACT_OPS && return true
    f in _RB_FLOAT_CHECKED_OPS && return _rb_float_exact(f, constants, r)
    name = string(nameof(f))
    # Any other float-flavoured intrinsic may round or depend on the FP environment.
    occursin("float", name) || startswith(name, "fp") ? false : true
end

"""
    _rb_float_exact(f, constants, r) -> Bool

Exactness cross-check for `add_float`/`sub_float`/`mul_float`: is the host result `r` the
exact real result of the operation on `constants`? The exact real result of one operation
on IEEE float operands is a dyadic rational of bounded size (≤ ~2200 bits of alignment for
add/sub, ≤ 106 bits of mantissa for mul), so at 65536 bits `BigFloat` represents it
EXACTLY and the comparison has no false positives. When it holds, `r` is representable,
hence identical under every rounding mode (nearest, directed, …). Chained folds are
checked statement by statement: each step's inputs are literals or previously
Exact-checked constants, so the induction holds. Any error (non-float operand, …)
refuses the fold.
"""
function _rb_float_exact(
        f::Core.IntrinsicFunction, constants::Vector{Any}, @nospecialize(r))::Bool
    (r isa AbstractFloat && all(a -> a isa AbstractFloat, constants)) || return false
    return try
        setprecision(BigFloat, 65536) do
            ba = BigFloat.(constants)
            exact = f === Core.Intrinsics.add_float ? ba[1] + ba[2] :
                    f === Core.Intrinsics.sub_float ? ba[1] - ba[2] : ba[1] * ba[2]
            BigFloat(r) == exact
        end
    catch
        false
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
           !(f in _RB_NOFOLD)
            constants = Any[a.v for a in argsyms]
            if any(_rb_is_subnormal, constants)
                # Flush-to-zero targets would compute different bits: unknown, not a proof.
                syms[e.idx] = _RB_UNKNOWN
                continue
            end
            r = try
                f(constants...)
            catch
                return false
            end
            if r isa AbstractFloat && (isnan(r) || _rb_is_subnormal(r))
                # NaN payloads and subnormal results are target-dependent: unknown.
                syms[e.idx] = _RB_UNKNOWN
                continue
            end
            isbits(r) || (syms[e.idx] = _RB_UNKNOWN; continue)
            # Rounding-mode independence: refuse folds whose bits could depend on the
            # target's FP environment (see `_rb_fold_allowed`).
            _rb_fold_allowed(f, constants, r) || (syms[e.idx] = _RB_UNKNOWN; continue)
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
        _rb_exec_entries(rest_entries, env, syms, proj_slot, yield_syms) || return nothing
        return _rb_sym(B.terminator.val, env, syms)
    end
end

# ---------------------------------------------------------------------------
# The rewrite of one IfOp
# ---------------------------------------------------------------------------

# Mutable pass state. The use map is rebuilt after every rewrite (statement moves
# invalidate it); the def index is maintained incrementally (see `_rb_forget_defs!`).
# `failed` records the ifs whose proof already failed: re-attempting them after every
# restart of the block scan would make the pass quadratic. Skipping them can only miss a
# rewrite that a later sibling rewrite would have enabled (a conservative miss: the branch
# simply stays), never an unsound one. `rewrites` counts the rewrites against
# `_RB_MAX_REWRITES`.
mutable struct _RBCtx
    uses::Dict{Int,Vector{_RBOwner}}
    defs::IRStructurizer.DefIndex
    failed::Set{Int}
    rewrites::Int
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
            s.args[3] isa Int || return false
            proj_slot[pidx] = s.args[3]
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

        # --- Apply ---------------------------------------------------------------
        if shape === :RR
            _rb_splice!(B, if_idx, kept_entries)
            B.terminator = ReturnNode(keep_region.terminator.val)
            _rb_forget_defs!(ctx, [if_idx])
        elseif shape === :YY || kept_yielding
            # Value if, or early return keeping the yielding arm: splice the kept arm in
            # and redirect the projections to its yielded values.
            _rb_splice!(B, if_idx, kept_entries)
            kept_yields = keep_region.terminator.values
            for (p_idx, slot) in proj_slot
                IRStructurizer.replace_uses!(sci.entry, SSAValue(p_idx), kept_yields[slot])
                owner = proj_owner[p_idx]
                delete!(owner.block.body, p_idx)
            end
            _rb_forget_defs!(ctx, [if_idx; collect(keys(proj_slot))])
        else
            # Early return keeping the returning arm: drop the yielding arm, the
            # continuation and the projections, and return the kept arm's value.
            for e in rest_entries
                delete!(B.body, e.idx)
            end
            _rb_splice!(B, if_idx, kept_entries)
            B.terminator = ReturnNode(keep_region.terminator.val)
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
            if ctx.rewrites < _RB_MAX_REWRITES &&
               _rb_try_rewrite_if!(sci, b, idx, stmt, ctx)
                changed = true
                ctx.rewrites += 1
                # Rebuild the stale use map (uses move in ways that are not tracked
                # incrementally: replace_uses! redirects arbitrary owners), forget the
                # removed defs (see `_rb_forget_defs!`), and resume the scan at the
                # CURRENT position: it now holds the first spliced entry (a flat
                # certified call, never an IfOp), and every statement before it was
                # already scanned (their ifs are rewritten or recorded in `ctx.failed`).
                # Restarting from 1 would make the scan quadratic in the number of
                # rewrites for no semantic gain.
                ctx.uses = _rb_collect_uses(sci)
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
    ctx = _RBCtx(_rb_collect_uses(sci), IRStructurizer.defs(sci), Set{Int}(), 0)
    changed = _rb_rewrite_block!(sci, sci.entry, ctx)
    # Re-validate the structured invariants once after all the rewrites of the pass.
    (changed && verify) && _verify_structured_ir(sci)
    return sci
end
