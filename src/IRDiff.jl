module IRDiff

using Core: MethodInstance, CodeInfo, SSAValue, Argument, ReturnNode, PiNode, QuoteNode,
            GlobalRef
using Compiler: Compiler as CC, IRCode
using IRStructurizer
using IRStructurizer: StructuredIRCode, Block, BlockArgument, ControlFlowOp,
                      IfOp, ForOp, WhileOp, LoopOp, TryOp,
                      YieldOp, ContinueOp, BreakOp, ConditionOp, LeaveOp,
                      Undef, UnstructuredControlFlowError,
                      instructions, arguments, terminator, operands, blocks,
                      ssavalue, value_type, source_location, carries, init_value, body_arg,
                      after_arg, term_value
using MistyClosures: MistyClosure
using WrappedUnions: @wrapped, unwrap
using EnzymeCore
using EnzymeCore: Annotation, Const, Active, Duplicated, DuplicatedNoNeed, MixedDuplicated,
                  make_zero, make_zero!
using EnzymeCore.EnzymeRules
using ChainRulesCore
using ChainRulesCore: rrule, rrule_via_ad, NoTangent, ZeroTangent, AbstractZero,
                      Tangent, Thunk, InplaceableThunk, unthunk, ProjectTo, RuleConfig,
                      HasReverseMode, HasForwardsMode
import ChainRules
using ADTypes
using GPUArraysCore: AbstractGPUArray
using Adapt
using PrecompileTools: @compile_workload, @setup_workload
using LinearAlgebra
import Random
import SparseArrays

# What the whole package shares: types, configuration, shadows, tape, plans already compiled
include("core/types.jl")
include("core/static.jl")
include("core/placeholder.jl")
include("core/kernel_array.jl")
include("core/type_activity.jl")
include("core/shadows.jl")
include("core/shadow_form.jl")
include("core/cotangents.jl")
include("core/tape.jl")
include("core/cache.jl")
include("core/rule_notes.jl")

# Access to the compiler of Julia, and preparation of the code to differentiate
include("compiler/compiler_compat.jl")
include("compiler/interpreter.jl")
include("compiler/opaque_functions.jl")
include("compiler/boxes.jl")
include("compiler/early_returns.jl")
include("compiler/array_loops.jl")

# Facts about this code
include("analysis/dependencies.jl")
include("analysis/calls.jl")
include("analysis/call_targets.jl")
include("analysis/dataflow.jl")
include("analysis/memory_roots.jl")
include("analysis/activity.jl")
include("analysis/recorded_values.jl")
include("analysis/overwrites.jl")
include("analysis/analyze.jl")

# Rules of reverse mode, and choice of the rule of a call
include("rules/rule_system.jl")
include("rules/scalar_rules.jl")
include("rules/primitives.jl")
include("rules/array_primitives.jl")
include("rules/restored_memory.jl")
include("rules/import_chainrule.jl")
include("rules/enzyme_rules.jl")
include("rules/chainrules.jl")
include("rules/resolution.jl")
include("rules/arrays/kinds.jl")
include("rules/arrays/unbroadcast.jl")
include("rules/arrays/broadcast.jl")
include("rules/elementwise.jl")
include("rules/arrays/fused_reverse.jl")
include("rules/arrays/reductions.jl")
include("rules/arrays/structure.jl")
include("rules/arrays/indexing.jl")
include("rules/arrays/linear_algebra.jl")
include("rules/arrays/dispatch.jl")

# Reverse mode: a pass that records, a pass that reads backwards
include("reverse/run_time.jl")
include("reverse/value_types.jl")
include("reverse/builder.jl")
include("reverse/strategies.jl")
include("reverse/context.jl")
include("reverse/rematerialization.jl")
include("reverse/kernel_values.jl")
include("reverse/shadow_flow.jl")
include("reverse/call_support.jl")
include("reverse/transform.jl")
include("reverse/statements.jl")
include("reverse/primal_needs.jl")
include("reverse/recomputed_values.jl")
include("reverse/control_flow.jl")
include("reverse/checkpointing.jl")
include("reverse/forward_pass.jl")
include("reverse/reverse_pass.jl")
include("reverse/thread_sharing.jl")
include("reverse/threads.jl")
include("reverse/activities.jl")
include("reverse/compile.jl")
include("reverse/prepare.jl")
include("reverse/execute.jl")
include("reverse/api.jl")

# Rules of forward mode, for one direction and for several at once
include("rules/forward/tangents.jl")
include("rules/forward/scalars.jl")
include("rules/forward/arrays.jl")
include("rules/forward/kernels.jl")
include("rules/forward/broadcast.jl")
include("rules/forward/reductions.jl")
include("rules/forward/linear_algebra.jl")
include("rules/forward/ranges.jl")
include("rules/forward/bridges.jl")
include("rules/forward/resolution.jl")
include("rules/batch/tangents.jl")
include("rules/batch/scalars.jl")
include("rules/batch/arrays.jl")
include("rules/batch/broadcast.jl")
include("rules/batch/reductions.jl")
include("rules/batch/linear_algebra.jl")
include("rules/batch/bridges.jl")

# Functions replaced by loops, and rules shared by both modes
include("rules/rule_functions.jl")
include("rules/broadcast_once.jl")
include("rules/vector_changes.jl")
include("rules/sparse_writes.jl")
include("rules/loops.jl")
include("rules/factorization_rules.jl")
include("rules/spectral_rules.jl")
include("rules/spectral_functions.jl")
include("rules/base_functions.jl")
include("rules/solve_rules.jl")
include("rules/qr_rules.jl")
include("rules/dict_rules.jl")
include("rules/float_parts.jl")
include("rules/batch/reverse_code.jl")

# Passes that name the functions above
include("compiler/call_rewrites.jl")
include("compiler/derived_functions.jl")
include("compiler/base_calls.jl")
include("compiler/thread_loops.jl")
include("analysis/effects.jl")
include("analysis/foreign_calls.jl")
include("analysis/constant_writes.jl")
include("analysis/modifying_rules.jl")
include("analysis/overwritten_globals.jl")

# Forward mode: a single pass, without tape
include("forward/plans.jl")
include("forward/emission.jl")
include("forward/tangent_sums.jl")
include("forward/control_flow.jl")
include("forward/statements.jl")
include("forward/calls.jl")
include("forward/threads.jl")
include("forward/opaque_closures.jl")
include("forward/run_time_calls.jl")
include("forward/call_rewrites.jl")
include("forward/compile.jl")
include("forward/nested.jl")
include("forward/api.jl")
include("rules/called_functions.jl")
include("rules/opaque_calls.jl")

# From the generated code to a function of Julia
include("compiler/liveness.jl")
# The largest number of arguments of a closure turned into an ordinary function
const _STATIC_MAX_ARGS = 64
include("compiler/kernel_memory.jl")
include("compiler/static_closure.jl")
include("compiler/kernels.jl")
include("compiler/kernel_tape.jl")
include("compiler/strict.jl")

export AutoIRDiff, AutoIRDiffForward, Revolve, IRDiffConfig,
       ActivityKind, ACT_CONST, ACT_ACTIVE, ACT_DUPLICATED, ACT_MIXED, Mixed,
       TangentBatch,
       Stack, Tape, TapeLayout, TapeSlot,
       CompiledADPlan, StaticADPlan, ADPrep,
       ForwardADPlan, StaticForwardADPlan, ForwardADPrep,
       IRDiffRevConfig, IRDiffRuleConfig, IRDiffStructurizationError,
# High-level AD API
       prepare_ad, prepare_pullback, prepare_pullback_inplace, prepare_gradient,
       static_prep,
       value_and_pullback, value_and_pullback!, pullback, pullback!,
       value_and_gradient, value_and_gradient!, gradient, gradient!,
       prepare_pushforward, prepare_pushforward_inplace,
       value_and_pushforward, value_and_pushforward!, pushforward, pushforward!,
       value_and_pushforward_batch, value_and_pushforward_batch!,
       pushforward_batch, pushforward_batch!,
# Shadow & tape helpers
       classify_type, is_inactive_type, make_shadow, zero_shadow!,
       accumulate_tangent, accumulate_tangent!,
       reset!, push_tape!, pop_tape!, get_stack, checkpoint_ptrs, restore_ptrs!,
       clear_plan_cache!,
# Rules & Macros
       @import_chainrule, @ignore_rules, find_rules, CallRules, AvailableRule,
# Re-exported EnzymeCore annotations
       Const, Active, Duplicated, DuplicatedNoNeed

include("find_rules.jl")
include("clear_caches.jl")
include("extension_interface.jl")
include("docstrings.jl")
include("compiler_entries.jl")
include("precompile.jl")

end # module IRDiff
