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
using ConstructionBase
using PrecompileTools: @compile_workload, @setup_workload
using LinearAlgebra

# 1. Core shared types & configuration
include("types.jl")
include("static.jl")

# 2. Task 1: Shadows, Tape, Cache (Modules 1 & 7)
include("placeholder.jl")
include("shadows.jl")
include("tape.jl")
include("cache.jl")

# 3. Task 2: Julia 1.13 Compiler compat, Interpreter & Static Analyses (Modules 2 & 3)
include("compiler_compat.jl")
include("interpreter.jl")
include("early_returns.jl")
include("redundant_branches.jl")
include("array_loops.jl")
include("dependencies.jl")
include("analysis.jl")

# 4. Task 3a: Primitives & Rules Engine (Module 5)
include("scalar_rules.jl")
include("primitives.jl")
include("rules.jl")

# 5. Task 4a: GPU High-Level Rules (Module 6)
include("gpu_rules.jl")

# 6. Task 3b: Structured AD Differentiation, Checkpointing & Compilation (Module 4)
include("differentiate.jl")
include("compile.jl")

# 7. Forward mode: tangents & jvp rules, then the tape-free structured transform
include("forward_rules.jl")
include("batch_rules.jl")
include("vector_changes.jl")
include("call_rewrites.jl")
include("effects.jl")
include("foreign_calls.jl")
include("factorization_rules.jl")
include("spectral_rules.jl")
include("solve_rules.jl")
include("qr_rules.jl")
include("dict_rules.jl")
include("float_parts.jl")
include("forward.jl")
include("liveness.jl")
include("static_closure.jl")
include("strict.jl")

export AutoIRDiff, AutoIRDiffForward, Revolve, IRDiffConfig,
       ActivityKind, ACT_CONST, ACT_ACTIVE, ACT_DUPLICATED, ACT_MIXED, Mixed,
       TangentBatch,
       Stack, Tape, TapeLayout, TapeSlot,
       CompiledADPlan, StaticADPlan, ADPrep,
       ForwardADPlan, StaticForwardADPlan, ForwardADPrep,
       IRDiffRevConfig, IRDiffRuleConfig, IRDiffStructurizationError,
# High-level AD API
       prepare_ad, prepare_pullback, prepare_gradient, static_prep,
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
       @import_chainrule, @ignore_rules,
# Re-exported EnzymeCore annotations
       Const, Active, Duplicated, DuplicatedNoNeed

include("docstrings.jl")
include("precompile.jl")

end # module IRDiff
