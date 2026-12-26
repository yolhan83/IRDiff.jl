using Test
using Random
using LinearAlgebra
using IRDiff
using IRStructurizer
using ADTypes
import EnzymeCore
import ChainRulesCore
import ChainRules
import DifferentiationInterface as DI
import DifferentiationInterfaceTest as DIT
using FiniteDifferences
using GPUArrays
using JLArrays

# Enforce strict zero scalar indexing on GPU arrays throughout the entire test suite (AUDIT §6.2)
GPUArrays.allowscalar(false)

# DifferentiationInterfaceTest 0.11.0 calls `gradient_and_hvp`, which DifferentiationInterface 0.7.22 deprecates, at
# each test of `hvp`: only these warnings are dropped (DifferentiationInterfaceTest no longer calls it on its `main`)
import Base.CoreLogging as CL
struct DropOldHVP{L<:CL.AbstractLogger} <: CL.AbstractLogger
    logger::L
end
CL.min_enabled_level(l::DropOldHVP) = CL.min_enabled_level(l.logger)
CL.shouldlog(l::DropOldHVP, args...) = CL.shouldlog(l.logger, args...)
CL.catch_exceptions(l::DropOldHVP) = CL.catch_exceptions(l.logger)
function CL.handle_message(l::DropOldHVP, level, message, args...; kwargs...)
    m = string(message)
    occursin("deprecated", m) && occursin("gradient_and_hvp", m) && return nothing
    return CL.handle_message(l.logger, level, message, args...; kwargs...)
end
CL.global_logger(DropOldHVP(CL.global_logger()))

#=============================================================================
 Helper types & custom rule functions (defined at top-level for compilation)
=============================================================================#

struct CacheTestNumber <: Real end

struct Point2D
    x::Float64
    y::Float64
end

mutable struct MutableState
    x::Float64
    y::Float64
end

struct HybridLayer
    w::Vector{Float64}
    b::Float64
end

struct NestedHybrid
    layer::HybridLayer
    scale::Float64
end

# Custom EnzymeRules function (Active scalar)
_custom_enzyme_scalar(x::Float64) = x^3 + 2.0 * x
function EnzymeCore.EnzymeRules.augmented_primal(
        ::EnzymeCore.EnzymeRules.RevConfig,
        ::EnzymeCore.Const{typeof(_custom_enzyme_scalar)},
        ::Type{<:EnzymeCore.Active},
        x::EnzymeCore.Active{Float64}
)
    return EnzymeCore.EnzymeRules.AugmentedReturn(
        _custom_enzyme_scalar(x.val), nothing, x.val)
end
function EnzymeCore.EnzymeRules.reverse(
        ::EnzymeCore.EnzymeRules.RevConfig,
        ::EnzymeCore.Const{typeof(_custom_enzyme_scalar)},
        dret::EnzymeCore.Active{Float64},
        tape::Float64,
        ::EnzymeCore.Active{Float64}
)
    return ((3.0 * tape^2 + 2.0) * dret.val,)
end

# Custom EnzymeRules function (Duplicated array)
_custom_enzyme_arr(x::Vector{Float64}) = sum(abs2, x) + 1.0
function EnzymeCore.EnzymeRules.augmented_primal(
        ::EnzymeCore.EnzymeRules.RevConfig,
        ::EnzymeCore.Const{typeof(_custom_enzyme_arr)},
        ::Type{<:EnzymeCore.Active},
        x::EnzymeCore.Duplicated{Vector{Float64}}
)
    return EnzymeCore.EnzymeRules.AugmentedReturn(
        _custom_enzyme_arr(x.val), nothing, nothing)
end
function EnzymeCore.EnzymeRules.reverse(
        ::EnzymeCore.EnzymeRules.RevConfig,
        ::EnzymeCore.Const{typeof(_custom_enzyme_arr)},
        dret::EnzymeCore.Active{Float64},
        ::Nothing,
        x::EnzymeCore.Duplicated{Vector{Float64}}
)
    x.dval .+= (2.0 * dret.val) .* x.val
    return (nothing,)
end

# Custom @import_chainrule scalar & InplaceableThunk array
_custom_cr_scalar(x::Float64) = exp(2.0 * x)
function ChainRulesCore.rrule(::typeof(_custom_cr_scalar), x::Float64)
    y = exp(2.0 * x)
    return y, dy -> (ChainRulesCore.NoTangent(), 2.0 * y * dy)
end
IRDiff.@import_chainrule _custom_cr_scalar(Float64)

const _INPLACE_THUNK_USED = Ref(false)
_custom_cr_inplace_vec(x::Vector{Float64}) = 3.0 .* x
function ChainRulesCore.rrule(::typeof(_custom_cr_inplace_vec), x::Vector{Float64})
    y = 3.0 .* x
    function pb(dy)
        dy_u = ChainRulesCore.unthunk(dy)
        dx = ChainRulesCore.InplaceableThunk(
            dst -> begin
                _INPLACE_THUNK_USED[] = true
                dst .+= 3.0 .* dy_u
                dst
            end,
            ChainRulesCore.@thunk(3.0 .* dy_u)
        )
        return (ChainRulesCore.NoTangent(), dx)
    end
    return y, pb
end
IRDiff.@import_chainrule _custom_cr_inplace_vec(Vector{Float64})

# Helper function for recursive AD compilation test
@noinline _nested_helper(a::Float64, b::Float64) = sin(a * b) + a * a

# Non-structurable function for diagnostic test
const _SCOPED_FACTOR = Base.ScopedValues.ScopedValue(1.0)
_unstructured_scope(x::Float64) = Base.ScopedValues.@with _SCOPED_FACTOR=>2.0 sin(x)

#=============================================================================
 Test Suite
=============================================================================#

# One line on `stderr` when each group starts, visible at once even when the output goes to a file. The results are on
# `stdout`, which is flushed at the same time.
const START = time()
function progress(message::String)
    flush(stdout)
    println(stderr, "[", lpad(round(Int, time() - START), 4), " s] ", message)
    flush(stderr)
    return nothing
end

include("groups.jl")
const SELECTED = ARGS == ["juliac"] ? String[] : selected_tests(ARGS)
isempty(ARGS) && check_ci_groups()
progress(i::Int, name::String) = progress("$i/$(length(SELECTED)) $name")

if ARGS == ["juliac"]
    progress("juliac.jl")
    include("juliac.jl")
else
    # The files of the selection (see `test/groups.jl`)
    for (i, file) in enumerate(SELECTED)
        progress(i, file)
        include(file)
    end
end
progress("all the tests have passed")
