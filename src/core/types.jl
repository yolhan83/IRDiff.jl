# An entry of an array that becomes undefined: `Base.unsetindex!` since Julia 1.14, which deprecates `Base._unsetindex!`
const _unsetindex! = isdefined(Base, :unsetindex!) ? getfield(Base, :unsetindex!) :
                     Base._unsetindex!
# The function that has a forward rule: that of Julia 1.13. The code of `Base.unsetindex!`, which Julia 1.14 calls, is
# differentiated: the rule made Julia crash on it (second order of the tests of `Dict`)
const _UNSETINDEX_FUNCTIONS = (Base._unsetindex!,)

# Shared core types, enums, and configuration for IRDiff.jl

#=============================================================================
 Activity classification (EnzymeCore-aligned + Mixed for hybrid structs)
=============================================================================#

@enum ActivityKind::UInt8 begin
    ACT_CONST = 0       # Inactive / constant (no derivative)
    ACT_ACTIVE = 1      # Purely immutable with differentiable floats (returned cotangent)
    ACT_DUPLICATED = 2  # Mutable container or view over mutable memory (in-place shadow)
    ACT_MIXED = 3       # Hybrid immutable struct with BOTH mutable and immutable float fields
end

"""
    Mixed{T, F, R}

Internal representation for a hybrid immutable struct `val::T` that contains both:
- mutable fields whose shadows live in `fshadow::F` (propagated forward, accumulated in-place),
- immutable differentiable fields whose cotangents live in `rgrad::R` (returned in reverse).
"""
struct Mixed{T,F,R}
    val::T
    fshadow::F
    rgrad::R
end

"""
    TangentBatch{B, T}

Batch of `B` forward-mode tangents of type `T` propagated simultaneously in a single pass.
"""
struct TangentBatch{B,T}
    vals::NTuple{B,T}
    @inline TangentBatch{B,T}(vals::Tuple) where {B,T} = new{B,T}(vals)
end
# A single method: with lanes of a small `Union` type (a field read at an index known at run time), the type of the
# first lane is split by the compiler, and the batch has the concrete type of its lanes. The lanes are the tangents
# of one value, so they have the same type
@inline TangentBatch(vals::NTuple{B,Any}) where {B} = _lane_batch(first(vals), vals)
@inline function _lane_batch(::T, vals::NTuple{B,Any}) where {T,B}
    all(x -> x isa T, vals) || _throw_lane_types()
    return TangentBatch{B,T}(map(x -> x::T, vals))
end
@noinline _throw_lane_types() = throw(ArgumentError(
    "IRDiff: the directions of a batched tangent have different types"))
@inline Base.getindex(b::TangentBatch, i::Int) = @inbounds b.vals[i]
@inline Base.length(::TangentBatch{B}) where {B} = B
@inline Base.length(::Type{<:TangentBatch{B}}) where {B} = B

#=============================================================================
 Checkpointing & Backend configuration (ADTypes.jl)
=============================================================================#

"""
    Revolve(n_checkpoints::Int=0)

Binomial checkpointing strategy for `ForOp` loops (critical for GPU VRAM and long loops).
When `n_checkpoints == 0`, uses `max(1, isqrt(n_steps))` checkpoints automatically.
"""
struct Revolve
    n_checkpoints::Int
end
Revolve() = Revolve(0)

"""
    AutoIRDiff{C, CR, ER, W, BW} <: ADTypes.AbstractADType

Reverse-mode AD backend powered by `IRStructurizer.jl` and `MistyClosures.jl`.

Fields:
- `checkpointing::C`: `nothing` (default, store-all) or `Revolve(n_checkpoints)`.
- `chainrules_fallback::CR`: `Val(true)` (default) or `Val(false)`.
- `enzyme_rules::ER`: `Val(true)` (default) or `Val(false)`, whether the `EnzymeRules` rules of other packages are used.
  `EnzymeRules.inactive` is always respected.
- `chainrules_warn::W`: `Val(true)` (default) or `Val(false)`, whether IRDiff warns when it takes an `rrule` of another
  package that was not named with [`@import_chainrule`](@ref).
- `boxes_warn::BW`: `Val(true)` (default) or `Val(false)`, whether IRDiff warns when a closure of your code captures a variable
  that is assigned more than once. Julia keeps it in a `Core.Box`, which slows down the function and its derivative.
"""
struct AutoIRDiff{C,CR,ER,W,BW} <: ADTypes.AbstractADType
    checkpointing::C
    chainrules_fallback::CR
    enzyme_rules::ER
    chainrules_warn::W
    boxes_warn::BW
end
function AutoIRDiff(checkpointing, chainrules_fallback::Val)
    AutoIRDiff(
        checkpointing, chainrules_fallback, Val(true))
end
function AutoIRDiff(checkpointing, chainrules_fallback::Val, enzyme_rules::Val)
    AutoIRDiff(
        checkpointing, chainrules_fallback, enzyme_rules, Val(true))
end
function AutoIRDiff(
        checkpointing, chainrules_fallback::Val, enzyme_rules::Val, chainrules_warn::Val)
    AutoIRDiff(
        checkpointing, chainrules_fallback, enzyme_rules, chainrules_warn, Val(true))
end

function AutoIRDiff(;
        checkpointing = nothing, chainrules_fallback::Union{Bool,Val} = Val(true),
        enzyme_rules::Union{Bool,Val} = Val(true), chainrules_warn::Union{Bool,Val} = Val(true),
        boxes_warn::Union{Bool,Val} = Val(true))
    AutoIRDiff(
        checkpointing, _val(chainrules_fallback), _val(enzyme_rules),
        _val(chainrules_warn), _val(boxes_warn))
end
_val(x::Val) = x
_val(x::Bool) = Val(x)

ADTypes.mode(::AutoIRDiff) = ADTypes.ReverseMode()

"""
    AutoIRDiffForward{CR, CS, ER, W, BW} <: ADTypes.AbstractADType

Forward-mode AD backend: a single tape-free pass over the same structured IR as [`AutoIRDiff`](@ref).

Fields:
- `chainrules_fallback::CR`: `Val(true)` (default) or `Val(false)`, whether `ChainRulesCore.frule`s are used.
- `chunksize::CS`: `nothing` (default, automatic) or an `Int` chunk size for batched forward mode.
- `enzyme_rules::ER`: `Val(true)` (default) or `Val(false)`, whether the `EnzymeRules.forward` rules of other
  packages are used.
- `chainrules_warn::W`: `Val(true)` (default) or `Val(false)`, whether IRDiff warns when it takes an `frule` of another
  package that was not named with [`@import_chainrule`](@ref).
- `boxes_warn::BW`: `Val(true)` (default) or `Val(false)`, whether IRDiff warns when a closure of your code captures a variable
  that is assigned more than once. Julia keeps it in a `Core.Box`, which slows down the function and its derivative.
"""
struct AutoIRDiffForward{CR,CS,ER,W,BW} <: ADTypes.AbstractADType
    chainrules_fallback::CR
    chunksize::CS
    enzyme_rules::ER
    chainrules_warn::W
    boxes_warn::BW
end
AutoIRDiffForward(cr::Val, chunksize) = AutoIRDiffForward(cr, chunksize, Val(true))
function AutoIRDiffForward(cr::Val, chunksize, er::Val)
    AutoIRDiffForward(cr, chunksize, er, Val(true))
end
function AutoIRDiffForward(cr::Val, chunksize, er::Val, chainrules_warn::Val)
    AutoIRDiffForward(cr, chunksize, er, chainrules_warn, Val(true))
end

function AutoIRDiffForward(;
        chainrules_fallback::Union{Bool,Val} = Val(true),
        chunksize::Union{Nothing,Int} = nothing,
        enzyme_rules::Union{Bool,Val} = Val(true),
        chainrules_warn::Union{Bool,Val} = Val(true),
        boxes_warn::Union{Bool,Val} = Val(true))
    AutoIRDiffForward(
        _val(chainrules_fallback), chunksize, _val(enzyme_rules), _val(chainrules_warn), _val(boxes_warn))
end
AutoIRDiffForward(cr::Val) = AutoIRDiffForward(cr, nothing)

ADTypes.mode(::AutoIRDiffForward) = ADTypes.ForwardMode()

"""
    TypeRef(T)

A Julia type handled as data. `DataType`, `UnionAll`, `Union`... have no concrete supertype: this is the only field of the
compiler part that holds one, and a collection of `TypeRef`s is a collection of a single concrete type. `TypeVar` and
`Vararg` only come from the parameters of a signature.
"""
struct TypeRef
    type::Union{Type,TypeVar,Core.TypeofVararg}
    function TypeRef(@nospecialize(T))
        T isa Union{Type,TypeVar,Core.TypeofVararg} && return new(T)
        return new(_widenconst(T))      # what inference knows of a value: `Core.Const`, `Core.PartialStruct`...
    end
end
Base.convert(::Type{TypeRef}, @nospecialize(T::Type)) = TypeRef(T)
TypeRef(T::TypeRef) = T

"""
    FuncRef(f)

Function called by a statement, `nothing` when it is not known: a single concrete type. Compare the field `f`.
"""
struct FuncRef
    f::Any
end

"""
    IRDiffConfig

Internal immutable compilation configuration: every option that changes the generated code, hence part of the keys of the
caches. Not part of the public API; use [`AutoIRDiff`](@ref) and [`AutoIRDiffForward`](@ref).
"""
struct IRDiffConfig
    checkpointing::Union{Nothing,Revolve}
    chainrules_fallback::Bool
    verify_ir::Bool
    forward::Bool
    # Types of the dual numbers of another package found in the arguments: handled as numbers (the derivative
    # of `*` is a product), not as the structs that they are
    numbers::TypeRef
    # Whether some arguments may share their memory, as in `f!(w, w)`: a write to one then changes the others
    aliased::Bool
    # Whether the value returned by the differentiated function is ignored (`f!(y, x)`); not for the calls inside
    discard_result::Bool
    # Number of forward-mode tangent directions propagated simultaneously (1 for scalar forward mode)
    width::Int
    # Whether the `EnzymeRules` rules of other packages are used (those of IRDiff always are)
    enzyme_rules::Bool
    # Whether IRDiff warns when it takes a rule of ChainRules of another package that was not imported
    chainrules_warn::Bool
    # Whether IRDiff warns when the code of the user has a variable in a `Core.Box`
    boxes_warn::Bool
    # A caller reads the previous contents of an array modified by this plan.
    restore_inputs::Bool
    # `Union` of the signatures of the calls whose rule of ChainRules is not used (`modifying_rules.jl`)
    ignored_rules::TypeRef
    # Types of the variables that Julia keeps in a `Core.Box`, as a `NamedTuple` type, or `Union{}` (`boxes.jl`)
    boxes::TypeRef
    # Whether a forward derivative follows the rules of the reverse mode, through their pullback (`rule_functions.jl`)
    reverse_rules::Bool
    # Whether `hcat(xs...)` is supposed to join something: without arrays it gives an `Any[]` (`base_calls.jl`)
    nonempty_splats::Bool
    # Methods that the inference sees in the place of the others: those of the functions of a device (`kernels.jl`)
    overlay::Union{Nothing,Core.MethodTable}
end

# The configuration `c` with other values for the fields that a compilation changes
function _derived_config(c::IRDiffConfig; numbers::TypeRef = c.numbers,
        aliased::Bool = c.aliased, discard_result::Bool = c.discard_result,
        width::Int = c.width, restore_inputs::Bool = c.restore_inputs,
        ignored_rules::TypeRef = c.ignored_rules, boxes::TypeRef = c.boxes,
        reverse_rules::Bool = c.reverse_rules, chainrules_warn::Bool = c.chainrules_warn,
        nonempty_splats::Bool = c.nonempty_splats,
        overlay::Union{Nothing,Core.MethodTable} = c.overlay)
    return IRDiffConfig(c.checkpointing, c.chainrules_fallback, c.verify_ir, c.forward,
        numbers, aliased, discard_result, width, c.enzyme_rules, chainrules_warn, c.boxes_warn,
        restore_inputs, ignored_rules, boxes, reverse_rules, nonempty_splats, overlay)
end
_with_numbers(c::IRDiffConfig, numbers::TypeRef) = _derived_config(c; numbers)
function _child_config(c::IRDiffConfig, aliased::Bool, restore::Bool)
    c.aliased === aliased && c.restore_inputs === restore && return c
    return _derived_config(
        c; aliased, discard_result = false, restore_inputs = restore)
end
function _with_discarded_result(c::IRDiffConfig, discard::Bool)
    return c.discard_result === discard ? c : _derived_config(c; discard_result = discard)
end
function _with_width(c::IRDiffConfig, width::Int)
    return c.width === width ? c : _derived_config(c; width)
end

function IRDiffConfig(;
        checkpointing::Union{Nothing,Revolve} = nothing,
        chainrules_fallback::Bool = true,
        verify_ir::Bool = true,
        forward::Bool = false,
        width::Int = 1,
        enzyme_rules::Bool = true,
        chainrules_warn::Bool = true,
        boxes_warn::Bool = true
)
    IRDiffConfig(checkpointing, chainrules_fallback, verify_ir, forward,
        TypeRef(Union{}), false, false, width, enzyme_rules, chainrules_warn, boxes_warn, false,
        TypeRef(Union{}), TypeRef(Union{}), false, false, nothing)
end

function IRDiffConfig(backend::AutoIRDiff)
    IRDiffConfig(
        checkpointing = backend.checkpointing,
        chainrules_fallback = (backend.chainrules_fallback isa Val{true}),
        enzyme_rules = (backend.enzyme_rules isa Val{true}),
        chainrules_warn = (backend.chainrules_warn isa Val{true}),
        boxes_warn = (backend.boxes_warn isa Val{true})
    )
end

function IRDiffConfig(backend::AutoIRDiffForward)
    IRDiffConfig(
        chainrules_fallback = (backend.chainrules_fallback isa Val{true}),
        forward = true,
        enzyme_rules = (backend.enzyme_rules isa Val{true}),
        chainrules_warn = (backend.chainrules_warn isa Val{true}),
        boxes_warn = (backend.boxes_warn isa Val{true})
    )
end

#=============================================================================
 Zero-allocation Stack & Tape
=============================================================================#

"""
    Stack{T}

Zero-allocation reusable stack backed by a `Vector{T}` and cursor `ptr::Int`.
`reset!(s)` sets `s.ptr = 0` and drops the references that `s` holds, without freeing capacity.
"""
mutable struct Stack{T}
    data::Vector{T}
    ptr::Int
end

Stack{T}(capacity::Int = 0) where {T} = Stack{T}(Vector{T}(undef, capacity), 0)

"""
    Tape{S<:Tuple}

Statically typed tuple of `Stack{T}` instances shared between forward and reverse passes.
"""
struct Tape{S<:Tuple}
    stacks::S
    # Never read: keeps an empty tape from being a singleton, so that each generated closure has an argument
    # stored unboxed. Julia 1.13 miscompiles calls to an `OpaqueClosure` without one (see `_ForwardClosure`).
    _unboxed::Bool
    Tape(stacks::S) where {S<:Tuple} = new{S}(stacks, true)
end
Tape() = Tape(())

"""
    TapeSlot

Descriptor of one statically typed slot in a `TapeLayout`.
"""
struct TapeSlot
    id::Int
    eltype::TypeRef
    kind::Symbol  # :value, :cond, :counter, :tag, :overwrite, :rule_tape, :sub_tape, :checkpoint
end

"""
    TapeLayout

Compile-time schema of all stacks required by a `CompiledADPlan`.
"""
struct TapeLayout
    slots::Vector{TapeSlot}
end

TapeLayout() = TapeLayout(TapeSlot[])

#=============================================================================
 Typed IR Value Keys (internal compiler maps/sets)
=============================================================================#

"""
    IRKey

Compact `isbits` identity for an IR value reference (`SSAValue`, `BlockArgument`, or `Argument`).
Used as a statically typed key in analysis and differentiation maps instead of `Any`.
"""
struct IRKey
    kind::UInt8  # 0 = SSAValue, 1 = BlockArgument, 2 = Argument
    id::Int
end

const IRKEY_SSA = UInt8(0)
const IRKEY_BARG = UInt8(1)
const IRKEY_ARG = UInt8(2)

@inline _ssa_key(id::Int) = IRKey(IRKEY_SSA, id)
@inline _barg_key(id::Int) = IRKey(IRKEY_BARG, id)
@inline _arg_key(n::Int) = IRKey(IRKEY_ARG, n)
@inline _is_ssa_key(k::IRKey) = k.kind == IRKEY_SSA
@inline _is_barg_key(k::IRKey) = k.kind == IRKEY_BARG
@inline _is_arg_key(k::IRKey) = k.kind == IRKEY_ARG

"""
    IRRef

Reference to a value of the original or emitted IR; anything else found in an operand is a constant.
"""
const IRRef = Union{SSAValue,BlockArgument,Argument}

# Any other value in the code: literal, `QuoteNode`, `GlobalRef`, `Undef`... The only field that holds an object of the user
struct Constant
    value::Any
end

"""
    Operand(x)

Operand of a statement: a single concrete type, so that a call with several operands is never resolved at run time. Pass
`Operand`s to functions, and look inside with `_raw(o) isa T` and the functions below.
"""
@wrapped struct Operand
    union::Union{SSAValue,Argument,BlockArgument,Constant}
    function Operand(@nospecialize(x))
        x isa Operand && return x
        x isa SSAValue && return new(x)
        x isa Argument && return new(x)
        x isa BlockArgument && return new(x)
        return new(Constant(x))
    end
end
_operands(xs::Vector{Operand}) = xs
function _operands(@nospecialize(xs))::Vector{Operand}
    out = Operand[]
    for i in 1:length(xs)
        push!(out, Operand(xs[i]))
    end
    return out
end
# The same as it is written in an `Expr`
function _raw(o::Operand)
    v = unwrap(o)
    return v isa Constant ? v.value : v
end
# `n` places without a value yet
_absent(n::Int)::Vector{Operand} = Operand[Operand(nothing) for _ in 1:n]
_raws(os::Vector{Operand})::Vector{Any} = Any[_raw(o) for o in os]
_is_nothing(o::Operand)::Bool = _raw(o) === nothing
# Number of an `SSAValue`, a `BlockArgument` or an `Argument`
function _id(o::Operand)::Int
    v = unwrap(o)
    return v isa SSAValue ? v.id : v isa BlockArgument ? v.id : (v::Argument).n
end
# Type of a `BlockArgument`, or of an `Undef`
function _barg_type(o::Operand)::TypeRef
    v = _raw(o)
    return TypeRef(v isa BlockArgument ? v.type : (v::Undef).type)
end
# Whether it designates a value computed by the code, or an argument
_is_ref(o::Operand)::Bool = !(unwrap(o) isa Constant)
_is_undef(o::Operand)::Bool = _raw(o) isa Undef
# Value of a `PiNode`
_pi_val(o::Operand)::Operand = Operand((_raw(o)::PiNode).val)
# A literal integer, or `default`
function _int(o::Operand, default::Int = 0)::Int
    v = _raw(o)
    return v isa Int ? v : default
end
# Type given by a `PiNode`, value of a `QuoteNode`, names of a `GlobalRef`
_pi_typ(o::Operand) = (_raw(o)::PiNode).typ
_quote_value(o::Operand) = (_raw(o)::QuoteNode).value
_global_mod(o::Operand)::Module = (_raw(o)::GlobalRef).mod
_global_name(o::Operand)::Symbol = (_raw(o)::GlobalRef).name

"""
    Statement

A statement of the code: one of these types and nothing else. A statement that is only a value is an `Operand`.
"""
const Statement = Union{Expr,PiNode,IfOp,ForOp,WhileOp,LoopOp,Operand}
function _statement(@nospecialize(x))::Statement
    x isa Expr && return x
    x isa PiNode && return x
    x isa IfOp && return x
    x isa ForOp && return x
    x isa WhileOp && return x
    x isa LoopOp && return x
    return Operand(x)
end
_statement(inst::Instruction)::Statement = _statement(inst[:stmt])
_result_type(inst::Instruction)::TypeRef = close_type(TypeRef(widen_type(inst[:type])))
# The statement as IRStructurizer stores it
_raw_statement(@nospecialize(s::Statement)) = s isa Operand ? _raw(s) : s
function _replace_statement!(block::Block, idx::Int, @nospecialize(s::Statement))
    (block.body[idx] = (; stmt = _raw_statement(s)); nothing)
end

# The parts of a `:call` or an `:invoke`
struct CallParts
    fn::FuncRef                # `FuncRef(nothing)` when it is only known at run time
    callee::Operand
    args::Vector{Operand}
    is_invoke::Bool
    mi::Union{Nothing,Core.MethodInstance,Core.CodeInstance}
end

# Key of an operand, `nothing` for a constant. A single method with branches: it is called on operands of unknown
# type, for which dispatch would be dynamic.
@inline function _ir_key(@nospecialize(v))::Union{Nothing,IRKey}
    v isa Operand && (v = unwrap(v))
    v isa SSAValue && return _ssa_key(v.id)
    v isa BlockArgument && return _barg_key(v.id)
    v isa Argument && return _arg_key(v.n)
    return nothing
end

"""
    IRMap{V}

Dictionary from IR values (see [`IRRef`](@ref)) to `V`, stored by [`IRKey`](@ref). Looking up a constant finds
nothing; storing under a constant is an error.
"""
struct IRMap{V}
    dict::Dict{IRKey,V}
end
IRMap{V}() where {V} = IRMap{V}(Dict{IRKey,V}())

Base.copy(m::IRMap{V}) where {V} = IRMap{V}(copy(m.dict))
function Base.get(m::IRMap, @nospecialize(v), @nospecialize(default))
    k = _ir_key(v)
    return k === nothing ? default : get(m.dict, k, default)
end
Base.getindex(m::IRMap, v::Union{IRRef,Operand}) = m.dict[_ir_key(v)::IRKey]
Base.haskey(m::IRMap, v::Union{IRRef,Operand}) = haskey(m.dict, _ir_key(v)::IRKey)
function Base.setindex!(m::IRMap{V}, x::V, v::Union{IRRef,Operand}) where {V}
    m.dict[_ir_key(v)::IRKey] = x
    return m
end
# Used by `_diff_if_rev!` to hide a placeholder zero cotangent from the branch
# maps (the first accumulation inside a branch must replace it, not add to it).
function Base.delete!(m::IRMap, v::Union{IRRef,Operand})
    k = _ir_key(v)
    k === nothing || delete!(m.dict, k)
    return m
end

#=============================================================================
 Static Analysis Results
=============================================================================#

"""
    AnalysisResult

Combined result of Activity, TBR (To-Be-Recorded), and Overwrite analyses on a `StructuredIRCode`.
"""
struct AnalysisResult
    arg_activities::Vector{ActivityKind}
    ssa_activities::Dict{Int,ActivityKind}
    blockarg_activities::Dict{Int,ActivityKind}
    ret_activity::ActivityKind
    tbr_ssas::Set{Int}
    tbr_blockargs::Set{Int}
    overwritten_stmts::Set{Int}        # SSA indices of mutating ops whose old value is needed in reverse
    mutated_roots::Set{IRKey}          # Argument/SSAValue roots mutated inside the function
    dead_throw_ssas::Set{Int}          # Terminal throw/unreachable SSA indices (primal-only)
    restore_calls::Set{Int}          # Calls whose writes must be undone for an earlier read
    restored_targets::Dict{Int,Vector{Operand}}   # The arguments of these calls that hold the memory to put back
    mutating_calls::Set{Int}           # Calls of functions without rule that modify an active argument
    # Statements that overwrite constant memory whose old value is needed in reverse, with this memory
    constant_overwrites::Dict{Int,Vector{Operand}}
    aliased_calls::Set{Int}            # Calls that modify an argument which may share its memory with another one
    written_roots::Set{IRKey}          # Roots of the memory that a call writes, with or without derivative
end

#=============================================================================
 Compiled Plan & Mutable Prep
=============================================================================#

"""
    AbstractADPlan

Compiled plan of either mode: code, hence constant for a differentiation of higher order.
"""
abstract type AbstractADPlan end
abstract type AbstractReverseADPlan <: AbstractADPlan end
abstract type AbstractForwardADPlan <: AbstractADPlan end
abstract type _AbstractForwardClosure end

"""
    CompiledADPlan{F, R, TL, Act}

Immutable, thread-safe compiled AD plan. The cache finds it by `(MethodInstance, activities, config)`, and compiles it
again when a method or a rule that it depends on is redefined.
"""
struct CompiledADPlan{F,R,TL,Act<:Tuple} <: AbstractReverseADPlan
    mi::Core.MethodInstance
    world_age::UInt
    activities::Act            # NTuple{N, ActivityKind}
    config::IRDiffConfig
    sci::IRStructurizer.StructuredIRCode
    fwds_mc::F                 # MistyClosure
    gradient_mc::F             # same tape, scalar result not demanded
    rev_mc::R                  # MistyClosure
    tape_layout::TL            # TapeLayout
    tape_type::TypeRef
    ret_activity::ActivityKind
    ret_type::TypeRef
    has_overwrites::Bool
end

# Never modified: the constant fields are read once. Not a plain `struct`, which would be copied where a derivative of
# higher order passes it to generated code (Hessians of small arrays took twice as long).
"""
    ADPrep{P<:AbstractReverseADPlan, S, T, InPlace}

Preparation object holding preallocated shadows and a reusable `Tape`. `InPlace` tells whether it is for a
function `f!(y, x)`. An execution uses the shadows and the tape until it returns: a preparation belongs to one task, and
the differentiated function must not run the same preparation again (reentrancy). This is not checked.
"""
mutable struct ADPrep{P<:AbstractReverseADPlan,S,T,InPlace}
    const plan::P
    const shadows::S
    const tape::T
end
function ADPrep(plan::P, shadows::S, tape::T,
        ::Val{I} = Val(false)) where {
        P<:AbstractReverseADPlan,S,T,I}
    return ADPrep{P,S,T,I}(plan, shadows, tape)
end
@inline _is_inplace(::ADPrep{P,S,T,I}) where {P,S,T,I} = I

#=============================================================================
 Rules Config Types
=============================================================================#

"""
    IRDiffRevConfig{NeedsPrimal, NeedsShadow, Width, Overwritten}

Alias for `EnzymeCore.EnzymeRules.RevConfig{NeedsPrimal, NeedsShadow, Width, Overwritten, false, false}`
(zero-overhead singleton, 100% compatible with all `EnzymeRules` methods).
"""
const IRDiffRevConfig{
NeedsPrimal,NeedsShadow,Width,Overwritten} = EnzymeCore.EnzymeRules.RevConfig{
    NeedsPrimal,NeedsShadow,Width,Overwritten,false,false}

function _rev_config(
        ::Val{NP} = Val(true), ::Val{NS} = Val(true), ::Val{W} = Val(1),
        ::Val{OW} = Val(())
) where {NP,NS,W,OW}
    IRDiffRevConfig{NP,NS,W,OW}()
end
# The configuration given to a rule of `EnzymeRules` for a call with `n` arguments. `overwritten` has an entry for the
# function and for each argument, as in Enzyme: all `true` (may be overwritten after the call), which is always right. The rule
# gives a shadow only for a `Duplicated` result: a number has none, and the rules of `Enzyme.@import_rrule` would build a wrong one
function _rule_config(n::Int, R::TypeRef)
    _rev_config(Val(true), Val(R.type <: EnzymeCore.Duplicated), Val(1),
        Val(ntuple(_ -> true, n + 1)))
end

"""
    IRDiffRuleConfig <: ChainRulesCore.RuleConfig{ChainRulesCore.HasReverseMode}

ChainRulesCore `RuleConfig` allowing higher-order ChainRules (`sum(f, x)`, `mapreduce`, etc.)
to invoke `IRDiff` via `rrule_via_ad`.
"""
struct IRDiffRuleConfig <: ChainRulesCore.RuleConfig{ChainRulesCore.HasReverseMode}
    config::IRDiffConfig
end
IRDiffRuleConfig() = IRDiffRuleConfig(IRDiffConfig())

#=============================================================================
 Custom Exceptions
=============================================================================#

struct IRDiffStructurizationError <: Exception
    func::Any
    argtypes::Any
    message::String
    locations::Vector{String}
end

function Base.showerror(io::IO, e::IRDiffStructurizationError)
    println(io, "IRDiffStructurizationError: failed to structurize ",
        e.func, " for ", e.argtypes)
    println(io, "  Reason: ", e.message)
    if !isempty(e.locations)
        println(io, "  Suspect source locations:")
        for loc in e.locations
            println(io, "    - ", loc)
        end
    end
    println(io,
        "  Hint: IRDiff supports structured Julia control flow (if/for/while). Avoid try/catch, @goto, or dynamic Any dispatch on active paths.")
end
