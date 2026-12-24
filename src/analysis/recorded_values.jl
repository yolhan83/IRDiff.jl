#=============================================================================
 Values to record: those that the derivative of an operation needs
=============================================================================#

const _LINEAR_OPS = let s = _functions([
        Base.:+, Base.:-, Base.copy, Base.deepcopy,
        Base.transpose, LinearAlgebra.transpose,
        Base.adjoint, LinearAlgebra.adjoint,
        Base.view, Base.maybeview, Base.reshape, Base.vec, memory_slice,
        Core.tuple, Core.getfield, Base.getfield,
        Base.real, Base.imag, Base.conj, Base.complex, Base.float,
        Base.convert, Base.promote, Base.identity,
        Core.Intrinsics.add_float, Core.Intrinsics.sub_float, Core.Intrinsics.neg_float,
        Core.Intrinsics.fptrunc, Core.Intrinsics.fpext,
        Core.Intrinsics.sitofp, Core.Intrinsics.uitofp
    ])
    _add_if_defined!(s, Core.Intrinsics, :add_float_fast)
    _add_if_defined!(s, Core.Intrinsics, :sub_float_fast)
    _add_if_defined!(s, Core.Intrinsics, :neg_float_fast)
    s
end

# sum(f, x) may need x again in reverse, e.g. when f is abs2.
function _linear_call(f::FuncRef, args::Vector{Operand})
    f in _LINEAR_OPS || (f.f === Base.sum && length(args) == 1)
end

const _BILINEAR_OPS = let s = _functions([
        Base.:*, LinearAlgebra.dot,
        Core.Intrinsics.mul_float
    ])
    _add_if_defined!(s, Core.Intrinsics, :mul_float_fast)
    s
end

const _DIV_OPS = let s = _functions([
        Base.:/, Core.Intrinsics.div_float
    ])
    _add_if_defined!(s, Core.Intrinsics, :div_float_fast)
    s
end

const _NONLINEAR_UNARY_OPS = let s = _functions([
        Base.sin, Base.cos, Base.tan, Base.sec, Base.csc, Base.cot,
        Base.sinpi, Base.cospi, Base.tanpi,
        Base.sinh, Base.cosh, Base.tanh, Base.asin, Base.acos, Base.atan,
        Base.asinh, Base.acosh, Base.atanh,
        Base.exp, Base.exp2, Base.exp10, Base.expm1,
        Base.log, Base.log2, Base.log10, Base.log1p,
        Base.sqrt, Base.cbrt, Base.abs, Base.abs2, Base.inv, Base.sign,
        Base.rad2deg, Base.deg2rad,
        Core.Intrinsics.sqrt_llvm, Core.Intrinsics.abs_float
    ])
    for sym in (:sin_fast, :cos_fast, :tan_fast, :exp_fast, :exp2_fast, :exp10_fast,
        :log_fast, :log2_fast, :log10_fast)
        _add_if_defined!(s, Base.Math, sym)
    end
    s
end

# Functions of two numbers or more: their derivative needs all of them as soon as one is active
const _NONLINEAR_OPS = _functions([
    Base.atan, Base.hypot, Base.max, Base.min, Base.log, Base.copysign, Base.flipsign,
    Core.Intrinsics.max_float, Core.Intrinsics.min_float, Core.Intrinsics.copysign_float
])
const _POWER_OPS = let s = _functions([Base.:(^)])
    _add_if_defined!(s, Base.Math, :pow_llvm)
    s
end

struct _RecordedValues
    acts::_Activities
    ssas::Set{Int}
    variables::Set{Int}
end
_RecordedValues(acts::_Activities) = _RecordedValues(acts, Set{Int}(), Set{Int}())

_is_varied(n::_RecordedValues, v::Operand)::Bool = _known(n.acts, v) != ACT_CONST
function _record!(n::_RecordedValues, v::Operand)
    index = n.acts.work.index
    if _raw(v) isa PiNode
        _record!(n, _pi_val(v))
    elseif _raw(v) isa SSAValue
        _id(v) in index.dead || push!(n.ssas, _id(v))
    elseif _raw(v) isa BlockArgument
        # The reverse of a counted loop computes its index again
        _id(v) in index.ivs || push!(n.variables, _id(v))
    end
    return nothing
end
_record!(n::_RecordedValues, vals::Vector{Operand}) = foreach(v -> _record!(n, v), vals)

function _visit!(n::_RecordedValues, block::Block)
    for inst in instructions(block)
        inst.ssa_idx in n.acts.work.index.dead && continue
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            _walk_child_blocks(b -> _visit!(n, b), stmt)
        else
            callee, args = extract_call_target(stmt)
            callee.f === nothing || is_inactive_call(stmt) ||
                _record_operands!(n, inst.ssa_idx, callee, args)
        end
    end
    return nothing
end

function _record_operands!(
        n::_RecordedValues, idx::Int, callee::FuncRef, args::Vector{Operand})
    is_active = get(n.acts.ssas, idx, ACT_CONST) != ACT_CONST
    _with_function(
        _record_for!, callee, _RECORDED_FUNCTIONS, false, n, args, idx, is_active) &&
        return nothing
    len = length(args)
    varied = Bool[_is_varied(n, a) for a in args]
    if _linear_call(callee, args)
        # Linear ops do NOT require active value operands to be recorded
    elseif callee in _BILINEAR_OPS
        # Each factor is needed if another one is active
        (len == 2 || len > 2 && is_active) || return nothing
        for (k, a) in enumerate(args)
            count(varied) > varied[k] && _record!(n, a)
        end
    elseif callee in _DIV_OPS && len >= 2
        _record_quotient!(n, args[1], args[2])
    elseif callee.f === Base.:(\) && len >= 2
        _record_quotient!(n, args[2], args[1])
    elseif callee in _NONLINEAR_UNARY_OPS && len == 1
        varied[1] && _record!(n, args[1])
    elseif callee in _POWER_OPS && len >= 2
        (varied[1] || varied[2]) && _record!(n, args[1])
        varied[1] && _record!(n, args[2])
    elseif callee in _NONLINEAR_OPS && len >= 2
        (varied[1] || varied[2]) && _record!(n, args[1:2])
    elseif callee.f === Base.clamp && len >= 3
        any(varied[1:3]) && _record!(n, args[1:3])
    elseif is_active || any(varied)
        # Non-primitive call / EnzymeRules / ChainRules / GPU rules: conservatively mark the local operands,
        # the constant ones too: the derivative of the others depends on them
        for a in args
            _known(n.acts, a) == ACT_DUPLICATED && !(_raw(a) isa BlockArgument) ||
                _record!(n, a)
        end
    end
    return nothing
end
# Of `x / y`
function _record_quotient!(n::_RecordedValues, x::Operand, y::Operand)
    (_is_varied(n, x) || _is_varied(n, y)) && _record!(n, y)
    _is_varied(n, y) && _record!(n, x)
    return nothing
end

# Functions that need only some of their arguments. A method returns `false` for the calls that it leaves to the general
# case. The value of an array is recorded by its shadow, except for a variable of a loop.
const _RECORDED_FUNCTIONS = (
    Core.ifelse, Base.ifelse, Core.getfield, Base.fma, Base.muladd,
    Core.Intrinsics.fma_float, LinearAlgebra.mul!, Base.getindex, Base.setindex!,
    Core.memoryrefnew, Core.memoryrefget, Core.memoryrefset!, Base.maximum, Base.minimum,
    LinearAlgebra.det, Base.fill!, Base.copyto!)

function _record_for!(::Union{typeof(Core.ifelse),typeof(Base.ifelse)}, n::_RecordedValues,
        args::Vector{Operand}, ::Int, ::Bool)::Bool
    length(args) >= 3 || return false
    (_is_varied(n, args[2]) || _is_varied(n, args[3])) && _record!(n, args[1])
    return true
end
# Tuple indexed at run time
function _record_for!(::typeof(Core.getfield), n::_RecordedValues,
        args::Vector{Operand}, ::Int, is_active::Bool)::Bool
    length(args) >= 2 && !(_raw(args[2]) isa Union{Int,QuoteNode}) || return false
    is_active && _record!(n, args[2])
    return true
end
function _record_for!(::Union{typeof(Base.fma),typeof(Base.muladd),Core.IntrinsicFunction},
        n::_RecordedValues, args::Vector{Operand}, ::Int, ::Bool)::Bool
    length(args) >= 3 || return false
    _is_varied(n, args[2]) && _record!(n, args[1])
    _is_varied(n, args[1]) && _record!(n, args[2])
    return true
end
function _record_for!(::typeof(LinearAlgebra.mul!), n::_RecordedValues,
        args::Vector{Operand}, ::Int, ::Bool)::Bool
    length(args) >= 3 || return false
    if _is_varied(n, args[1])
        _is_varied(n, args[3]) && _record!(n, args[2])
        _is_varied(n, args[2]) && _record!(n, args[3])
        _record!(n, args[4:min(5, end)])
    end
    return true
end
function _record_for!(::typeof(Base.getindex), n::_RecordedValues, args::Vector{Operand},
        ::Int, is_active::Bool)::Bool
    length(args) >= 2 || return false
    (is_active || _is_varied(n, args[1])) && _record_access!(n, args[1], args[2:end])
    return true
end
function _record_for!(::typeof(Base.setindex!), n::_RecordedValues, args::Vector{Operand},
        ::Int, ::Bool)::Bool
    length(args) >= 3 || return false
    (_is_varied(n, args[1]) || _is_varied(n, args[2])) &&
        _record_access!(n, args[1], args[3:end])
    return true
end
function _record_for!(::typeof(Core.memoryrefnew), n::_RecordedValues,
        args::Vector{Operand}, ::Int, is_active::Bool)::Bool
    length(args) >= 2 || return false
    (is_active || _is_varied(n, args[1])) && _record!(n, args[2])
    return true
end
function _record_for!(::typeof(Core.memoryrefget), n::_RecordedValues,
        args::Vector{Operand}, ::Int, is_active::Bool)::Bool
    isempty(args) && return false
    (is_active || _is_varied(n, args[1])) && _record_access!(n, args[1], Operand[])
    return true
end
function _record_for!(::typeof(Core.memoryrefset!), n::_RecordedValues,
        args::Vector{Operand}, ::Int, is_active::Bool)::Bool
    isempty(args) && return false
    (is_active || any(a -> _is_varied(n, a), args[1:min(2, end)])) &&
        _record_access!(n, args[1], Operand[])
    return true
end
function _record_access!(n::_RecordedValues, array::Operand, indices::Vector{Operand})
    _record!(n, indices)
    _raw(array) isa BlockArgument && _record!(n, array)
    return nothing
end
# The result itself
function _record_for!(
        ::Union{typeof(Base.maximum),typeof(Base.minimum),typeof(LinearAlgebra.det)},
        n::_RecordedValues, args::Vector{Operand}, idx::Int, is_active::Bool)::Bool
    length(args) == 1 || return false
    is_active && push!(n.ssas, idx)
    return true
end
function _record_for!(
        ::typeof(Base.fill!), ::_RecordedValues, ::Vector{Operand}, ::Int, ::Bool)
    true
end
# The reverse copy needs both offsets and the count, including
# values computed outside the loop that performs the copy.
function _record_for!(::typeof(Base.copyto!), n::_RecordedValues, args::Vector{Operand},
        ::Int, ::Bool)::Bool
    length(args) == 5 && _record!(n, args[[2, 4, 5]])
    return true
end
