#=============================================================================
 ChainRulesCore bridge
=============================================================================#

function _is_concrete_rrule_method(m::Method, f_param_idx::Int)::Bool
    params = _params(m.sig)
    length(params) >= f_param_idx || return false
    pf = params[f_param_idx]
    (pf === Any || pf === Function) && return false
    if f_param_idx == 2
        (Tuple{typeof(ChainRulesCore.rrule),_IRDiffDummyCallable,Vararg{Any}} <: m.sig) &&
            return false
    elseif f_param_idx == 3
        (Tuple{typeof(ChainRulesCore.rrule),IRDiffRuleConfig,
            _IRDiffDummyCallable,Vararg{Any}} <: m.sig) && return false
    end
    return true
end

# The functions that IRDiff differentiates itself, such as `fill!`: the rules of ChainRules.jl do not replace it.
# Those of `task_local_storage(key, value)` say that it has no derivative, and lose the one of the value. That of `filter`
# would call the function of the user again for each direction.
function _skips_chainrules(f::FuncRef, argtypes::TypeRef)::Bool
    return _has_known_targets(f) || f.f === filter ||
           f.f === task_local_storage && length(_type_list(argtypes.type)) <= 2
end

_is_from_chainrules(m::Method) = nameof(Base.moduleroot(m.module)) === :ChainRules

function _has_concrete_rrule(sig::TypeRef, f_param_idx::Int, user_only::Bool)::Bool
    return _concrete_rrule(sig, f_param_idx, user_only) !== nothing
end
function _concrete_rrule(
        sig::TypeRef, f_param_idx::Int, user_only::Bool)::Union{Nothing,Method}
    full_sig = if sig.type isa DataType
        TypeRef(Tuple{typeof(ChainRulesCore.rrule),_params(sig.type)...})
    else
        u = Base.unwrap_unionall(sig.type)
        u isa DataType ? TypeRef(Tuple{typeof(ChainRulesCore.rrule),u.parameters...}) :
        return nothing
    end
    full_sig.type === Union{} && return nothing
    ms = Base._methods_by_ftype(full_sig.type, -1, Base.get_world_counter())
    ms isa Vector || return nothing
    for mm in ms
        match = mm::Core.MethodMatch
        match.fully_covers || continue
        cand = match.method
        user_only && _is_from_chainrules(cand) && continue
        _is_concrete_rrule_method(cand, f_param_idx) && return cand
    end
    return nothing
end

# With `@opt_out`, a package asks to differentiate the code of its function for some types, for which a more general rule would
# be wrong: the rule then returns `nothing`. Julia knows it at compile time. A rule that returns `nothing` for some values only
# is kept, and throws an error for them (`chainrule_fwd`).
function _declines(rule::FuncRef, head::TypeRef, f::FuncRef, argtypes::TypeRef)::Bool
    tt = TypeRef(Tuple{
        _params(head.type)...,Core.Typeof(f.f),_raw_types(_type_list(argtypes.type))...})
    return infer_return_type(rule, tt.type) === Nothing
end
function _rrule_declines(f::FuncRef, argtypes::TypeRef)
    _declines(
        FuncRef(ChainRulesCore.rrule), TypeRef(Tuple{IRDiffRuleConfig}), f, argtypes)
end

"""
    has_chainrule(f, argtypes, config::IRDiffConfig; user_only = false)::Bool

Return `true` if `(f, argtypes)` is explicitly imported via `@import_chainrule`,
or if `config.chainrules_fallback` is enabled and a concrete `ChainRulesCore.rrule`
method exists. With `user_only`, rules defined in `ChainRules.jl` itself do not count,
while explicit user-defined rules are always respected. A rule that always returns `nothing` does not count.
"""
function has_chainrule(f::FuncRef, argtypes::TypeRef, config::IRDiffConfig;
        user_only::Bool = false)::Bool
    is_imported_chainrule(f, argtypes) && return true
    config.chainrules_fallback || return false
    skip_chainrules = user_only || _skips_chainrules(f, argtypes)

    ts = _type_list(argtypes.type)
    FT = Core.Typeof(f.f)
    found = _has_concrete_rrule(
        TypeRef(Tuple{FT,_raw_types(ts)...}), 2, skip_chainrules) ||
            _has_concrete_rrule(
        TypeRef(Tuple{IRDiffRuleConfig,FT,_raw_types(ts)...}), 3, skip_chainrules)
    return found && !_rrule_declines(f, argtypes)
end

"""
    chainrule_fwd(rcfg::IRDiffRuleConfig, f, args...)

Invoke `ChainRulesCore.rrule(rcfg, f, args...)` and return `(y, pb)`, throwing
an explicit error if `rrule` returns `nothing`.
"""
# The result of an `rrule` in which the code writes later must not share the memory of an argument: the `rrule` does
# not see what is written in it, and the derivative would be wrong
function _check_rule_alias(y::AbstractArray, f, args...)
    for a in args
        a isa AbstractArray && Base.mightalias(y, a) && _throw_rule_alias(f, args)
    end
    return nothing
end
# Format the diagnostic at specialization time. Even an untaken throw branch
# must be statically callable in a trimmed executable.
@generated function _throw_rule_alias(f::F, args::T) where {F,T<:Tuple}
    m = parentmodule(F)
    fun = Base.issingletontype(F) ? F.instance : F
    name = m === Base || m === Core ? string(nameof(fun)) : string(m, ".", nameof(fun))
    types = join(("::" * string(nameof(a)) for a in T.parameters), ", ")
    msg = (
        "IRDiff: the `rrule` of `$(name)` returns an array that shares the memory of one of its arguments, and the " *
        "code writes in it later: the rule does not see this write, and the derivative would be wrong. Ignore the " *
        "rules of this function, so that IRDiff differentiates its code: `IRDiff.@ignore_rules $(name)($(types))`, " *
        "or write a rule of `EnzymeRules` for it.")
    return :(throw(ArgumentError($msg)))
end

# The signature of a call as it is written in `@ignore_rules`
function _rule_signature(f, argtypes)
    m = parentmodule(f)
    name = m === Base || m === Core || m === Main ? string(nameof(f)) :
           string(m, ".", nameof(f))
    types = join(("::" * _type_name(T) for T in argtypes.parameters), ", ")
    return name * "(" * types * ")"
end
function _type_name(T)
    T isa DataType && isdefined(T, :instance) && T.instance isa Function ?
    "typeof(" * string(nameof(T.instance)) * ")" :
    T isa DataType ? string(nameof(T)) : string(T)
end
@noinline function _throw_rrule_type(f, argtypes, R, T)
    sig = _rule_signature(f, argtypes)
    throw(ArgumentError(
        "IRDiff: the `rrule` of `$(sig)` gives a result of type `$(R)`, and the call gives one of type `$(T)`: the " *
        "rule cannot replace the call. Ignore the rules of this function, so that IRDiff differentiates its code: " *
        "`IRDiff.@ignore_rules $(sig)`, or write a rule of `EnzymeRules` for it."))
end

@inline function chainrule_fwd(rcfg::IRDiffRuleConfig, f, args...)
    res = ChainRulesCore.rrule(rcfg, f, args...)
    res === nothing &&
        error("ChainRulesCore.rrule returned nothing for $(typeof(f)) with argument types $(typeof(args))")
    return res
end

@inline _zero_active_cotangent(x::Number) = zero(x)
@inline _zero_active_cotangent(x::Tuple) = map(_zero_active_cotangent, x)
@inline _zero_active_cotangent(x) = make_shadow(x)

# An object of type `T`, whose fields may have got other types, such as a lazy array. With the same types, no constructor is called:
# cotangents need not obey its checks (the derivatives of ordered endpoints can have opposite signs).
@inline @generated function _from_fields(::Type{T}, fields::F) where {T,F<:Tuple}
    values = (:(getfield(fields, $i)) for i in 1:fieldcount(F))
    all(i -> fieldtype(F, i) <: fieldtype(T, i), 1:fieldcount(T)) &&
        return Expr(:new, T, values...)
    return Expr(:call, Base.typename(T).wrapper, values...)
end

@generated function _struct_tangent_to_value(
        x::T, backing::NamedTuple{Names}) where {
        T,Names}
    n = fieldcount(T)
    exprs = Vector{Expr}(undef, n)
    for i in 1:n
        fn = fieldname(T, i)
        if fn in Names
            exprs[i] = :(_active_tangent_to_value(
                getfield(x, $(QuoteNode(fn))), getfield(backing, $(QuoteNode(fn)))))
        else
            exprs[i] = :(_zero_active_cotangent(getfield(x, $(QuoteNode(fn)))))
        end
    end
    return :(_from_fields($T, $(Expr(:tuple, exprs...))))
end

@inline _active_tangent_to_value(x, t::ChainRulesCore.AbstractZero) = _zero_active_cotangent(x)
@inline _active_tangent_to_value(x, t::ChainRulesCore.AbstractThunk) = _active_tangent_to_value(
    x, ChainRulesCore.unthunk(t))
@inline function _active_tangent_to_value(x::Tuple, t::ChainRulesCore.Tangent)
    b = ChainRulesCore.backing(t)
    return ntuple(Val(nfields(x))) do i
        @inline
        _active_tangent_to_value(x[i], b[i])
    end
end
@inline function _active_tangent_to_value(x, t::ChainRulesCore.Tangent)
    b = ChainRulesCore.backing(t)
    return _struct_tangent_to_value(x, b)
end
@inline _active_tangent_to_value(x, t) = ChainRulesCore.ProjectTo(x)(t)

"""
    chainrule_apply_tangent!(::Val{Act}, shadow, tang, x)

Apply a `ChainRulesCore` tangent `tang` for primal `x` according to activity `Act`:
- `ACT_CONST`: returns `nothing`.
- `ACT_ACTIVE`: returns concrete cotangent of `x`.
- `ACT_DUPLICATED`: accumulates in-place into `shadow` (using `InplaceableThunk.add!`
  directly when available for zero allocations) and returns `nothing`.
- `ACT_MIXED`: updates mutable fields in-place and returns immutable cotangents.
"""
@inline chainrule_apply_tangent!(::Val{ACT_CONST}, shadow, tang, x) = nothing

@inline function chainrule_apply_tangent!(::Val{ACT_ACTIVE}, shadow, tang, x)
    return _active_tangent_to_value(x, tang)
end

@inline chainrule_apply_tangent!(::Val{ACT_DUPLICATED}, ::Nothing, tang, x) = nothing
for T in (Nothing, ChainRulesCore.AbstractZero, ChainRulesCore.AbstractThunk,
    ChainRulesCore.InplaceableThunk)
    @eval @inline chainrule_apply_tangent!(::Val{ACT_DUPLICATED}, ::Nothing, ::$T, x) = nothing
end
@inline chainrule_apply_tangent!(::Val{ACT_DUPLICATED}, shadow, ::ChainRulesCore.AbstractZero, x) = nothing
# `nothing` is not a cotangent: the pullback forgot this argument
@noinline function _throw_no_cotangent(x)
    throw(ArgumentError("a `ChainRulesCore.rrule` returned `nothing` as the cotangent of a `$(typeof(x))`. It \
        must return `NoTangent()` or `ZeroTangent()` when there is none."))
end
@inline chainrule_apply_tangent!(::Val{ACT_DUPLICATED}, shadow, ::Nothing, x) = _throw_no_cotangent(x)
@inline function chainrule_apply_tangent!(
        ::Val{ACT_DUPLICATED}, shadow, tang::ChainRulesCore.InplaceableThunk, x)
    # `add!` knows nothing of the entries that are not stored
    shadow isa PartialMatrix ? accumulate_natural!(shadow, tang) : tang.add!(shadow)
    return nothing
end
@inline function chainrule_apply_tangent!(
        ::Val{ACT_DUPLICATED}, shadow, tang::ChainRulesCore.AbstractThunk, x)
    accumulate_natural!(shadow, ChainRulesCore.unthunk(tang))
    return nothing
end
@inline function chainrule_apply_tangent!(::Val{ACT_DUPLICATED}, shadow, tang, x)
    accumulate_natural!(shadow, tang)
    return nothing
end

@generated function _apply_mixed_struct_tangent!(
        fshadow, x::T, backing::NamedTuple{Names}) where {
        T,Names}
    n = fieldcount(T)
    stmts = Expr[]
    rgrad_exprs = Union{Expr,Symbol}[]
    for i in 1:n
        fn = fieldname(T, i)
        FT = fieldtype(T, i)
        act = classify_type(FT)
        if act == ACT_DUPLICATED
            if fn in Names
                push!(stmts,
                    :(accumulate_natural!(getfield(fshadow, $(QuoteNode(fn))),
                        getfield(backing, $(QuoteNode(fn))))))
            end
            push!(rgrad_exprs, :nothing)
        elseif act == ACT_ACTIVE
            if fn in Names
                push!(rgrad_exprs,
                    :(_active_tangent_to_value(getfield(x, $(QuoteNode(fn))),
                        getfield(backing, $(QuoteNode(fn))))))
            else
                push!(rgrad_exprs, :(_zero_active_cotangent(getfield(x, $(QuoteNode(fn))))))
            end
        elseif act == ACT_MIXED
            if fn in Names
                push!(rgrad_exprs,
                    :(chainrule_apply_tangent!(
                        Val(ACT_MIXED), getfield(fshadow, $(QuoteNode(fn))),
                        getfield(backing, $(QuoteNode(fn))),
                        getfield(x, $(QuoteNode(fn))))))
            else
                push!(rgrad_exprs, :(_zero_active_cotangent(getfield(x, $(QuoteNode(fn))))))
            end
        else
            push!(rgrad_exprs, :nothing)
        end
    end
    ret = Expr(:tuple, rgrad_exprs...)
    return Expr(:block, stmts..., :(return $ret))
end

@inline function chainrule_apply_tangent!(
        ::Val{ACT_MIXED}, shadow::Mixed, tang::ChainRulesCore.AbstractZero, x)
    return shadow.rgrad
end
@inline function chainrule_apply_tangent!(
        ::Val{ACT_MIXED}, shadow, tang::ChainRulesCore.AbstractZero, x)
    return _zero_active_cotangent(x)
end
@inline function chainrule_apply_tangent!(
        ::Val{ACT_MIXED}, shadow, tang::ChainRulesCore.AbstractThunk, x)
    return chainrule_apply_tangent!(Val(ACT_MIXED), shadow, ChainRulesCore.unthunk(tang), x)
end
@inline function chainrule_apply_tangent!(
        ::Val{ACT_MIXED}, shadow::Mixed, tang::ChainRulesCore.Tangent, x)
    return _apply_mixed_struct_tangent!(shadow.fshadow, x, ChainRulesCore.backing(tang))
end
@inline function chainrule_apply_tangent!(
        ::Val{ACT_MIXED}, shadow, tang::ChainRulesCore.Tangent, x)
    return _apply_mixed_struct_tangent!(shadow, x, ChainRulesCore.backing(tang))
end
@inline function chainrule_apply_tangent!(::Val{ACT_MIXED}, shadow, tang, x)
    return _active_tangent_to_value(x, tang)
end

@inline function _chainrule_apply_all(
        ::Val{Acts}, xs::NTuple{N,Any}, shadows::NTuple{N,Any},
        tang::ChainRulesCore.AbstractZero) where {Acts,N}
    return ntuple(Val(N)) do i
        @inline
        chainrule_apply_tangent!(Val(Acts[i]), shadows[i], tang, xs[i])
    end
end

@inline function _chainrule_apply_all(
        ::Val{Acts}, xs::NTuple{N,Any}, shadows::NTuple{N,Any},
        tangs::NTuple{N,Any}) where {Acts,N}
    return ntuple(Val(N)) do i
        @inline
        chainrule_apply_tangent!(Val(Acts[i]), shadows[i], tangs[i], xs[i])
    end
end

@inline function _chainrule_apply_all(
        ::Val{Acts}, xs::NTuple{N,Any}, shadows::NTuple{N,Any}, tangs::Tuple) where {Acts,N}
    # Standard ChainRulesCore pullback returns (df, darg1, ..., dargN)
    return ntuple(Val(N)) do i
        @inline
        chainrule_apply_tangent!(Val(Acts[i]), shadows[i], tangs[i + 1], xs[i])
    end
end

"""
    chainrule_rev(pb, dret, activities::Val{Acts}, xs::Tuple, shadows::Tuple)

Run ChainRulesCore pullback `pb(dret)` and apply each argument's tangent via
`chainrule_apply_tangent!` in a type-stable `ntuple`, returning the tuple of
`Active`/`Mixed` cotangents.
"""
@inline function chainrule_rev(pb, dret, activities::Val{Acts}, xs::NTuple{N,Any},
        shadows::NTuple{N,Any}) where {Acts,N}
    tangs = pb(_chainrule_cotangent(dret))
    return _chainrule_apply_all(activities, xs, shadows, tangs)
end

#=============================================================================
 Higher-order ChainRulesCore.rrule_via_ad
=============================================================================#

@inline _to_cr_tangent(::Nothing) = ChainRulesCore.NoTangent()
@inline _to_cr_tangent(g) = _natural(g)

"""
    ChainRulesCore.rrule_via_ad(rcfg::IRDiffRuleConfig, f, args...)

Delegate higher-order AD callbacks from ChainRules (e.g. `sum(f, x)`,
`mapreduce`) back into `IRDiff`'s reverse mode.

`f` runs once, here: its effects are not repeated, and the pullback reverses the execution that returned the value.
Some reverse passes use up what this execution recorded. The pullback then runs `f` again when it is applied another
time, and throws an `ArgumentError` when `f` does not return the same value.
"""
function ChainRulesCore.rrule_via_ad(rcfg::IRDiffRuleConfig, f, args...)
    # One preparation per call: ChainRules may apply the pullbacks in any order
    prep = prepare_ad(f, args...; config = rcfg.config)
    y, shadows = _record!(prep, f, args...)
    return y,
    _RecordedPullback(prep, shadows, f, args, y, checkpoint_ptrs(prep.tape), false)
end

# Forward pass alone: the value, and the shadows that it used
function _record!(prep::ADPrep, f, args...)
    reset!(prep.tape)
    shadows = _start_shadows!(prep, f, args...)
    return _call_ad(prep.plan.fwds_mc, prep.tape, f, args..., shadows...), shadows
end

mutable struct _RecordedPullback{P,S<:Tuple,F,A<:Tuple,Y,I<:Tuple}
    const prep::P
    shadows::S
    const f::F
    const args::A
    const y::Y
    const ptrs::I
    used::Bool
end

function (pb::_RecordedPullback)(dy)
    (; prep, f, args) = pb
    if pb.used
        if _can_reverse_again(prep.plan)
            restore_ptrs!(prep.tape, pb.ptrs)
            zero_shadow!(pb.shadows)
        else
            y, pb.shadows = _record!(prep, f, args...)
            isequal(y, pb.y) || throw(ArgumentError(
                "IRDiff: this pullback of `$f` cannot be applied again. The function does not return the same value \
                when it runs another time: it modifies its arguments, or depends on a state."))
        end
    end
    pb.used = true
    rev = prep.plan.rev_mc
    dret = _fit_dret(rev, _resolve_dret(prep.plan, pb.y, ChainRulesCore.unthunk(dy)))
    grads = _call_ad(rev, prep.tape, dret, f, args..., pb.shadows...)
    return map(_to_cr_tangent, map(_extract_arg_grad, grads, pb.shadows, (f, args...)))
end
