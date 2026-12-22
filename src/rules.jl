# EnzymeRules, ChainRulesCore bridge, @import_chainrule & rule resolution hierarchy

const _ER = EnzymeCore.EnzymeRules

struct _IRDiffDummyCallable end

#=============================================================================
 @import_chainrule macro & registry
=============================================================================#

@inline _is_imported_chainrule(@nospecialize(f), @nospecialize(argtypes))::Bool = false

"""
    register_chainrule!(sig)

Register a function type or `(func_type, argtypes_tuple_type)` in the
`@import_chainrule` method-dispatch predicate (advancing the world age).
"""
function register_chainrule!(sig)
    if sig isa Type
        Core.eval(@__MODULE__,
            :(_is_imported_chainrule(::$sig, @nospecialize(argtypes))::Bool = true))
    elseif sig isa Tuple{Any,Any}
        ft, sigt = sig
        Core.eval(
            @__MODULE__, :(_is_imported_chainrule(::$ft, ::Type{<:$sigt})::Bool = true))
    else
        throw(ArgumentError("Invalid chainrule signature: $sig"))
    end
    return sig
end

@inline function _to_tuple_type(argtypes::TypeRef)
    return Tuple{_raw_types(_type_list(argtypes.type))...}
end

"""
    is_imported_chainrule(f, argtypes)::Bool

Return `true` if `(f, argtypes)` matches an entry explicitly registered via
`@import_chainrule`.
"""
function is_imported_chainrule(f::FuncRef, argtypes::TypeRef)::Bool
    arg_tup = TypeRef(_to_tuple_type(argtypes))
    return _is_registered_chainrule(f.f, arg_tup.type)
end

function _parse_import_chainrule_arg(arg)
    if arg isa Expr && arg.head === :(::)
        return length(arg.args) == 1 ? arg.args[1] : arg.args[2]
    end
    return arg
end

"""
    @import_chainrule expr

Explicitly import a `ChainRulesCore.rrule` into `IRDiff`'s rule registry.
Supports:
- `@import_chainrule foo`
- `@import_chainrule MyPkg.foo`
- `@import_chainrule MyPkg.foo(::AbstractArray, ::Real)`
- `@import_chainrule foo(Float64)`
"""
macro import_chainrule(expr)
    return _rule_predicate(:_is_imported_chainrule, expr, "@import_chainrule")
end

"""
    @ignore_rules expr

IRDiff ignores the rules of `EnzymeRules` and of `ChainRulesCore` for these calls, and differentiates their code. For a
package that defines rules for other backends, in its extension for IRDiff. `EnzymeRules.inactive` is still respected.
Same syntax as [`@import_chainrule`](@ref):
- `@ignore_rules MyPkg.foo`
- `@ignore_rules MyPkg.foo(::AbstractArray, ::Real)`
"""
macro ignore_rules(expr)
    return _rule_predicate(:_is_ignored_rule, expr, "@ignore_rules")
end
@inline _is_ignored_rule(@nospecialize(f), @nospecialize(argtypes))::Bool = false

"""
    ignores_rules(f, argtypes)::Bool

Whether `(f, argtypes)` is named with [`@ignore_rules`](@ref).
"""
function ignores_rules(f::FuncRef, argtypes::TypeRef)::Bool
    return _has_ignored_rules(f.f, TypeRef(_to_tuple_type(argtypes)).type)
end

# The method `name(::typeof(f), argtypes) = true`, defined in the module that calls the macro
function _rule_predicate(name::Symbol, expr, macro_name::String)
    pred = GlobalRef(@__MODULE__, name)
    typeof_ref = GlobalRef(Core, :Typeof)
    if expr isa Symbol || (expr isa Expr && expr.head === :(.))
        f_esc = esc(expr)
        return :(function $pred(::$typeof_ref($f_esc), @nospecialize(argtypes))::Bool
            return true
        end)
    elseif expr isa Expr && expr.head === :call
        f_esc = esc(expr.args[1])
        arg_types = map(a -> esc(_parse_import_chainrule_arg(a)), expr.args[2:end])
        return :(function $pred(
                ::$typeof_ref($f_esc), ::Type{<:Tuple{$(arg_types...)}})::Bool
            return true
        end)
    else
        error("Invalid ", macro_name,
            " syntax: expected `f` or `f(T1, T2, ...)`, got `", expr, "`")
    end
end

#=============================================================================
 EnzymeRules integration
=============================================================================#

const _PURE_INACTIVE_CALLS = let s = _functions([
        string, repr, print, println, show, display, _static_parameter,
        Base.maxintfloat, Base.precision, Base.eps, Base.exponent,
        Base.floatmax, Base.floatmin, Base.isinteger, Base.issubnormal, Base.signbit
    ])
    _add_if_defined!(s, Base.MPFR, :_precision_with_base_2)
    s
end

"""
    is_enzyme_inactive(f, argtypes)::Bool

Safely query `EnzymeCore.EnzymeRules.inactive` for `(f, argtypes)` without
throwing on missing or ambiguous methods.
"""
function is_enzyme_inactive(f::FuncRef, argtypes::TypeRef, inlining::Bool = false)::Bool
    # Text, formatting, and pure piecewise-constant/metadata queries have no derivative
    f in _PURE_INACTIVE_CALLS && return true
    isdefined(EnzymeCore.EnzymeRules, :inactive) || return false
    ts = _type_list(argtypes.type)
    _among(f.f, (floor, ceil, trunc, round, sign)) && !isempty(ts) &&
        ts[1].type === BigFloat &&
        return true
    FT = TypeRef(Core.Typeof(f.f))
    _matches_inactive(TypeRef(typeof(EnzymeRules.inactive)), FT, ts) && return true
    # inactive_noinl only applies if the call survived normal inlining.
    return !inlining &&
           _matches_inactive(TypeRef(typeof(EnzymeRules.inactive_noinl)), FT, ts)
end

function _matches_inactive(rule::TypeRef, FT::TypeRef, ts::TypeList)::Bool
    full_sig = TypeRef(Tuple{rule.type,FT.type,_raw_types(ts)...})
    full_sig.type === Union{} && return false
    ms = Base._methods_by_ftype(full_sig.type, -1, Base.get_world_counter())
    ms isa Vector || return false
    for mm in ms
        cand = (mm::Core.MethodMatch).method
        ps = _params(cand.sig)
        if length(ps) >= 2
            p2 = ps[2]
            if p2 !== Any && p2 !== Function &&
               !(Tuple{
                   rule.type,_IRDiffDummyCallable,Vararg{Any}} <:
                 cand.sig)
                return true
            end
        end
    end
    return false
end

function _enzyme_arg_matches(param_type::TypeRef, arg_type::TypeRef)::Bool
    target = Base.isconcretetype(arg_type.type) ? EnzymeCore.Annotation{arg_type.type} :
             EnzymeCore.Annotation{<:arg_type.type}
    return !(typeintersect(param_type.type, target) === Union{})
end

# `sig`: the signature of the method, whose type variables the parameters may use (Julia 1.14 intersects nothing
# with a type whose variables are free)
function _enzyme_params_match_args(
        params::Core.SimpleVector, start_idx::Int, ts::TypeList, @nospecialize(sig))::Bool
    n_args = length(ts)
    n_params = length(params)
    i = 1
    p_idx = start_idx
    while i <= n_args
        p_idx > n_params && return false
        p = params[p_idx]
        if Base.isvarargtype(p)
            elem_p = p isa Core.TypeofVararg && isdefined(p, :T) ? p.T : Any
            while i <= n_args
                _enzyme_arg_matches(TypeRef(Base.rewrap_unionall(elem_p, sig)), ts[i]) ||
                    return false
                i += 1
            end
            return true
        else
            _enzyme_arg_matches(TypeRef(Base.rewrap_unionall(p, sig)), ts[i]) ||
                return false
            i += 1
            p_idx += 1
        end
    end
    # Remaining parameters must either be exhausted or a trailing Vararg
    if p_idx <= n_params
        return Base.isvarargtype(params[p_idx]) && p_idx == n_params
    end
    return true
end

"""
    has_enzyme_rule(f, argtypes)::Bool

Check whether a custom `EnzymeCore.EnzymeRules.augmented_primal` method exists
for `(IRDiffRevConfig, Const{typeof(f)}, ...)` or `(RevConfig, Annotation{typeof(f)}, ...)`,
ignoring generic fallbacks.
"""
function has_enzyme_rule(f::FuncRef, argtypes::TypeRef, own_only::Bool = false,
        kw::TypeRef = TypeRef(Nothing))::Bool
    ts = _type_list(argtypes.type)
    FT = Core.Typeof(f.f)
    arg_anns = _map_types(
        (t) -> Base.isconcretetype(t.type) ? EnzymeCore.Annotation{t.type} :
               EnzymeCore.Annotation{<:t.type},
        ts)
    query_sig = TypeRef(Tuple{
        IRDiffRevConfig,EnzymeCore.Annotation{FT},Type,_raw_types(arg_anns)...})
    full_query_sig = TypeRef(Tuple{typeof(EnzymeCore.EnzymeRules.augmented_primal),
        IRDiffRevConfig,EnzymeCore.Annotation{FT},Type,_raw_types(arg_anns)...})

    ms = try
        methods(EnzymeCore.EnzymeRules.augmented_primal, query_sig.type)
    catch
        _rethrow_interrupt()
        return false
    end

    dummy_func_ann = EnzymeCore.Const{_IRDiffDummyCallable}
    for m in ms
        own_only && m.module !== IRDiff && continue
        kw.type !== Nothing && !_accepts_keywords(m, kw) && continue
        typeintersect(m.sig, full_query_sig.type) === Union{} && continue
        params = _params(m.sig)
        length(params) >= 4 || continue

        p_cfg = params[2]
        p_func = params[3]

        # Must accept IRDiffRevConfig
        typeintersect(p_cfg, IRDiffRevConfig) === Union{} && continue

        # Ignore generic fallback rules that match arbitrary functions
        if p_func === Any || p_func === EnzymeCore.Annotation ||
           p_func === EnzymeCore.Const ||
           (dummy_func_ann <: p_func)
            continue
        end
        typeintersect(p_func, EnzymeCore.Annotation{FT}) === Union{} && continue

        if _enzyme_params_match_args(params, 5, ts, m.sig)
            kw.type === Nothing && return true
            # Both halves receive the same keywords, even if reverse only uses its tape.
            rev_sig = TypeRef(Tuple{IRDiffRevConfig,EnzymeCore.Const{FT},Any,Any,
                _raw_types(arg_anns)...})
            return any(r -> _accepts_keywords(r, kw),
                methods(EnzymeCore.EnzymeRules.reverse, rev_sig.type))
        end
    end
    return false
end

@inline to_enzyme_annotation(::Val{ACT_CONST}, x, sx) = EnzymeCore.Const(x)
@inline to_enzyme_annotation(::Val{ACT_ACTIVE}, x, sx) = EnzymeCore.Active(x)
@inline to_enzyme_annotation(::Val{ACT_DUPLICATED}, x, sx) = EnzymeCore.Duplicated(x, sx)
@inline to_enzyme_annotation(::Val{ACT_MIXED}, x, sx) = EnzymeCore.MixedDuplicated(
    x, Ref(sx))

"""
    enzyme_augmented_primal(cfg::IRDiffRevConfig, ret_ann, f_ann, args_ann...)

Invoke `EnzymeCore.EnzymeRules.augmented_primal` and return `(primal, shadow, tape)`.
"""
@inline function enzyme_augmented_primal(cfg::IRDiffRevConfig, ret_ann, f_ann, args_ann...)
    res = EnzymeCore.EnzymeRules.augmented_primal(cfg, f_ann, ret_ann, args_ann...)
    return (res.primal, res.shadow, res.tape)
end

@inline _enzyme_dret_ann(::Type{RT}, dret) where {RT<:EnzymeCore.Active} = EnzymeCore.Active(dret)
@inline _enzyme_dret_ann(::Type{RT}, dret) where {RT<:EnzymeCore.Annotation} = RT

"""
    enzyme_reverse(cfg::IRDiffRevConfig, ret_ann, f_ann, dret, tape, args_ann...)

Invoke `EnzymeCore.EnzymeRules.reverse` and return the tuple of cotangents.
"""
@inline function enzyme_reverse(
        cfg::IRDiffRevConfig, ret_ann, f_ann, dret, tape, args_ann...)
    dret_ann = _enzyme_dret_ann(ret_ann, dret)
    return EnzymeCore.EnzymeRules.reverse(cfg, f_ann, dret_ann, tape, args_ann...)
end

# Positional method lookup also finds rules that cannot take the supplied keywords.
function _accepts_keywords(m::Method, kw::TypeRef)::Bool
    K = kw.type::DataType
    names = Base.kwarg_decl(m)
    any(name -> endswith(String(name), "..."), names) && return true
    for i in 1:fieldcount(K)
        fieldname(K, i) in names || return false
    end
    return true
end

# Core.kwcall passes (kw, f, args...). Only strip kw when it cannot carry activity
# or the rule author explicitly declares it inactive.
function _kw_enzyme_rule(
        f::FuncRef, argtypes::TypeRef, config::IRDiffConfig, forward::Bool)::Symbol
    f.f === Core.kwcall && config.enzyme_rules || return :recurse
    ts = _type_list(argtypes.type)
    length(ts) >= 2 && ts[1].type <: NamedTuple && isconcretetype(ts[1].type) ||
        return :recurse
    F = ts[2].type
    F isa DataType && isdefined(F, :instance) || return :recurse
    inner = FuncRef(F.instance)
    inner_tt = TypeRef(Tuple{_raw_types(ts[3:end])...})
    ignores_rules(inner, inner_tt) && return :recurse
    _inactive(ts[1].type) || _has_inactive_kwarg(F, inner_tt.type) || return :recurse
    if !forward
        return has_enzyme_rule(inner, inner_tt, false, ts[1]) ? :enzyme : :recurse
    end
    return has_enzyme_forward_rule(inner, inner_tt, false, ts[1], 0) ? :enzyme : :recurse
end
# The configuration of the call of `kwcall` has an entry of `overwritten` for `kw` and `f`: not that of `f`
@inline function _kw_config(::IRDiffRevConfig{NP,NS,W,OW}) where {NP,NS,W,OW}
    return IRDiffRevConfig{NP,NS,W,(OW[1], OW[4:end]...)}()
end
@inline _kw_cotangent(::EnzymeCore.Const) = nothing
@inline _kw_cotangent(kw::EnzymeCore.Annotation) = zero_rgrad(typeof(kw.val))
@inline function enzyme_augmented_primal(cfg::IRDiffRevConfig, ret_ann,
        ::EnzymeCore.Const{typeof(Core.kwcall)}, kw::EnzymeCore.Annotation, f_ann, args_ann...)
    res = EnzymeCore.EnzymeRules.augmented_primal(
        _kw_config(cfg), f_ann, ret_ann, args_ann...; kw.val...)
    return (res.primal, res.shadow, res.tape)
end
@inline function enzyme_reverse(cfg::IRDiffRevConfig, ret_ann,
        ::EnzymeCore.Const{typeof(Core.kwcall)}, dret, tape, kw::EnzymeCore.Annotation, f_ann,
        args_ann...)
    grads = EnzymeCore.EnzymeRules.reverse(_kw_config(cfg), f_ann,
        _enzyme_dret_ann(ret_ann, dret), tape, args_ann...; kw.val...)
    return (_kw_cotangent(kw), nothing, grads...)
end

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

_is_from_chainrules(m::Method) = nameof(Base.moduleroot(m.module)) === :ChainRules

function _has_concrete_rrule(sig::TypeRef, f_param_idx::Int, user_only::Bool)::Bool
    full_sig = if sig.type isa DataType
        TypeRef(Tuple{typeof(ChainRulesCore.rrule),_params(sig.type)...})
    else
        u = Base.unwrap_unionall(sig.type)
        u isa DataType ? TypeRef(Tuple{typeof(ChainRulesCore.rrule),u.parameters...}) :
        return false
    end
    full_sig.type === Union{} && return false
    ms = Base._methods_by_ftype(full_sig.type, -1, Base.get_world_counter())
    ms isa Vector || return false
    for mm in ms
        match = mm::Core.MethodMatch
        match.fully_covers || continue
        cand = match.method
        user_only && _is_from_chainrules(cand) && continue
        _is_concrete_rrule_method(cand, f_param_idx) && return true
    end
    return false
end

"""
    has_chainrule(f, argtypes, config::IRDiffConfig; user_only = false)::Bool

Return `true` if `(f, argtypes)` is explicitly imported via `@import_chainrule`,
or if `config.chainrules_fallback` is enabled and a concrete `ChainRulesCore.rrule`
method exists. With `user_only`, rules defined in `ChainRules.jl` itself do not count,
while explicit user-defined rules are always respected.
"""
function has_chainrule(f::FuncRef, argtypes::TypeRef, config::IRDiffConfig;
        user_only::Bool = false)::Bool
    is_imported_chainrule(f, argtypes) && return true
    config.chainrules_fallback || return false
    # The functions that IRDiff differentiates itself, such as `fill!`: the rules of ChainRules.jl do not replace it
    skip_chainrules = user_only || _has_known_targets(f)

    ts = _type_list(argtypes.type)
    FT = Core.Typeof(f.f)
    if _has_concrete_rrule(TypeRef(Tuple{FT,_raw_types(ts)...}), 2, skip_chainrules)
        return true
    end
    if _has_concrete_rrule(
        TypeRef(Tuple{IRDiffRuleConfig,FT,_raw_types(ts)...}), 3, skip_chainrules)
        return true
    end
    return false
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

@inline _tangent_field_value(x::T, v) where {T} = _active_tangent_to_value(x, v)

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
    # Cotangents of scalar fields need not obey primal constructor invariants
    # (e.g. the derivatives of ordered endpoints can have opposite signs).
    if isbitstype(T) && all(t -> t <: AbstractFloat, fieldtypes(T))
        return Expr(:new, T, exprs...)
    end
    return :(ConstructionBase.constructorof($T)($(exprs...)))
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
    rgrad_exprs = Expr[]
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
    y = _record!(prep, f, args...)
    return y, _RecordedPullback(prep, f, args, y, checkpoint_ptrs(prep.tape), false)
end

# Forward pass alone
function _record!(prep::ADPrep, f, args...)
    reset!(prep.tape)
    zero_shadow!(prep.shadows)
    return _call_ad(prep.plan.fwds_mc, prep.tape, f, args..., prep.shadows...)
end

mutable struct _RecordedPullback{P,F,A<:Tuple,Y,I<:Tuple}
    const prep::P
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
            zero_shadow!(prep.shadows)
        else
            isequal(_record!(prep, f, args...), pb.y) || throw(ArgumentError(
                "IRDiff: this pullback of `$f` cannot be applied again. The function does not return the same value \
                when it runs another time: it modifies its arguments, or depends on a state."))
        end
    end
    pb.used = true
    rev = prep.plan.rev_mc
    dret = _fit_dret(rev, _resolve_dret(prep.plan, pb.y, ChainRulesCore.unthunk(dy)))
    grads = _call_ad(rev, prep.tape, dret, f, args..., prep.shadows...)
    return map(_to_cr_tangent, map(_extract_arg_grad, grads, prep.shadows, (f, args...)))
end

#=============================================================================
 Rule resolution hierarchy
=============================================================================#

# Numbers made of several ones (dual numbers seen as structs) and arrays of structs: the cotangent of a struct is
# not a number, so that the rules written for numbers (`dot`, `*`, ...) are wrong for them.
const _STRUCTURAL_FUNCTIONS = _functions([getindex, setindex!, copy, copyto!, fill!, sum])
function _is_struct_number_call(
        f::FuncRef, argtypes::TypeRef, numbers::TypeRef)::Bool
    types = _type_list(argtypes.type)
    f in _STRUCTURAL_FUNCTIONS && !(f.f === sum && length(types) > 1) && return false
    return any(T -> _holds_structs(T, numbers), types)
end
function _holds_structs(T::TypeRef, numbers::TypeRef)::Bool
    T.type isa DataType || return false
    if T.type <: AbstractArray
        E = TypeRef(_eltype(T.type))
        return Base.isconcretetype(E.type) &&
               !(E.type <: AbstractArray && !_is_value_array(E.type)) &&
               !ismutabletype(E.type) &&
               !_is_number(E, numbers) && _activity(E.type) == ACT_ACTIVE
    end
    return T.type <: Real && Base.isconcretetype(T.type) && !_is_number(T, numbers) &&
           !_inactive(T.type)
end
function _is_number(T::TypeRef, numbers::TypeRef)
    T.type <:
    Union{AbstractFloat,Complex{<:AbstractFloat},numbers.type,Complex{<:numbers.type}}
end

function _is_immutable_array_call(f::FuncRef, argtypes::TypeRef)::Bool
    types = _type_list(argtypes.type)
    # Elements of an array of immutable arrays
    (f.f === getindex || f.f === setindex!) &&
        return !isempty(types) && _has_value_array(types[1])
    return any(_has_value_array, types) && !any(_type_contains_gpu, types)
end

"""
    resolve_call_rule(f, argtypes, config::IRDiffConfig)::Symbol

Select the AD rule strategy for calling `f` with `argtypes` in strict priority:
1. `:inactive`
2. `:gpu`
3. `:primitive`
4. `:enzyme`
5. `:chainrule`
6. `:recurse`

Exceptions to this order:
- a rule named with [`@import_chainrule`](@ref) comes before those of `EnzymeRules`;
- a call with keywords that has an `EnzymeRules` rule takes it before the primitives;
- [`@ignore_rules`](@ref) skips the rules of other packages, not the primitives;
- calls on immutable arrays and on dual numbers of another package only take an imported or an `EnzymeRules` rule.
"""
function resolve_call_rule(
        f::FuncRef, argtypes::TypeRef, config::IRDiffConfig)::Symbol
    is_enzyme_inactive(f, argtypes) && return :inactive
    if !_is_immutable_array_call(f, argtypes) && has_gpu_rule(f, argtypes)
        return :gpu
    end
    _kw_enzyme_rule(f, argtypes, config, false) === :enzyme && return :enzyme
    ignored = ignores_rules(f, argtypes)
    if _is_immutable_array_call(f, argtypes) ||
       _is_struct_number_call(f, argtypes, TypeRef(config.numbers.type))
        ignored && return :recurse
        is_imported_chainrule(f, argtypes) && return :chainrule
        return has_enzyme_rule(f, argtypes, !config.enzyme_rules) ? :enzyme : :recurse
    end
    has_primitive_rule(f, argtypes.type) && return :primitive
    ignored && return :recurse
    # A rule named with `@import_chainrule` comes before those of `EnzymeRules`
    is_imported_chainrule(f, argtypes) && return :chainrule
    has_enzyme_rule(f, argtypes, !config.enzyme_rules) && return :enzyme
    has_chainrule(f, argtypes, config) && return :chainrule
    return :recurse
end
