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

# `argmax(x)`, `argmin(A; dims = 1)`: indices, which have no derivative. `argmax(f, xs)` gives an element of `xs`.
function _gives_places(f::FuncRef, ts::TypeList)::Bool
    n = length(ts)
    g = f.f === Core.kwcall && n == 3 ? ts[2] : TypeRef(Core.Typeof(f.f))
    return (f.f === Core.kwcall ? n == 3 : n == 1) &&
           (g.type === typeof(argmax) || g.type === typeof(argmin)) &&
           ts[n].type isa Type && ts[n].type <: AbstractArray{<:Number}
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
    _gives_places(f, ts) && return true
    FT = TypeRef(Core.Typeof(f.f))
    _matches_inactive(TypeRef(typeof(EnzymeRules.inactive)), FT, ts) && return true
    # inactive_noinl only applies if the call survived normal inlining.
    return !inlining &&
           _matches_inactive(TypeRef(typeof(EnzymeRules.inactive_noinl)), FT, ts)
end

# The packages whose rules give the derivative of the code itself, for functions of Julia
_is_rule_library(m::Method)::Bool = nameof(Base.moduleroot(m.module)) in (
    :IRDiff, :Enzyme, :EnzymeCore, :ChainRules)

function _matches_inactive(
        rule::TypeRef, FT::TypeRef, ts::TypeList, user_only::Bool = false)::Bool
    full_sig = TypeRef(Tuple{rule.type,FT.type,_raw_types(ts)...})
    full_sig.type === Union{} && return false
    ms = Base._methods_by_ftype(full_sig.type, -1, Base.get_world_counter())
    ms isa Vector || return false
    for mm in ms
        cand = (mm::Core.MethodMatch).method
        user_only && _is_rule_library(cand) && continue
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
function has_enzyme_rule(f::FuncRef, argtypes::TypeRef,
        kw::TypeRef = TypeRef(Nothing))::Bool
    return _enzyme_rule(f, argtypes, kw) !== nothing
end
function _enzyme_rule(f::FuncRef, argtypes::TypeRef,
        kw::TypeRef = TypeRef(Nothing))::Union{Nothing,Method}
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
        return nothing
    end

    dummy_func_ann = EnzymeCore.Const{_IRDiffDummyCallable}
    for m in ms
        kw.type !== Nothing && !_accepts_keywords(m, kw) && continue
        typeintersect(m.sig, full_query_sig.type) === Union{} && continue
        params = _params(m.sig)
        length(params) >= 4 || continue

        # `where {F<:Annotation{typeof(f)}}`, as in the rules of `Enzyme.@import_rrule`
        p_cfg, p_func = params[2], params[3]
        p_cfg isa TypeVar && (p_cfg = p_cfg.ub)
        p_func isa TypeVar && (p_func = p_func.ub)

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
            kw.type === Nothing && return m
            # Both halves receive the same keywords, even if reverse only uses its tape.
            rev_sig = TypeRef(Tuple{IRDiffRevConfig,EnzymeCore.Const{FT},Any,Any,
                _raw_types(arg_anns)...})
            return any(r -> _accepts_keywords(r, kw),
                methods(EnzymeCore.EnzymeRules.reverse, rev_sig.type)) ? m : nothing
        end
    end
    return nothing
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
        return has_enzyme_rule(inner, inner_tt, ts[1]) ? :enzyme : :recurse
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
