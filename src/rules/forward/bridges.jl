#=============================================================================
 EnzymeRules.forward and ChainRulesCore.frule bridges
=============================================================================#

const _FwdRuleConfig{NP,NS} = EnzymeCore.EnzymeRules.FwdConfig{NP,NS,1,false,false}

"""
    has_enzyme_forward_rule(f, argtypes)::Bool

Check whether a custom `EnzymeRules.forward` method exists for `f`, ignoring generic fallbacks.
"""
function has_enzyme_forward_rule(
        f::FuncRef, argtypes::TypeRef, own_only::Bool = false,
        kw::TypeRef = TypeRef(Nothing), width::Int = 1)::Bool
    return _enzyme_forward_rule(f, argtypes, own_only, kw, width) !== nothing
end
function _enzyme_forward_rule(f::FuncRef, argtypes::TypeRef, own_only::Bool,
        kw::TypeRef, width::Int)::Union{Nothing,Method}
    ts = _type_list(argtypes.type)
    FT = Core.Typeof(f.f)
    # Type{<:Duplicated} and Type{<:BatchDuplicated} intersect at Type{Union{}}.
    # Restrict the argument annotations to the requested width as well.
    anns = _map_types(ts) do t
        if !isconcretetype(t.type)
            EnzymeCore.Annotation{<:t.type}
        elseif width == 0
            EnzymeCore.Annotation{t.type}
        elseif width == 1
            Union{EnzymeCore.Const{t.type},EnzymeCore.Duplicated{t.type}}
        else
            Union{EnzymeCore.Const{t.type},EnzymeCore.BatchDuplicated{t.type,width}}
        end
    end
    cfg = TypeRef(width == 0 ? EnzymeRules.FwdConfig :
                  width == 1 ? _FwdRuleConfig :
                  _BatchFwdRuleConfig{NP,NS,width} where {NP,NS})
    ret = if kw.type === Nothing || width == 0
        TypeRef(Type)
    elseif width == 1
        TypeRef(Type{<:Union{EnzymeCore.Const,EnzymeCore.Duplicated}})
    else
        TypeRef(Type{<:Union{EnzymeCore.Const,EnzymeCore.BatchDuplicated{T,width} where T}})
    end
    ms = try
        methods(EnzymeCore.EnzymeRules.forward,
            Tuple{cfg.type,EnzymeCore.Annotation{FT},ret.type,_raw_types(anns)...})
    catch
        _rethrow_interrupt()
        return nothing
    end
    for m in ms
        own_only && m.module !== IRDiff && continue
        kw.type !== Nothing && !_accepts_keywords(m, kw) && continue
        params = _params(m.sig)
        length(params) >= 4 || continue
        p_func = params[3]
        p_func isa TypeVar && (p_func = p_func.ub)
        EnzymeCore.Const{_IRDiffDummyCallable} <: p_func && continue
        _enzyme_params_match_args(params, 5, ts, m.sig) && return m
    end
    return nothing
end

# Width zero searches all widths so a mismatched rule cannot silently disappear
# through inlining. The call site resolves the exact method during preparation.
function _uses_enzyme_forward(f::FuncRef, args::TypeRef, config::IRDiffConfig)
    return has_enzyme_forward_rule(f, args, !config.enzyme_rules, TypeRef(Nothing), 0)
end

const _AUTO_FORWARD_LIMIT = 12

# Expose compatible widths to the dense gradient planner. A pushforward
# with explicit directions must never silently change its tuple length.
struct EnzymeWidthError <: Exception
    signature::String
    requested::Int
    available::Vector{Int}
end
function Base.showerror(io::IO, err::EnzymeWidthError)
    print(io, "No compatible EnzymeRules.forward method for ", err.signature,
        " at width ", err.requested, ". Define a matching method or explicitly ignore the rule.")
end

# Resolve the exact annotations only once the argument tangents are known.
# Method discovery alone cannot tell Const and Duplicated arguments apart.
function _select_enzyme_forward(callee, types, R, activity, width, world)
    f, tt, active, kw = if callee === Core.kwcall
        (types.parameters[2].instance, Tuple{types.parameters[3:end]...},
            (false, activity[4:end]...), types.parameters[1])
    else
        (callee, types, activity, Nothing)
    end
    function signature(n)
        cfg = EnzymeRules.FwdConfig{R !== Nothing,!_is_fwd_inactive(R),n,false,false}
        function ann(T, a)
            !a ? EnzymeCore.Const{T} :
            n == 1 ? EnzymeCore.Duplicated{T} : EnzymeCore.BatchDuplicated{T,n}
        end
        RT = ann(R, !_is_fwd_inactive(R))
        args = map(ann, Tuple(tt.parameters), Base.tail(active))
        return Tuple{cfg,ann(Core.Typeof(f), active[1]),Type{RT},args...}
    end
    function supported(sig)
        m = Base._which(Tuple{typeof(EnzymeRules.forward),sig.parameters...};
            world, raise = false)
        return m !== nothing && (kw === Nothing || _accepts_keywords(m.method, TypeRef(kw)))
    end
    supported(signature(width)) && return :enzyme
    scalar = signature(1)
    name = _rule_signature(f, tt)
    if width == 1 || !supported(scalar)
        available = [n for n in 2:_AUTO_FORWARD_LIMIT if supported(signature(n))]
        throw(EnzymeWidthError(name, width, available))
    end
    # Repeating the scalar rule is valid only when it has no observable effects.
    fn, sig = kw === Nothing ? (EnzymeRules.forward, scalar) :
              (Core.kwcall, Tuple{kw,typeof(EnzymeRules.forward),scalar.parameters...})
    effects = Base.infer_effects(fn, sig; world)
    CC.is_effect_free(effects) || throw(ArgumentError(
        "Cannot repeat the scalar EnzymeRules.forward method for $name at width $width. " *
        "It may have side effects. Define a BatchDuplicated method."))
    @warn "No EnzymeRules.forward method for $name at width $width. Applying the scalar rule once per direction." maxlog=1 _id=hash(
        (:irdiff_scalar_fallback, f, tt, kw, width))
    return :enzyme_scalar
end

@inline _enzyme_fwd_ann(x, ::Nothing) = EnzymeCore.Const(x)
@inline _enzyme_fwd_ann(x, dx) = EnzymeCore.Duplicated(x, to_tangent(x, dx))

"""
    enzyme_forward(f, df, ::Type{R}, xs::Tuple, dxs::Tuple) -> (y, dy)

Call `EnzymeRules.forward` for `f(xs...)::R`.
"""
@inline function enzyme_forward(f, df, ::Type{R}, xs::Tuple, dxs::Tuple) where {R}
    anns = map(_enzyme_fwd_ann, xs, dxs)
    f_ann = _enzyme_fwd_ann(f, df)
    if _is_fwd_inactive(R)
        y = EnzymeCore.EnzymeRules.forward(
            _FwdRuleConfig{R !== Nothing,false}(), f_ann, EnzymeCore.Const{R}, anns...)
        return (y, nothing)
    end
    r = EnzymeCore.EnzymeRules.forward(
        _FwdRuleConfig{true,true}(), f_ann, EnzymeCore.Duplicated{R}, anns...)
    return (r.val, r.dval)
end
# `f(args...; kw...)` with inactive keywords: the rule of `f`, with `kw` as keyword arguments
@inline function enzyme_forward(
        ::typeof(Core.kwcall), df, ::Type{R}, xs::Tuple, dxs::Tuple) where {R}
    kw, f = xs[1], xs[2]
    anns = map(_enzyme_fwd_ann, Base.tail(Base.tail(xs)), Base.tail(Base.tail(dxs)))
    if _is_fwd_inactive(R)
        y = EnzymeCore.EnzymeRules.forward(_FwdRuleConfig{R !== Nothing,false}(),
            EnzymeCore.Const(f), EnzymeCore.Const{R}, anns...; kw...)
        return (y, nothing)
    end
    r = EnzymeCore.EnzymeRules.forward(_FwdRuleConfig{true,true}(), EnzymeCore.Const(f),
        EnzymeCore.Duplicated{R}, anns...; kw...)
    return (r.val, r.dval)
end

"""
    IRDiffForwardRuleConfig <: ChainRulesCore.RuleConfig{HasForwardsMode}

`RuleConfig` through which `frule`s call back into IRDiff (`frule_via_ad`).
"""
struct IRDiffForwardRuleConfig <: ChainRulesCore.RuleConfig{HasForwardsMode}
    config::IRDiffConfig
end

function _has_concrete_frule(sig::TypeRef, f_param_idx::Int, user_only::Bool)::Bool
    return _concrete_frule(sig, f_param_idx, user_only) !== nothing
end
function _concrete_frule(
        sig::TypeRef, f_param_idx::Int, user_only::Bool)::Union{Nothing,Method}
    ms = try
        methods(ChainRulesCore.frule, sig.type)
    catch
        _rethrow_interrupt()
        return nothing
    end
    for m in ms
        user_only && nameof(Base.moduleroot(m.module)) === :ChainRules && continue
        params = _params(m.sig)
        length(params) >= f_param_idx || continue
        pf = params[f_param_idx]
        Base.isvarargtype(pf) && continue
        pf isa TypeVar && (pf = pf.ub)
        _IRDiffDummyCallable <: pf || return m
    end
    return nothing
end

"""
    has_frule(f, argtypes, config; user_only = false)::Bool

Return `true` if a concrete `ChainRulesCore.frule` exists for the non-mutating function `f`. With `user_only`,
the rules of ChainRules.jl itself do not count. A rule that always returns `nothing` does not count either.
"""
function has_frule(f::FuncRef, argtypes::TypeRef, config::IRDiffConfig;
        user_only::Bool = false)::Bool
    imported = is_imported_chainrule(f, argtypes)
    (imported || config.chainrules_fallback) || return false
    skip_chainrules = user_only || _skips_chainrules(f, argtypes)
    ts = _type_list(argtypes.type)
    FT = Core.Typeof(f.f)
    found = _has_concrete_frule(
        TypeRef(Tuple{Tuple,FT,_raw_types(ts)...}), 3, skip_chainrules) ||
            _has_concrete_frule(
        TypeRef(Tuple{IRDiffForwardRuleConfig,Tuple,FT,_raw_types(ts)...}), 4, skip_chainrules)
    return found && !_frule_declines(f, argtypes)
end
# For any tangents: their types are not known here
function _frule_declines(f::FuncRef, argtypes::TypeRef)::Bool
    n = length(_type_list(argtypes.type)) + 1
    head = TypeRef(Tuple{IRDiffForwardRuleConfig,NTuple{n,Any}})
    return _declines(FuncRef(ChainRulesCore.frule), head, f, argtypes)
end

@inline _to_frule_tangent(x::T, ::Nothing) where {T} = _is_fwd_inactive(T) ? NoTangent() :
                                                       ZeroTangent()
@inline _to_frule_tangent(x::Tuple, ::Nothing) = _is_fwd_inactive(typeof(x)) ? NoTangent() :
                                                 ZeroTangent()
@inline _to_frule_tangent(x::Union{Number,AbstractArray}, ::Nothing) = _is_fwd_inactive(typeof(x)) ?
                                                                       NoTangent() :
                                                                       ZeroTangent()
@inline _to_frule_tangent(x::Union{Number,AbstractArray}, dx) = dx
@inline _to_frule_tangent(x::Tuple, dx) = (d = to_tangent(x, dx);
Tangent{typeof(x)}(map(_to_frule_component, x, d)...))
@inline _to_frule_tangent(x::T, dx) where {T} = _struct_frule_tangent(x, to_tangent(x, dx))
@inline _to_frule_component(x::T, dx) where {T} = _is_fwd_inactive(T) ? NoTangent() :
                                                  _to_frule_tangent(x, dx)
@inline @generated function _struct_frule_tangent(x::T, dx) where {T}
    kws = (Expr(:kw,
               n,
               :(_to_frule_component(
                   getfield(x, $(QuoteNode(n))), getfield(dx, $(QuoteNode(n))))))
    for n in fieldnames(T))
    return Expr(:call, Tangent{T}, Expr(:parameters, kws...))
end

"""
    chainrule_forward(rcfg, f, df, xs::Tuple, dxs::Tuple) -> (y, dy)

Call `ChainRulesCore.frule` for `f(xs...)` and convert its tangent to IRDiff's representation.
"""
@inline function chainrule_forward(
        rcfg::IRDiffForwardRuleConfig, f::F, df, xs::Tuple, dxs::Tuple) where {F}
    y, dy = _call_frule(rcfg, f, df, xs, dxs)
    return (y, to_tangent(y, dy))
end
@inline function _call_frule(
        rcfg::IRDiffForwardRuleConfig, f::F, df, xs::Tuple, dxs::Tuple) where {F}
    ds = (_to_frule_tangent(f, df), map(_to_frule_tangent, xs, _entry_tangents(f, dxs))...)
    res = ChainRulesCore.frule(rcfg, ds, f, xs...)
    res === nothing && _throw_unsupported_forward("`$f` (its `frule` returned `nothing`)")
    return (res[1], res[2])
end

function ChainRulesCore.frule_via_ad(rcfg::IRDiffForwardRuleConfig, ds, f, args...)
    d(x, dx) = dx isa AbstractZero ? nothing : to_tangent(x, dx)
    return forward_call(rcfg.config, f, d(f, ds[1]), args, map(d, args, Base.tail(ds)))
end
