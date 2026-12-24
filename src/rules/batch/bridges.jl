#=============================================================================
 Bridges (`_entry_rule_batch`, `enzyme_forward_batch`, `chainrule_forward_batch`)
     & Generic pure fallback
=============================================================================#

@inline _entry_tangent_batch(d) = d
@inline _entry_tangent_batch(d::TangentBatch{B,T}) where {B,T<:_UnitTriangular} = TangentBatch(
    map(_natural, d.vals))
@inline _entry_tangents_batch(f, dxs::Tuple) = map(_entry_tangent_batch, dxs)
for F in (typeof(copyto!), typeof(LinearAlgebra.lmul!), typeof(LinearAlgebra.rmul!),
    typeof(LinearAlgebra.ldiv!), typeof(LinearAlgebra.rdiv!), typeof(push_tape!),
    typeof(_store_entry!))
    @eval @inline _entry_tangents_batch(::$F, dxs::Tuple) = dxs
end

@inline _entry_rule_batch(::Val{B}, f::F, xs::Tuple, dxs::Tuple) where {B,F} = forward_rule(
    Val(B), f, xs, _entry_tangents_batch(f, dxs))

const _BatchFwdRuleConfig{NP,NS,B} = EnzymeCore.EnzymeRules.FwdConfig{NP,NS,B,false,false}
@inline _enzyme_batch_ann(::Val{B}, x, ::Nothing) where {B} = EnzymeCore.Const(x)
@inline _enzyme_batch_ann(::Val{B}, x, dx) where {B} = EnzymeCore.BatchDuplicated(
    x, to_tangent_batch(Val(B), x, dx).vals)

"""
    enzyme_forward_batch(::Val{B}, f, df, ::Type{R}, xs::Tuple, dxs::Tuple) -> (y, dy)

Call `EnzymeRules.forward` using `BatchDuplicated` when the rule supports width `B`,
or fall back to per-lane width-1 `enzyme_forward` otherwise.
"""
@inline function enzyme_forward_batch(
        ::Val{B}, f::F, df, ::Type{R}, xs::Tuple, dxs::Tuple) where {B,F,R}
    if f === Core.kwcall
        kw = xs[1]
        f_ann = EnzymeCore.Const(xs[2])
        args, dargs = Base.tail(Base.tail(xs)), Base.tail(Base.tail(dxs))
    else
        kw = (;)
        f_ann = _enzyme_batch_ann(Val(B), f, df)
        args, dargs = xs, dxs
    end
    anns = map((x, dx) -> _enzyme_batch_ann(Val(B), x, dx), args, dargs)
    if _is_fwd_inactive(R)
        cfg = _BatchFwdRuleConfig{R !== Nothing,false,B}()
        if applicable(EnzymeCore.EnzymeRules.forward, cfg, f_ann, EnzymeCore.Const{R},
            anns...)
            y = EnzymeCore.EnzymeRules.forward(
                cfg, f_ann, EnzymeCore.Const{R}, anns...; kw...)
            return (y, nothing)
        end
        return enzyme_forward(f, _lane(df, 1), R, xs, _extract_lane(dxs, 1))
    end
    cfg = _BatchFwdRuleConfig{true,true,B}()
    RT = EnzymeCore.BatchDuplicated{R,B}
    if applicable(EnzymeCore.EnzymeRules.forward, cfg, f_ann, RT, anns...)
        r = EnzymeCore.EnzymeRules.forward(cfg, f_ann, RT, anns...; kw...)
        return (r.val, TangentBatch(r.dval))
    end
    return _enzyme_forward_lanes(Val(B), f, df, R, xs, dxs)
end

@inline function _enzyme_forward_lanes(
        ::Val{B}, f::F, df, ::Type{R}, xs::Tuple, dxs::Tuple) where {B,F,R}
    y, d1 = enzyme_forward(f, _lane(df, 1), R, xs, _extract_lane(dxs, 1))
    d1 === nothing && return (y, nothing)
    rest = ntuple(
        i -> enzyme_forward(f, _lane(df, i + 1), R, xs, _extract_lane(dxs, i + 1))[2],
        Val(B - 1))
    return (y, _pack_batch(y, d1, rest))
end

"""
    chainrule_forward_batch(::Val{B}, rcfg, f, df, xs::Tuple, dxs::Tuple) -> (y, dy)

Call `ChainRulesCore.frule` per lane for `f(xs...)` and pack the `B` tangents into `TangentBatch{B}`.
"""
@inline function chainrule_forward_batch(
        ::Val{B}, rcfg::IRDiffForwardRuleConfig, f::F, df, xs::Tuple, dxs::Tuple) where {
        B,F}
    y, dy = _call_frule(rcfg, f, _lane(df, 1), xs, _extract_lane(dxs, 1))
    d1 = to_tangent(y, dy)
    d1 === nothing && return (y, nothing)
    # Without derivative in any direction: another call would only repeat its effects (`randn(rng, n)` draws numbers)
    (dy isa NoTangent || _all_constant(df, dxs)) &&
        return (y, _pack_batch(y, d1, ntuple(_ -> to_tangent(y, NoTangent()), Val(B - 1))))
    rest = ntuple(
        i -> chainrule_forward(rcfg, f, _lane(df, i + 1), xs, _extract_lane(dxs, i + 1))[2],
        Val(B - 1))
    return (y, _pack_batch(y, d1, rest))
end

@inline _all_constant(df, dxs::Tuple) = df === nothing && all(isnothing, dxs)

"""
    chainrule_forward_modifying(rcfg, modified, f, df, xs::Tuple, dxs::Tuple) -> (y, dy)
    chainrule_forward_restored(::Val{B}, rcfg, modified, f, df, xs::Tuple, dxs::Tuple) -> (y, dy)

Same as `chainrule_forward` and `chainrule_forward_batch` for a function that modifies its arguments `modified` (0 is
`f`). Each direction starts from their first values, and an argument that is returned has the tangent of the result.
"""
@inline function chainrule_forward_modifying(rcfg::IRDiffForwardRuleConfig,
        modified::Tuple, f::F, df, xs::Tuple, dxs::Tuple) where {F}
    y, d = chainrule_forward(rcfg, f, df, xs, dxs)
    return (y, _returned_tangent(y, d, modified, xs, dxs))
end
@inline function chainrule_forward_restored(
        ::Val{B}, rcfg::IRDiffForwardRuleConfig, modified::Tuple, f::F, df, xs::Tuple,
        dxs::Tuple) where {B,F}
    _all_constant(df, dxs) && return chainrule_forward_batch(Val(B), rcfg, f, df, xs, dxs)
    in_place = all(k -> k != 0 && _is_plain_array(xs[k]), modified)
    # The first direction runs on the arguments. The others start from the same values: these are put back, or the call
    # receives copies, which share what the arguments share.
    targets = in_place ? map(k -> xs[k], modified) : ()
    saved = in_place ? map(copy, targets) :
            ntuple(_ -> deepcopy((f, xs))::Tuple{F,typeof(xs)}, Val(B - 1))
    y, dy = _call_frule(rcfg, f, _lane(df, 1), xs, _extract_lane(dxs, 1))
    function tangent(d, b)
        _returned_tangent(
            y, to_tangent(y, d), modified, xs, _extract_lane(dxs, b))
    end
    d1 = tangent(dy, 1)
    dy isa NoTangent &&
        return (y, _pack_batch(y, d1, ntuple(b -> tangent(NoTangent(), b + 1), Val(B - 1))))
    rest = ntuple(Val(B - 1)) do b
        if in_place
            foreach(copyto!, targets, saved)
            chainrule_forward_modifying(
                rcfg, modified, f, _lane(df, b + 1), xs, _extract_lane(dxs, b + 1))[2]
        else
            g, ys = saved[b]
            chainrule_forward_modifying(
                rcfg, modified, g, _lane(df, b + 1), ys, _extract_lane(dxs, b + 1))[2]
        end
    end
    d1 === nothing && return (y, nothing)
    return (y, TangentBatch((d1, rest...)))
end
_is_plain_array(x) = x isa Array && isbitstype(eltype(x))
@inline _returned_tangent(y, d, modified, xs, dxs) = d
@inline function _returned_tangent(
        y::AbstractArray, d::AbstractArray, modified::Tuple, xs::Tuple, dxs::Tuple)
    for k in modified
        (k != 0 && xs[k] === y) || continue
        dx = dxs[k]
        dx === d && return d
        dx === nothing && (_check_const_write(d); return d)
        return copyto!(dx, d)
    end
    return d
end

# By the rule for one direction. A function that modifies its arguments must not run several times: its rule has a method for
# several directions
@inline function forward_rule(::Val{B}, f::F, xs::Tuple, dxs::Tuple) where {B,F}
    r1 = forward_rule(f, xs, _extract_lane(dxs, 1))
    y = r1[1]
    d1 = r1[2]
    d1 === nothing && return (y, nothing)
    rest = ntuple(i -> forward_rule(f, xs, _extract_lane(dxs, i + 1))[2], Val(B - 1))
    return (y, _pack_batch(y, d1, rest))
end
@inline function forward_rule(::Val{B}, ::Type{T}, xs::Tuple, dxs::Tuple) where {B,T}
    r1 = forward_rule(T, xs, _extract_lane(dxs, 1))
    y = r1[1]
    d1 = r1[2]
    d1 === nothing && return (y, nothing)
    rest = ntuple(i -> forward_rule(T, xs, _extract_lane(dxs, i + 1))[2], Val(B - 1))
    return (y, _pack_batch(y, d1, rest))
end
