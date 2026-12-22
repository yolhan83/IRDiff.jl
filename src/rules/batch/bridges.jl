#=============================================================================
 Bridges (`_entry_jvp_batch`, `enzyme_forward_batch`, `chainrule_forward_batch`)
     & Generic pure fallback
=============================================================================#

@inline _entry_tangent_batch(d) = d
@inline _entry_tangent_batch(d::TangentBatch{B,T}) where {B,T<:_UnitTriangular} = TangentBatch(
    map(_natural, d.vals))
@inline _entry_tangents_batch(f, dxs::Tuple) = map(_entry_tangent_batch, dxs)
for F in (typeof(copyto!), typeof(LinearAlgebra.lmul!), typeof(LinearAlgebra.rmul!),
    typeof(LinearAlgebra.ldiv!), typeof(LinearAlgebra.rdiv!))
    @eval @inline _entry_tangents_batch(::$F, dxs::Tuple) = dxs
end

@inline _entry_jvp_batch(::Val{B}, f::F, xs::Tuple, dxs::Tuple) where {B,F} = jvp_batch(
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
    y, d1 = chainrule_forward(rcfg, f, _lane(df, 1), xs, _extract_lane(dxs, 1))
    d1 === nothing && return (y, nothing)
    rest = ntuple(
        i -> chainrule_forward(rcfg, f, _lane(df, i + 1), xs, _extract_lane(dxs, i + 1))[2],
        Val(B - 1))
    return (y, _pack_batch(y, d1, rest))
end

# Generic pure fallback (every mutating `jvp` in IRDiff has a dedicated single-primal `jvp_batch` above)
@inline function jvp_batch(::Val{B}, f::F, xs::Tuple, dxs::Tuple) where {B,F}
    r1 = jvp(f, xs, _extract_lane(dxs, 1))
    y = r1[1]
    d1 = r1[2]
    d1 === nothing && return (y, nothing)
    rest = ntuple(i -> jvp(f, xs, _extract_lane(dxs, i + 1))[2], Val(B - 1))
    return (y, _pack_batch(y, d1, rest))
end
@inline function jvp_batch(::Val{B}, ::Type{T}, xs::Tuple, dxs::Tuple) where {B,T}
    r1 = jvp(T, xs, _extract_lane(dxs, 1))
    y = r1[1]
    d1 = r1[2]
    d1 === nothing && return (y, nothing)
    rest = ntuple(i -> jvp(T, xs, _extract_lane(dxs, i + 1))[2], Val(B - 1))
    return (y, _pack_batch(y, d1, rest))
end
