#=============================================================================
 Second Order
=============================================================================#

DI.inner_preparation_behavior(::IRDiff.AutoIRDiffForward) = DI.PrepareInnerSimple()

# Preparing the inner backend is not differentiated, but its buffers get a tangent
for op in (:pushforward, :pullback, :derivative, :gradient, :jacobian)
    prepare = Symbol(:prepare_, op, :_nokwarg)
    @eval function IRDiff.forward_rule(
            ::typeof(DI.$prepare), xs::Tuple{Val,Any,Vararg{Any}}, dxs::Tuple)
        prep = DI.$prepare(xs...)
        return (prep, IRDiff.zero_tangent(prep))
    end
    @eval function IRDiff.forward_rule(
            ::Val{B}, ::typeof(DI.$prepare), xs::Tuple{Val,Any,Vararg{Any}}, dxs::Tuple) where {B}
        prep = DI.$prepare(xs...)
        return (prep, IRDiff.zero_tangent_batch(Val(B), prep))
    end
end

# The vectors of the standard basis are constant. On a GPU, they are filled by scalar indexing, inside a `try`.
for f in (:basis, :multibasis)
    @eval function IRDiff.forward_rule(
            ::typeof(DI.$f), xs::Tuple{IRDiff.AbstractGPUArray,Any}, dxs::Tuple)
        b = DI.$f(xs...)
        return (b, IRDiff.zero_tangent(b))
    end
    @eval function IRDiff.forward_rule(::Val{B}, ::typeof(DI.$f),
            xs::Tuple{IRDiff.AbstractGPUArray,Any}, dxs::Tuple) where {B}
        b = DI.$f(xs...)
        return (b, IRDiff.zero_tangent_batch(Val(B), b))
    end
end
