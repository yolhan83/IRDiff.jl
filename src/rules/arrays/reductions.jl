#=============================================================================
 GPU-Native Reductions (Zero Scalar Indexing)
=============================================================================#

"""
    gpu_sum_rev!(dx, x, dy; dims=Colon())

GPU-native reverse rule for `sum(x; dims=dims)`. Delegates to `prim_sum_rev!`.
"""
@inline function gpu_sum_rev!(dx, x, dy; dims = Colon())
    prim_sum_rev!(dx, x, dy)
    return dx
end

"""
    gpu_prod_rev!(dx, x, y, dy; dims=Colon())

GPU-native reverse rule for `y = prod(x; dims=dims)` with safe zero handling
and zero scalar indexing.
"""
function gpu_prod_rev!(dx, x::AbstractArray{T}, y, dy; dims = Colon()) where {T}
    dx === nothing && return nothing
    if !any(iszero, x)
        dx .+= dy .* (y ./ x)
    elseif is_gpu_array(x)
        g = zeros(T, size(x))
        _add_other_products!(g, Array(x), dy isa AbstractArray ? Array(dy) : dy, dims)
        dx .+= copyto!(similar(x), g)
    else
        _add_other_products!(dx, x, dy, dims)
    end
    return dx
end
# With zeros in `x`: the derivative for an element is the product of the others. It is computed as such, even where it is
# zero, because its own derivative, for a hessian, may not be.
function _add_other_products!(dx, x, dy, dims)
    dims isa Colon && return _add_other_products!(vec(dx), vec(x), dy)
    for J in CartesianIndices(dy)
        slice = ntuple(d -> d in dims ? Colon() : J[d], Val(ndims(x)))
        _add_other_products!(vec(view(dx, slice...)), vec(view(x, slice...)), dy[J])
    end
    return nothing
end
function _add_other_products!(dx::AbstractVector, x::AbstractVector{T}, dy) where {T}
    before = Vector{T}(undef, length(x))
    p = one(T)
    for i in 1:length(x)
        before[i] = p
        p *= x[i]
    end
    after = one(T)
    for i in length(x):-1:1
        dx[i] += dy * (before[i] * after)
        after *= x[i]
    end
    return nothing
end

# `prod(x)` on the CPU: the rule of ChainRules loses second derivatives where `x` has zeros
@noinline _prod(x::StridedArray{<:Base.IEEEFloat}) = prod(x)
_is_plain_prod(types::TypeList)::Bool = length(types) == 1 &&
                                        !is_gpu_array_type(types[1]) &&
                                        types[1].type <: StridedArray{<:Base.IEEEFloat} &&
                                        Base.isconcretetype(types[1].type)
function EnzymeRules.augmented_primal(
        ::EnzymeRules.RevConfig, ::EnzymeCore.Const{typeof(_prod)}, ::Type,
        x::EnzymeCore.Annotation{<:StridedArray})
    y = _prod(x.val)
    return EnzymeRules.AugmentedReturn(y, nothing, y)
end
function EnzymeRules.reverse(
        ::EnzymeRules.RevConfig, ::EnzymeCore.Const{typeof(_prod)}, dy, y,
        x::EnzymeCore.Annotation{<:StridedArray})
    x isa EnzymeCore.Duplicated && dy isa EnzymeCore.Active &&
        gpu_prod_rev!(x.dval, x.val, y, dy.val)
    return (nothing,)
end

"""
    gpu_maximum_rev!(dx, x, m, dy; dims=Colon())

GPU-native reverse rule for `m = maximum(x; dims=dims)`. Ties share `dy` equally.
Delegates to `prim_extrema_rev!`.
"""
@inline function gpu_maximum_rev!(dx, x, m, dy; dims = Colon())
    prim_extrema_rev!(dx, x, m, dy; dims = dims)
    return dx
end

"""
    gpu_minimum_rev!(dx, x, m, dy; dims=Colon())

GPU-native reverse rule for `m = minimum(x; dims=dims)`. Ties share `dy` equally.
Delegates to `prim_extrema_rev!`.
"""
@inline function gpu_minimum_rev!(dx, x, m, dy; dims = Colon())
    prim_extrema_rev!(dx, x, m, dy; dims = dims)
    return dx
end

"""
    gpu_mapreduce_fwd(f, op, x; dims=Colon())

Forward pass for `mapreduce(f, op, x; dims=dims)`.
"""
@inline gpu_mapreduce_fwd(f, op, x; dims = Colon()) = mapreduce(f, op, x; dims = dims)

"""
    gpu_mapreduce_rev!(dx, f, op, x, y, dy; dims=Colon())

GPU-native reverse pass for `y = mapreduce(f, op, x; dims=dims)`.
Supports `op === +`, `op === max`, `op === min`, and `op === *`.
"""
function gpu_mapreduce_rev!(dx, f::F, op, x, y, dy; dims = Colon()) where {F}
    dx === nothing && return nothing
    if op === Base.:+ || op === Base.add_sum
        dx .+= _BwdSeeded{F,1}(f).(dy, x)
        return dx
    elseif op === max || op === Base.max || op === min || op === Base.min
        fx = f.(x)
        mask = (fx .== y)
        counts = max.(sum(mask; dims = dims), 1)
        dfx = ifelse.(mask, dy ./ counts, zero(eltype(fx)))
        dx .+= _BwdSeeded{F,1}(f).(dfx, x)
        return dx
    elseif op === Base.:* || op === Base.mul_prod
        fx = f.(x)
        dfx = fill!(similar(fx), zero(eltype(fx)))
        gpu_prod_rev!(dfx, fx, y, dy; dims = dims)
        dx .+= _BwdSeeded{F,1}(f).(dfx, x)
        return dx
    else
        throw(ArgumentError("Unsupported GPU mapreduce operator: $op"))
    end
end
