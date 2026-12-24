#=============================================================================
 Array, Memory & LinearAlgebra CPU/GPU primitives
=============================================================================#

@inline _is_scalar_index(::Integer) = true
@inline _is_scalar_index(::CartesianIndex) = true
@inline _is_scalar_index(::Any) = false

@inline _all_scalar_indices() = true
@inline _all_scalar_indices(i, rest...) = _is_scalar_index(i) &&
                                          _all_scalar_indices(rest...)

# The zero that replaces the cotangent `dv` in an array of `T`: a `Vector{Any}` keeps the type of the number
@inline _zero_element(::Type{T}, dv) where {T} = Base.isconcretetype(T) || T <: Number ?
                                                 _zero_bits(typeof(dv)) :
                                                 _zero_field(dv, IdDict{Any,Any}())
@inline function _define_element!(dA::AbstractArray, x, idx...)
    isassigned(dA, idx...) || (dA[idx...] = _zero_field(x, IdDict{Any,Any}()))
    return nothing
end
@inline function _define_element!(dA::Core.GenericMemoryRef, x, order, boundscheck)
    Core.memoryref_isassigned(dA, order, boundscheck) ||
        Core.memoryrefset!(dA, _zero_field(x, IdDict{Any,Any}()), order, boundscheck)
    return nothing
end

# Adds a cotangent to an element of a shadow, which has the type of the original element
@inline _accumulate_element(cur, dy) = accumulate_tangent(cur, dy)
@inline _accumulate_element(cur, ::Nothing) = cur
@inline _accumulate_element(cur::Tuple, dy::Tuple) = map(_accumulate_element, cur, dy)
@generated function _accumulate_element(cur::T, dy::NamedTuple) where {T}
    T <: AbstractZero && return :dy
    parts = [:(_accumulate_element(getfield(cur, $i), getfield(dy, $i)))
             for i in 1:fieldcount(T)]
    return Expr(:new, T, parts...)
end

"""
    prim_getindex_rev!(dA, dy, idx...)

Accumulate cotangent `dy` into shadow array `dA` at indices `idx...`.
"""
@inline prim_getindex_rev!(::Nothing, dy, idx...) = nothing
@inline function prim_getindex_rev!(dA::PartialMatrix, dy, idx...)
    dy === nothing && return nothing
    if _all_scalar_indices(idx...)
        I = length(idx) == ndims(dA) && all(i -> i isa Integer, idx) ? idx :
            Tuple(CartesianIndices(dA)[idx...])
        _add_entry!(dA, dy, map(Int, I)...)
    else
        G = dA isa _SparseArray ? zeros(eltype(dA), size(dA)) :
            fill!(similar(parent(dA), eltype(dA), size(dA)), zero(eltype(dA)))
        v = view(G, idx...)
        v .+= dy
        accumulate_natural!(dA, G)
    end
    return nothing
end
# IRStructurizer drops the flags of the statements, so `@inbounds` has to be inside a function
@inline _getindex_inbounds(A, idx...) = @inbounds A[idx...]
@inline function prim_getindex_rev!(dA::AbstractArray, dy, idx...)
    dy === nothing && return nothing
    if _all_scalar_indices(idx...)
        @inbounds dA[idx...] = _accumulate_element(dA[idx...], dy)
    else
        v = view(dA, idx...)
        v .+= dy
    end
    return nothing
end

@inline _is_unique_index(::Union{
Integer,CartesianIndex,Colon,AbstractUnitRange,StepRange,AbstractArray{Bool}}) = true
# The step of a `StepRangeLen` may be zero
@inline _is_unique_index(r::AbstractRange) = length(r) <= 1 || !iszero(step(r))
@inline _is_unique_index(::Any) = false

@inline _all_unique_indices() = true
@inline _all_unique_indices(i, rest...) = _is_unique_index(i) &&
                                          _all_unique_indices(rest...)

@inline function _root_parent(x)
    while x isa SubArray || x isa Base.ReshapedArray || x isa LinearAlgebra.Transpose ||
              x isa LinearAlgebra.Adjoint || x isa PermutedDimsArray
        x = parent(x)
    end
    return x
end

"""
    prim_setindex_rev!(A, dA, saved_old, ::Val{R}, idx...)

Reverse pass for `setindex!`: reads and zeros `dA[idx...]`, restores `A[idx...]`
when `R == true`, and returns the extracted cotangent `dv`. Handles duplicate indices
in reverse write order so earlier overwritten entries receive zero cotangent.
"""
@inline function prim_setindex_rev!(
        A::AbstractArray, ::Nothing, saved_old, ::Val{R}, idx...) where {R}
    if R
        if _all_scalar_indices(idx...)
            @inbounds A[idx...] = saved_old
        else
            view(A, idx...) .= saved_old
        end
    end
    return nothing
end

@inline function prim_setindex_rev!(
        A::AbstractArray, dA::AbstractArray, saved_old, ::Val{R}, idx...) where {R}
    if _all_scalar_indices(idx...)
        @inbounds dv = dA[idx...]
        @inbounds dA[idx...] = _zero_element(eltype(dA), dv)
        if R
            @inbounds A[idx...] = saved_old
        end
        return dv
    else
        v_dA = view(dA, idx...)
        if _all_unique_indices(idx...)
            dv = copy(v_dA)
            fill!(v_dA, zero(eltype(dA)))
        else
            dv = similar(v_dA)
            z = zero(eltype(dA))
            @inbounds for k in reverse(eachindex(dv))
                dv[k] = v_dA[k]
                v_dA[k] = z
            end
        end
        if R
            view(A, idx...) .= saved_old
        end
        return dv
    end
end

# Arrays whose elements are arrays: the shadow holds the shadows of the elements. An element that is replaced is
# saved, unless it was never assigned.
@inline _saved_element(A::AbstractArray, idx...) = isassigned(A, idx...) ?
                                                   @inbounds(A[idx...]) : nothing
@inline _saved_element(A::Core.MemoryRef, rest...) = Core.memoryref_isassigned(
    A, :not_atomic, false) ?
                                                     Core.memoryrefget(
    A, :not_atomic, false) : nothing
# Number about to be overwritten in an array of references; an undefined one is worth zero
@inline _saved_number(A, idx...) = (x = _saved_element(A, idx...);
x === nothing ? _zero_bits(eltype(A)) : x)
# Not inlined: Julia 1.14.0-rc1 crashes on the code of `unsetindex!` in that of a reverse pass (test/ohmythreads.jl, a vector of
# vectors that a function captures)
@noinline _undefine!(A, i::Vararg{Int}) = (_unsetindex!(A, i...); nothing)
# `Base._unsetindex!` calls itself forever on a view
@inline _unset_element!(A::AbstractArray, i::Int) = _undefine!(A, i)
@inline _unset_element!(A::Base.ReshapedArray, i::Int) = _unset_element!(parent(A), i)
@inline function _unset_element!(A::SubArray, i::Int)
    P = parent(A)
    J = Base.reindex(parentindices(A), Tuple(CartesianIndices(A)[i]))
    return _unset_element!(P, LinearIndices(P)[J...])
end
@inline _restore_element!(::Nothing, saved, idx...) = nothing
@inline _restore_element!(A::AbstractArray, ::Nothing, idx...) = (
_unset_element!(
    A, LinearIndices(A)[idx...]);
nothing)
@inline _restore_element!(A::Core.MemoryRef, ::Nothing, rest...) = _undefine!(A)
@inline _restore_element!(A::AbstractArray, saved, idx...) = (
@inbounds(A[idx...]=saved); nothing)
@inline _restore_element!(A::Core.MemoryRef, saved, rest...) = (
Core.memoryrefset!(A, saved, :not_atomic, false); nothing)

# `push!` may have moved the vector to another memory. What was recorded before refers to the old one, which must
# receive the cotangents.
function _restore_shadow_memory!(dv::Vector{T}, dref::Core.MemoryRef{T}) where {T}
    dv.ref === dref && return nothing
    new = copy(dv)
    setfield!(dv, :ref, dref)
    for i in eachindex(dv)
        isassigned(new, i) || continue
        @inbounds dv[i] = classify_type(T) == ACT_DUPLICATED ? new[i] :
                          _accumulate_element(dv[i], new[i])
    end
    return nothing
end

# The cotangent `dy` of `x` as an element of a shadow
@inline _element_of_cotangent(x::Number, dy) = dy
@inline _element_of_cotangent(x::Number, ::Nothing) = zero(x)
@inline _element_of_cotangent(x, dy) = _accumulate_element(
    _zero_field(x, IdDict{Any,Any}()), dy)

# Growing vectors (see `rewrite_calls!`)
@inline _push!(v::Vector, x) = (push!(v, x); nothing)
@inline _pop!(v::Vector) = pop!(v)
modifies(::Union{typeof(_push!),typeof(_pop!)}) = (1,)

@inline function augmented_rule(
        ::ReverseConfig, ::typeof(_push!), (v, x)::Tuple{Vector,Any}, (∂v, ∂x)::Tuple)
    before = (v.ref, ∂v !== nothing ? ∂v.ref : nothing)
    push!(v, x)
    ∂v !== nothing &&
        push!(∂v,
            ∂x !== nothing ? ∂x : _zero_field(x, IdDict{Any,Any}()))
    return (nothing, nothing, before)
end
@inline function reverse_rule(config::ReverseConfig, ::typeof(_push!), _,
        (
            ref, dref), (v, x)::Tuple{Vector,Any}, (∂v, _)::Tuple)
    pop!(v)
    dx = ∂v !== nothing ? pop!(∂v) : nothing
    v.ref === ref || setfield!(v, :ref, ref)
    ∂v !== nothing && _restore_shadow_memory!(∂v, dref)
    # Nothing comes back from a vector without derivative, such as a journal
    by_value(config, 2) || return (nothing, nothing)
    return (nothing, dx === nothing ? zero_rgrad(typeof(x)) : dx)
end
@inline function augmented_rule(
        ::ReverseConfig, ::typeof(_pop!), (v,)::Tuple{Vector}, (∂v,)::Tuple)
    x = pop!(v)
    dx = ∂v !== nothing ? pop!(∂v) : nothing
    return (x, dx, (x, dx))
end
@inline function reverse_rule(config::ReverseConfig, ::typeof(_pop!), dret,
        (
            x, dx), (v,)::Tuple{Vector}, (∂v,)::Tuple)
    push!(v, x)
    ∂v !== nothing && push!(∂v,
        result_by_value(config) ? _element_of_cotangent(x, dret) : dx)
    return (nothing,)
end

"""
    prim_memoryrefget_rev!(dref, dy)

Accumulate `dy` into `Core.MemoryRef` shadow `dref`.
"""
@inline prim_memoryrefget_rev!(::Nothing, dy) = nothing
@inline prim_memoryrefget_rev!(dref::Core.MemoryRef, ::Nothing) = nothing
@inline function prim_memoryrefget_rev!(dref::Core.MemoryRef{T}, dy) where {T}
    @inbounds cur = Core.memoryrefget(dref, :not_atomic, false)
    @inbounds Core.memoryrefset!(dref, _accumulate_element(cur, dy), :not_atomic, false)
    return nothing
end

"""
    prim_memoryrefset_rev!(ref, dref, saved_old, ::Val{R})

Reverse pass for `Core.memoryrefset!`: reads and zeros `dref`, restores `ref`
when `R == true`, and returns `dv`.
"""
@inline function prim_memoryrefset_rev!(
        ref::Core.MemoryRef{T}, ::Nothing, saved_old, ::Val{R}) where {
        T,R}
    if R
        @inbounds Core.memoryrefset!(ref, saved_old, :not_atomic, false)
    end
    return nothing
end

@inline function prim_memoryrefset_rev!(
        ref::Core.MemoryRef{T}, dref::Core.MemoryRef{T}, saved_old, ::Val{R}) where {T,R}
    @inbounds dv = Core.memoryrefget(dref, :not_atomic, false)
    @inbounds Core.memoryrefset!(dref, _zero_bits(T), :not_atomic, false)
    if R
        @inbounds Core.memoryrefset!(ref, saved_old, :not_atomic, false)
    end
    return dv
end

"""
    prim_dot_rev!(dx, dy_arr, x, y, dret)

Reverse pass for `LinearAlgebra.dot(x, y)`.
"""
@inline prim_dot_rev!(dx, dy_arr, x, y, ::Nothing) = nothing
@inline function prim_dot_rev!(dx, dy_arr, x, y, dret)
    dx === nothing || _add_scaled!(dx, conj(dret), y)
    dy_arr === nothing || _add_scaled!(dy_arr, dret, x)
    return nothing
end

@inline _add_scaled!(dx, a, y) = (dx .+= a .* y; dx)
@inline _add_scaled!(dx::PartialMatrix, a, y) = accumulate_natural!(dx, a * y)

# Accumulate the squared-norm pullback directly into the input shadow.
@inline function _sum_abs2_rev!(dx, x, dy)
    @inbounds @simd for i in eachindex(dx, x)
        dx[i] += (2 * x[i]) * dy
    end
    return nothing
end

"""
    prim_sum_rev!(dx, x, dret)

Reverse pass for `sum(x)` (and `sum(x; dims=...)`).
"""
@inline prim_sum_rev!(::Nothing, x, dret) = nothing
@inline function prim_sum_rev!(dx::AbstractArray, x, dret)
    dret === nothing && return nothing
    if dx isa PartialMatrix
        accumulate_natural!(dx, fill(dret, size(dx)))
    else
        dx .+= dret
    end
    return nothing
end
@inline function prim_sum_rev!(dx::AbstractArray{<:Union{AbstractArray,Tuple}}, x, dret)
    dret === nothing && return nothing
    # Mutable elements may share their shadow with an input, even repeatedly.
    if eltype(dx) <: AbstractArray && !_is_value_array(eltype(dx))
        for d in dx
            accumulate_tangent!(d, dret)
        end
    else
        map!(d -> accumulate_tangent(d, dret), dx, dx)
    end
    return nothing
end

# `dst .+= α * A * B` (CPU BLAS & GPU-safe, zero scalar indexing)
@inline function _add_product!(dst, A, B, α)
    if is_gpu_array(dst)
        A_eff = (A isa AbstractVector &&
                 B isa Union{LinearAlgebra.Adjoint{<:Any,<:AbstractVector},
            LinearAlgebra.Transpose{<:Any,<:AbstractVector}}) ?
                reshape(A, :, 1) : A
        α_eff = α === true ? one(eltype(dst)) : α
        return LinearAlgebra.mul!(dst, A_eff, B, α_eff, one(eltype(dst)))
    end
    return LinearAlgebra.mul!(dst, A, B, α, true)
end
# In the shadow of `A'`, the product is added to that of `A`, as `B' * A'`: no fast product writes in such a view, neither on the CPU nor
# on a GPU
@inline function _add_product!(dst::LinearAlgebra.Adjoint{<:Any,<:AbstractMatrix}, A, B, α)
    _add_product!(parent(dst), _adjoint_of(B), _adjoint_of(A), conj(α))
    return dst
end
@inline function _add_product!(
        dst::LinearAlgebra.Transpose{<:Any,<:AbstractMatrix}, A, B, α)
    _add_product!(parent(dst), _transpose_of(B), _transpose_of(A), α)
    return dst
end
# That of `v'`, from a row and a matrix
const _RowVector = Union{LinearAlgebra.Adjoint{<:Any,<:AbstractVector},
    LinearAlgebra.Transpose{<:Any,<:AbstractVector}}
@inline function _add_product!(dst::LinearAlgebra.Adjoint{<:Any,<:AbstractVector},
        A::_RowVector, B::AbstractMatrix, α)
    _add_product!(parent(dst), _adjoint_of(B), _adjoint_of(A), conj(α))
    return dst
end
@inline function _add_product!(dst::LinearAlgebra.Transpose{<:Any,<:AbstractVector},
        A::_RowVector, B::AbstractMatrix, α)
    _add_product!(parent(dst), _transpose_of(B), _transpose_of(A), α)
    return dst
end
# Never a wrapper of a wrapper, for which there is no fast product either
@inline _adjoint_of(x) = adjoint(x)
@inline _adjoint_of(x::LinearAlgebra.Transpose{<:Complex}) = conj(parent(x))
@inline _transpose_of(x) = transpose(x)
@inline _transpose_of(x::LinearAlgebra.Adjoint{<:Complex}) = conj(parent(x))
@inline _add_product!(dst::PartialMatrix, A, B, α) = accumulate_natural!(
    dst, α * (A * B))
# The whole product would be a full matrix: only the entries that are stored are computed
@inline function _add_product!(dst::_SparseArray, A, B, α)
    return _add_to_stored!(dst) do i, J...
        s = zero(promote_type(eltype(A), eltype(B)))
        for r in axes(B, 1)
            s += A[i, r] * B[r, J...]
        end
        α * s
    end
end

@inline function _scale_shadow!(dst, β)
    if iszero(β)
        fill!(dst, zero(eltype(dst)))
    elseif is_gpu_array(dst)
        dst .*= conj(β)
    else
        LinearAlgebra.rmul!(dst, conj(β))
    end
    return dst
end

const _AdjointOrTranspose = Union{LinearAlgebra.Adjoint,LinearAlgebra.Transpose}

# Is the product `C = A * B` that of a matrix and of its own adjoint (or transpose), with derivatives that are
# also the adjoint of each other? The two terms of its derivative are then adjoint too: one product gives both.
@inline _is_gram(C, A, B, dA, dB)::Bool = false
for (W, S) in ((LinearAlgebra.Adjoint, LinearAlgebra.BlasFloat),
    (LinearAlgebra.Transpose, LinearAlgebra.BlasReal))
    @eval begin
        @inline _is_gram(C::Matrix{T}, A::Matrix{T}, B::$W{T,Matrix{T}}, dA::Matrix{T},
        dB::$W{T,Matrix{T}}) where {T<:$S} = parent(B) === A && parent(dB) === dA
        @inline _is_gram(C::Matrix{T}, A::$W{T,Matrix{T}}, B::Matrix{T},
        dA::$W{T,Matrix{T}}, dB::Matrix{T}) where {T<:$S} = parent(A) === B &&
                                                            parent(dA) === dB
    end
end

# `M .+= M'`, by blocks: both sides of the diagonal are visited together
function _add_adjoint!(M::Matrix)
    n = LinearAlgebra.checksquare(M)
    w = 32
    @inbounds for J in 1:w:n, I in 1:w:J
        for j in J:min(J + w - 1, n), i in I:min(I + w - 1, j)
            s = M[i, j] + conj(M[j, i])
            M[i, j] = s
            M[j, i] = conj(s)
        end
    end
    return M
end
_add_gram!(dst, A, B) = (LinearAlgebra.mul!(dst, A, B, true, true); nothing)

"""
    prim_matmul_rev!(dA, dB, A, B, dC)

Reverse pass for matrix/mat-vec/row-vec multiplication `C = A * B` (CPU & GPU).
"""
@inline prim_matmul_rev!(dA, dB, A, B, ::Nothing) = nothing
@inline function prim_matmul_rev!(
        dA,
        dB,
        A::Union{LinearAlgebra.Adjoint{<:Any,<:AbstractVector},
            LinearAlgebra.Transpose{<:Any,<:AbstractVector}},
        B::AbstractVector,
        dC::Number
)
    dA === nothing || _add_scaled!(dA, dC, adjoint(B))
    dB === nothing || _add_scaled!(dB, dC, adjoint(A))
    return nothing
end
@inline function prim_matmul_rev!(dA, dB, A, B, dC)
    if _is_gram(dC, A, B, dA, dB)
        # Both terms go to the same shadow: `(dC + dC') * B'` needs one product
        S = _add_adjoint!(copy(dC))
        return A isa _AdjointOrTranspose ? _add_gram!(dB, adjoint(A), S) :
               _add_gram!(dA, S, adjoint(B))
    end
    if dA !== nothing
        _add_product!(dA, dC, adjoint(B), true)
    end
    if dB !== nothing
        _add_product!(dB, adjoint(A), dC, true)
    end
    return nothing
end

"""
    prim_mul!_rev!(dC, dA, dB, C, A, B, saved_C, ::Val{R})
    prim_mul!_rev!(dC, dA, dB, C, A, B, α, β, saved_C, ::Val{R})

Reverse pass for 3-arg `mul!(C, A, B)` and 5-arg `mul!(C, A, B, α, β)` (CPU & GPU).
Restores `C` first so overlapping views of `A` or `B` see pre-write values, and copies
`dC` before zeroing when `dC` shares storage with `dA` or `dB`.
"""
@inline function prim_mul!_rev!(dC, dA, dB, C, A, B, saved_C, ::Val{R}) where {R}
    if R && saved_C !== nothing
        copyto!(C, saved_C)
    end
    if dC !== nothing
        rC = _root_parent(dC)
        aliased = (dA !== nothing && _root_parent(dA) === rC) ||
                  (dB !== nothing && _root_parent(dB) === rC)
        dC_prop = aliased ? copy(_natural(dC)) : dC
        if aliased
            fill!(dC, zero(eltype(dC)))
        end
        prim_matmul_rev!(dA, dB, A, B, dC_prop)
        if !aliased
            fill!(dC, zero(eltype(dC)))
        end
    end
    return nothing
end

@inline function prim_mul!_rev!(dC, dA, dB, C, A, B, α, β, saved_C, ::Val{R}) where {R}
    if R && saved_C !== nothing
        copyto!(C, saved_C)
    end
    dα = zero(α)
    dβ = zero(β)
    if dC !== nothing
        rC = _root_parent(dC)
        aliased = (dA !== nothing && _root_parent(dA) === rC) ||
                  (dB !== nothing && _root_parent(dB) === rC)
        dC_prop = aliased ? copy(_natural(dC)) : dC
        if aliased
            _scale_shadow!(dC, β)
        end
        if dA !== nothing
            _add_product!(dA, dC_prop, adjoint(B), conj(α))
        end
        if dB !== nothing
            _add_product!(dB, adjoint(A), dC_prop, conj(α))
        end
        # `true` and integers have no derivative
        is_inactive_type(typeof(α)) ||
            (dα = convert(typeof(α), LinearAlgebra.dot(A * B, dC_prop)))
        if !is_inactive_type(typeof(β)) && saved_C !== nothing
            dβ = convert(typeof(β), LinearAlgebra.dot(saved_C, dC_prop))
        end
        if !aliased
            _scale_shadow!(dC, β)
        end
    end
    return (dα, dβ)
end

"""
    prim_copyto!_rev!(ddst, dsrc, dst, saved_dst, ::Val{R}, n)

Reverse pass for `copyto!(dst, src)` of `n` elements (handles overlapping views safely).
"""
@inline function prim_copyto!_rev!(
        ddst, dsrc, dst, saved_dst, ::Val{R}, n::Int = length(dst)) where {R}
    if R && saved_dst !== nothing
        copyto!(dst, saved_dst)
    end
    if ddst !== nothing
        # The elements of the destination after the `n` first ones keep their derivative
        n == length(dst) || return _copyto_start_rev!(ddst, dsrc, n)
        if dsrc !== nothing
            if _root_parent(ddst) === _root_parent(dsrc)
                tmp = copy(_natural(ddst))
                zero_shadow!(ddst)
                accumulate_tangent!(dsrc, tmp)
            else
                accumulate_tangent!(dsrc, ddst)
                zero_shadow!(ddst)
            end
        else
            zero_shadow!(ddst)
        end
    end
    return nothing
end

@noinline function _copyto_start_rev!(ddst, dsrc, n::Int)
    d = view(vec(ddst), 1:n)
    tmp = copy(d)
    zero_shadow!(d)
    dsrc === nothing || accumulate_tangent!(vec(dsrc), tmp)
    return nothing
end

@inline function _save_copyto5(dst, doffs::Integer, n::Integer)
    return copy(view(vec(dst), Int(doffs):(Int(doffs) + Int(n) - 1)))
end

@inline function prim_copyto5!_rev!(
        ddst, dsrc, dst, doffs::Integer, soffs::Integer, n::Integer,
        saved_dst, ::Val{R}) where {R}
    di = Int(doffs):(Int(doffs) + Int(n) - 1)
    si = Int(soffs):(Int(soffs) + Int(n) - 1)
    if R && saved_dst !== nothing
        copyto!(view(vec(dst), di), saved_dst)
    end
    if ddst !== nothing
        vd = view(vec(ddst), di)
        if dsrc !== nothing
            vs = view(vec(dsrc), si)
            if _root_parent(ddst) === _root_parent(dsrc)
                tmp = copy(vd)
                fill!(vd, zero(eltype(vd)))
                vs .+= tmp
            else
                vs .+= vd
                fill!(vd, zero(eltype(vd)))
            end
        else
            fill!(vd, zero(eltype(vd)))
        end
    end
    return nothing
end

@inline function prim_axpy!_rev!(dy, dx, y, α, x, saved_y, ::Val{R}) where {R}
    dα = α === nothing ? nothing : zero(α)
    aliased_primal = _root_parent(x) === _root_parent(y)
    if aliased_primal && !(x isa AbstractGPUArray || y isa AbstractGPUArray)
        # Sequential reverse loop matches BLAS/Julia forward loop for any overlap direction
        want_α = !is_inactive_type(typeof(α))
        @inbounds for i in reverse(eachindex(x, y))
            if R && saved_y !== nothing
                y[i] = saved_y[i]
            end
            if dy !== nothing
                d = dy[i]
                if want_α
                    dα += convert(typeof(α), conj(x[i]) * d)
                end
                if dx !== nothing
                    dx[i] += conj(α) * d
                end
            end
        end
        return dα
    end
    if R && saved_y !== nothing
        copyto!(y, saved_y)
    end
    if dy !== nothing
        aliased = dx !== nothing && _root_parent(dx) === _root_parent(dy)
        dy_prop = aliased ? copy(_natural(dy)) : dy
        if !is_inactive_type(typeof(α))
            dα = convert(typeof(α), LinearAlgebra.dot(x, dy_prop))
        end
        if dx !== nothing
            _add_scaled!(dx, conj(α), dy_prop)
        end
    end
    return dα
end

@inline function prim_axpby!_rev!(dy, dx, y, α, x, β, saved_y, ::Val{R}) where {R}
    dα = zero(α)
    dβ = zero(β)
    aliased_primal = _root_parent(x) === _root_parent(y)
    if aliased_primal && !(x isa AbstractGPUArray || y isa AbstractGPUArray)
        want_α = !is_inactive_type(typeof(α))
        want_β = !is_inactive_type(typeof(β)) && saved_y !== nothing
        zβ = iszero(β)
        @inbounds for i in reverse(eachindex(x, y))
            if R && saved_y !== nothing
                y[i] = saved_y[i]
            end
            if dy !== nothing
                d = dy[i]
                if want_α
                    dα += convert(typeof(α), conj(x[i]) * d)
                end
                if want_β
                    dβ += convert(typeof(β), conj(saved_y[i]) * d)
                end
                dy[i] = zβ ? zero(d) : conj(β) * d
                if dx !== nothing
                    dx[i] += conj(α) * d
                end
            end
        end
        return (dα, dβ)
    end
    if R && saved_y !== nothing
        copyto!(y, saved_y)
    end
    if dy !== nothing
        aliased = dx !== nothing && _root_parent(dx) === _root_parent(dy)
        dy_prop = aliased ? copy(_natural(dy)) : dy
        if aliased
            if iszero(β)
                fill!(dy, zero(eltype(dy)))
            else
                LinearAlgebra.rmul!(dy, conj(β))
            end
        end
        if !is_inactive_type(typeof(α))
            dα = convert(typeof(α), LinearAlgebra.dot(x, dy_prop))
        end
        if !is_inactive_type(typeof(β)) && saved_y !== nothing
            dβ = convert(typeof(β), LinearAlgebra.dot(saved_y, dy_prop))
        end
        if dx !== nothing
            _add_scaled!(dx, conj(α), dy_prop)
        end
        if !aliased
            if iszero(β)
                fill!(dy, zero(eltype(dy)))
            else
                LinearAlgebra.rmul!(dy, conj(β))
            end
        end
    end
    return (dα, dβ)
end

@inline function prim_lmul!_rev!(dB, B, α, saved_B, ::Val{R}) where {R}
    if R && saved_B !== nothing
        copyto!(B, saved_B)
    end
    # The factor is `nothing` when the matrix has no derivative
    dα = α === nothing ? nothing : zero(α)
    if dB !== nothing
        if !is_inactive_type(typeof(α)) && saved_B !== nothing
            dα = convert(typeof(α), LinearAlgebra.dot(saved_B, dB))
        end
        if iszero(α)
            fill!(dB, zero(eltype(dB)))
        else
            LinearAlgebra.rmul!(dB, conj(α))
        end
    end
    return dα
end

@inline prim_rmul!_rev!(dA, A, β, saved_A, ::Val{R}) where {R} = prim_lmul!_rev!(
    dA, A, β, saved_A, Val(R))

@inline function prim_extrema_rev!(dx::AbstractArray, x, y, dy; dims = Colon())
    (dx === nothing || dy === nothing) && return nothing
    if dims === Colon() && !(dx isa PartialMatrix) && !is_gpu_array(dx) && !is_gpu_array(x)
        c = 0
        @inbounds for xi in x
            c += (xi == y)
        end
        c == 0 && return nothing
        w = dy / c
        @inbounds for i in eachindex(dx, x)
            if x[i] == y
                dx[i] += w
            end
        end
        return nothing
    end
    mask = (x .== y)
    counts = max.(sum(mask; dims = dims), 1)
    if dx isa PartialMatrix
        accumulate_natural!(dx, (dy ./ counts) .* mask)
    else
        dx .+= dy .* mask ./ counts
    end
    return nothing
end
@inline prim_extrema_rev!(::Nothing, x, y, dy; dims = Colon()) = nothing

function _det_adjugate_t(A::AbstractMatrix)
    F = LinearAlgebra.svd(A)
    U, s, Vt = F.U, F.S, F.Vt
    n = length(s)
    c = similar(s)
    @inbounds for i in 1:n
        p = one(eltype(s))
        for j in 1:n
            j == i && continue
            p *= s[j]
        end
        c[i] = p
    end
    return conj(LinearAlgebra.det(U) * LinearAlgebra.det(Vt)) .*
           (U * LinearAlgebra.Diagonal(c) * Vt)
end

function _det_grad_matrix(A::AbstractMatrix, yv)
    if is_gpu_array(A)
        if iszero(yv)
            G_cpu = _det_adjugate_t(Array(A))
            return copyto!(similar(A, eltype(G_cpu), size(G_cpu)), G_cpu)
        end
        return conj(yv) .* adjoint(_gpu_inv(A))
    else
        if iszero(yv)
            return _det_adjugate_t(A)
        end
        F = LinearAlgebra.lu(A isa Matrix ? A : Matrix(A); check = false)
        return LinearAlgebra.issuccess(F) ? (conj(yv) .* adjoint(inv(F))) :
               _det_adjugate_t(A)
    end
end

function prim_det_rev!(dA, A::AbstractMatrix, y, dy)
    (dA === nothing || dy === nothing) && return nothing
    yv = y === nothing ? LinearAlgebra.det(A) : y
    G = _det_grad_matrix(A, yv)
    if dA isa PartialMatrix
        accumulate_natural!(dA, dy .* G)
    else
        dA .+= dy .* G
    end
    return nothing
end

"""
    prim_fill!_rev!(dA, A, saved_A, ::Val{R})

Reverse pass for `fill!(A, val)`: returns sum of `dA`, zeros `dA`, and restores
`A` when `R == true`.
"""
@inline function prim_fill!_rev!(dA, A, saved_A, ::Val{R}) where {R}
    dv = dA === nothing ? nothing : sum(dA)
    if dA !== nothing
        fill!(dA, zero(eltype(dA)))
    end
    if R && saved_A !== nothing
        copyto!(A, saved_A)
    end
    return dv
end
