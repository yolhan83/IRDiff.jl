#=============================================================================
 Linear algebra (BLAS-3 batched GEMM + single-pass factorizations + mutating ops)
=============================================================================#

const _BlasMat{T<:LinearAlgebra.BlasFloat} = Union{
    StridedMatrix{T},
    Adjoint{T,<:StridedMatrix{T}},
    Transpose{T,<:StridedMatrix{T}}
}

# Local type aliases (distinct names from `factorization_rules.jl` to avoid redefinition)
const _BatchUnitTri = Union{
    UnitLowerTriangular{<:Number},
    UnitUpperTriangular{<:Number},
    Adjoint{<:Number,<:UnitLowerTriangular{<:Number}},
    Transpose{<:Number,<:UnitLowerTriangular{<:Number}},
    Adjoint{<:Number,<:UnitUpperTriangular{<:Number}},
    Transpose{<:Number,<:UnitUpperTriangular{<:Number}}
}
const _BatchTriMat = Union{
    LinearAlgebra.AbstractTriangular{<:Number},
    Adjoint{<:Number,<:LinearAlgebra.AbstractTriangular{<:Number}},
    Transpose{<:Number,<:LinearAlgebra.AbstractTriangular{<:Number}}
}
const _BatchAdjTransFact = Union{
    LinearAlgebra.AdjointFactorization{<:Number,<:_LU},
    LinearAlgebra.TransposeFactorization{<:Number,<:_LU},
    LinearAlgebra.AdjointFactorization{<:Number,<:_Cholesky},
    LinearAlgebra.TransposeFactorization{<:Number,<:_Cholesky}
}

@inline function _pack_cols(::Type{T}, vecs::NTuple{B,Any}, n::Int) where {T,B}
    M = Matrix{T}(undef, n, B)
    @inbounds for b in 1:B
        copyto!(view(M, :, b), vecs[b])
    end
    return M
end

@inline function forward_rule(
        ::Val{B}, ::typeof(+), xs::Tuple{_Arr,_Arr}, dxs::Tuple) where {B}
    y = xs[1] + xs[2]
    d1, d2 = dxs[1], dxs[2]
    (d1 === nothing && d2 === nothing) && return (y, nothing)
    return (y,
        TangentBatch(ntuple(
            b -> to_tangent(y, _tadd(_lane(d1, b), _lane(d2, b))), Val(B))))
end
@inline function forward_rule(
        ::Val{B}, ::typeof(-), xs::Tuple{_Arr,_Arr}, dxs::Tuple) where {B}
    y = xs[1] - xs[2]
    d1, d2 = dxs[1], dxs[2]
    (d1 === nothing && d2 === nothing) && return (y, nothing)
    return (y,
        TangentBatch(ntuple(
            b -> to_tangent(y, _tadd(_lane(d1, b), _tneg(_lane(d2, b)))), Val(B))))
end

# Matrix-vector `*` with BLAS-3 GEMM batching for `A * [dx_1 ... dx_B]`
@inline function _mul_tangent_batch(
        ::Val{B}, y, A, x, dA, dx) where {B}
    (dA === nothing && dx === nothing) && return nothing
    return TangentBatch(ntuple(
        b -> _mul_tangent(y, A, x, _lane(dA, b), _lane(dx, b)), Val(B)))
end
@inline function _mul_tangent_batch(::Val{B}, y::Vector{T}, A::_BlasMat{T},
        x::AbstractVector{T}, ::Nothing,
        dx::TangentBatch{B,<:AbstractVector{T}}) where {B,T<:LinearAlgebra.BlasFloat}
    n = length(x)
    if B >= 4 && n >= 16 && length(y) >= 8
        dX = _pack_cols(T, dx.vals, n)
        dY = A * dX
        return TangentBatch(ntuple(b -> dY[:, b], Val(B)))
    end
    return TangentBatch(ntuple(b -> to_tangent(y, A * @inbounds(dx.vals[b])), Val(B)))
end
@inline function _mul_tangent_batch(::Val{B}, y::Vector{T}, A::_BlasMat{T},
        x::AbstractVector{T}, dA::TangentBatch{B,<:AbstractMatrix},
        dx::TangentBatch{B,<:AbstractVector{T}}) where {B,T<:LinearAlgebra.BlasFloat}
    n = length(x)
    if B >= 4 && n >= 16 && length(y) >= 8
        dX = _pack_cols(T, dx.vals, n)
        dY = A * dX
        return TangentBatch(ntuple(Val(B)) do b
            yb = dY[:, b]
            mul!(yb, @inbounds(dA.vals[b]), x, true, true)
            yb
        end)
    end
    return TangentBatch(ntuple(
        b -> _mul_tangent(y, A, x, @inbounds(dA.vals[b]), @inbounds(dx.vals[b])), Val(B)))
end

@inline function forward_rule(::Val{B}, ::typeof(*),
        xs::Tuple{Union{_Arr,Number},Union{_Arr,Number}}, dxs::Tuple) where {B}
    A, X = xs
    y = A * X
    return (y, _mul_tangent_batch(Val(B), y, A, X, dxs[1], dxs[2]))
end

@inline function forward_rule(::Val{B}, ::typeof(*),
        xs::Tuple{_BatchUnitTri,Union{_Arr,Number}}, dxs::Tuple) where {B}
    A, X = xs
    y = A * X
    dA, dX = dxs
    (dA === nothing && dX === nothing) && return (y, nothing)
    return (y,
        TangentBatch(ntuple(Val(B)) do b
            dAb = dA === nothing ? nothing : _tri_tangent_mat(A, @inbounds(dA.vals[b]))
            _tri_wrap_tangent(y, _tadd(_linop(*, dAb, X), _linop(*, A, _lane(dX, b))))
        end))
end
@inline function forward_rule(::Val{B}, ::typeof(*),
        xs::Tuple{Union{_Arr,Number},_BatchUnitTri}, dxs::Tuple) where {B}
    A, X = xs
    y = A * X
    dA, dX = dxs
    (dA === nothing && dX === nothing) && return (y, nothing)
    return (y,
        TangentBatch(ntuple(Val(B)) do b
            dXb = dX === nothing ? nothing : _tri_tangent_mat(X, @inbounds(dX.vals[b]))
            _tri_wrap_tangent(y, _tadd(_linop(*, _lane(dA, b), X), _linop(*, A, dXb)))
        end))
end
@inline function forward_rule(::Val{B}, ::typeof(*),
        xs::Tuple{_BatchUnitTri,_BatchUnitTri}, dxs::Tuple) where {B}
    A, X = xs
    y = A * X
    dA, dX = dxs
    (dA === nothing && dX === nothing) && return (y, nothing)
    return (y,
        TangentBatch(ntuple(Val(B)) do b
            dAb = dA === nothing ? nothing : _tri_tangent_mat(A, @inbounds(dA.vals[b]))
            dXb = dX === nothing ? nothing : _tri_tangent_mat(X, @inbounds(dX.vals[b]))
            _tri_wrap_tangent(y, _tadd(_linop(*, dAb, X), _linop(*, A, dXb)))
        end))
end

@inline function forward_rule(
        ::Val{B}, ::typeof(/), xs::Tuple{_Arr,Number}, dxs::Tuple) where {B}
    y = xs[1] / xs[2]
    dA, ds = dxs
    (dA === nothing && ds === nothing) && return (y, nothing)
    return (y,
        TangentBatch(ntuple(
            b -> to_tangent(
                y, _tdiv(_tadd(_lane(dA, b), _tneg(_tscale(y, _lane(ds, b)))), xs[2])),
            Val(B))))
end
@inline function forward_rule(::Val{B}, ::typeof(/),
        xs::Tuple{AbstractMatrix{<:Number},_BatchTriMat}, dxs::Tuple) where {B}
    X, U = xs
    Y = X / U
    dX, dU = dxs
    (dX === nothing && dU === nothing) && return (Y, nothing)
    return (Y,
        TangentBatch(ntuple(Val(B)) do b
            dUb = dU === nothing ? nothing : _tri_tangent_mat(U, @inbounds(dU.vals[b]))
            rhs = _tadd(_lane(dX, b), _tneg(_linop(*, Y, dUb)))
            _tri_wrap_tangent(Y, rhs / U)
        end))
end

# Mutating `mul!` (3-arg and 5-arg): primal runs ONCE!
@inline function forward_rule(::Val{B}, ::typeof(LinearAlgebra.mul!),
        xs::Tuple{_Arr,Any,Any}, dxs::Tuple) where {B}
    C, A, X = xs
    dC, dA, dX = dxs
    if dC === nothing
        _check_const_write(dA, dX)
    elseif dA === nothing && dX === nothing
        ntuple(b -> fill!(@inbounds(dC.vals[b]), zero(eltype(@inbounds(dC.vals[b])))),
            Val(B))
    elseif dA === nothing
        if B >= 4 && dX isa TangentBatch{B,<:AbstractVector} && A isa _BlasMat &&
           X isa AbstractVector && C isa StridedVector &&
           eltype(A) === eltype(X) === eltype(C) && eltype(C) <: LinearAlgebra.BlasFloat &&
           length(X) >= 16 && length(C) >= 8
            T = eltype(C)
            dXm = _pack_cols(T, dX.vals, length(X))
            dY = A * dXm
            ntuple(b -> copyto!(@inbounds(dC.vals[b]), view(dY, :, b)), Val(B))
        else
            ntuple(b -> mul!(@inbounds(dC.vals[b]), A, _lane(dX, b)), Val(B))
        end
    else
        ntuple(Val(B)) do b
            dCb = @inbounds dC.vals[b]
            mul!(dCb, _lane(dA, b), X)
            dX === nothing || mul!(dCb, A, _lane(dX, b), true, true)
        end
    end
    mul!(C, A, X)
    return (C, dC)
end

@inline function forward_rule(::Val{B}, ::typeof(LinearAlgebra.mul!),
        xs::Tuple{_Arr,Any,Any,Number,Number}, dxs::Tuple) where {B}
    C, A, X, α, β = xs
    dC, dA, dX, dα, dβ = dxs
    if dC === nothing
        _check_const_write(dxs...)
    else
        use_gemm = B >= 4 && dA === nothing && dX isa TangentBatch{B,<:AbstractVector} &&
                   dα === nothing && A isa _BlasMat && X isa AbstractVector &&
                   C isa StridedVector && eltype(A) === eltype(X) === eltype(C) &&
                   eltype(C) <: LinearAlgebra.BlasFloat &&
                   length(X) >= 16 && length(C) >= 8
        if use_gemm
            T = eltype(C)
            αT = convert(T, α)
            dXm = _pack_cols(T, dX.vals, length(X))
            dY = A * dXm
            ntuple(Val(B)) do b
                dCb = @inbounds dC.vals[b]
                iszero(β) ? fill!(dCb, zero(eltype(dCb))) : rmul!(dCb, β)
                dβ === nothing || (dCb .+= _lane(dβ, b) .* C)
                LinearAlgebra.axpy!(αT, view(dY, :, b), dCb)
            end
        else
            ntuple(Val(B)) do b
                dCb = @inbounds dC.vals[b]
                iszero(β) ? fill!(dCb, zero(eltype(dCb))) : rmul!(dCb, β)
                dβ === nothing || (dCb .+= _lane(dβ, b) .* C)
                dA === nothing || mul!(dCb, _lane(dA, b), X, α, true)
                dX === nothing || mul!(dCb, A, _lane(dX, b), α, true)
                dα === nothing || mul!(dCb, A, X, _lane(dα, b), true)
            end
        end
    end
    mul!(C, A, X, α, β)
    return (C, dC)
end

# Mutating `axpy!` and `axpby!`: primal runs ONCE!
@inline function forward_rule(::Val{B}, ::typeof(LinearAlgebra.axpy!),
        xs::Tuple{Number,AbstractArray,AbstractArray}, dxs::Tuple) where {B}
    α, X, Y = xs
    dα, dX, dY = dxs
    if dY === nothing
        (dα === nothing && dX === nothing) || _throw_const_write()
        LinearAlgebra.axpy!(α, X, Y)
        return (Y, nothing)
    end
    if dα !== nothing && Base.mightalias(X, Y)
        if Y isa AbstractGPUArray
            X0 = copy(X)
            ntuple(Val(B)) do b
                dYb = @inbounds dY.vals[b]
                if dX !== nothing
                    dXb = @inbounds dX.vals[b]
                    LinearAlgebra.axpy!(α, Base.mightalias(dXb, dYb) ? copy(dXb) : dXb, dYb)
                end
                LinearAlgebra.axpy!(@inbounds(dα.vals[b]), X0, dYb)
            end
            LinearAlgebra.axpy!(α, X, Y)
        else
            _axpy_aliased_batch!(Val(B), α, dα, X, dX, Y, dY)
        end
    else
        ntuple(Val(B)) do b
            dYb = @inbounds dY.vals[b]
            dX === nothing || LinearAlgebra.axpy!(α, @inbounds(dX.vals[b]), dYb)
            dα === nothing || LinearAlgebra.axpy!(@inbounds(dα.vals[b]), X, dYb)
        end
        LinearAlgebra.axpy!(α, X, Y)
    end
    return (Y, dY)
end
@inline function forward_rule(::Val{B}, ::typeof(LinearAlgebra.axpy!),
        xs::Tuple{Number,AbstractArray,AbstractArray{<:Integer},AbstractArray,
            AbstractArray{<:Integer}}, dxs::Tuple) where {B}
    α, X, rx, Y, ry = xs
    dα, dX, _, dY, _ = dxs
    forward_rule(Val(B), LinearAlgebra.axpy!, (α, view(X, rx), view(Y, ry)),
        (dα,
            dX === nothing ? nothing :
            TangentBatch(ntuple(b -> view(@inbounds(dX.vals[b]), rx), Val(B))),
            dY === nothing ? nothing :
            TangentBatch(ntuple(b -> view(@inbounds(dY.vals[b]), ry), Val(B)))))
    return (Y, dY)
end
function _axpy_aliased_batch!(::Val{B}, α, dα, X, dX, Y, dY::TangentBatch{B}) where {B}
    length(X) == length(Y) ||
        throw(DimensionMismatch("X has length $(length(X)), Y has length $(length(Y))"))
    @inbounds for (ix, iy) in zip(eachindex(X), eachindex(Y))
        xi = X[ix]
        ntuple(Val(B)) do b
            dYb = @inbounds dY.vals[b]
            dxi = dX === nothing ? nothing : @inbounds(dX.vals[b][ix])
            dYb[iy] = _tadd(dYb[iy], _tadd(_tscale(α, dxi), @inbounds(dα.vals[b]) * xi))
        end
        Y[iy] = muladd(α, xi, Y[iy])
    end
    return nothing
end

@inline function forward_rule(::Val{B}, ::typeof(LinearAlgebra.axpby!),
        xs::Tuple{Number,AbstractArray,Number,AbstractArray}, dxs::Tuple) where {B}
    α, X, β, Y = xs
    dα, dX, dβ, dY = dxs
    if dY === nothing
        (dα === nothing && dX === nothing && dβ === nothing) || _throw_const_write()
        LinearAlgebra.axpby!(α, X, β, Y)
        return (Y, nothing)
    end
    if Base.mightalias(X, Y)
        if Y isa AbstractGPUArray
            X0 = dα === nothing ? nothing : copy(X)
            Y0 = dβ === nothing ? nothing : copy(Y)
            ntuple(Val(B)) do b
                dYb = @inbounds dY.vals[b]
                if dX !== nothing
                    dX0 = copy(@inbounds dX.vals[b])
                    LinearAlgebra.axpby!(α, dX0, β, dYb)
                else
                    iszero(β) ? fill!(dYb, zero(eltype(dYb))) : rmul!(dYb, β)
                end
                dα === nothing || LinearAlgebra.axpy!(@inbounds(dα.vals[b]), X0, dYb)
                dβ === nothing || LinearAlgebra.axpy!(@inbounds(dβ.vals[b]), Y0, dYb)
            end
            LinearAlgebra.axpby!(α, X, β, Y)
        else
            _axpby_aliased_batch!(Val(B), α, dα, X, dX, β, dβ, Y, dY)
        end
    else
        ntuple(Val(B)) do b
            dYb = @inbounds dY.vals[b]
            if dX !== nothing
                LinearAlgebra.axpby!(α, @inbounds(dX.vals[b]), β, dYb)
            else
                iszero(β) ? fill!(dYb, zero(eltype(dYb))) : rmul!(dYb, β)
            end
            dα === nothing || LinearAlgebra.axpy!(@inbounds(dα.vals[b]), X, dYb)
            dβ === nothing || LinearAlgebra.axpy!(@inbounds(dβ.vals[b]), Y, dYb)
        end
        LinearAlgebra.axpby!(α, X, β, Y)
    end
    return (Y, dY)
end
function _axpby_aliased_batch!(
        ::Val{B}, α, dα, X, dX, β, dβ, Y, dY::TangentBatch{B}) where {B}
    length(X) == length(Y) ||
        throw(DimensionMismatch("X has length $(length(X)), Y has length $(length(Y))"))
    @inbounds for (ix, iy) in zip(eachindex(X), eachindex(Y))
        xi = X[ix]
        yi = Y[iy]
        ntuple(Val(B)) do b
            dYb = @inbounds dY.vals[b]
            dyi = dYb[iy]
            dxi = dX === nothing ? nothing : @inbounds(dX.vals[b][ix])
            d = iszero(β) ? zero(dyi) : β * dyi
            dβ === nothing || (d += @inbounds(dβ.vals[b]) * yi)
            dxi === nothing || (d += α * dxi)
            dα === nothing || (d += @inbounds(dα.vals[b]) * xi)
            dYb[iy] = d
        end
        Y[iy] = iszero(β) ? α * xi : muladd(α, xi, β * yi)
    end
    return nothing
end

# Dot, trace, norm
@inline function forward_rule(::Val{B}, ::typeof(LinearAlgebra.dot),
        xs::Tuple{Union{_Arr,Number},Union{_Arr,Number}}, dxs::Tuple) where {B}
    y = dot(xs[1], xs[2])
    d1, d2 = dxs
    (d1 === nothing && d2 === nothing) && return (y, nothing)
    return (y,
        TangentBatch(ntuple(
            b -> _tadd(_linop(dot, _lane(d1, b), xs[2]), _linop(dot, xs[1], _lane(d2, b))),
            Val(B))))
end
@inline function forward_rule(
        ::Val{B}, ::typeof(LinearAlgebra.tr), xs::Tuple{AbstractMatrix}, dxs::Tuple) where {B}
    y = tr(xs[1])
    dA = dxs[1]
    dA === nothing && return (y, nothing)
    return (y, TangentBatch(ntuple(b -> tr(@inbounds(dA.vals[b])), Val(B))))
end
@inline function forward_rule(
        ::Val{B}, ::typeof(LinearAlgebra.norm), xs::Tuple{_NumArray}, dxs::Tuple) where {B}
    y = norm(xs[1])
    dx = dxs[1]
    dx === nothing && return (y, nothing)
    z = iszero(y)
    sy = ifelse(z, one(y), y)
    return (y,
        TangentBatch(ntuple(
            b -> ifelse(z, zero(y), real(dot(xs[1], @inbounds(dx.vals[b]))) / sy), Val(B))))
end
@inline function forward_rule(::Val{B}, ::typeof(LinearAlgebra.norm),
        xs::Tuple{_NumArray,Real}, dxs::Tuple) where {B}
    x, p = xs
    dxs[2] === nothing || _throw_unsupported_forward("`norm(x, p)` with respect to `p`")
    dx = dxs[1]
    p == 2 && return forward_rule(Val(B), norm, (x,), (dx,))
    y = norm(x, p)
    dx === nothing && return (y, nothing)
    if isinf(p)
        a = abs.(x)
        return (y,
            TangentBatch(ntuple(
                b -> _reduced_tangent(
                    p > 0 ? max : min, a, _abs_tangent(x, _lane(dx, b)), y, (;), nothing),
                Val(B))))
    end
    z = iszero(y)
    scale = z ? zero(y) : y^(1 - p)
    nt = _NormTerm(p)
    dy = TangentBatch(ntuple(Val(B)) do b
        s = sum(Base.Broadcast.instantiate(
            Base.Broadcast.broadcasted(nt, x, @inbounds(dx.vals[b]))))
        z ? zero(y) : convert(typeof(y), scale * s)
    end)
    return (y, dy)
end

# Solves, inverses, det, logdet (factorize ONCE for dense CPU BlasFloat matrices!)
@inline forward_rule(::Val{B}, ::typeof(\),
xs::Tuple{AbstractMatrix,AbstractVecOrMat}, dxs::Tuple) where {B} = _solve_jvp_batch(
    Val(B), xs..., dxs...)
# For the matrices that have no rule in `solve_rules.jl`
@inline function _solve_jvp_batch(::Val{B}, A, X_rhs, dA, dX) where {B}
    size(A, 1) == size(A, 2) ||
        _throw_unsupported_forward("a least-squares solve `A \\ b`")
    X = A \ X_rhs
    (dA === nothing && dX === nothing) && return (X, nothing)
    return (
        X, TangentBatch(ntuple(Val(B)) do b
            rhs = _tadd(_lane(dX, b), _tneg(_linop(*, _lane(dA, b), X)))
            to_tangent(X, A \ rhs)
        end))
end

@inline function forward_rule(
        ::Val{B}, ::typeof(inv), xs::Tuple{AbstractMatrix}, dxs::Tuple) where {B}
    Y = inv(xs[1])
    dA = dxs[1]
    dA === nothing && return (Y, nothing)
    return (Y,
        TangentBatch(ntuple(
            b -> to_tangent(Y, -(Y * @inbounds(dA.vals[b]) * Y)), Val(B))))
end

function _det_singular_jvp_batch(
        ::Val{B}, A::AbstractMatrix, dA::TangentBatch{B}) where {B}
    n = size(A, 1)
    T = promote_type(float(eltype(A)), float(eltype(@inbounds dA.vals[1])))
    if n == 0
        z = zero(T)
        return TangentBatch(ntuple(_ -> z, Val(B)))
    end
    if n == 1
        return TangentBatch(ntuple(b -> convert(T, sum(@inbounds(dA.vals[b]))), Val(B)))
    end
    if T <: LinearAlgebra.BlasFloat
        Am = A isa Matrix{T} ? A : Matrix{T}(A)
        F = svd(Am)
        U, S, V = F.U, F.S, F.V
        p = similar(S)
        acc = one(eltype(S))
        @inbounds for k in 1:n
            p[k] = acc
            acc *= S[k]
        end
        acc = one(eltype(S))
        @inbounds for k in n:-1:1
            p[k] *= acc
            acc *= S[k]
        end
        s_det = det(U * F.Vt)
        VP = V * Diagonal(p)
        return TangentBatch(ntuple(Val(B)) do b
            dAb = @inbounds dA.vals[b]
            dAm = dAb isa Matrix{T} ? dAb : Matrix{T}(dAb)
            s_det * dot(U, dAm * VP)
        end)
    end
    return TangentBatch(ntuple(b -> _det_singular_jvp(A, @inbounds(dA.vals[b])), Val(B)))
end

@inline function forward_rule(
        ::Val{B}, ::typeof(LinearAlgebra.det), xs::Tuple{AbstractMatrix}, dxs::Tuple) where {B}
    A = xs[1]
    dA = dxs[1]
    if A isa Matrix{<:LinearAlgebra.BlasFloat} && size(A, 1) >= 4
        F = lu(A; check = false)
        y0 = det(F)
        dA === nothing && return (y0, nothing)
        if iszero(y0)
            return (y0, _btas_type(y0, _det_singular_jvp_batch(Val(B), A, dA)))
        end
        return (y0,
            TangentBatch(ntuple(
                b -> convert(typeof(y0), y0 * tr(F \ @inbounds(dA.vals[b]))), Val(B))))
    end
    y = det(A)
    dA === nothing && return (y, nothing)
    if iszero(y)
        return (y, _btas_type(y, _det_singular_jvp_batch(Val(B), A, dA)))
    end
    return (y,
        TangentBatch(ntuple(
            b -> convert(typeof(y), y * tr(A \ @inbounds(dA.vals[b]))), Val(B))))
end

@inline function forward_rule(::Val{B}, ::typeof(LinearAlgebra.logdet),
        xs::Tuple{AbstractMatrix}, dxs::Tuple) where {B}
    A = xs[1]
    dA = dxs[1]
    if A isa Matrix{<:LinearAlgebra.BlasFloat} && size(A, 1) >= 4
        F = lu(A; check = false)
        y0 = logdet(F)
        dA === nothing && return (y0, nothing)
        return (y0,
            TangentBatch(ntuple(
                b -> convert(typeof(y0), tr(F \ @inbounds(dA.vals[b]))), Val(B))))
    end
    y = logdet(A)
    dA === nothing && return (y, nothing)
    return (y,
        TangentBatch(ntuple(
            b -> convert(typeof(y), tr(A \ @inbounds(dA.vals[b]))), Val(B))))
end
function forward_rule(::Val{B}, ::typeof(_det_grad_matrix),
        xs::Tuple{AbstractMatrix,Number}, dxs::Tuple) where {B}
    A, yv = xs
    dA, dyv = dxs
    if is_gpu_array(A) || iszero(yv)
        _throw_unsupported_forward("second derivative of `det` on GPU or at a singular matrix")
    end
    F = LinearAlgebra.lu(A isa Matrix ? A : Matrix(A); check = false)
    LinearAlgebra.issuccess(F) ||
        _throw_unsupported_forward("second derivative of `det` at a singular matrix")
    invA_adj = adjoint(inv(F))
    G = conj(yv) .* invA_adj
    dG = TangentBatch(ntuple(Val(B)) do b
        dg = _det_grad_tangent(invA_adj, G, _lane(dA, b), _lane(dyv, b))
        dg === nothing ? zero_tangent(G) : to_tangent(G, dg)
    end)
    return (G, dG)
end

# Factorizations: compute factorization ONCE, pushforward all `B` lanes!
@inline function forward_rule(::Val{B}, ::typeof(LinearAlgebra.lu),
        xs::Tuple{StridedMatrix,Vararg}, dxs::Tuple) where {B}
    F = lu(xs...)
    dA = dxs[1]
    return (F, TangentBatch(ntuple(b -> _lu_tangent(F, _lane(dA, b)), Val(B))))
end
@inline function forward_rule(::Val{B}, ::typeof(Core.kwcall),
        xs::Tuple{NamedTuple,typeof(LinearAlgebra.lu),StridedMatrix,Vararg},
        dxs::Tuple) where {B}
    F = Core.kwcall(xs...)
    dA = dxs[3]
    return (F, TangentBatch(ntuple(b -> _lu_tangent(F, _lane(dA, b)), Val(B))))
end

@inline function forward_rule(::Val{B}, ::typeof(LinearAlgebra.lu!),
        xs::Tuple{StridedMatrix,Vararg}, dxs::Tuple) where {B}
    F = lu!(xs...)
    dA = dxs[1]
    return (F, TangentBatch(ntuple(b -> _lu_overwritten!(F, _lane(dA, b)), Val(B))))
end
@inline function forward_rule(::Val{B}, ::typeof(Core.kwcall),
        xs::Tuple{NamedTuple,typeof(LinearAlgebra.lu!),StridedMatrix,Vararg},
        dxs::Tuple) where {B}
    F = Core.kwcall(xs...)
    dA = dxs[3]
    return (F, TangentBatch(ntuple(b -> _lu_overwritten!(F, _lane(dA, b)), Val(B))))
end
@inline function forward_rule(
        ::Val{B}, ::typeof(LinearAlgebra.inv!), xs::Tuple{_LU}, dxs::Tuple) where {B}
    F, dF = xs[1], dxs[1]
    products = ntuple(b -> _lu_product_tangent(F, _lane(dF, b)), Val(B))
    p = F.p
    Y = LinearAlgebra.inv!(F)
    return (Y,
        TangentBatch(ntuple(
            b -> _inv_overwritten!(Y, p, products[b], _lane(dF, b)), Val(B))))
end

@inline function forward_rule(::Val{B}, ::typeof(LinearAlgebra.cholesky),
        xs::Tuple{_CholeskyArg,Vararg}, dxs::Tuple) where {B}
    F = cholesky(xs...)
    dA = dxs[1]
    return (F, TangentBatch(ntuple(b -> _cholesky_tangent(F, _lane(dA, b)), Val(B))))
end
@inline function forward_rule(::Val{B}, ::typeof(Core.kwcall),
        xs::Tuple{NamedTuple,typeof(LinearAlgebra.cholesky),_CholeskyArg,Vararg},
        dxs::Tuple) where {B}
    F = Core.kwcall(xs...)
    dA = dxs[3]
    return (F, TangentBatch(ntuple(b -> _cholesky_tangent(F, _lane(dA, b)), Val(B))))
end

@inline function forward_rule(::Val{B}, ::typeof(LinearAlgebra.eigvals),
        xs::Tuple{_RealSymmetric}, dxs::Tuple) where {B}
    F = eigen(xs[1])
    dA = dxs[1]
    dA === nothing && return (F.values, nothing)
    V = F.vectors
    return (
        F.values, TangentBatch(ntuple(b -> diag(V' * @inbounds(dA.vals[b]) * V), Val(B))))
end
@inline function forward_rule(::Val{B}, ::typeof(LinearAlgebra.eigen),
        xs::Tuple{_RealSymmetric}, dxs::Tuple) where {B}
    F = eigen(xs[1])
    dA = dxs[1]
    dA === nothing && return (F, nothing)
    λ, V = F.values, F.vectors
    return (F,
        TangentBatch(ntuple(Val(B)) do b
            W = V' * @inbounds(dA.vals[b]) * V
            dλ = diag(W)
            for j in axes(W, 2), i in axes(W, 1)
                W[i, j] = i == j ? zero(eltype(W)) : W[i, j] / (λ[j] - λ[i])
            end
            typeof(F)(dλ, V * W)
        end))
end
@inline function forward_rule(::Val{B}, ::typeof(LinearAlgebra.svdvals),
        xs::Tuple{StridedMatrix{<:LinearAlgebra.BlasReal}}, dxs::Tuple) where {B}
    F = svd(xs[1])
    dA = dxs[1]
    dA === nothing && return (F.S, nothing)
    U, V = F.U, F.V
    return (F.S, TangentBatch(ntuple(b -> diag(U' * @inbounds(dA.vals[b]) * V), Val(B))))
end

# Triangular & factorization solves and in-place `ldiv!`/`rdiv!`/`lmul!`/`rmul!`
@inline function forward_rule(::Val{B}, ::typeof(\),
        xs::Tuple{Union{_LU,_Cholesky},AbstractVecOrMat}, dxs::Tuple) where {B}
    F, X_rhs = xs
    X = F \ X_rhs
    dF, dX = dxs
    (dF === nothing && dX === nothing) && return (X, nothing)
    return (X,
        TangentBatch(ntuple(
            b -> to_tangent(X, F \ _factor_rhs_tangent(F, _lane(dF, b), _lane(dX, b), X)),
            Val(B))))
end
@inline function forward_rule(::Val{B}, ::typeof(\),
        xs::Tuple{_BatchAdjTransFact,AbstractVecOrMat}, dxs::Tuple) where {B}
    F, X_rhs = xs
    X = F \ X_rhs
    dF, dX = dxs
    (dF === nothing && dX === nothing) && return (X, nothing)
    return (X,
        TangentBatch(ntuple(
            b -> to_tangent(X, F \ _factor_rhs_tangent(F, _lane(dF, b), _lane(dX, b), X)),
            Val(B))))
end
@inline function forward_rule(::Val{B}, ::typeof(\),
        xs::Tuple{_BatchUnitTri,AbstractVecOrMat}, dxs::Tuple) where {B}
    L, X_rhs = xs
    X = L \ X_rhs
    dL, dX = dxs
    (dL === nothing && dX === nothing) && return (X, nothing)
    return (X,
        TangentBatch(ntuple(Val(B)) do b
            dLb = dL === nothing ? nothing : _tri_tangent_mat(L, @inbounds(dL.vals[b]))
            rhs = _tadd(_lane(dX, b), _tneg(_linop(*, dLb, X)))
            _tri_wrap_tangent(X, L \ rhs)
        end))
end

@inline function forward_rule(::Val{B}, ::typeof(LinearAlgebra.ldiv!),
        xs::Tuple{Union{_LU,_Cholesky},AbstractVecOrMat}, dxs::Tuple) where {B}
    F, X = xs
    dF, dX = dxs
    if dX === nothing
        dF === nothing || _throw_const_write()
        ldiv!(F, X)
        return (X, nothing)
    end
    ldiv!(F, X)
    ntuple(Val(B)) do b
        dXb = @inbounds dX.vals[b]
        dF === nothing || (dXb .-= _factor_tangent_mul(F, @inbounds(dF.vals[b]), X))
        ldiv!(F, dXb)
    end
    return (X, dX)
end
@inline function forward_rule(::Val{B}, ::typeof(LinearAlgebra.ldiv!),
        xs::Tuple{_BatchAdjTransFact,AbstractVecOrMat}, dxs::Tuple) where {B}
    F, X = xs
    dF, dX = dxs
    if dX === nothing
        dF === nothing || _throw_const_write()
        ldiv!(F, X)
        return (X, nothing)
    end
    ldiv!(F, X)
    ntuple(Val(B)) do b
        dXb = @inbounds dX.vals[b]
        dF === nothing || (dXb .-= _factor_tangent_mul(F, @inbounds(dF.vals[b]), X))
        ldiv!(F, dXb)
    end
    return (X, dX)
end
@inline function forward_rule(::Val{B}, ::typeof(LinearAlgebra.ldiv!),
        xs::Tuple{_BatchTriMat,AbstractVecOrMat}, dxs::Tuple) where {B}
    L, X = xs
    dL, dX = dxs
    if dX === nothing
        dL === nothing || _throw_const_write()
        ldiv!(L, X)
        return (X, nothing)
    end
    ldiv!(L, X)
    ntuple(Val(B)) do b
        dXb = @inbounds dX.vals[b]
        dL === nothing || (dXb .-= _tri_tangent_mat(L, @inbounds(dL.vals[b])) * X)
        ldiv!(L, dXb)
    end
    return (X, dX)
end
@inline function forward_rule(::Val{B}, ::typeof(LinearAlgebra.rdiv!),
        xs::Tuple{AbstractMatrix,_BatchTriMat}, dxs::Tuple) where {B}
    X, U = xs
    dX, dU = dxs
    if dX === nothing
        dU === nothing || _throw_const_write()
        rdiv!(X, U)
        return (X, nothing)
    end
    rdiv!(X, U)
    ntuple(Val(B)) do b
        dXb = @inbounds dX.vals[b]
        dU === nothing || (dXb .-= X * _tri_tangent_mat(U, @inbounds(dU.vals[b])))
        rdiv!(dXb, U)
    end
    return (X, dX)
end
@inline function forward_rule(::Val{B}, ::typeof(LinearAlgebra.lmul!),
        xs::Tuple{_BatchTriMat,AbstractVecOrMat}, dxs::Tuple) where {B}
    L, X = xs
    dL, dX = dxs
    if dX === nothing
        dL === nothing || _throw_const_write()
        lmul!(L, X)
        return (X, nothing)
    end
    dL_terms = dL === nothing ? nothing :
               ntuple(b -> _tri_tangent_mat(L, @inbounds(dL.vals[b])) * X, Val(B))
    lmul!(L, X)
    ntuple(Val(B)) do b
        dXb = @inbounds dX.vals[b]
        lmul!(L, dXb)
        dL_terms === nothing || (dXb .+= @inbounds(dL_terms[b]))
    end
    return (X, dX)
end
@inline function forward_rule(::Val{B}, ::typeof(LinearAlgebra.rmul!),
        xs::Tuple{AbstractMatrix,_BatchTriMat}, dxs::Tuple) where {B}
    X, U = xs
    dX, dU = dxs
    if dX === nothing
        dU === nothing || _throw_const_write()
        rmul!(X, U)
        return (X, nothing)
    end
    dU_terms = dU === nothing ? nothing :
               ntuple(b -> X * _tri_tangent_mat(U, @inbounds(dU.vals[b])), Val(B))
    rmul!(X, U)
    ntuple(Val(B)) do b
        dXb = @inbounds dX.vals[b]
        rmul!(dXb, U)
        dU_terms === nothing || (dXb .+= @inbounds(dU_terms[b]))
    end
    return (X, dX)
end

# Floating-point ranges
@inline function forward_rule(::Val{B}, ::typeof(Base.range_start_stop_length),
        xs::Tuple{T,T,Integer}, dxs::Tuple) where {B,T<:Base.IEEEFloat}
    r = Base.range_start_stop_length(xs...)
    denom = max(xs[3] - 1, 1)
    return (r, TangentBatch(ntuple(Val(B)) do b
        da = _tangent_or_zero(xs[1], _lane(dxs[1], b))
        db = _tangent_or_zero(xs[2], _lane(dxs[2], b))
        _range_tangent(r, da, (db - da) / denom)
    end))
end
@inline function forward_rule(::Val{B}, ::typeof(Base.range_start_step_length),
        xs::Tuple{T,T,Integer}, dxs::Tuple) where {B,T<:Base.IEEEFloat}
    r = Base.range_start_step_length(xs...)
    return (r,
        TangentBatch(ntuple(
            b -> _range_tangent(r, _lane(dxs[1], b), _lane(dxs[2], b)), Val(B))))
end
@inline function forward_rule(::Val{B}, ::Colon,
        xs::Tuple{T,T,T}, dxs::Tuple) where {B,T<:Base.IEEEFloat}
    r = (:)(xs...)
    return (r,
        TangentBatch(ntuple(
            b -> _range_tangent(r, _lane(dxs[1], b), _lane(dxs[2], b)), Val(B))))
end
