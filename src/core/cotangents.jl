#=============================================================================
 Zero reverse cotangent (rgrad) & Hybrid Struct (ACT_MIXED) splitting
=============================================================================#

"""
    _union_number(T)

For a `Union` of numbers such as `Union{Int,Float64}` (an accumulator initialized with `0`), the type of their
common cotangent; `nothing` for any other type.
"""
Base.@assume_effects :foldable function _union_number(@nospecialize(T))
    T isa Union || return nothing
    types = filter(U -> !(U.type === Nothing), TypeList((Base.uniontypes(T)...,)))
    all(U -> Base.isconcretetype(U.type) && U.type <: Union{Real,Complex}, types) ||
        return nothing
    types = filter(U -> !_inactive(U.type), types)
    isempty(types) && return nothing
    N = promote_type(_raw_types(types)...)
    return Base.isconcretetype(N) ? N : nothing
end

@inline zero_rgrad(::Type{Nothing}) = nothing
@inline zero_rgrad(::Type{T}) where {T<:Union{Real,Complex}} = _zero_cotangent(
    T, _union_number(T))
@inline _zero_cotangent(::Type{T}, ::Type{N}) where {T,N} = zero(N)
@inline _zero_cotangent(::Type{T}, ::Nothing) where {T} = is_inactive_type(T) ? nothing :
                                                          zero(T)
@inline zero_rgrad(::Type{T}) where {T<:Integer} = nothing
@inline zero_rgrad(::Type{Bool}) = nothing
@inline zero_rgrad(::Type{Symbol}) = nothing
@inline zero_rgrad(::Type{Tuple{}}) = ()
@inline @generated function zero_rgrad(::Type{T}) where {T<:Tuple}
    N = fieldcount(T)
    # Same type as `cotangent_type`
    is_inactive_type(T) && return nothing
    exprs = [:(zero_rgrad($(fieldtype(T, i)))) for i in 1:N]
    return Expr(:tuple, exprs...)
end
@inline @generated function zero_rgrad(::Type{NamedTuple{Names,T}}) where {Names,T}
    N = fieldcount(T)
    # Same type as `cotangent_type`
    is_inactive_type(NamedTuple{Names,T}) && return nothing
    exprs = [:(zero_rgrad($(fieldtype(T, i)))) for i in 1:N]
    return :(NamedTuple{Names}($(Expr(:tuple, exprs...))))
end
@inline @generated function zero_rgrad(::Type{T}) where {T}
    if is_inactive_type(T) || ismutabletype(T) ||
       (T <: AbstractArray && !_is_value_array(T))
        return :(nothing)
    end
    if Base.isconcretetype(T) && isstructtype(T)
        N = fieldcount(T)
        exprs = [:(zero_rgrad($(fieldtype(T, i)))) for i in 1:N]
        return :(_construct_rgrad(T, $(Expr(:tuple, exprs...))))
    end
    return :(nothing)
end

@inline @generated function _construct_rgrad(::Type{T}, vals::Tuple) where {T}
    N = fieldcount(T)
    all_match = all(i -> fieldtype(vals, i) <: fieldtype(T, i), 1:N)
    if all_match
        args = [:(getfield(vals, $i)) for i in 1:N]
        return Expr(:new, T, args...)
    else
        names = fieldnames(T)
        return :(NamedTuple{$names}(vals))
    end
end

@inline extract_fshadow(x::T) where {T} = _extract_fshadow_impl(x)
@inline @generated function _extract_fshadow_impl(x::T) where {T}
    k = classify_type(T)
    if k == ACT_CONST || k == ACT_ACTIVE
        return :(nothing)
    elseif k == ACT_DUPLICATED &&
           (ismutabletype(T) || T <: AbstractArray || T <: Base.RefValue)
        return :(make_shadow(x))
    elseif T <: Tuple
        N = fieldcount(T)
        exprs = [:(extract_fshadow(getfield(x, $i))) for i in 1:N]
        return Expr(:tuple, exprs...)
    elseif T <: NamedTuple
        names = fieldnames(T)
        N = fieldcount(T)
        exprs = [:(extract_fshadow(getfield(x, $i))) for i in 1:N]
        return :(NamedTuple{$names}($(Expr(:tuple, exprs...))))
    elseif isstructtype(T) && !ismutabletype(T)
        names = fieldnames(T)
        N = fieldcount(T)
        exprs = [:(extract_fshadow(getfield(x, $i))) for i in 1:N]
        return :(NamedTuple{$names}($(Expr(:tuple, exprs...))))
    else
        return :(make_shadow(x))
    end
end

"""
    reconstruct_mixed_tangent(fshadow, rgrad, ::Type{T})

Combine mutable field shadows `fshadow` and immutable field gradients `rgrad` into a unified
tangent value for hybrid struct `T`.
"""
@inline @generated function reconstruct_mixed_tangent(
        fshadow::F, rgrad::R, ::Type{T}) where {
        F,R,T}
    N = fieldcount(T)
    names = fieldnames(T)
    exprs = _raws(_absent(N))
    for i in 1:N
        ft = fieldtype(T, i)
        fk = classify_type(ft)
        if fk == ACT_CONST
            exprs[i] = :(nothing)
        elseif fk == ACT_ACTIVE
            exprs[i] = R === Nothing ? :(zero_rgrad($ft)) : :(getfield(rgrad, $i))
        elseif fk == ACT_DUPLICATED
            exprs[i] = F === Nothing ? :(nothing) : :(getfield(fshadow, $i))
        else
            exprs[i] = :(reconstruct_mixed_tangent(
                getfield(fshadow, $i), getfield(rgrad, $i), $ft))
        end
    end
    T <: Tuple && return Expr(:tuple, exprs...)
    return :(NamedTuple{$names}($(Expr(:tuple, exprs...))))
end

#=============================================================================
 Type-stable tangent accumulation (functional & in-place)
=============================================================================#

const _NoDerivative = Union{Nothing,AbstractZero}

@inline accumulate_tangent(a, b) = _accumulate(unthunk(a), unthunk(b))
@inline _accumulate(a, b) = _accumulate_fields(a, b)
@inline _accumulate(a, ::_NoDerivative) = a
@inline _accumulate(::_NoDerivative, b) = b
@inline _accumulate(a::_NoDerivative, ::_NoDerivative) = a
@inline _accumulate(a::Number, b::Number) = a + b
# The shadow of an array of `Union{Missing,Float64}` starts from missing entries
@inline _accumulate(::Missing, b::Number) = b
@inline _accumulate(a, ::Missing) = a
@inline _accumulate(::Missing, ::Missing) = missing
@inline _accumulate(a::_NoDerivative, ::Missing) = a
@inline _accumulate(a::AbstractArray, b::AbstractArray) = a .+ b
@inline _accumulate(a::T, b::T) where {T<:AbstractArray} = _is_value_array(T) ?
                                                           _accumulate_fields(a, b) :
                                                           a .+ b
@inline _accumulate(a::Tuple, b::Tuple) = map(accumulate_tangent, a, b)
@inline _accumulate(a::NamedTuple{N}, b::NamedTuple{N}) where {N} = NamedTuple{N}(map(
    accumulate_tangent, values(a), values(b)))
# The same sum, written in the arrays and the mutable objects that `a` holds
@inline _accumulate_inside(a, b) = accumulate_tangent(a, b)
@inline _accumulate_inside(a::AbstractArray, b::AbstractArray) = _is_value_array(typeof(a)) ?
                                                                 accumulate_tangent(a, b) :
                                                                 accumulate_tangent!(a, b)
@inline _accumulate_inside(a::Tuple, b::Tuple) = map(_accumulate_inside, a, b)
@inline @generated function _accumulate_inside(a::T, b::T) where {T}
    k = classify_type(T)
    k == ACT_DUPLICATED && ismutabletype(T) && return :(accumulate_tangent!(a, b))
    (k == ACT_DUPLICATED || k == ACT_MIXED) && Base.isconcretetype(T) && isstructtype(T) &&
        !(T <: Union{Number,AbstractArray}) || return :(accumulate_tangent(a, b))
    args = [is_inactive_type(fieldtype(T, i)) ? :(getfield(a, $i)) :
            :(_accumulate_inside(getfield(a, $i), getfield(b, $i)))
            for i in 1:fieldcount(T)]
    return T <: Tuple ? Expr(:tuple, args...) : Expr(:new, T, args...)
end
@inline @generated function _accumulate_fields(a::T, b::T) where {T}
    if Base.isconcretetype(T) && isstructtype(T) && !ismutabletype(T) && !(T <: Number)
        N = fieldcount(T)
        args = [is_inactive_type(fieldtype(T, i)) ? :(getfield(a, $i)) :
                :(accumulate_tangent(getfield(a, $i), getfield(b, $i))) for i in 1:N]
        return Expr(:new, T, args...)
    end
    return :(a + b)
end

@inline accumulate_tangent!(dst, ::Nothing) = dst
@inline accumulate_tangent!(::Nothing, src) = nothing
@inline accumulate_tangent!(dst, ::AbstractZero) = dst
@inline accumulate_tangent!(dst, src::InplaceableThunk) = (src.add!(dst); dst)
@inline accumulate_tangent!(dst, src::Thunk) = accumulate_tangent!(dst, unthunk(src))
for T in (Nothing, AbstractZero, Thunk, InplaceableThunk)
    @eval @inline accumulate_tangent!(::Nothing, ::$T) = nothing
end
@inline function accumulate_tangent!(dst::AbstractGPUArray, src::AbstractArray)
    dst .+= src
    return dst
end
@inline function accumulate_tangent!(dst::AbstractGPUArray, src::Number)
    dst .+= src
    return dst
end
@inline function accumulate_tangent!(dst::Array{T}, src::Array{T}) where {T<:Number}
    @inbounds @simd for i in eachindex(dst, src)
        dst[i] += src[i]
    end
    return dst
end
@inline function accumulate_tangent!(dst::AbstractArray{T}, src::AbstractArray) where {T}
    if T <: AbstractArray && !isbitstype(T)
        # The elements belong to other values: they must not be replaced
        for i in eachindex(dst, src)
            accumulate_tangent!(dst[i], src[i])
        end
    elseif T <: Union{Number,AbstractArray}
        dst .+= src
    else
        # Structs, or elements of several types. The arrays that they hold belong to other values too.
        for i in eachindex(dst, src)
            dst[i] = _accumulate_inside(dst[i], src[i])
        end
    end
    return dst
end
@inline function accumulate_tangent!(dst::AbstractArray, src::Number)
    dst .+= src
    return dst
end
# Matrices that store a part of their entries. Their cotangents may be dense: keep what the stored entries receive.
const StructuredMatrix = Union{
    Diagonal,Symmetric,Hermitian,LinearAlgebra.AbstractTriangular}
accumulate_tangent!(dst::StructuredMatrix, src::AbstractMatrix) = _add_stored!(dst, src)
function accumulate_tangent!(dst::Diagonal, src::Diagonal)
    (accumulate_tangent!(dst.diag, src.diag); dst)
end
for T in (:Symmetric, :Hermitian)
    # Two shadows
    @eval accumulate_tangent!(dst::D, src::D) where {D<:$T} = (
    accumulate_tangent!(parent(dst), parent(src)); dst)
end

#=
 The shadow of a matrix that stores a part of its entries is structural: it holds the derivatives with respect to the
 stored entries. The rules work with the natural cotangent `G`, for which `df = sum(G .* dS)` over all the entries. For a
 `Symmetric`, an entry stored once counts twice, so that the two must never be mixed.
=#
const _SymmetricMatrix = Union{Symmetric,Hermitian,SymTridiagonal}
const _UnitTriangular = Union{UnitUpperTriangular,UnitLowerTriangular}
# A write to an entry that a sparse array does not store inserts it: the shadow would not have the form of its array any
# more. This holds through an adjoint and through a view.
const _SparseMatrix = SparseArrays.AbstractSparseMatrixCSC
const _SparseVector = SparseArrays.AbstractCompressedVector
const _SparseWrapper = Union{
    Adjoint{<:Any,<:_SparseMatrix},Transpose{<:Any,<:_SparseMatrix},
    SubArray{<:Any,<:Any,<:_SparseMatrix},SubArray{<:Any,<:Any,<:_SparseVector}}
const _SparseArray = Union{_SparseMatrix,_SparseVector,_SparseWrapper}
const PartialMatrix = Union{
    StructuredMatrix,SymTridiagonal,Tridiagonal,Bidiagonal,_SparseArray}
accumulate_tangent!(dst::_SparseArray, src::AbstractArray) = _add_stored!(dst, src)

"""
    accumulate_natural!(dst, G)

Like `accumulate_tangent!`, for a cotangent `G` given by a rule, where each entry of a matrix counts for itself.
"""
@inline accumulate_natural!(dst, src) = accumulate_tangent!(dst, src)
@inline accumulate_natural!(dst, src::Thunk) = accumulate_natural!(dst, unthunk(src))
@inline accumulate_natural!(::Nothing, ::Thunk) = nothing
@inline accumulate_natural!(dst::PartialMatrix, src::InplaceableThunk) = accumulate_natural!(
    dst, unthunk(src))
@inline accumulate_natural!(dst::PartialMatrix, src::AbstractMatrix) = _add_stored!(
    dst, src)
@inline accumulate_natural!(dst::_SparseArray, src::AbstractVector) = _add_stored!(dst, src)

_reflect(::Union{Symmetric,SymTridiagonal}, A) = transpose(A)
_reflect(::Hermitian, A) = adjoint(A)
_stored_part(S::Union{Symmetric,Hermitian}, A) = S.uplo == 'U' ? triu(A) : tril(A)
function _add_stored!(dst::Union{Symmetric,Hermitian}, src::AbstractMatrix)
    d = diag(src)
    full = src .+ _reflect(dst, src) .- Diagonal(dst isa Hermitian ? real.(d) : d)
    accumulate_tangent!(parent(dst), _stored_part(dst, full))
    return dst
end
for (T, part) in ((:UpperTriangular, :triu), (:LowerTriangular, :tril),
    (:UnitUpperTriangular, :(A -> triu(A, 1))), (:UnitLowerTriangular, :(A -> tril(A, -1))))
    @eval function _add_stored!(dst::$T, src::AbstractMatrix)
        accumulate_tangent!(parent(dst), $part(src))
        return dst
    end
end
_add_stored!(dst::Diagonal, src::AbstractMatrix) = (dst.diag .+= diag(src); dst)
function _add_stored!(dst::SymTridiagonal, src::AbstractMatrix)
    dst.dv .+= diag(src)
    ev = view(dst.ev, 1:(size(dst, 1) - 1))
    ev .+= diag(src, 1) .+ diag(src, -1)
    return dst
end
function _add_stored!(dst::Tridiagonal, src::AbstractMatrix)
    dst.dl .+= diag(src, -1)
    dst.d .+= diag(src)
    dst.du .+= diag(src, 1)
    return dst
end
function _add_stored!(dst::Bidiagonal, src::AbstractMatrix)
    dst.dv .+= diag(src)
    dst.ev .+= diag(src, dst.uplo == 'U' ? 1 : -1)
    return dst
end
# The position of an entry among those that are stored, 0 for another one
function _stored_position(d::_SparseMatrix, i::Int, j::Int)::Int
    range = SparseArrays.nzrange(d, j)
    k = searchsorted(view(SparseArrays.rowvals(d), range), i)
    return isempty(k) ? 0 : range[first(k)]
end
function _stored_position(d::_SparseVector, i::Int)::Int
    k = searchsorted(SparseArrays.nonzeroinds(d), i)
    return isempty(k) ? 0 : first(k)
end
# Adds `entry(i, j)`, or `entry(i)` for a vector, to each stored entry
function _add_to_stored!(entry::F, dst::_SparseMatrix) where {F}
    rows, values = SparseArrays.rowvals(dst), SparseArrays.nonzeros(dst)
    for j in axes(dst, 2), k in SparseArrays.nzrange(dst, j)
        values[k] += entry(rows[k], j)
    end
    return dst
end
function _add_to_stored!(entry::F, dst::_SparseVector) where {F}
    values = SparseArrays.nonzeros(dst)
    for (k, i) in enumerate(SparseArrays.nonzeroinds(dst))
        values[k] += entry(i)
    end
    return dst
end
function _add_to_stored!(entry::F, dst::Adjoint{<:Any,<:_SparseMatrix}) where {F}
    _add_to_stored!((i, j) -> conj(entry(j, i)), parent(dst))
    return dst
end
function _add_to_stored!(entry::F, dst::Transpose{<:Any,<:_SparseMatrix}) where {F}
    _add_to_stored!((i, j) -> entry(j, i), parent(dst))
    return dst
end
function _add_to_stored!(entry::F, dst::SubArray) where {F}
    A = parent(dst)
    for I in CartesianIndices(dst)
        k = _stored_position(A, map(Int, Base.reindex(parentindices(dst), Tuple(I)))...)
        k == 0 || (SparseArrays.nonzeros(A)[k] += entry(Tuple(I)...))
    end
    return dst
end
function _add_stored!(dst::_SparseArray, src::AbstractArray)
    size(dst) == size(src) || throw(DimensionMismatch(
        "cotangent of size $(size(src)) for an array of size $(size(dst))"))
    return _add_to_stored!((I...) -> (@inbounds src[I...]), dst)
end

# The natural cotangent that a structural shadow stands for
@inline _natural(d) = d
function _natural(d::Union{Symmetric,Hermitian})
    A = _stored_part(d, parent(d))
    return typeof(d)((A .+ _reflect(d, A)) ./ 2, d.uplo)
end
_natural(d::SymTridiagonal) = typeof(d)(copy(d.dv), d.ev ./ 2)
_natural(d::UnitUpperTriangular) = UpperTriangular(triu(parent(d), 1))
_natural(d::UnitLowerTriangular) = LowerTriangular(tril(parent(d), -1))
# The other way, for a cotangent given by the user
@inline _structural(d) = d
_structural(d::_SymmetricMatrix) = accumulate_natural!(zero_shadow!(copy(d)), d)

# Adds `dy` to the entry that is stored for `(i, j)`
@inline function _add_entry!(d::Union{Symmetric,Hermitian}, dy, i::Int, j::Int)
    stored = d.uplo == 'U' ? i <= j : i >= j
    c = d isa Symmetric ? dy : (i == j ? real(dy) : (stored ? dy : conj(dy)))
    p, q = stored ? (i, j) : (j, i)
    _add_entry!(parent(d), c, p, q)
    return nothing
end
for (T, cond) in ((:UpperTriangular, :(i <= j)), (:LowerTriangular, :(i >= j)),
    (:UnitUpperTriangular, :(i < j)), (:UnitLowerTriangular, :(i > j)))
    @eval @inline function _add_entry!(d::$T, dy, i::Int, j::Int)
        $cond && _add_entry!(parent(d), dy, i, j)
        return nothing
    end
end
@inline _add_entry!(d::Diagonal, dy, i::Int, j::Int) = (i == j &&
    (@inbounds d.diag[i] += dy);
nothing)
function _add_entry!(d::Union{_SparseMatrix,_SparseVector}, dy, I::Vararg{Int})
    k = _stored_position(d, I...)
    k == 0 || (SparseArrays.nonzeros(d)[k] += dy)
    return nothing
end
function _add_entry!(d::Adjoint{<:Any,<:_SparseMatrix}, dy, i::Int, j::Int)
    _add_entry!(
        parent(d), conj(dy), j, i)
end
function _add_entry!(d::Transpose{<:Any,<:_SparseMatrix}, dy, i::Int, j::Int)
    _add_entry!(
        parent(d), dy, j, i)
end
function _add_entry!(d::SubArray{<:Any,<:Any,<:Union{_SparseMatrix,_SparseVector}}, dy,
        I::Vararg{Int})
    return _add_entry!(parent(d), dy, map(Int, Base.reindex(parentindices(d), I))...)
end
# To the matrix behind a triangular or symmetric one
@inline _add_entry!(d::AbstractMatrix, dy, i::Int, j::Int) = (@inbounds d[i, j] += dy;
nothing)
@inline function _add_entry!(d::SymTridiagonal, dy, i::Int, j::Int)
    i == j ? (@inbounds d.dv[i] += dy) :
    abs(i - j) == 1 && (@inbounds d.ev[min(i, j)] += dy)
    return nothing
end
@inline function _add_entry!(d::Tridiagonal, dy, i::Int, j::Int)
    i == j ? (@inbounds d.d[i] += dy) :
    j == i + 1 ? (@inbounds d.du[i] += dy) :
    i == j + 1 && (@inbounds d.dl[j] += dy)
    return nothing
end
@inline function _add_entry!(d::Bidiagonal, dy, i::Int, j::Int)
    i == j ? (@inbounds d.dv[i] += dy) :
    (d.uplo == 'U' ? j == i + 1 : i == j + 1) && (@inbounds d.ev[min(i, j)] += dy)
    return nothing
end

@inline function accumulate_tangent!(dst::Base.RefValue, src::Base.RefValue)
    dst[] = accumulate_tangent(dst[], src[])
    return dst
end
@inline accumulate_tangent!(dst::Tuple{}, ::Tuple{}) = dst
@inline @generated function accumulate_tangent!(dst::D, src::S) where {D<:Tuple,S<:Tuple}
    N = fieldcount(D)
    exprs = [:(accumulate_tangent!(getfield(dst, $i), getfield(src, $i))) for i in 1:N]
    return Expr(:block, exprs..., :(return dst))
end
@inline @generated function accumulate_tangent!(
        dst::NamedTuple{N,D}, src::NamedTuple{
            N,S}) where {N,D,S}
    M = fieldcount(D)
    exprs = [:(accumulate_tangent!(getfield(dst, $i), getfield(src, $i))) for i in 1:M]
    return Expr(:block, exprs..., :(return dst))
end
# Structs: `src` is another shadow, or a `Tangent` that only holds some of the fields
@inline function _accum_field!(
        dst::T, ::Val{I}, ::Val{F}, cur::C, dv, src) where {T,I,F,C}
    is_inactive_type(C) && return nothing
    if cur isa PartialMatrix && src isa ChainRulesCore.Tangent
        accumulate_natural!(cur, dv)
    elseif ismutabletype(C) || cur isa AbstractArray
        accumulate_tangent!(cur, dv)
    elseif ismutabletype(T)
        setfield!(dst, I, accumulate_tangent(cur, dv))
    elseif classify_type(C) == ACT_DUPLICATED
        accumulate_tangent!(cur, dv)
    else
        # Never lose a derivative silently
        throw(ArgumentError(
            "IRDiff cannot accumulate a derivative in the field `$F` of the immutable `$T`"))
    end
    return nothing
end
@inline function _field_tangent_val(src::S, ::Val{F}) where {S,F}
    return hasfield(S, F) && isdefined(src, F) ? getfield(src, F) : nothing
end
@inline function _field_tangent_val(src::ChainRulesCore.Tangent, ::Val{F}) where {F}
    b = ChainRulesCore.backing(ChainRulesCore.canonicalize(src))
    return _backing_field(b, Val(F))
end
@inline function _backing_field(b::NamedTuple{N}, ::Val{F}) where {N,F}
    return F in N ? getfield(b, F) : nothing
end
@inline _backing_field(b, ::Val{F}) where {F} = get(b, F, nothing)

@generated function accumulate_tangent!(dst::T, src::S) where {T,S}
    (Base.isconcretetype(T) && isstructtype(T)) || return :(dst)
    n = fieldcount(T)
    n == 0 && return :(dst)
    stmts = Expr[:(is_inactive_type(T) && return dst)]
    for i in 1:n
        f = fieldname(T, i)
        push!(stmts,
            quote
                if isdefined(dst, $i)
                    dv = _field_tangent_val(src, Val($(QuoteNode(f))))
                    if !(dv === nothing || dv isa AbstractZero)
                        _accum_field!(
                            dst, Val($i), Val($(QuoteNode(f))), getfield(dst, $i), dv, src)
                    end
                end
            end)
    end
    push!(stmts, :(return dst))
    return Expr(:block, stmts...)
end
