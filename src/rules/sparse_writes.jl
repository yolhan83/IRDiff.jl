#=============================================================================
 Writes in sparse arrays

 `A[i, j] = v`, `A[:, 1] = v`, `A .= B`... may add entries to a sparse array, or remove some: the arrays that hold its
 entries change, and those of the shadow or of the tangent must change with them. These two functions run the write of
 SparseArrays itself on the array, and have rules for both modes. A shadow may share the positions of its entries with
 its array (`make_shadow`), or have its own.
=============================================================================#

const _SparseStore = Union{SparseArrays.SparseMatrixCSC,SparseArrays.SparseVector}

function _positions(A::SparseArrays.SparseMatrixCSC)
    (SparseArrays.getcolptr(A), SparseArrays.rowvals(A))
end
_positions(A::SparseArrays.SparseVector) = (SparseArrays.nonzeroinds(A),)

# `d` receives the positions of `A`, unless it has the same arrays
function _share_positions!(d::_SparseStore, A::_SparseStore)
    for (own, new) in zip(_positions(d), _positions(A))
        own === new || copyto!(resize!(own, length(new)), new)
    end
    return nothing
end

"""
    _set_entry!(A, v, i, j)

`A[i, j] = v` for a sparse matrix, `A[i] = v` for a sparse vector. Returns nothing.
"""
@noinline _set_entry!(A::_SparseStore, v::Number, I::Vararg{Integer}) = (A[I...] = v; nothing)

# Where the entry is, 0 if it is not stored, and whether the write has added it
function _run_set_entry!(A::_SparseStore, v, I::Vararg{Integer})
    before = _stored_position(A, map(Int, I)...)
    n = length(SparseArrays.nonzeros(A))
    old = before == 0 ? zero(eltype(A)) : SparseArrays.nonzeros(A)[before]
    _set_entry!(A, v, I...)
    after = _stored_position(A, map(Int, I)...)
    return (after, before == 0 && after != 0, n, old)
end
# SparseArrays only makes the array of the values longer when it is full
function _insert_value!(values::Vector, n_values::Int, n_entries::Int, k::Int, x)
    if length(values) < n_values
        insert!(values, k, x)
    else
        for i in n_entries:-1:(k + 1)
            values[i] = values[i - 1]
        end
        values[k] = x
    end
    return nothing
end
function _remove_value!(values::Vector, n_values::Int, n_entries::Int, k::Int)
    if length(values) > n_values
        deleteat!(values, k)
    else
        for i in k:(n_entries - 1)
            values[i] = values[i + 1]
        end
    end
    return nothing
end
function _add_zero_entry!(d::_SparseStore, A::_SparseStore, k::Int)
    _share_positions!(d, A)
    _insert_value!(SparseArrays.nonzeros(d), length(SparseArrays.nonzeros(A)),
        SparseArrays.nnz(A), k, zero(eltype(d)))
    return nothing
end
function _remove_position!(A::SparseArrays.SparseVector, n_values::Int, n::Int, k::Int, i)
    _remove_value!(
        SparseArrays.nonzeroinds(A), n_values, n, k)
end
function _remove_position!(
        A::SparseArrays.SparseMatrixCSC, n_values::Int, n::Int, k::Int, i, j)
    _remove_value!(SparseArrays.rowvals(A), n_values, n, k)
    columns = SparseArrays.getcolptr(A)
    for c in (Int(j) + 1):length(columns)
        columns[c] -= 1
    end
    return nothing
end

modifies(::typeof(_set_entry!)) = (1,)

_value_cotangent(v::Real, d) = convert(typeof(v), real(d))
_value_cotangent(v, d) = convert(typeof(v), d)

function augmented_rule(::ReverseConfig, ::typeof(_set_entry!),
        (A, v, I...)::Tuple{_SparseStore,Any,Vararg{Any}}, (∂A, _, _...)::Tuple)
    k, added, n, old = _run_set_entry!(A, v, I...)
    added && ∂A !== nothing && _add_zero_entry!(∂A, A, k)
    return (nothing, nothing, (k, added, n, old))
end
function reverse_rule(config::ReverseConfig, ::typeof(_set_entry!), _, (
            k, added, n, old),
        (A, v, I...)::Tuple{_SparseStore,Any,Vararg{Any}}, (∂A, _, _...)::Tuple)
    d = zero(eltype(A))
    if k != 0
        if ∂A !== nothing
            values = SparseArrays.nonzeros(∂A)
            d = values[k]
            values[k] = zero(d)
        end
        if added
            entries, idx = SparseArrays.nnz(A), I
            if ∂A !== nothing
                _remove_value!(SparseArrays.nonzeros(∂A), n, entries, k)
            end
            _remove_value!(SparseArrays.nonzeros(A), n, entries, k)
            _remove_position!(A, n, entries, k, idx...)
            ∂A !== nothing && _share_positions!(∂A, A)
        else
            SparseArrays.nonzeros(A)[k] = old
        end
    end
    return (nothing, by_value(config, 2) ? _value_cotangent(v, d) : nothing,
        map(_ -> nothing, I)...)
end

@inline _set_entry_tangent!(::Nothing, A, dv, k, added) = dv === nothing ? nothing :
                                                          _check_const_write(dv)
function _set_entry_tangent!(dA::_SparseStore, A, dv, k::Int, added::Bool)
    added && _add_zero_entry!(dA, A, k)
    k == 0 || (SparseArrays.nonzeros(dA)[k] = dv === nothing ? zero(eltype(dA)) : dv)
    return nothing
end
function forward_rule(
        ::typeof(_set_entry!), xs::Tuple{_SparseStore,Number,Vararg{Integer}}, dxs::Tuple)
    k, added, _, _ = _run_set_entry!(xs...)
    _set_entry_tangent!(dxs[1], xs[1], dxs[2], k, added)
    return (nothing, nothing)
end
function forward_rule(::Val{B}, ::typeof(_set_entry!),
        xs::Tuple{_SparseStore,Number,Vararg{Integer}}, dxs::Tuple) where {B}
    k, added, _, _ = _run_set_entry!(xs...)
    for b in 1:B
        _set_entry_tangent!(_lane(dxs[1], b), xs[1], _lane(dxs[2], b), k, added)
    end
    return (nothing, nothing)
end

"""
    _set_region!(A, C, how, idx...)

`A[idx...] = C` when `how` is `setindex!`, `view(A, idx...) .= C` or `A .= C` when it is `broadcast!`, for a sparse array `A`.
Returns nothing.
"""
@noinline function _set_region!(A::_SparseStore, C, how::H, idx::Vararg{Any,N}) where {H,N}
    if how === setindex!
        A[idx...] = C
    elseif N == 0
        A .= C
    else
        view(A, idx...) .= C
    end
    return nothing
end

modifies(::typeof(_set_region!)) = (1,)

# The element of `C` that an entry of `A` receives, nothing for an entry outside of the region
struct _RegionMap{P}
    places::P     # `nothing` for the whole array
end
function _region_map(A::_SparseStore, idx...)
    isempty(idx) && return _RegionMap(nothing)
    region = CartesianIndices(A)[idx...]
    places = Dict{CartesianIndex{ndims(A)},CartesianIndex}()
    if region isa CartesianIndex
        places[region] = CartesianIndex()
    else
        for J in CartesianIndices(region)
            places[region[J]] = J
        end
    end
    return _RegionMap(places)
end
_place(m::_RegionMap{Nothing}, I::CartesianIndex) = I
_place(m::_RegionMap, I::CartesianIndex) = get(m.places, I, nothing)

# A number goes everywhere. `A[I, J] = C` follows the linear order of `C`, whose shape may have other dimensions of length 1.
_source_index(C::Number, how, region_size, J::CartesianIndex) = CartesianIndex()
function _source_index(C::AbstractArray, how, region_size, J::CartesianIndex)
    how === setindex! &&
        return CartesianIndices(C)[LinearIndices(region_size)[J]]
    return CartesianIndex(ntuple(
        d -> d <= length(J) && size(C, d) != 1 ? J[d] : 1, Val(ndims(C))))
end
function _region_size(A, idx...)
    isempty(idx) && return size(A)
    region = CartesianIndices(A)[idx...]
    return region isa CartesianIndex ? () : size(region)
end

function _each_entry(f::F, A::SparseArrays.SparseMatrixCSC) where {F}
    rows = SparseArrays.rowvals(A)
    for j in axes(A, 2), k in SparseArrays.nzrange(A, j)
        f(k, CartesianIndex(rows[k], j))
    end
    return nothing
end
function _each_entry(f::F, A::SparseArrays.SparseVector) where {F}
    for (k, i) in enumerate(SparseArrays.nonzeroinds(A))
        f(k, CartesianIndex(i))
    end
    return nothing
end
function _set_content!(A::_SparseStore, from::_SparseStore)
    _share_positions!(A, from)
    values = SparseArrays.nonzeros(from)
    copyto!(resize!(SparseArrays.nonzeros(A), length(values)), values)
    return nothing
end
function _zero_like(A::_SparseStore, ::Type{T}) where {T}
    d = similar(A, T)
    fill!(SparseArrays.nonzeros(d), zero(T))
    return d
end

_add_to_source!(dC::PartialMatrix, d, J::CartesianIndex) = _add_entry!(dC, d, Tuple(J)...)
_add_to_source!(dC::AbstractArray, d, J::CartesianIndex) = (dC[J] += d; nothing)

function augmented_rule(::ReverseConfig, ::typeof(_set_region!),
        (A, C, how, idx...)::Tuple{_SparseStore,Any,Any,Vararg{Any}},
        (∂A, _, _, _...)::Tuple)
    old = copy(A)
    _set_region!(A, C, how, idx...)
    ∂A !== nothing && _set_content!(∂A, _zero_like(A, eltype(A)))
    return (nothing, nothing, old)
end
function reverse_rule(config::ReverseConfig, ::typeof(_set_region!), _, old,
        (A, C, how, idx...)::Tuple{_SparseStore,Any,Any,Vararg{Any}},
        (∂A, ∂C, _, _...)::Tuple)
    dv = zero(eltype(A))
    if ∂A !== nothing
        at = idx
        region, region_size = _region_map(A, at...), _region_size(A, at...)
        before, new = _zero_like(old, eltype(A)), copy(SparseArrays.nonzeros(∂A))
        total = Ref(dv)
        _each_entry(A) do k, I
            J = _place(region, I)
            if J === nothing
                _add_entry!(before, new[k], Tuple(I)...)
            elseif by_value(config, 2)
                total[] += new[k]
            elseif ∂C !== nothing
                _add_to_source!(
                    ∂C, new[k], _source_index(C, how, region_size, J))
            end
        end
        dv = total[]
        _set_content!(∂A, before)
    end
    _set_content!(A, old)
    return (nothing, by_value(config, 2) ? _value_cotangent(C, dv) : nothing,
        nothing, map(_ -> nothing, idx)...)
end

_entry_or_zero(d::_SparseStore, I::CartesianIndex) = d[I]
@inline _set_region_tangent!(::Nothing, old, A, C, dC, how, region, region_size) = dC ===
                                                                                   nothing ?
                                                                                   nothing :
                                                                                   _check_const_write(dC)
function _set_region_tangent!(
        dA::_SparseStore, before, A, C, dC, how, region, region_size)
    d = _zero_like(A, eltype(dA))
    values = SparseArrays.nonzeros(d)
    _each_entry(A) do k, I
        J = _place(region, I)
        if J === nothing
            values[k] = before[I]
        elseif dC isa Number
            values[k] = dC
        elseif dC !== nothing
            values[k] = dC[_source_index(C, how, region_size, J)]
        end
    end
    _set_content!(dA, d)
    return nothing
end
function _set_region_tangents!(dAs::Tuple, dCs::Tuple, A, C, how, idx...)
    # The tangents may share the positions of the entries with `A`
    before = map(d -> d === nothing ? nothing : copy(d), dAs)
    region, region_size = _region_map(A, idx...), _region_size(A, idx...)
    _set_region!(A, C, how, idx...)
    for b in eachindex(dAs)
        _set_region_tangent!(dAs[b], before[b], A, C, dCs[b], how, region, region_size)
    end
    return nothing
end
function forward_rule(
        ::typeof(_set_region!), xs::Tuple{_SparseStore,Any,Any,Vararg}, dxs::Tuple)
    _set_region_tangents!((dxs[1],), (dxs[2],), xs...)
    return (nothing, nothing)
end
function forward_rule(::Val{B}, ::typeof(_set_region!),
        xs::Tuple{_SparseStore,Any,Any,Vararg}, dxs::Tuple) where {B}
    _set_region_tangents!(
        ntuple(b -> _lane(dxs[1], b), Val(B)), ntuple(b -> _lane(dxs[2], b), Val(B)), xs...)
    return (nothing, nothing)
end

#=
 The calls that become these writes
=#

# An array that stands for the entries of a sparse one: `A'`, `transpose(A)`, `view(A, :, 1)`, `view(A, :, 1:2)'`...
const _SparseLayer{P} = Union{
    Adjoint{<:Any,<:P},LinearAlgebra.Transpose{<:Any,<:P},SubArray{<:Any,<:Any,<:P}}
const _SparseView = _SparseLayer{Union{
    _SparseStore,_SparseLayer{Union{_SparseStore,_SparseLayer{_SparseStore}}}}}
function _write_sparse!(A::_SparseStore, v, idx::Vararg{Any,N}) where {N}
    if v isa Number && N == ndims(A) && all(i -> i isa Integer, idx)
        _set_entry!(A, v, idx...)
    else
        _set_region!(A, v, setindex!, idx...)
    end
    return A
end
function _write_sparse!(V::_SparseView, v, idx::Vararg{Integer})
    _write_in_parent!(V, v, Tuple(CartesianIndices(V)[idx...])...)
    return V
end
# As the code of Base for any array, one entry at a time
function _write_sparse!(V::_SparseView, C, idx::Vararg{Any,N}) where {N}
    places = CartesianIndices(V)[to_indices(V, idx)...]
    _same_shape(size(C), size(places)) || throw(DimensionMismatch(
        "tried to assign an array of size $(size(C)) to $(size(places)) entries"))
    for (k, v) in zip(eachindex(places), Base.unalias(V, C))
        _write_in_parent!(V, v, Tuple(places[k])...)
    end
    return V
end
# Dimensions of length 1 do not count, as in Base
_same_shape(a::Dims, b::Dims) = filter(!=(1), a) == filter(!=(1), b)
function _write_in_parent!(V::SubArray, v, I::Vararg{Int})
    _write_sparse!(parent(V), v, Base.reindex(parentindices(V), I)...)
    return nothing
end
function _write_in_parent!(V::Adjoint, v, i::Int, j::Int)
    _write_transposed!(parent(V), adjoint(v), i, j)
end
function _write_in_parent!(V::LinearAlgebra.Transpose, v, i::Int, j::Int)
    _write_transposed!(parent(V), transpose(v), i, j)
end
function _write_transposed!(P::AbstractMatrix, v, i::Int, j::Int)
    (_write_sparse!(P, v, j, i); nothing)
end
function _write_transposed!(P::AbstractVector, v, i::Int, j::Int)
    (_write_sparse!(P, v, j); nothing)
end
function _write_sparse_broadcast!(A::_SparseStore, bc)
    _set_region!(A, Base.Broadcast.materialize(bc), broadcast!)
    return A
end
function _write_sparse_broadcast!(V::SubArray{<:Any,<:Any,<:_SparseStore}, bc)
    _set_region!(
        parent(V), Base.Broadcast.materialize(bc), broadcast!, parentindices(V)...)
    return V
end
function _write_sparse_broadcast!(V::_SparseView, bc)
    C = Base.Broadcast.materialize(Base.Broadcast.broadcasted(identity, bc))
    for I in CartesianIndices(V)
        _write_in_parent!(V, _broadcast_entry(C, I), Tuple(I)...)
    end
    return V
end
_broadcast_entry(C, I::CartesianIndex) = C
function _broadcast_entry(C::AbstractArray, I::CartesianIndex)
    C[CartesianIndex(ntuple(
        d -> size(C, d) == 1 ? 1 : I[d], Val(ndims(C))))]
end
function _rewritten_sparse_write(f::FuncRef, args::Vector{Operand}, types::TypeList)
    n = length(types)
    n >= 2 && types[1].type <: Union{_SparseStore,_SparseView} &&
        Base.isconcretetype(types[1].type) && !_inactive(types[1].type) || return nothing
    if f.f === setindex! && n >= 3
        return Expr(:call, _write_sparse!, _raws(args)...)
    elseif f.f === Base.Broadcast.materialize! && n == 2 &&
           types[2].type <: Base.Broadcast.Broadcasted
        return Expr(:call, _write_sparse_broadcast!, _raws(args)...)
    end
    return nothing
end
