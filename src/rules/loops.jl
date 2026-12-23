#=============================================================================
 Calls rewritten before reverse-mode differentiation

 The rules for broadcasts and reductions assume that the mapped function has no derivative of its own. When it
 does (a closure over differentiated values), the call is replaced by a plain loop, which is differentiated
 like any other code.
=============================================================================#

# Stands for the call of a value: `f` becomes an ordinary argument, with its own derivative
@inline _call_value(f::F, args::Vararg{Any,N}) where {F,N} = f(args...)

# The keyword body receives dims as its first argument. For a single
# unsliced axis each callback sees a fresh array of known rank.
const _mapslices_body = Base.bodyfunction(which(mapslices, (Any, AbstractArray)))
function _slice_axis(dims, n)
    all(d -> 1 <= d <= n, dims) || throw(ArgumentError("invalid mapslices dimensions"))
    return only(d for d in 1:n if !(d in dims))
end
_ER.inactive(::typeof(_slice_axis), args...) = nothing

function _slice_output_size(sz::NTuple{N,Int}, d, shape) where {N}
    all(==(1), shape[N:end]) || throw(DimensionMismatch("too many slice dimensions"))
    return ntuple(Val(N)) do i
        j = i < d ? i : i - 1
        i == d ? sz[i] : j <= length(shape) ? shape[j] : 1
    end
end
_ER.inactive(::typeof(_slice_output_size), args...) = nothing

# selectdim with a runtime axis loses the rank of the slice in inference.
# Copy contiguous runs on either side of that axis in column-major order.
function _slice_shape(sz::NTuple{N,Int}, d) where {N}
    ntuple(i -> sz[i < d ? i : i + 1], Val(N - 1))
end
_ER.inactive(::typeof(_slice_shape), args...) = nothing
@inline function _slice_position(j, i, width, count)
    return j + ((i - 1) + div(j - 1, width) * (count - 1)) * width
end
function _read_slice(x::Array{T,N}, d, i) where {T,N}
    v = Array{T,N - 1}(undef, _slice_shape(size(x), d))
    width, count = stride(x, d), size(x, d)
    for j in 1:length(v)
        v[j] = x[_slice_position(j, i, width, count)]
    end
    return v
end
_save_slice!(y, d, i, v::Number) = (y[i] = v; nothing)
function _save_slice!(y, d, i, v::AbstractArray)
    width, count = stride(y, d), size(y, d)
    length(v) * count == length(y) || throw(DimensionMismatch("inconsistent slice sizes"))
    for j in 1:length(v)
        y[_slice_position(j, i, width, count)] = v[j]
    end
    return nothing
end

function _mapslices_loop(dims, f::F, x::Array{T,N}) where {F,T,N}
    d = _slice_axis(dims, N)
    size(x, d) > 0 || throw(BoundsError(x, 1))
    first = f(_read_slice(x, d, 1))
    shape = _slice_output_size(size(x), d, size(first))
    y = Array{eltype(first),N}(undef, shape)
    _save_slice!(y, d, 1, first)
    for i in 2:size(x, d)
        _save_slice!(y, d, i, f(_read_slice(x, d, i)))
    end
    return y
end

function _rewrite_mapslices(block::Block, inst::Instruction, ssa_types::TypeMap,
        args::Vector{Operand}, types::TypeList)
    length(args) == 4 && types[2].type === typeof(mapslices) || return nothing
    A = types[4]
    A.type <: Array{<:Number} && Base.isconcretetype(A.type) || return nothing
    D = types[1]
    if D.type <: Vector{Int}
        a = args[1]
        _raw(a) isa SSAValue && haskey(block.body, _id(a)) || return nothing
        st = _statement(block.body[_id(a)].stmt)
        st isa Expr && st.head === :new || return nothing
        st.args[end] isa Tuple{Int} || return nothing
        sz = st.args[end]::Tuple{Int}
        k = sz[1]
    elseif D.type <: Tuple{Vararg{Int}} && Base.isconcretetype(D.type)
        k = fieldcount(D.type)
    else
        return nothing
    end
    k > 0 && k + 1 === _params(A.type)[2] || return nothing
    R = TypeRef(widen_type(infer_return_type(FuncRef(_mapslices_loop),
        Tuple{D.type,types[3].type,A.type})))
    Base.isconcretetype(R.type) && R.type <: Array{<:Number} || return nothing
    block.body[inst.ssa_idx] = NamedTuple{(:type,),Tuple{Any}}((R.type,))
    ssa_types[inst.ssa_idx] = R.type
    return Expr(:call, _mapslices_loop, _raw(args[1]), _raw(args[3]), _raw(args[4]))
end

# A value array has no writable shadow. Avoid taping broadcast index
# expansion at every iteration when both vectors share their axes.
function _value_vector_broadcast(bc)
    a, b = bc.args
    axes(a) == axes(b) && axes(a, 1) isa Base.OneTo || return _broadcast_loop(bc)
    y = Vector{Base.Broadcast.combine_eltypes(bc.f, bc.args)}(undef, length(a))
    @inbounds for i in 1:length(a)
        y[i] = bc.f(a[i], b[i])
    end
    return y
end

function _broadcast_loop(bc::Base.Broadcast.Broadcasted{<:Base.Broadcast.AbstractArrayStyle})
    T = Base.Broadcast.combine_eltypes(bc.f, bc.args)
    ax = Base.Broadcast.combine_axes(bc.args...)
    dest = Array{T}(undef, map(length, ax))
    for I in CartesianIndices(dest)
        dest[I] = Base.Broadcast._broadcast_getindex(bc, I)
    end
    return dest
end
function _broadcast_loop(bc::Base.Broadcast.Broadcasted{<:Base.Broadcast.AbstractArrayStyle{0}})
    Base.Broadcast._broadcast_getindex(
        bc, CartesianIndex())
end
function _broadcast_loop(bc::Base.Broadcast.Broadcasted{Base.Broadcast.Style{Tuple}})
    ntuple(
        i -> Base.Broadcast._broadcast_getindex(bc, i), Val(length(Base.Broadcast.combine_axes(bc.args...)[1])))
end

# A new array for the results of a loop over `x`, of the type that Base chooses: that of `x` for the dense arrays of
# packages, `Array` otherwise
_new_array(::Array, ::Type{T}, dims::Dims{N}) where {T,N} = Array{T,N}(undef, dims)
_new_array(x::DenseArray, ::Type{T}, dims::Dims) where {T} = similar(x, T, dims)
_new_array(::AbstractArray, ::Type{T}, dims::Dims{N}) where {T,N} = Array{T,N}(undef, dims)

# Type of the elements that `map` gives to its result
_map_eltype(f::F, Ts...) where {F} = Base.promote_typejoin_union(Base.promote_op(f, Ts...))
function _map_loop(f::F, x::AbstractArray) where {F}
    y = _new_array(x, _map_eltype(f, eltype(x)), size(x))
    for i in 1:length(x)
        y[i] = f(x[i])
    end
    return y
end
# Base gives an `Array` for several arrays, whatever their types
function _map_loop(f::F, x1::AbstractArray, x2::AbstractArray) where {F}
    size(x1) == size(x2) || throw(DimensionMismatch("`map` needs arrays of the same size"))
    y = Array{_map_eltype(f, eltype(x1), eltype(x2))}(undef, size(x1))
    for i in 1:length(x1)
        y[i] = f(x1[i], x2[i])
    end
    return y
end

# `map!` over GPU arrays starts a kernel, which cannot be read. `map!` stops at the end of the shortest array, which a broadcast
# cannot do.
function _map_broadcast!(f::F, y::AbstractArray, xs::Vararg{AbstractArray,N}) where {F,N}
    all(x -> size(x) == size(y), xs) ||
        throw(DimensionMismatch("`map!` over GPU arrays needs arrays of the same size"))
    y .= f.(xs...)
    return y
end

const _SUM_INNER_BLOCK = 64
const _SUM_OUTER_BLOCK = 4096

# A sum starts from `-0.0`, which changes no number: `0.0` would lose the sign of a sum of `-0.0`
@inline _sum_start(::Type{T}) where {T} = -zero(T)
# `sum` widens the small integers
@inline _sum_type(::Type{T}) where {T} = Base.promote_op(Base.add_sum, T, T)

function _sum_loop(f::F, x::AbstractArray) where {F}
    n = length(x)
    n == 0 && return Base.mapreduce_empty(f, Base.add_sum, eltype(x))
    T = _sum_type(Base.promote_op(f, eltype(x)))
    s = _sum_start(T)
    if n <= _SUM_INNER_BLOCK
        for i in 1:n
            s += f(x[i])
        end
        return s
    end
    # 3-level blocked summation (64 x 64 = 4096): Float32-accurate, pure ForOp, zero heap allocs
    n_outer = cld(n, _SUM_OUTER_BLOCK)
    for k in 1:n_outer
        outer_start = (k - 1) * _SUM_OUTER_BLOCK
        outer_end = min(outer_start + _SUM_OUTER_BLOCK, n)
        n_mid = cld(outer_end - outer_start, _SUM_INNER_BLOCK)
        s_mid = _sum_start(T)
        for j in 1:n_mid
            mid_start = outer_start + (j - 1) * _SUM_INNER_BLOCK
            mid_end = min(mid_start + _SUM_INNER_BLOCK, outer_end)
            s_in = _sum_start(T)
            for i in (mid_start + 1):mid_end
                s_in += f(x[i])
            end
            s_mid += s_in
        end
        s += s_mid
    end
    return s
end

function _mapreduce_loop(f::F, op::O, x::AbstractArray) where {F,O}
    isempty(x) && return Base.mapreduce_empty(f, op, eltype(x))
    n = length(x)
    if (op === Base.:+ || op === Base.add_sum) && n > _SUM_INNER_BLOCK
        T = Base.promote_op(
            op, Base.promote_op(f, eltype(x)), Base.promote_op(f, eltype(x)))
        if T <: Number && Base.isconcretetype(T)
            s = _sum_start(T)
            n_outer = cld(n, _SUM_OUTER_BLOCK)
            for k in 1:n_outer
                outer_start = (k - 1) * _SUM_OUTER_BLOCK
                outer_end = min(outer_start + _SUM_OUTER_BLOCK, n)
                n_mid = cld(outer_end - outer_start, _SUM_INNER_BLOCK)
                s_mid = _sum_start(T)
                for j in 1:n_mid
                    mid_start = outer_start + (j - 1) * _SUM_INNER_BLOCK
                    mid_end = min(mid_start + _SUM_INNER_BLOCK, outer_end)
                    s_in = _sum_start(T)
                    for i in (mid_start + 1):mid_end
                        s_in = op(s_in, f(x[i]))
                    end
                    s_mid = op(s_mid, s_in)
                end
                s = op(s, s_mid)
            end
            return s
        end
    end
    v = Base.mapreduce_first(f, op, x[1])
    for i in 2:n
        v = op(v, f(x[i]))
    end
    return v
end

# ---------------------------------------------------------------------------
# The public calls `mapreduce(f, op, itr)` and `mapreduce(f, op, itr; init)` become ordinary sequential loops, which are
# then differentiated like any other loop, in both modes. The public call is replaced rather than `mapreduce_impl`, which
# iterators that are not arrays never reach. The loops call none of the reductions of Base, so they are not replaced again.
#
# - `AbstractArray` with `IndexLinear`: loop on `LinearIndices(A)`, whatever the axes. The others are iterated, as Base does.
# - Any other iterator: `iterate` only, without `length`, `getindex` nor `axes`.
#
# Kept from Base: `mapreduce_empty_iter` without elements and `init`, `mapreduce_first` for the first element, and `init`
# used once at the start and returned as it is for an empty collection.
#
# Not kept: Base reduces large arrays pairwise, the loops from left to right. The last bits of the result may differ.
#
# Whether `T` is a collection that the loops accept. Not `Number`, which has a method of its own in Base, nor `Tuple`
# and `NamedTuple`, which Base unrolls and IRDiff differentiates as they are, nor the arrays of a GPU, which have rules.
# Calls with `dims` or several collections do not come here.
function _is_mapreduce_redirectable(T::TypeRef)::Bool
    T.type isa DataType || return false
    Base.isconcretetype(T.type) || return false
    T.type <: Number && return false
    T.type <: Union{Tuple,NamedTuple} && return false
    is_gpu_array_type(T) && return false
    _type_contains_gpu(T) && return false
    T.type <: AbstractArray && return true
    return hasmethod(Base.iterate, Tuple{T.type})
end

# --- Chemin AbstractArray IndexLinear : boucle d'indices sur LinearIndices ---
function _irc_mapreduce_linear(f, op, A::AbstractArray)
    inds = LinearIndices(A)
    n = length(inds)
    if n == 0
        return Base.mapreduce_empty_iter(f, op, A, Base.IteratorEltype(A))
    elseif n == 1
        @inbounds a1 = A[first(inds)]
        return Base.mapreduce_first(f, op, a1)
    end
    @inbounds i0 = first(inds)
    @inbounds a1 = A[i0]
    @inbounds a2 = A[i0 + 1]
    v = op(f(a1), f(a2))
    for i in (i0 + 2):last(inds)
        @inbounds ai = A[i]
        v = op(v, f(ai))
    end
    return v
end

# --- Chemin itérateur quelconque : boucle sur iterate / Iterators.rest ---
function _irc_mapreduce_iter(f, op, itr)
    y = iterate(itr)
    y === nothing && return Base.mapreduce_empty_iter(f, op, itr, Base.IteratorEltype(itr))
    v = f(y[1])
    for x in Iterators.rest(itr, y[2])
        v = op(v, f(x))
    end
    return v
end

# Dispatch public : `IndexStyle` décide du chemin, comme `Base._mapreduce`
# (IndexCartesian → itérateur) ; tout le reste (générateurs, tuples, itérateurs
# custom…) prend le chemin itérateur.
_irc_mapreduce(f, op, A::AbstractArray) = _irc_mapreduce_style(f, op, IndexStyle(A), A)
function _irc_mapreduce_style(f, op, ::IndexLinear, A::AbstractArray)
    _irc_mapreduce_linear(f, op, A)
end
function _irc_mapreduce_style(f, op, ::IndexCartesian, A::AbstractArray)
    _irc_mapreduce_iter(f, op, A)
end
_irc_mapreduce(f, op, itr) = _irc_mapreduce_iter(f, op, itr)

# --- Forme `init` (kwcall) : init utilisé exactement une fois, au début ---
# Sémantique de `Base._mapreduce_dim(f, op, nt, A, ::Colon)` et
# `Base.mapfoldl` (Julia 1.13) : collection vide → `init` retourné tel quel ;
# sinon `v = op(init, f(y1))` puis pli à gauche. Valable pour les deux familles
# (Base itère aussi les tableaux dans ce chemin).
function _irc_mapreduce_init(kw::NamedTuple{(:init,)}, f, op, itr)
    init = kw.init
    y = iterate(itr)
    y === nothing && return init
    v = op(init, f(y[1]))
    for x in Iterators.rest(itr, y[2])
        v = op(v, f(x))
    end
    return v
end

# Products of arrays of dual numbers seen as structs
function _matmul_loop(A::AbstractMatrix, b::AbstractVector)
    size(A, 2) == length(b) ||
        throw(DimensionMismatch("matrix of size $(size(A)) times vector of length $(length(b))"))
    T = Base.promote_op(*, eltype(A), eltype(b))
    y = Vector{T}(undef, size(A, 1))
    for i in 1:size(A, 1)
        s = zero(T)
        for j in 1:length(b)
            s += A[i, j] * b[j]
        end
        y[i] = s
    end
    return y
end
function _matmul_loop(A::AbstractMatrix, B::AbstractMatrix)
    size(A, 2) == size(B, 1) ||
        throw(DimensionMismatch("product of matrices of sizes $(size(A)) and $(size(B))"))
    T = Base.promote_op(*, eltype(A), eltype(B))
    C = Matrix{T}(undef, size(A, 1), size(B, 2))
    for k in 1:size(B, 2), i in 1:size(A, 1)
        s = zero(T)
        for j in 1:size(A, 2)
            s += A[i, j] * B[j, k]
        end
        C[i, k] = s
    end
    return C
end
function _dot_loop(x::AbstractArray, y::AbstractArray)
    length(x) == length(y) ||
        throw(DimensionMismatch("`dot` needs arrays of the same length"))
    s = zero(Base.promote_op(*, eltype(x), eltype(y)))
    for i in 1:length(x)
        s += x[i] * y[i]
    end
    return s
end

# Reductions with the keyword arguments `dims` and `init`
function _reduce_loop(kw::NamedTuple, r::_Reduction, x::AbstractArray)
    _reduce_loop(
        kw, mapreduce, identity, _reduction_op(r), x)
end
function _reduce_loop(kw::NamedTuple, r::_Reduction, f, x::AbstractArray)
    _reduce_loop(
        kw, mapreduce, f, _reduction_op(r), x)
end
function _reduce_loop(kw::NamedTuple, ::typeof(reduce), op, x::AbstractArray)
    _reduce_loop(
        kw, mapreduce, identity, op, x)
end
function _reduce_loop(kw::@NamedTuple{init::I}, ::typeof(mapreduce),
        f::F, op::O, x::AbstractArray) where {I,F,O}
    # As in Base, `init` is returned as it is when there is nothing to reduce, and enters `op` without conversion
    isempty(x) && return kw.init
    R = Base.promote_op(op, I, Base.promote_op(f, eltype(x)))
    if (op === Base.:+ || op === Base.add_sum) && length(x) > _SUM_INNER_BLOCK &&
       R <: Number && Base.isconcretetype(R)
        return op(kw.init, _mapreduce_loop(f, op, x))
    end
    v = op(kw.init, f(x[1]))
    for i in 2:length(x)
        v = op(v, f(x[i]))
    end
    return v
end
# The operators that Base reduces over `dims` without `init`; it throws for any other one
const _DimsOperator = Union{typeof(+),typeof(Base.add_sum),typeof(*),
    typeof(Base.mul_prod),typeof(max),typeof(min)}
function _reduce_loop(kw::@NamedTuple{dims::D}, ::typeof(mapreduce), f::F, op::O,
        x::AbstractArray{T,N}) where {D,F,O<:_DimsOperator,T,N}
    kw.dims isa Colon && return _mapreduce_loop(f, op, x)
    dims = kw.dims
    reduced = ntuple(d -> d in dims, Val(N))
    isempty(x) &&
        throw(ArgumentError("IRDiff reverse mode does not support reductions of empty arrays"))
    # The type of the values once reduced: `add_sum` widens the small integers
    E = Base.promote_op(f, T)
    R = Base.promote_op(op, E, E)
    y = _new_array(x, R, ntuple(d -> reduced[d] ? 1 : size(x, d), Val(N)))
    if all(reduced)
        v = _mapreduce_loop(f, op, x)
        # Base starts the sums over `dims` from zero, those of a whole array from their first element
        y[1] = op isa Union{typeof(+),typeof(Base.add_sum)} && R <: Number ? zero(R) + v : v
        return y
    end
    if (op === Base.:+ || op === Base.add_sum) && R <: Number && Base.isconcretetype(R)
        red_shape = ntuple(d -> reduced[d] ? size(x, d) : 1, Val(N))
        red_ci = CartesianIndices(red_shape)
        m = length(red_ci)
        for J in CartesianIndices(y)
            s = zero(R)
            if m <= _SUM_INNER_BLOCK
                for i in 1:m
                    ri = red_ci[i]
                    I = CartesianIndex(ntuple(d -> reduced[d] ? ri[d] : J[d], Val(N)))
                    s = op(s, f(x[I]))
                end
            else
                n_outer = cld(m, _SUM_OUTER_BLOCK)
                for k in 1:n_outer
                    outer_start = (k - 1) * _SUM_OUTER_BLOCK
                    outer_end = min(outer_start + _SUM_OUTER_BLOCK, m)
                    n_mid = cld(outer_end - outer_start, _SUM_INNER_BLOCK)
                    s_mid = zero(R)
                    for j in 1:n_mid
                        mid_start = outer_start + (j - 1) * _SUM_INNER_BLOCK
                        mid_end = min(mid_start + _SUM_INNER_BLOCK, outer_end)
                        s_in = zero(R)
                        for i in (mid_start + 1):mid_end
                            ri = red_ci[i]
                            I = CartesianIndex(ntuple(
                                d -> reduced[d] ? ri[d] : J[d], Val(N)))
                            s_in = op(s_in, f(x[I]))
                        end
                        s_mid = op(s_mid, s_in)
                    end
                    s = op(s, s_mid)
                end
            end
            y[J] = s
        end
        return y
    end
    for I in CartesianIndices(x)
        J = CartesianIndex(ntuple(d -> reduced[d] ? 1 : I[d], Val(N)))
        first = all(ntuple(d -> !reduced[d] || I[d] == 1, Val(N)))
        v = f(x[I])
        y[J] = first ? v : op(y[J], v)
    end
    return y
end
