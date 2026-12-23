#=============================================================================
 Arrays of objects, and vectors whose length changes, in reverse mode

 `rewrite_calls!` replaces the calls below by plain loops, which are differentiated like any other code.
=============================================================================#

_is_cpu_vector(T::TypeRef) = T.type isa DataType && T.type <: Vector
function _is_cpu_array(T::TypeRef)
    Base.isconcretetype(T.type) && T.type <: AbstractArray && !_type_contains_gpu(T)
end

# Integer index arrays can name the same destination more than once.
# Differentiate writes in order so only the last overwrite receives its seed.
function _indexed_destination(T::TypeRef)
    T.type <: SubArray{<:Number} && _is_cpu_array(T) || return false
    fieldtype(T.type, :parent) <: Array || return false
    return any(I -> I.type <: AbstractArray && !(I.type <: AbstractRange),
        _raw_field_types(fieldtype(T.type, :indices)))
end

function _indexed_broadcast!(dest, bc)
    Base.Broadcast.check_broadcast_axes(axes(dest), bc.args...)
    src = Base.Broadcast.preprocess(dest, bc)
    for i in CartesianIndices(dest)
        dest[i] = Base.Broadcast._broadcast_getindex(src, i)
    end
    return dest
end

# Copies of arrays whose elements are arrays or structs. The shadow of the copy must hold the shadows of the same
# elements: the rules for arrays of numbers would give it new ones, and add cotangents that have no `+`.
function _copy_loop(x::AbstractArray)
    y = Array{eltype(x)}(undef, size(x))
    for i in 1:length(x)
        y[i] = x[i]
    end
    return y
end
_getindex_loop(x::AbstractArray, idx...) = _copy_loop(view(x, idx...))
function _copyto_loop!(y::AbstractArray, x::AbstractArray)
    length(y) >= length(x) ||
        throw(ArgumentError("destination has fewer elements than required"))
    # The values first: both may share memory
    z = _copy_loop(x)
    for i in 1:length(z)
        y[i] = z[i]
    end
    return y
end
function _setindex_loop!(y::AbstractArray, x::AbstractArray, idx...)
    v = view(y, idx...)
    length(v) == length(x) ||
        throw(DimensionMismatch("tried to assign $(length(x)) elements to $(length(v)) destinations"))
    _copyto_loop!(v, x)
    return y
end
# `y .= x`
function _store_loop!(y::AbstractArray, x::AbstractArray)
    size(x) == size(y) && return _copyto_loop!(y, x)
    for I in CartesianIndices(y)
        y[I] = x[Base.Broadcast.newindex(x, I)]
    end
    return y
end
function _fill_loop!(y::AbstractArray, x)
    for i in 1:length(y)
        y[i] = x
    end
    return y
end

# An empty splat returns Any[], whereas reduce(hcat, xs) requires an element.
_splat_hcat(xs) = isempty(xs) ? Any[] : reduce(hcat, xs)
_splat_vcat(xs) = isempty(xs) ? Any[] : reduce(vcat, xs)
# `vcat(x...)` for numbers
_splat_numbers(x) = isempty(x) ? Any[] : copy(x)
# When the arrays are supposed not to be empty, which gives the result a type (`_joined_type`)
_joined_hcat(xs) = (isempty(xs) && _throw_empty_splat("hcat"); reduce(hcat, xs))
_joined_vcat(xs) = (isempty(xs) && _throw_empty_splat("vcat"); reduce(vcat, xs))
_joined_row(x) = (isempty(x) && _throw_empty_splat("hcat"); reshape(copy(x), 1, :))
_joined_numbers(x) = (isempty(x) && _throw_empty_splat("vcat"); copy(x))
@noinline _throw_empty_splat(name) = throw(ArgumentError(
    "IRDiff reverse mode: `$name(xs...)` of an empty `xs` gives a `Vector{Any}`, which the rest of the function cannot \
    be differentiated with. Use `reduce($name, xs; init)`."))
const _SplatCat = Union{typeof(_splat_hcat),typeof(_splat_vcat),typeof(_splat_numbers),
    typeof(_joined_hcat),typeof(_joined_vcat),typeof(_joined_row),typeof(_joined_numbers)}
function _ER.augmented_primal(
        ::_ER.RevConfig, f::EnzymeCore.Const{<:_SplatCat}, ::Type,
        xs::EnzymeCore.Annotation)
    # A prepared shadow fixes each block's shape. Equal total lengths
    # alone do not guarantee that the same columns belong to each block.
    if xs isa EnzymeCore.Duplicated
        axes(xs.val) == axes(xs.dval) &&
            all(i -> axes(xs.val[i]) == axes(xs.dval[i]), eachindex(xs.val)) ||
            throw(DimensionMismatch("concatenated block sizes changed; prepare the gradient again"))
    end
    y = f.val(xs.val)
    dy = xs isa EnzymeCore.Duplicated ? make_shadow(y) : nothing
    return _ER.AugmentedReturn(y, dy, dy)
end
function _ER.reverse(::_ER.RevConfig, ::EnzymeCore.Const{<:_SplatCat},
        ::Type, dy, xs::EnzymeCore.Annotation)
    if xs isa EnzymeCore.Duplicated && eltype(xs.dval) <: Number
        isempty(xs.dval) || (xs.dval .+= vec(dy))
    elseif xs isa EnzymeCore.Duplicated
        offset = 0
        for dx in xs.dval
            n = length(dx)
            for i in 1:n
                dx[i] += dy[offset + i]
            end
            offset += n
        end
    end
    return (nothing,)
end

# Concatenation of vectors and matrices
_vcat_rows() = 0
_vcat_rows(x::AbstractVecOrMat, xs...) = size(x, 1) + _vcat_rows(xs...)
_hcat_columns() = 0
_hcat_columns(x::AbstractVecOrMat, xs...) = size(x, 2) + _hcat_columns(xs...)
_vcat_fill!(y, n::Int) = y
function _vcat_fill!(y, n::Int, x::AbstractVecOrMat, xs...)
    size(x, 2) == size(y, 2) ||
        throw(DimensionMismatch("number of columns of each array must match"))
    for j in 1:size(x, 2), i in 1:size(x, 1)
        y[n + i, j] = x[i, j]
    end
    return _vcat_fill!(y, n + size(x, 1), xs...)
end
_hcat_fill!(y, n::Int) = y
function _hcat_fill!(y, n::Int, x::AbstractVecOrMat, xs...)
    size(x, 1) == size(y, 1) ||
        throw(DimensionMismatch("number of rows of each array must match"))
    for j in 1:size(x, 2), i in 1:size(x, 1)
        y[i, n + j] = x[i, j]
    end
    return _hcat_fill!(y, n + size(x, 2), xs...)
end
function _vcat_loop(x::AbstractVector, xs::AbstractVector...)
    _vcat_fill!(
        Vector{Base.promote_eltype(x, xs...)}(undef, _vcat_rows(x, xs...)), 0, x, xs...)
end
function _vcat_loop(x::AbstractVecOrMat, xs::AbstractVecOrMat...)
    _vcat_fill!(
        Matrix{Base.promote_eltype(x, xs...)}(undef, _vcat_rows(x, xs...), size(x, 2)),
        0, x, xs...)
end
function _hcat_loop(x::AbstractVecOrMat, xs::AbstractVecOrMat...)
    _hcat_fill!(
        Matrix{Base.promote_eltype(x, xs...)}(undef, size(x, 1), _hcat_columns(x, xs...)),
        0, x, xs...)
end
# `[a b; c d]` of numbers: the rule of ChainRules for `hvcat` catches exceptions (`@allowscalar`), which derivatives of
# higher order cannot go through
_hvcat_fill!(y::Matrix, k::Int) = y
function _hvcat_fill!(y::Matrix, k::Int, x::Number, xs::Number...)
    c = size(y, 2)
    y[div(k, c) + 1, rem(k, c) + 1] = x
    return _hvcat_fill!(y, k + 1, xs...)
end
function _hvcat_loop(rows::Tuple{Vararg{Int}}, xs::Number...)
    c = rows[1]
    for r in rows
        r == c || throw(DimensionMismatch("row of $r values, expected $c"))
    end
    length(rows) * c == length(xs) ||
        throw(ArgumentError("$(length(xs)) values for $(length(rows)) rows of $c"))
    return _hvcat_fill!(
        Matrix{Base.promote_typeof(xs...)}(undef, length(rows), c), 0, xs...)
end
function _permutedims_loop(x::AbstractVecOrMat)
    y = Matrix{eltype(x)}(undef, size(x, 2), size(x, 1))
    for j in 1:size(x, 2), i in 1:size(x, 1)
        y[j, i] = x[i, j]
    end
    return y
end
_reverse_loop(x::AbstractVector) = _copy_loop(view(x, length(x):-1:1))
function _copyto_loop!(
        y::AbstractArray, i::Integer, x::AbstractArray, j::Integer, n::Integer)
    _copyto_loop!(view(y, i:(i + n - 1)), view(x, j:(j + n - 1)))
    return y
end
function _copyto_loop!(
        y::AbstractArray, R::CartesianIndices, x::AbstractArray, S::CartesianIndices)
    _copyto_loop!(view(y, R), view(x, S))
    return y
end
function _reduce_vcat_loop(
        ::typeof(vcat), xs::AbstractVector{<:AbstractVector{T}}) where {T}
    y = T[]
    for k in 1:length(xs)
        x = xs[k]
        for i in 1:length(x)
            push!(y, x[i])
        end
    end
    return y
end

# `sort` with keyword arguments: the order has no derivative
_sort_positions(kw::NamedTuple, x::AbstractVector) = sortperm(x; kw...)
_ER.inactive(::typeof(_sort_positions), args...) = nothing
function _sort_loop(kw::NamedTuple, ::typeof(sort), x::AbstractVector)
    return _copy_loop(view(x, _sort_positions(kw, x)))
end
function _sort_loop(kw::NamedTuple, ::typeof(sort!), x::Vector)
    _assign!(x, _sort_loop(kw, sort, x))
    return x
end
# The algorithms of Base sort floating point numbers as integers with the same bits, and those of packages may do the same:
# the derivatives do not follow. The algorithm runs on a copy, then the numbers are moved to the places that it gave them.
# Every method of `sort!`, `partialsort!`, `median!`... goes through `Base.Sort._sort!`, which only sorts `lo:hi`.
function _sorted_range(v::AbstractVector, kw::NamedTuple)
    return get(kw, :lo, firstindex(v)):get(kw, :hi, lastindex(v))
end
function _sorted_places(v::AbstractVector, algorithm, order, kw::NamedTuple)
    w = copyto!(similar(v), v)
    Base.Sort._sort!(w, algorithm, order, kw)
    range = _sorted_range(v, kw)
    places = Vector{Int}(undef, length(range))
    # Equal numbers keep their order, as with a stable algorithm
    places[sortperm(view(w, range))] = sortperm(view(v, range))
    return places
end
_ER.inactive(::typeof(_sorted_places), args...) = nothing
function _sort_by_places!(v::AbstractVector, algorithm, order, kw::NamedTuple)
    part = view(v, _sorted_range(v, kw))
    _copyto_loop!(part, _copy_loop(view(part, _sorted_places(v, algorithm, order, kw))))
    return get(kw, :scratch, nothing)
end
# The older form `sort!(v, lo, hi, algorithm, order)`, which `quantile` calls
function _sort_by_places!(
        v::AbstractVector, lo::Integer, hi::Integer, algorithm, order)
    _sort_by_places!(v, algorithm, order, (; lo, hi))
    return v
end
# The insertion sort moves the numbers themselves
function _is_sort_algorithm(f::FuncRef, types::TypeList)::Bool
    n = length(types)
    k = f.f === Base.Sort._sort! && n == 4 ? 2 :
        f.f === sort! && n == 5 && types[2].type isa Type &&
        types[2].type <: Integer ? 4 : 0
    k != 0 && all(T -> T.type isa Type, types) || return false
    return _is_cpu_array(types[1]) && !_inactive(types[1].type) &&
           _eltype(types[1].type) <: Union{Missing,AbstractFloat} &&
           !(types[k].type <: Base.Sort.InsertionSortAlg)
end

# `rand!`, `randn!` and `randexp!` replace the numbers of an array by others that have no derivative. Their own code goes
# through pointers and vector instructions, which cannot be differentiated.
function _random_fill!(fill_random!::F, A::AbstractArray, args...) where {F}
    # A write that keeps the values: reverse mode records them and clears their cotangent, as before any other write
    copyto!(A, _without_derivative(A))
    _fill_random!(fill_random!, args...)
    return A
end
_without_derivative(x) = x
_ER.inactive(::typeof(_without_derivative), args...) = nothing
@noinline _fill_random!(fill_random!::F, args...) where {F} = (fill_random!(args...); nothing)
_ER.inactive(::typeof(_fill_random!), args...) = nothing
const _RANDOM_FILLS = _functions([Random.rand!, Random.randn!, Random.randexp!])
# The position of the array, 0 for another call: it comes first, or after the generator
function _random_fill_target(f::FuncRef, types::TypeList)::Int
    f in _RANDOM_FILLS && !isempty(types) && all(T -> T.type isa Type, types) || return 0
    k = types[1].type <: Random.AbstractRNG ? 2 : 1
    k <= length(types) && types[k].type <: AbstractArray{<:Number} || return 0
    return k
end
function _rewritten_random_fill(f::FuncRef, args::Vector{Operand}, types::TypeList)
    k = _random_fill_target(f, types)
    k == 0 && return nothing
    return Expr(:call, _random_fill!, f.f, _raw(args[k]), _raws(args)...)
end

function _is_sort_call(f::FuncRef, types::TypeList)::Bool
    return f.f === Core.kwcall && length(types) == 3 &&
           (types[2].type === typeof(sort) ||
            types[2].type === typeof(sort!) && _is_cpu_vector(types[3])) &&
           types[1].type <: NamedTuple && _is_cpu_array(types[3]) &&
           types[3].type <: AbstractVector && !_inactive(types[3].type)
end

# An array whose elements are neither numbers nor constant: arrays, structs...
function _holds_objects(T::TypeRef)::Bool
    _is_cpu_array(T) && !_is_value_array(T.type) || return false
    E = TypeRef(_eltype(T.type))
    return !(E.type <: Number) && !_inactive(E.type)
end
_is_scalar_position(T::TypeRef) = T.type <: Union{Integer,CartesianIndex}

# The calls on such arrays that are written as loops
function _rewritten_object_call(f::FuncRef, args::Vector{Operand}, types::TypeList)
    loop = _object_loop(f, types)
    return loop === nothing ? nothing : Expr(:call, loop.f, _raws(args)...)
end
_is_object_copy(f::FuncRef, types::TypeList)::Bool = _object_loop(f, types) !== nothing
const _OBJECT_COPIES = _functions([
    vcat, hcat, reduce, copy, reverse, permutedims, getindex, copyto!, setindex!, fill!])
function _object_loop(f::FuncRef, types::TypeList)::Union{Nothing,FuncRef}
    n = length(types)
    n > 0 && f in _OBJECT_COPIES || return nothing
    if f.f === vcat || f.f === hcat
        all(T -> _is_cpu_array(T) && T.type <: AbstractVecOrMat, types) &&
            any(_holds_objects, types) || return nothing
        return f.f === vcat ? FuncRef(_vcat_loop) : FuncRef(_hcat_loop)
    elseif f.f === reduce
        return n == 2 && types[1].type === typeof(vcat) && _holds_objects(types[2]) &&
               types[2].type <: AbstractVector{<:AbstractVector} &&
               _holds_objects(TypeRef(_eltype(types[2].type))) ?
               FuncRef(_reduce_vcat_loop) : nothing
    end
    if f.f === copyto! && n == 4
        return all(k -> _is_cpu_array(types[k]), (1, 3)) && !_inactive(types[1].type) &&
               all(k -> types[k].type <: CartesianIndices, (2, 4)) ?
               FuncRef(_copyto_loop!) : nothing
    end
    _holds_objects(types[1]) ||
        ((f.f === copyto! || f.f === fill!) && _indexed_destination(types[1])) ||
        return nothing
    if f.f === copy && n == 1
        return FuncRef(_copy_loop)
    elseif f.f === reverse && n == 1 && types[1].type <: AbstractVector
        return FuncRef(_reverse_loop)
    elseif f.f === permutedims && n == 1 && types[1].type <: AbstractVecOrMat
        return FuncRef(_permutedims_loop)
    elseif f.f === getindex && n > 1
        return all(k -> _is_scalar_position(types[k]), 2:n) ? nothing :
               FuncRef(_getindex_loop)
    elseif f.f === copyto!
        return n == 2 && _is_cpu_array(types[2]) ||
               n == 5 && _is_cpu_array(types[3]) ? FuncRef(_copyto_loop!) : nothing
    elseif f.f === setindex! && n > 2 && _is_cpu_array(types[2])
        return all(k -> _is_scalar_position(types[k]), 3:n) ? nothing :
               FuncRef(_setindex_loop!)
    elseif f.f === fill! && n == 2
        return FuncRef(_fill_loop!)
    end
    return nothing
end

#=============================================================================
 Vectors whose length changes

 `push!` and `pop!` have their own rules. The other functions compute the new content apart, then give it to the vector:
 what was recorded before still refers to the old memory, which nothing modifies any more.
=============================================================================#

"""
    _assign!(v, w)

Make `w`, a new vector that nothing else refers to, the content of `v`.
"""
@noinline function _assign!(v::Vector{T}, w::Vector{T}) where {T}
    setfield!(v, :ref, w.ref)
    setfield!(v, :size, w.size)
    return nothing
end
function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_assign!)}, ::Type,
        v::EnzymeCore.Annotation{<:Vector}, w::EnzymeCore.Annotation{<:Vector})
    old = (v.val.ref, v.val.size)
    _assign!(v.val, w.val)
    v isa EnzymeCore.Duplicated ||
        return _ER.AugmentedReturn(nothing, nothing, (old, nothing))
    dold = (v.dval.ref, v.dval.size)
    # The cotangents of the new content go to the shadow of `w`
    _assign!(v.dval, w isa EnzymeCore.Duplicated ? w.dval : make_shadow(w.val))
    return _ER.AugmentedReturn(nothing, nothing, (old, dold))
end
function _ER.reverse(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_assign!)}, ::Type, (old, dold),
        v::EnzymeCore.Annotation{<:Vector}, w::EnzymeCore.Annotation{<:Vector})
    _restore_content!(v.val, old)
    dold === nothing || _restore_content!(v.dval, dold)
    return (nothing, nothing)
end
@inline function _restore_content!(v::Vector, (ref, size))
    setfield!(v, :ref, ref)
    setfield!(v, :size, size)
    return nothing
end

function _append_loop!(v::Vector, x::AbstractArray)
    for i in 1:length(x)
        push!(v, x[i])
    end
    return v
end
_prepend_loop!(v::Vector, x::AbstractArray) = _insert_all!(v, 1, x)
_pushfirst_loop!(v::Vector, x) = _insert_loop!(v, 1, x)
function _insert_loop!(v::Vector{T}, i::Integer, x) where {T}
    n = length(v)
    1 <= i <= n + 1 || throw(BoundsError(v, i))
    w = Vector{T}(undef, n + 1)
    for k in 1:(i - 1)
        w[k] = v[k]
    end
    w[i] = x
    for k in i:n
        w[k + 1] = v[k]
    end
    _assign!(v, w)
    return v
end
function _insert_all!(v::Vector{T}, i::Integer, x::AbstractArray) where {T}
    n, m = length(v), length(x)
    w = Vector{T}(undef, n + m)
    for k in 1:(i - 1)
        w[k] = v[k]
    end
    for k in 1:m
        w[i - 1 + k] = x[k]
    end
    for k in i:n
        w[k + m] = v[k]
    end
    _assign!(v, w)
    return v
end
# `v` with only the elements at the positions `kept`
function _keep_loop!(v::Vector{T}, kept) where {T}
    w = Vector{T}(undef, length(kept))
    for k in 1:length(kept)
        w[k] = v[kept[k]]
    end
    _assign!(v, w)
    return v
end
function _kept_positions(n::Int, removed)
    keep = fill(true, n)
    for i in (removed isa AbstractVector{Bool} ? findall(removed) : removed)
        1 <= i <= n || throw(BoundsError(1:n, i))
        keep[i] = false
    end
    return findall(keep)
end
_ER.inactive(::typeof(_kept_positions), args...) = nothing
_deleteat_loop!(v::Vector, removed) = _keep_loop!(v, _kept_positions(length(v), removed))
function _popfirst_loop!(v::Vector)
    isempty(v) && throw(ArgumentError("array must be non-empty"))
    x = v[1]
    _keep_loop!(v, 2:length(v))
    return x
end
_empty_loop!(v::Vector) = _keep_loop!(v, 1:0)
function _resize_loop!(v::Vector{T}, n::Integer) where {T}
    n >= 0 || throw(ArgumentError("new length must be ≥ 0"))
    w = Vector{T}(undef, n)
    for k in 1:min(n, length(v))
        w[k] = v[k]
    end
    _assign!(v, w)
    return v
end
function _filter_loop(f::F, x::AbstractArray{T}) where {F,T}
    y = T[]
    for i in 1:length(x)
        e = x[i]
        f(e) && push!(y, e)
    end
    return y
end
function _filter_loop!(f::F, v::Vector) where {F}
    _assign!(v, _filter_loop(f, v))
    return v
end
# Only a hint
_sizehint_loop!(v::Vector, n) = v

function _rewritten_vector_change(f::FuncRef, args::Vector{Operand}, types::TypeList)
    loop = _vector_change(f, types)
    return loop === nothing ? nothing : Expr(:call, loop.f, _raws(args)...)
end
_is_vector_change(f::FuncRef, types::TypeList)::Bool = _vector_change(f, types) !== nothing
const _VECTOR_CHANGES = _functions([
    filter, filter!, popfirst!, empty!, pushfirst!, sizehint!, resize!, deleteat!, append!,
    prepend!, insert!])
function _vector_change(f::FuncRef, types::TypeList)::Union{Nothing,FuncRef}
    n = length(types)
    f in _VECTOR_CHANGES || return nothing
    if n == 2 && (f.f === filter || f.f === filter!)
        _is_cpu_array(types[2]) && !_inactive(types[2].type) || return nothing
        f.f === filter && return FuncRef(_filter_loop)
        return _is_cpu_vector(types[2]) ? FuncRef(_filter_loop!) : nothing
    end
    n > 0 && _is_cpu_array(types[1]) && _is_cpu_vector(types[1]) &&
        !_inactive(types[1].type) || return nothing
    if n == 1
        f.f === popfirst! && return FuncRef(_popfirst_loop!)
        f.f === empty! && return FuncRef(_empty_loop!)
    elseif n == 2
        f.f === pushfirst! && return FuncRef(_pushfirst_loop!)
        f.f === sizehint! && return FuncRef(_sizehint_loop!)
        f.f === resize! && types[2].type <: Integer && return FuncRef(_resize_loop!)
        f.f === deleteat! &&
            types[2].type <: Union{Integer,AbstractVector{<:Integer}} &&
            return FuncRef(_deleteat_loop!)
        _is_cpu_array(types[2]) || return nothing
        f.f === append! && return FuncRef(_append_loop!)
        f.f === prepend! && return FuncRef(_prepend_loop!)
    elseif n == 3 && f.f === insert! && types[2].type <: Integer
        return FuncRef(_insert_loop!)
    end
    return nothing
end

#=============================================================================
 Reductions of GPU arrays along some dimensions
=============================================================================#

const _DimsKw = NamedTuple{(:dims,)}
const _NamedReduction = Union{typeof(sum),typeof(prod),typeof(maximum),typeof(minimum)}
_gpu_reduce(kw::_DimsKw, f::_NamedReduction, x::AbstractArray) = f(x; kw...)
function _is_gpu_reduction(f::FuncRef, types::TypeList)::Bool
    return f.f === Core.kwcall && length(types) == 3 && types[1].type <: _DimsKw &&
           types[2].type <: _NamedReduction && Base.isconcretetype(types[3].type) &&
           is_gpu_array_type(types[3])
end
function _ER.augmented_primal(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_gpu_reduce)}, ::Type,
        kw::EnzymeCore.Annotation, f::EnzymeCore.Annotation, x::EnzymeCore.Annotation)
    y = _gpu_reduce(kw.val, f.val, x.val)
    dy = x isa EnzymeCore.Duplicated ? make_shadow(y) : nothing
    return _ER.AugmentedReturn(y, dy, (y, dy))
end
function _ER.reverse(
        ::_ER.RevConfig, ::EnzymeCore.Const{typeof(_gpu_reduce)}, ::Type, (y, dy),
        kw::EnzymeCore.Annotation, f::EnzymeCore.Annotation, x::EnzymeCore.Annotation)
    if x isa EnzymeCore.Duplicated
        _gpu_reduce_rev!(f.val, x.dval, x.val, y, dy, kw.val.dims)
        zero_shadow!(dy)
    end
    return (nothing, nothing, nothing)
end
_gpu_reduce_rev!(::typeof(sum), dx, x, y, dy, dims) = gpu_sum_rev!(dx, x, dy; dims)
_gpu_reduce_rev!(::typeof(prod), dx, x, y, dy, dims) = gpu_prod_rev!(dx, x, y, dy; dims)
function _gpu_reduce_rev!(::typeof(maximum), dx, x, y, dy, dims)
    gpu_maximum_rev!(
        dx, x, y, dy; dims)
end
function _gpu_reduce_rev!(::typeof(minimum), dx, x, y, dy, dims)
    gpu_minimum_rev!(
        dx, x, y, dy; dims)
end
