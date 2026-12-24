#=============================================================================
 Broadcasts of a function that must not be called again: it writes into memory (a counter, `rand`) or reads memory that is
 not in its arguments.

 Base runs its own broadcast once, with a kernel that gives the value and the partial derivatives of each element. The
 order and the number of the calls are then those of Base for any kind of array: dense, banded, sparse, static, on a GPU.
 The derivatives are products with the partials kept.
=============================================================================#

# The value of an element, and its partial derivatives. LinearAlgebra and SparseArrays ask whether an element is zero, to
# choose the array of the result and what it stores.
struct _Recorded{T<:Number,D<:Tuple} <: Number
    val::T
    partials::D
    unstored::Bool                 # computed from no stored element (see `_Stored`)
end
function Base.zero(::Type{_Recorded{T,D}}) where {T,D}
    _Recorded{T,D}(
        zero(T), map(zero, fieldtypes(D)), true)
end
Base.zero(r::_Recorded) = zero(typeof(r))
# A stored element that happens to be zero keeps its derivative
Base.iszero(r::_Recorded) = iszero(r.val) && (r.unstored || all(iszero, r.partials))
Base.:(==)(a::_Recorded, b::_Recorded) = a.val == b.val && a.partials == b.partials
function Base.isequal(a::_Recorded, b::_Recorded)
    isequal(a.val, b.val) &&
        isequal(a.partials, b.partials)
end
Base.transpose(r::_Recorded) = r
_recorded_value(r::_Recorded) = r.val

# An element of an array that stores only some of them. The value alone does not tell a stored zero, which may have a
# derivative, from the zero that stands for all the others.
struct _Stored{T<:Number} <: Number
    val::T
    stored::Bool
end
Base.zero(::Type{_Stored{T}}) where {T} = _Stored{T}(zero(T), false)
Base.zero(::_Stored{T}) where {T} = zero(_Stored{T})
Base.iszero(x::_Stored) = iszero(x.val)
# The elements of an `Adjoint`
Base.conj(x::_Stored{T}) where {T} = _Stored{T}(conj(x.val), x.stored)
Base.convert(::Type{_Stored{T}}, x::T) where {T<:Number} = _Stored{T}(x, true)
Base.convert(::Type{_Stored{T}}, x::_Stored{T}) where {T<:Number} = x
_Stored{T}(x::T) where {T<:Number} = _Stored{T}(x, true)
@inline _element_value(x) = x
@inline _element_value(x::_Stored) = x.val
@inline _is_stored(x) = false
@inline _is_stored(x::_Stored) = x.stored

# The banded and triangular matrices of LinearAlgebra keep all their entries, and dense arrays too
@inline _mark_stored(::_BC, args::Tuple) = any(is_gpu_array, args) ? args :
                                           map(_mark_stored, args)
@inline _mark_stored(
::_BC{<:Union{LinearAlgebra.StructuredMatrixStyle,Base.Broadcast.DefaultArrayStyle}}, args::Tuple) = args
@inline _mark_stored(a) = a
@inline _mark_stored(a::DenseArray) = a
@inline _mark_stored(a::AbstractArray{T}) where {T<:Union{AbstractFloat,Complex{<:AbstractFloat}}} = convert(
    AbstractArray{_Stored{T}}, a)

struct _RecordKernel{B,K,S<:Tuple}
    kernel::K
    seeds::S
end
@inline function (k::_RecordKernel{B})(vals::Vararg{Any,M}) where {B,M}
    r = k.kernel(map(_element_value, vals)..., k.seeds...)
    return _Recorded(_bdual_val(r), ntuple(b -> _bdual_deriv(r, b), Val(B)),
        !any(_is_stored, vals))
end

# A complex argument has two directions, its real and its imaginary part
function _n_partials(@nospecialize(T))
    T <: AbstractFloat ? 1 : T <: Complex{<:AbstractFloat} ? 2 : 0
end
# For each argument the place of its first partial, or 0
function _partial_places(@nospecialize(As))
    places, n = Int[], 0
    for T in fieldtypes(As)
        k = _n_partials(T)
        push!(places, k == 0 ? 0 : n + 1)
        n += k
    end
    return places, n
end
# With at least `Min` directions
@generated function _partial_seeds(::Type{As}, ::Val{Min}) where {As<:Tuple,Min}
    places, n = _partial_places(As)
    n = max(n, Min)
    seeds = Expr(:tuple)
    for (T, at) in zip(fieldtypes(As), places)
        at == 0 && continue
        push!(seeds.args,
            Expr(:tuple,
                (b == at ? :(one($T)) :
                 b == at + 1 && _n_partials(T) == 2 ? :($T(im)) : :(zero($T))
                for b in 1:n)...))
    end
    return :((Val($n), Val($(Tuple(at != 0 for at in places))), $seeds))
end

# A counter in a `Core.Box` has no derivative, but its type does not tell it: the plan of the function writes one there
@inline function _boxes_tangent(w::Val, f::F) where {F}
    return is_inactive_type(F) ? nothing : zero_tangent_batch(w, f)
end
@inline function _record_kernel(f::F, args::Tuple) where {F}
    As = Tuple{map(_bc_eltype, args)...}
    w, mask, seeds = _partial_seeds(As, Val(0))
    k = _batch_dual_kernel(w, f, mask)
    T = Base.promote_op(k, map(_bc_eltype, args)..., map(typeof, seeds)...)
    T <: _BatchDualResult && T !== Union{} && return _new_record_kernel(w, k, seeds)
    # The plan of a function has another form for a single direction
    w2, mask, seeds2 = _partial_seeds(As, Val(2))
    return _new_record_kernel(
        w2, _batch_plan_kernel(w2, f, _boxes_tangent(w2, f), mask, args), seeds2)
end
@inline _new_record_kernel(::Val{B}, k::K, seeds::S) where {B,K,S} = _RecordKernel{B,K,S}(
    k, seeds)

# `dest` is the array where the values will be stored, or `nothing` for a new array
@inline _run_once(::Nothing, bc::_BC) = Base.Broadcast.materialize(bc)
@inline _run_once(dest::AbstractArray, bc::_BC) = Base.Broadcast.materialize!(
    similar(dest, Base.Broadcast.combine_eltypes(bc.f, bc.args)), bc)
_broadcast_once(dest, bc) = _run_once(dest, bc)

@inline function _recorded_broadcast(dest, bc::_BC{S}) where {S}
    flat = _flatten(bc)
    records = _BC{S}(
        _record_kernel(flat.f, flat.args), _mark_stored(flat, flat.args), flat.axes)
    return _run_once(dest, _nested_like(bc, bc.args, records))
end
# LinearAlgebra gives a `Symmetric` for a function of symmetric matrices, and a full matrix for nested broadcasts
@inline function _nested_like(::_BC{S}, args::Tuple, records::_BC) where {S}
    S <: LinearAlgebra.StructuredMatrixStyle && any(a -> a isa _BC, args) || return records
    return _BC{S}(identity, (records,), records.axes)
end

# Reductions of such a function over an array of a GPU
_sum_of_values(f::F, x::AbstractArray) where {F} = sum(f.(x))
function _reduce_of_values(f::F, op::O, x::AbstractArray) where {F,O}
    mapreduce(identity, op, f.(x))
end

# Reverse mode
@inline function augmented_rule(
        ::ReverseConfig, ::typeof(_broadcast_once), (dest, bc)::Tuple{Any,_BC}, ::Tuple)
    records = _recorded_broadcast(dest, bc)
    y = _recorded_value.(records)
    return (y, make_shadow(y), records)
end
@inline function reverse_rule(::ReverseConfig, ::typeof(_broadcast_once), dy, records,
        args::Tuple{Any,Any}, shadows::Tuple)
    dy === nothing && return (nothing, nothing)
    bc, sh = args[2], shadows[2]
    sh === nothing || _pull_records!(
        _flatten_bc_shadows(sh, bc), _natural(dy), records, _flatten(bc).args)
    return (nothing, nothing)
end
@inline @generated function _pull_records!(
        dargs::Tuple, dy, records, args::A) where {A<:Tuple}
    places, _ = _partial_places(Tuple{map(_bc_eltype_type, fieldtypes(A))...})
    return Expr(:block,
        (:(_pull_record!(getfield(dargs, $i), dy, records,
             _PullPartial{$at,$(_n_partials(_bc_eltype_type(fieldtype(A, i))))}()))
        for (i, at) in enumerate(places) if at != 0)..., :nothing)
end
struct _PullPartial{At,N} end
@inline (::_PullPartial)(::Nothing, r) = nothing
@inline (::_PullPartial{At,1})(dy::Number, r::_Recorded) where {At} = real(conj(dy) *
                                                                           r.partials[At])
@inline (::_PullPartial{At,2})(dy::Number, r::_Recorded) where {At} = Complex(
    real(conj(dy) * r.partials[At]), real(conj(dy) * r.partials[At + 1]))
@inline _pull_record!(::Nothing, dy, records, k) = nothing
@inline function _pull_record!(dx::AbstractArray, dy, records, k::K) where {K}
    dval = k.(dy, records)
    dx isa PartialMatrix ? _accumulate_broadcast!(dx, dval) : unbroadcast_add!(dx, dval)
    return nothing
end
@inline function _pull_record!(dx::Base.RefValue, dy, records, k::K) where {K}
    dval = k.(dy, records)
    dx[] = dx[] isa Tuple ? unbroadcast_tuple(dx[], dval) : dx[] + unbroadcast_scalar(dval)
    return nothing
end

# Forward mode
struct _PushPartials{Places} end
@inline @generated function (::_PushPartials{Places})(
        r::_Recorded{T}, ds::Vararg{Any,N}) where {Places,T,N}
    ex = :(zero(T))
    for (i, (at, n)) in enumerate(Places)
        d = :(getfield(ds, $i))
        ex = n == 1 ? :($ex + r.partials[$at] * $d) :
             :($ex + r.partials[$at] * real($d) + r.partials[$(at + 1)] * imag($d))
    end
    return Expr(:block, Expr(:meta, :inline), :(convert(T, $ex)))
end
@generated function _push_kernel(args::A, ds::D) where {A<:Tuple,D<:Tuple}
    places, _ = _partial_places(Tuple{map(_bc_eltype_type, fieldtypes(A))...})
    return _PushPartials{Tuple((places[i], _n_partials(_bc_eltype_type(fieldtype(A, i))))
    for i in eachindex(places) if fieldtype(D, i) !== Nothing)}()
end
@inline function _push_records(y, records, args::Tuple, ds::Tuple)
    _all_nothing(ds) && return nothing
    return to_tangent(y, _push_kernel(args, ds).(records, _drop_nothing(ds)...))
end
@inline function forward_rule(::typeof(_broadcast_once), xs::Tuple{Any,_BC}, dxs::Tuple)
    dest, bc = xs
    d = dxs[2]
    d === nothing && return (_run_once(dest, bc), nothing)
    records = _recorded_broadcast(dest, bc)
    y = _recorded_value.(records)
    return (y,
        _push_records(y, records, _flatten(bc).args,
            _flat_tangents(bc.args, _bc_args_tangent(bc, d))))
end
@inline function forward_rule(
        w::Val{B}, ::typeof(_broadcast_once), xs::Tuple{Any,_BC}, dxs::Tuple) where {B}
    dest, bc = xs
    d = dxs[2]
    d === nothing && return (_run_once(dest, bc), nothing)
    records = _recorded_broadcast(dest, bc)
    y, args = _recorded_value.(records), _flatten(bc).args
    dys = ntuple(w) do b
        db = _lane(d, b)
        _push_records(y, records, args, _flat_tangents(bc.args, _bc_args_tangent(bc, db)))
    end
    return (y, first(dys) === nothing ? nothing : TangentBatch(dys))
end
