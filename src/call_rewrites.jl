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

# Type of the elements that `map` gives to its result
_map_eltype(f::F, Ts...) where {F} = Base.promote_typejoin_union(Base.promote_op(f, Ts...))
function _map_loop(f::F, x::AbstractArray) where {F}
    y = Array{_map_eltype(f, eltype(x))}(undef, size(x))
    for i in 1:length(x)
        y[i] = f(x[i])
    end
    return y
end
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

function _sum_loop(f::F, x::AbstractArray) where {F}
    n = length(x)
    T = Base.promote_op(f, eltype(x))
    s = zero(T)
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
        s_mid = zero(T)
        for j in 1:n_mid
            mid_start = outer_start + (j - 1) * _SUM_INNER_BLOCK
            mid_end = min(mid_start + _SUM_INNER_BLOCK, outer_end)
            s_in = zero(T)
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
            s = zero(T)
            n_outer = cld(n, _SUM_OUTER_BLOCK)
            for k in 1:n_outer
                outer_start = (k - 1) * _SUM_OUTER_BLOCK
                outer_end = min(outer_start + _SUM_OUTER_BLOCK, n)
                n_mid = cld(outer_end - outer_start, _SUM_INNER_BLOCK)
                s_mid = zero(T)
                for j in 1:n_mid
                    mid_start = outer_start + (j - 1) * _SUM_INNER_BLOCK
                    mid_end = min(mid_start + _SUM_INNER_BLOCK, outer_end)
                    s_in = zero(T)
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
    v = f(x[1])
    for i in 2:n
        v = op(v, f(x[i]))
    end
    return v
end

# ---------------------------------------------------------------------------
# B3/MAIN-15 (arbitrage parent « reset mapreduce — boucles IRS génériques ») :
# redirection de l'appel PUBLIC `Base.mapreduce` vers des boucles Julia
# ordinaires, séquentielles, diferenciées nativement par IRDiff — sur le modèle
# de l'override Enzyme (`override_bc_mapreduceimpl` est une simple boucle
# séquentielle qui ne reproduit PAS l'arbre pairwise de Base), intégrée au
# niveau IRS/IRStructurizer uniquement : aucun LLVM IR, codegen ou intrinsèque
# de plus bas niveau, aucune pile `Any` manuelle ni tape adjoint écrit à la main.
#
# Point d'intégration : l'appel public `mapreduce` (3 arguments, et la forme
# `kwcall` avec `init`), dans `_rewritten_call` (pipeline REVERSE,
# `rewrite_calls!` via `_capture_reverse`, src/compile.jl) et dans
# `_rewrite_forward_block!` (pipeline FORWARD, src/forward.jl). Remonter à
# l'appel public plutôt que `mapreduce_impl` couvre les DEUX familles :
# les `AbstractArray` (qui passent par `_mapreduce`/`mapreduce_impl`) ET les
# itérateurs quelconques (générateurs, tuples, itérateurs custom,
# `Iterators.product`…) qui passent par `mapfoldl` et ne rencontrent jamais
# `mapreduce_impl`. Garde anti-récursion : les corps ci-dessous n'appellent
# jamais `mapreduce`/`_mapreduce`/`mapreduce_impl`/`mapfoldl`, donc la
# redirection ne peut pas se ré-appliquer à elle-même.
#
# Deux chemins (dispatch Julia ordinaire) :
# - `AbstractArray` CPU `IndexLinear` : boucle d'indices séquentielle sur
#   `LinearIndices(A)` — respecte les axes (y compris décalés) et l'indexation
#   linéaire définie pour tout `AbstractArray` ; pas d'hypothèse `1:length`.
#   `IndexCartesian` délègue au chemin itérateur, comme `Base._mapreduce`.
# - itérateur quelconque : boucle sur `iterate`/`Iterators.rest`, sans exiger
#   `length`, `getindex` ni `axes`. `Tuple`/`NamedTuple` sont exclus de la
#   redirection (chemin natif Base `afoldl` conservé — voir la garde
#   `_is_mapreduce_redirectable`) ; générateurs, itérateurs custom,
#   `Iterators.product`, Dict, etc. prennent ce chemin.
#
# Sémantiques Base conservées (Julia 1.13, reduce.jl / reducedim.jl) :
# - vide sans `init` : `Base.mapreduce_empty_iter` (IteratorEltype/eltype,
#   spécialisations `identity`/`abs`/`abs2` de `mapreduce_empty`, ArgumentError
#   d'eltype inconnu) ;
# - singleton : `Base.mapreduce_first(f, op, a1)` (= `reduce_first(op, f(a1))`) ;
# - `init` : utilisé exactement une fois, au début (`v = op(init, f(y1))`),
#   retourné tel quel pour une collection vide — comme `Base._mapreduce_dim`
#   (tableaux) et `Base.mapfoldl` (itérateurs).
#
# ORDRE DE CALCUL : cette redirection est séquentielle. Base peut utiliser un
# arbre pairwise sur les grandes collections : l'ordre et les derniers bits
# peuvent donc différer. Conformément à l'arbitrage parent, on valide la justesse
# numérique et les dérivées, sans exigence générale bit-à-bit avec Base.
#
# Signatures NON couvertes par cette redirection (comportement Base natif
# conservé, listé plutôt que prétendu universel) : `dims` (y compris `dims=:`
# en forme kwcall), entrées multiples `mapreduce(f, op, itr, itrs...)`,
# `mapreduce(f, op, ::Number)` (méthode Base dédiée), `Tuple`/`NamedTuple`
# (chemin natif `afoldl`, non reproduit), `SkipMissing`, et tout itérateur dont
# le protocole `iterate` n'est pas diferenciable nativement (blocker documenté
# au cas par cas, pas de garde spécifique à un MWE).
# GPU : exclu par les gardes (règles GPU existantes inchangées, pas d'indexage
# scalaire interdit).

# Garde : collection rédirigeable — `AbstractArray` concret CPU (GPU exclu), ou
# tout autre type concret non `Number` implémentant le protocole `iterate`.
# `Tuple`/`NamedTuple` sont EXCLUS : Base a un chemin dédié (`_foldl_impl` →
# `afoldl`, déroulé jusqu'à 32 éléments) que cette redirection ne reproduit pas
# (règle parent : pas de déroulage massif), et le chemin natif de main y est déjà
# correct — les rediriger ne gagnerait rien et ralentirait le forward.
function _is_mapreduce_redirectable(T::TypeRef)::Bool
    T.type isa DataType || return false
    Base.isconcretetype(T.type) || return false
    T.type <: Number && return false  # `mapreduce(f, op, ::Number)` : méthode Base dédiée
    T.type <: Union{Tuple,NamedTuple} && return false  # chemin natif Base (afoldl), voir ci-dessus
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
    R = Base.promote_op(op, I, Base.promote_op(f, eltype(x)))
    v = convert(R, kw.init)
    if (op === Base.:+ || op === Base.add_sum) && length(x) > _SUM_INNER_BLOCK &&
       R <: Number && Base.isconcretetype(R)
        return op(v, _mapreduce_loop(f, op, x))
    end
    for i in 1:length(x)
        v = op(v, f(x[i]))
    end
    return v
end
function _reduce_loop(kw::@NamedTuple{dims::D}, ::typeof(mapreduce), f::F, op::O,
        x::AbstractArray{T,N}) where {D,F,O,T,N}
    kw.dims isa Colon && return _mapreduce_loop(f, op, x)
    dims = kw.dims
    reduced = ntuple(d -> d in dims, Val(N))
    isempty(x) &&
        throw(ArgumentError("IRDiff reverse mode does not support reductions of empty arrays"))
    R = Base.promote_op(f, T)
    y = Array{R}(undef, ntuple(d -> reduced[d] ? 1 : size(x, d), Val(N)))
    if all(reduced)
        y[1] = _mapreduce_loop(f, op, x)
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

# `sum(f, v)` for a vector of arrays, where `f` gives numbers
function _is_sum_over_arrays(F::TypeRef, T::TypeRef)::Bool
    T.type isa DataType && T.type <: Array &&
        _activity(_eltype(T.type)) in (ACT_DUPLICATED, ACT_MIXED) ||
        return false
    F.type isa DataType && isdefined(F.type, :instance) || return false
    R = TypeRef(_promote_op(F.type.instance, _eltype(T.type)))
    return R.type isa DataType && R.type <: Number && Base.isconcretetype(R.type)
end

# `sum(f, x)` over numbers: the rule of ChainRules prepares one gradient per element, which forward mode cannot
# differentiate. That of `sum(abs2, x)` does not.
function _is_mapped_sum(F::TypeRef, T::TypeRef)::Bool
    F.type <: Union{typeof(abs2),Type} && return false
    Base.isconcretetype(F.type) || return false
    E = TypeRef(_eltype(T.type))
    (T.type <: AbstractUnitRange{Int} || _is_number(E, TypeRef(Union{}))) &&
        Base.isconcretetype(E.type) || return false
    R = TypeRef(_return_type(Tuple{F.type,E.type}))
    return _is_number(R, TypeRef(Union{})) && Base.isconcretetype(R.type)
end

function _is_active_function(T::TypeRef)
    T.type isa DataType && !isdefined(T.type, :instance) &&
        !(T.type <: Union{Type,Core.OpaqueClosure,MistyClosure}) &&
        _activity(T.type) != ACT_CONST
end

function _is_active_ref(@nospecialize(T))
    T isa DataType && T <: Base.RefValue && Base.isconcretetype(T) &&
        _activity(_eltype(T)) in (ACT_DUPLICATED, ACT_MIXED)
end

# Whether a broadcast applies a function that has a derivative of its own
function _has_active_function(T::TypeRef)::Bool
    T.type isa DataType && T.type <: Base.Broadcast.Broadcasted &&
        length(_params(T.type)) == 4 ||
        return false
    ps = _params(T.type)
    F, A = TypeRef(ps[3]), TypeRef(ps[4])
    _is_active_function(F) && return true
    # `getindex.(Ref(x), 1:n)`: each call takes a whole array
    A.type isa DataType && any(_is_active_ref, _params(A.type)) && return true
    # The rules for broadcasts only know arrays of numbers
    A.type isa DataType && any(_holds_objects, _type_params(A)) && return true
    return A.type isa DataType && any(_has_active_function, _type_params(A))
end

# Whether the elements of a broadcast hold several numbers: tuples, static arrays, dual numbers made from floats...
function _has_struct_elements(T::TypeRef, numbers::TypeRef)::Bool
    T.type isa DataType &&
        T.type <: Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle} ||
        return false
    R = TypeRef(infer_return_type(FuncRef(Base.Broadcast.materialize), Tuple{T.type}))
    E = if R.type isa DataType && R.type <: AbstractArray
        TypeRef(_eltype(R.type))
    elseif T.type <: Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle{0}}
        # A broadcast over scalars returns the element itself, not a zero-dimensional array.
        R
    else
        return false
    end
    return Base.isconcretetype(E.type) && _activity(E.type) != ACT_CONST &&
           !_is_number(E, numbers)
end

function _is_array_broadcast(T::TypeRef)
    T.type isa DataType && !_type_contains_gpu(T) &&
        T.type <: Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle}
end

# A dense CPU array of numbers
function _is_plain_array(T::TypeRef)
    T.type isa DataType && T.type <: DenseArray{<:Number} && !is_gpu_array_type(T)
end

# A dense CPU array of structs holding numbers
function _is_struct_array(T::TypeRef, numbers::TypeRef)
    T.type isa DataType && T.type <: DenseArray &&
        !is_gpu_array_type(T) && _holds_structs(T, numbers)
end

function _rewritten_call(
        f::FuncRef, args::Vector{Operand}, types::TypeList,
        numbers::TypeRef)::Union{Nothing,Expr}
    n = length(args)
    if n > 0
        new = _rewritten_vector_change(f, args, types)
        new === nothing && (new = _rewritten_object_call(f, args, types))
        new === nothing || return new
    end
    if f.f === Base.Broadcast.materialize && n == 1 &&
       types[1].type <: Base.Broadcast.Broadcasted{Base.Broadcast.DefaultArrayStyle{1},
           Nothing,<:Any,<:Tuple{AbstractVector,AbstractVector}} &&
       _has_value_array(types[1]) && !_type_contains_gpu(types[1])
        return Expr(:call, _value_vector_broadcast, _raw(args[1]))
    elseif f.f === Base.Broadcast.materialize && n == 1 &&
           (_has_active_function(types[1]) || _has_struct_elements(types[1], numbers))
        return Expr(:call, _broadcast_loop, _raws(args)...)
    elseif _is_gpu_reduction(f, types)
        return Expr(:call, _gpu_reduce, _raws(args)...)
    elseif _is_sort_call(f, types)
        return Expr(:call, _sort_loop, _raws(args)...)
    elseif f.f === Core.kwcall && n in (3, 4, 5) && _is_plain_array(types[end]) &&
           types[1].type <: Union{NamedTuple{(:dims,)},NamedTuple{(:init,)}} &&
           hasmethod(_reduce_loop, Tuple{_raw_types(types)...})
        return Expr(:call, _reduce_loop, _raws(args)...)
    elseif f.f === Base.map && n in (2, 3) &&
           all(T -> _is_plain_array(T) || _is_struct_array(T, numbers), types[2:end])
        return Expr(:call, _map_loop, _raws(args)...)
    elseif f.f === Base.map! && n >= 3 && is_gpu_array_type(types[2])
        return Expr(:call, _map_broadcast!, _raws(args)...)
    elseif f.f === Base.sum && n == 2 &&
           (_is_struct_array(types[2], numbers) ||
            (types[2].type <: AbstractUnitRange{Int} && _is_active_function(types[1]) &&
             _is_mapped_sum(types[1], types[2])) ||
            _is_sum_over_arrays(types[1], types[2]) ||
            _is_plain_array(types[2]) &&
            (_is_active_function(types[1]) || _is_mapped_sum(types[1], types[2])))
        return Expr(:call, _sum_loop, _raws(args)...)
    elseif (f.f === (*) || f.f === LinearAlgebra.dot) && n == 2 &&
           any(T -> _is_struct_array(T, numbers), types) &&
           all((T) -> T.type isa DataType && T.type <: StridedVecOrMat{<:Real}, types)
        if f.f === LinearAlgebra.dot
            return Expr(:call, _dot_loop, _raws(args)...)
        elseif types[1].type <: AbstractMatrix
            return Expr(:call, _matmul_loop, _raws(args)...)
        end
    elseif f.f === Base.mapreduce && n == 3 && _is_mapreduce_redirectable(types[3])
        # B3/MAIN-15 (arbitrage parent « reset mapreduce ») : redirect the public
        # call to IRDiff's own sequential loops (see the note above
        # `_irc_mapreduce`), covering both CPU AbstractArray and any iterable.
        return Expr(:call, _irc_mapreduce, _raws(args)...)
    elseif f.f === Core.kwcall && n == 5 && types[1].type <: NamedTuple{(:init,)} &&
           types[2].type === typeof(Base.mapreduce) && _is_mapreduce_redirectable(types[5])
        # `mapreduce(f, op, itr; init=v)` : same redirect, with Base init semantics
        # (used exactly once, at the start; returned as-is for empty collections).
        # Placed after the pre-existing `_reduce_loop` kwcall branch, which keeps
        # serving plain arrays (and sum/prod/reduce) unchanged.
        return Expr(:call, _irc_mapreduce_init,
            _raw(args[1]), _raw(args[3]), _raw(args[4]), _raw(args[5]))
    end
    return nothing
end

# `F.factors`: the rules of ChainRules for `getproperty` are only about the computed properties (`F.L`...)
function _is_stored_field(T::TypeRef, @nospecialize(name))::Bool
    name isa QuoteNode && (name = name.value)
    return name isa Symbol && T.type isa DataType &&
           T.type <: LinearAlgebra.Factorization &&
           parentmodule(T.type) === LinearAlgebra && hasfield(T.type, name)
end

# Numbers next to ordinary arrays, in a concatenation
function _mixes_numbers(types::TypeList)
    any(T -> T.type <: Number, types) &&
        all(T -> Base.isconcretetype(T.type) && (T.type <: Number || _is_plain_array(T)),
            types)
end

# In `f(a, b, xs...)`, Julia puts `a` and `b` in a `SimpleVector`, whose type says nothing of what it holds
function _rewrite_splats!(sci::StructuredIRCode, arg_types::TypeList)
    ssa_types = TypeMap()
    _collect_ssa_types!(ssa_types, sci.entry)
    return _rewrite_splats!(sci.entry, arg_types, ssa_types)
end
function _rewrite_splats!(
        block::Block, arg_types::TypeList, ssa_types::TypeMap)
    for inst in collect(instructions(block))
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            _walk_child_blocks(b -> _rewrite_splats!(b, arg_types, ssa_types), stmt)
            continue
        end
        call = _extract_call(stmt)
        f, args = call.fn, call.args
        f.f === Core._apply_iterate || continue
        new = copy(args)
        for (i, a) in enumerate(args)
            _raw(a) isa SSAValue || continue
            haskey(block.body, _id(a)) || continue
            call = _extract_call(_statement(block.body[_id(a)].stmt))
            g, vals = call.fn, call.args
            g.f === Core.svec || continue
            T = TypeRef(Tuple{_raw_types(_map_types(
                (v) -> widen_type(_orig_type(v, arg_types, ssa_types).type),
                vals))...})
            t = IRStructurizer.insert_before!(
                block, inst, Expr(:call, Core.tuple, _raws(vals)...), T.type)
            ssa_types[t.ssa_idx] = T.type
            new[i] = Operand(SSAValue(t.ssa_idx))
        end
        block.body[inst.ssa_idx] = (;
            stmt = Expr(:call, Core._apply_iterate, _raws(new)...))
    end
    return nothing
end

# `Core._apply_iterate(iterate, f, args...)` applies `f` to the concatenation of the
# iterations of `args`. When the callee is statically known and every applied argument is
# a tuple built in this block from known elements, the call is exactly the direct call
# `f(elements...)`: rewrite it so that the reverse pass differentiates the callee's own
# code instead of refusing the indirect call (B3/MAIN-14: an n-ary `+` chain lowers to
# `_apply_iterate(iterate, afoldl, ...)` once Julia's inlining limit is reached, and the
# reverse lost-derivative guard refuses that indirect call even though callee and
# arguments are entirely static). Anything less static is left untouched, so the guard
# keep refusing genuinely dynamic calls.
function _rewrite_static_apply!(block::Block)
    for inst in collect(instructions(block))
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            _walk_child_blocks(_rewrite_static_apply!, stmt)
            continue
        end
        stmt isa Expr && stmt.head === :call || continue
        call = _extract_call(stmt)
        call.fn.f === Core._apply_iterate || continue
        args = call.args
        length(args) >= 3 || continue
        _resolve_fn_obj(_raw(args[1])).f === Base.iterate || continue
        _resolve_fn_obj(_raw(args[2])).f === nothing && continue
        flat = Operand[]
        static = true
        for a in args[3:end]
            elems = _static_tuple_elements(block, a)
            if elems === nothing
                static = false
                break
            end
            append!(flat, elems)
        end
        static || continue
        block.body[inst.ssa_idx] = (;
            stmt = Expr(:call, _raw(args[2]), _raws(flat)...))
    end
    return nothing
end

# The elements of a tuple built in this block by a `Core.tuple` call, or `nothing` when
# `a` is not such a tuple (argument, phi, partially unknown, ...): only then is the
# iteration of `a` statically known.
function _static_tuple_elements(block::Block, a::Operand)
    _raw(a) isa SSAValue || return nothing
    haskey(block.body, _id(a)) || return nothing
    st = _statement(block.body[_id(a)].stmt)
    st isa Expr && st.head === :call || return nothing
    call = _extract_call(st)
    call.fn.f === Core.tuple || return nothing
    return call.args
end

function rewrite_calls!(
        sci::StructuredIRCode, arg_types::TypeList, numbers::TypeRef, verify::Bool = true)
    # Reverse over forward reuses the already differentiated structured body.
    differentiated = !isempty(arg_types) && arg_types[1].type <: _ForwardClosure
    _rewrite_splats!(sci, arg_types)
    # B3/MAIN-14: turn fully static `_apply_iterate` calls into direct calls (see below).
    _rewrite_static_apply!(sci.entry)
    verify && _verify_structured_ir(sci, differentiated)
    ssa_types = TypeMap()
    _collect_ssa_types!(ssa_types, sci.entry)
    if numbers.type !== Union{}
        _rewrite_number_calls!(sci.entry, arg_types, ssa_types, numbers)
        verify && _verify_structured_ir(sci, differentiated)
    end
    _rewrite_calls!(sci.entry, arg_types, ssa_types, numbers)
    verify && _verify_structured_ir(sci, differentiated)
    return sci
end

# Calls on dual numbers: conversions that do nothing are removed, and the constants are converted to the type of
# the dual numbers, so that the rules see a single type.
function _rewrite_number_calls!(
        block::Block, arg_types::TypeList, ssa_types::TypeMap, numbers::TypeRef)
    for inst in collect(instructions(block))
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            for b in _child_blocks(stmt)
                _rewrite_number_calls!(b, arg_types, ssa_types, numbers)
            end
            continue
        end
        call = _extract_call(stmt)
        f, args = call.fn, call.args
        f.f === nothing && continue
        types = _map_types(
            (a) -> _orig_type(a, arg_types, ssa_types).type, args)
        k = findfirst(T -> T.type isa DataType && T.type <: numbers.type, types)
        k === nothing && continue
        T = types[k]
        R = _result_type(inst)
        new = if R.type === T.type && k == length(args) &&
                 (f.f === convert || f.f === float || f.f === real || f.f === T.type ||
                  (f.f === copy && k == 1 && isbitstype(T.type)))
            args[k]
        elseif f.f === Base.literal_pow && length(args) == 3 && types[3].type <: Val
            Expr(:call, ^, _raw(args[2]), _params(types[3].type)[1])
        elseif has_primitive_rule(f, types) && all(T -> T.type <: Real, types)
            new_args = Operand[a for a in args]
            for (i, a) in enumerate(args)
                (types[i].type === T.type ||
                 (f.f === (^) && i == 2 && types[i].type <: Integer)) &&
                    continue
                if _raw(a) isa Number
                    new_args[i] = Operand(_convert(T.type, _raw(a)))
                    continue
                end
                c = IRStructurizer.insert_before!(
                    block, inst, Expr(:call, convert, T.type, _raw(a)), T.type)
                ssa_types[c.ssa_idx] = T.type
                new_args[i] = Operand(SSAValue(c.ssa_idx))
            end
            Expr(:call, f.f, _raws(new_args)...)
        else
            continue
        end
        _replace_statement!(block, inst.ssa_idx, new)
    end
    return nothing
end

# hcat(xs...) and reduce(hcat, xs) differ for empty xs. A new vector
# with a positive literal length stays nonempty if its only other uses
# read fields (notably the memory reference used to fill the literal).
function _nonempty_splat(block::Block, xs::Operand)
    _raw(xs) isa SSAValue && haskey(block.body, _id(xs)) || return false
    st = _statement(block.body[_id(xs)].stmt)
    st isa Expr && st.head === :new || return false
    st.args[end] isa Tuple{Int} || return false
    dims = st.args[end]::Tuple{Int}
    dims[1] > 0 || return false
    key = _ir_key(xs)
    uses = 1
    for b in IRStructurizer.eachblock(block), inst in instructions(b)
        call = _extract_call(_statement(inst))
        if call.fn.f === Core.getfield && _ir_key(call.args[1]) === key
            uses += 1
        end
    end
    return uses == _count_uses(block, key)
end

function _rewrite_calls!(
        block::Block, arg_types::TypeList, ssa_types::TypeMap, numbers::TypeRef)
    for inst in collect(instructions(block))
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            for b in _child_blocks(stmt)
                _rewrite_calls!(b, arg_types, ssa_types, numbers)
            end
            continue
        end
        call = _extract_call(stmt)
        f, callee, args = call.fn, call.callee, call.args
        _raw(callee) === nothing && continue
        if f.f === nothing
            # An argument whose type is the one of a function
            T = _orig_type(callee, arg_types, ssa_types)
            T.type isa DataType && Base.issingletontype(T.type) &&
                (f = FuncRef(T.type.instance))
        end
        new = if f.f === _mapslices_body
            _rewrite_mapslices(block, inst, ssa_types, args,
                _map_types(
                    a -> _orig_type(a, arg_types, ssa_types).type, args))
        elseif f.f === Core._apply_iterate && length(args) == 3 &&
               _resolve_fn_obj(_raw(args[1])).f === iterate &&
               _resolve_fn_obj(_raw(args[2])).f === hcat &&
               (T = _orig_type(args[3], arg_types, ssa_types)).type <:
               Vector{<:VecOrMat{<:Number}} && Base.isconcretetype(_eltype(T.type))
            static = _nonempty_splat(block, args[3])
            splat_matrix = TypeRef(Matrix{_eltype(_eltype(T.type))})
            splat_result = TypeRef(static ? splat_matrix.type :
                                   Union{splat_matrix.type,Vector{Any}})
            block.body[inst.ssa_idx] = NamedTuple{(:type,),Tuple{Any}}((splat_result.type,))
            ssa_types[inst.ssa_idx] = splat_result.type
            static ? Expr(:call, reduce, hcat, _raw(args[3])) :
            Expr(:call, _splat_hcat, _raw(args[3]))
        elseif f.f !== nothing &&
               (c = _rewritten_dict_call(f, args,
            _map_types(
                (a) -> widen_type(_orig_type(a, arg_types, ssa_types).type),
                args),
            _result_type(inst))) !== nothing
            c
        elseif f.f !== nothing &&
               (c = _rewritten_qr_call(f, args,
            _map_types(
                (a) -> widen_type(_orig_type(a, arg_types, ssa_types).type),
                args))) !== nothing
            c
        elseif f.f !== nothing &&
               (c = _rewritten_float_part(f, args,
            _map_types(
                (a) -> widen_type(_orig_type(a, arg_types, ssa_types).type),
                args))) !== nothing
            c
        elseif f.f === nothing
            T = _orig_type(callee, arg_types, ssa_types)
            if T.type isa DataType && Base.isconcretetype(T.type) &&
               !(T.type <: Union{Type,Core.OpaqueClosure,MistyClosure})
                Expr(:call, _call_value, _raw(callee), _raws(args)...)
            else
                nothing
            end
        elseif (f.f === (\) || f.f === LinearAlgebra.ldiv!) && length(args) == 2 &&
               _orig_type(args[1], arg_types, ssa_types).type <: _RealSolveLHS &&
               _orig_type(args[2], arg_types, ssa_types).type <: _RealVecOrMat
            Expr(:call, f.f === (\) ? _solve : _solve!, _raws(args)...)
        elseif f.f === (\) && length(args) == 2 &&
               _orig_type(args[1], arg_types, ssa_types).type <: _RealSolveLHS &&
               _orig_type(args[2], arg_types, ssa_types).type <: AbstractVecOrMat{<:Real}
            # A range or an array of integers: the same solve, with a dense copy of the right-hand side
            Expr(:call, _solve_copy, _raws(args)...)
        elseif f.f === (\) && length(args) == 2 &&
               _is_dense_solve(_orig_type(args[1], arg_types, ssa_types),
                   _orig_type(args[2], arg_types, ssa_types))
            Expr(:call, _solve_dense, _raws(args)...)
        elseif f.f === (/) && length(args) == 2 &&
               _is_dense_rsolve(_orig_type(args[1], arg_types, ssa_types),
                   _orig_type(args[2], arg_types, ssa_types))
            Expr(:call, _rsolve_dense, _raws(args)...)
        elseif (f.f === (/) || f.f === LinearAlgebra.rdiv!) && length(args) == 2 &&
               _orig_type(args[1], arg_types, ssa_types).type <: _RealMat &&
               _orig_type(args[2], arg_types, ssa_types).type <: _RealTriMat
            Expr(:call, f.f === (/) ? _rsolve : _rsolve!, _raws(args)...)
        elseif _is_nary_operation(f, length(args)) &&
               all(a -> _orig_type(a, arg_types, ssa_types).type <: Real, args)
            R = _result_type(inst)
            acc = args[1]
            for a in args[2:(end - 1)]
                acc = Operand(SSAValue(IRStructurizer.insert_before!(
                    block, inst, Expr(:call, f.f, _raw(acc), _raw(a)), R.type).ssa_idx))
            end
            Expr(:call, f.f, _raw(acc), _raw(args[end]))
        elseif (f.f === vcat || f.f === hcat) &&
               _mixes_numbers(_map_types(
            (a) -> _orig_type(a, arg_types, ssa_types).type, args))
            # The rule of ChainRules for numbers catches exceptions, which derivatives of higher order cannot
            new_args = Operand[a for a in args]
            for (i, a) in enumerate(args)
                N = _orig_type(a, arg_types, ssa_types)
                N.type <: Number || continue
                v = IRStructurizer.insert_before!(
                    block, inst, Expr(:call, Base.fill, _raw(a), 1), Vector{N.type})
                ssa_types[v.ssa_idx] = Vector{N.type}
                new_args[i] = Operand(SSAValue(v.ssa_idx))
            end
            Expr(:call, f.f, _raws(new_args)...)
        elseif f.f === hvcat && length(args) >= 2 &&
               _orig_type(args[1], arg_types, ssa_types).type <: Tuple{Vararg{Int}} &&
               all(a -> _orig_type(a, arg_types, ssa_types).type <: Number, args[2:end])
            Expr(:call, _hvcat_loop, _raws(args)...)
        elseif f.f === Base.getproperty && length(args) == 2 &&
               _is_stored_field(_orig_type(args[1], arg_types, ssa_types), _raw(args[2]))
            Expr(:call, getfield, _raws(args)...)
        elseif f.f === inv && length(args) == 1 &&
               _orig_type(args[1], arg_types, ssa_types).type <: _RealMat
            Expr(:call, _dense_inv, _raw(args[1]))
        elseif f.f === LinearAlgebra.logdet && length(args) == 1 &&
               _orig_type(args[1], arg_types, ssa_types).type <:
               Union{_RealMat,_RealSymmetricMatrix}
            Expr(:call, _logdet, _raw(args[1]))
        elseif f.f === LinearAlgebra.cholesky && length(args) == 1
            # ChainRules only has rules for the calls with an explicit pivot
            Expr(:call, f.f, _raw(args[1]), LinearAlgebra.NoPivot())
        elseif f.f === LinearAlgebra.lu && length(args) == 1 &&
               _orig_type(args[1], arg_types, ssa_types).type <: StridedMatrix
            Expr(:call, f.f, _raw(args[1]), LinearAlgebra.RowMaximum())
        elseif f.f === Base.Broadcast.materialize! && length(args) == 2 &&
               _indexed_destination(_orig_type(args[1], arg_types, ssa_types)) &&
               _orig_type(args[2], arg_types, ssa_types).type <: Base.Broadcast.Broadcasted
            Expr(:call, _indexed_broadcast!, _raws(args)...)
        elseif f.f === Base.Broadcast.materialize! && length(args) == 2 &&
               (_has_active_function(_orig_type(args[2], arg_types, ssa_types)) ||
                _has_struct_elements(_orig_type(args[2], arg_types, ssa_types), numbers))
            # Compute the values first, then store them
            T = _orig_type(args[2], arg_types, ssa_types)
            R = TypeRef(widen_type(infer_return_type(
                FuncRef(_broadcast_loop), Tuple{T.type})))
            vals = IRStructurizer.insert_before!(
                block, inst, Expr(:call, _broadcast_loop, _raw(args[2])), R.type)
            src = SSAValue(vals.ssa_idx)
            store = _holds_objects(_orig_type(args[1], arg_types, ssa_types)) ?
                    _store_loop! : Base.Broadcast.materialize!
            Expr(:call, store, _raw(args[1]), src)
        elseif f.f === Base.mapreduce && length(args) == 3 &&
               _is_array_broadcast(_orig_type(args[3], arg_types, ssa_types))
            T = _orig_type(args[3], arg_types, ssa_types)
            fill = _has_struct_elements(T, numbers) || _has_active_function(T) ?
                   _broadcast_loop : Base.Broadcast.materialize
            R = TypeRef(widen_type(infer_return_type(FuncRef(fill), Tuple{T.type})))
            vals = IRStructurizer.insert_before!(
                block, inst, Expr(:call, fill, _raw(args[3])), R.type)
            Expr(:call, _mapreduce_loop, _raw(args[1]),
                _raw(args[2]), SSAValue(vals.ssa_idx))
        elseif f.f === sizehint! && length(args) == 2 && _result_type(inst).type === Any &&
               _is_cpu_vector(_orig_type(args[1], arg_types, ssa_types))
            # The forward rule can leave the result untyped. A capacity
            # hint returns its input and does not change any entries.
            R = _orig_type(args[1], arg_types, ssa_types)
            block.body[inst.ssa_idx] = NamedTuple{(:type,),Tuple{Any}}((R.type,))
            ssa_types[inst.ssa_idx] = R.type
            args[1]
        elseif f.f === push! && length(args) == 2 &&
               _is_cpu_vector(_orig_type(args[1], arg_types, ssa_types))
            E = TypeRef(_eltype(_orig_type(args[1], arg_types, ssa_types).type))
            x = args[2]
            if !(_orig_type(x, arg_types, ssa_types).type <: E.type)
                x = Operand(SSAValue(IRStructurizer.insert_before!(
                    block, inst, Expr(:call, convert, E.type, _raw(x)), E.type).ssa_idx))
            end
            IRStructurizer.insert_before!(
                block, inst, Expr(:call, _push!, _raw(args[1]), _raw(x)), Nothing)
            args[1]
        elseif f.f === pop! && length(args) == 1 &&
               _is_cpu_vector(_orig_type(args[1], arg_types, ssa_types))
            Expr(:call, _pop!, _raw(args[1]))
        else
            _rewritten_call(
                f, args,
                _map_types(
                    (a) -> _orig_type(a, arg_types, ssa_types).type, args),
                numbers)
        end
        new === nothing && f.f !== nothing &&
            _resolve_fn_obj(_raw(callee)).f === nothing &&
            (new = Expr(:call, f.f, _raws(args)...))
        new === nothing || _replace_statement!(block, inst.ssa_idx, new)
    end
    return nothing
end

# Broadcasts consumed by anything else than the rules for broadcasts: their `Broadcasted` are ordinary structs
function _collect_plain_broadcasts(block::Block)::Set{Int}
    defs = Dict{Int,Statement}()
    work = Int[]
    _collect_broadcast_defs!(defs, work, block)
    out = Set{Int}()
    while !isempty(work)
        id = pop!(work)
        (id in out || !haskey(defs, id)) && continue
        stmt = defs[id]::Expr
        stmt.head === :new && push!(out, id)
        for a in _operands(stmt.args[2:end])
            _raw(a) isa SSAValue && push!(work, _id(a))
        end
    end
    return out
end

function _collect_broadcast_defs!(
        defs::Dict{Int,Statement}, roots::Vector{Int}, block::Block)
    for inst in instructions(block)
        stmt = _statement(inst)
        if stmt isa ControlFlowOp
            for b in _child_blocks(stmt)
                _collect_broadcast_defs!(defs, roots, b)
            end
            stmt isa Union{ForOp,LoopOp,WhileOp} &&
                append!(roots,
                    Int[_id(v) for v in _operands(stmt.init_values) if _raw(v) isa SSAValue])
            continue
        end
        call = _extract_call(stmt)
        f, args = call.fn, call.args
        if f.f === Core.tuple || (stmt isa Expr && stmt.head === :new &&
            widen_type(inst[:type]) <: Base.Broadcast.Broadcasted)
            defs[inst.ssa_idx] = stmt
        elseif !(f.f === Base.Broadcast.materialize || f.f === Base.Broadcast.materialize!)
            for a in args
                _raw(a) isa SSAValue && push!(roots, _id(a))
            end
        end
    end
    # A value that leaves the block
    term = terminator(block)
    if term isa ReturnNode
        val = isdefined(term, :val) ? Operand(term.val) : Operand(nothing)
        _raw(val) isa SSAValue && push!(roots, _id(val))
    elseif term isa Union{YieldOp,ContinueOp,BreakOp}
        append!(roots, Int[_id(v) for v in _operands(term.values) if _raw(v) isa SSAValue])
    end
    return nothing
end
