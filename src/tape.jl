# Zero-allocation, strictly type-stable Stack and Tape for IRDiff.jl

@inline function push_tape!(s::Stack{T}, x::T) where {T}
    ptr = s.ptr + 1
    data = s.data
    if ptr > length(data)
        resize!(data, max(8, length(data) * 2))
    end
    s.ptr = ptr
    @inbounds data[ptr] = x
    return nothing
end

# Only slots for freshly created shadows use this path. Each live iteration
# owns a separate entry. A previous run may have stopped before cleanup.
const _ScratchArray = Union{Array{<:Base.IEEEFloat},Memory{<:Base.IEEEFloat}}
@inline function _acquire_shadow!(s::Stack{A}, x::A) where {A<:_ScratchArray}
    i = s.ptr + 1
    if i <= length(s.data) && isassigned(s.data, i)
        a = @inbounds s.data[i]
        if size(a) == size(x)
            s.ptr = i
            return fill!(a, zero(eltype(A)))
        end
    end
    a = make_shadow(x)
    push_tape!(s, a)
    return a
end

@inline function pop_tape!(s::Stack{T})::T where {T}
    ptr = s.ptr
    @inbounds x = s.data[ptr]
    s.ptr = ptr - 1
    return x
end

@inline function peek_tape(s::Stack{T})::T where {T}
    @inbounds return s.data[s.ptr]
end

@inline isempty_tape(s::Stack)::Bool = (s.ptr == 0)

@inline length_tape(s::Stack)::Int = s.ptr

@inline function sizehint_tape!(s::Stack{T}, n::Int) where {T}
    needed = s.ptr + n
    if needed > length(s.data)
        resize!(s.data, needed)
    end
    return s
end

#=
 Counted loops push and pop one value per iteration: the place of the iteration in the stack is known. The
 position of the stack is then updated once, outside of the loop, and the loop accesses an ordinary array.
=#
@inline function _advance_tape!(s::Stack, n::Int)::Int
    base = s.ptr
    sizehint_tape!(s, n)
    s.ptr = base + n
    return base
end
@inline _retreat_tape!(s::Stack, n::Int)::Int = (s.ptr -= n)
@inline _tape_data(s::Stack{T}) where {T} = s.data
@inline _entry_index(base::Int, lo::Int, iv::Int, st::Int)::Int = base + 1 +
                                                                  div(iv - lo, st)
@inline function _store_entry!(
        data::Vector{T}, base::Int, lo::Int, iv::Int, st::Int, x::T) where {T}
    @inbounds data[_entry_index(base, lo, iv, st)] = x
    return nothing
end
@inline _load_entry(data::Vector, base::Int, n::Int, k::Int) = @inbounds data[base + n - k]

# Only internal scalar tape operations carry this marker. Plain reverse mode
# uses the normal layout. Forward over reverse stores (x, dx₁, …, dx_B)
# contiguously, avoiding a separate memory stream per lane per saved value.
const _Interleaved = Val{:interleaved}
@inline push_tape!(s, x, ::_Interleaved) = push_tape!(s, x)
@inline pop_tape!(s, ::_Interleaved) = pop_tape!(s)
@inline _advance_tape!(s, n, ::_Interleaved) = _advance_tape!(s, n)
@inline _retreat_tape!(s, n, ::_Interleaved) = _retreat_tape!(s, n)
@inline _store_entry!(a, base, lo, iv, st, x, ::_Interleaved) = _store_entry!(
    a, base, lo, iv, st, x)
@inline _load_entry(a, base, n, k, ::_Interleaved) = _load_entry(a, base, n, k)

# The entries are still there after they are popped: a reverse pass may run several times on one tape. Here nothing reads
# them any more, and the references that they hold would keep the objects of the longest execution alive. Stacks of
# plain arrays are left as they are, because `_acquire_shadow!` takes the arrays of the previous execution again. So are
# short ones: the next execution overwrites these few entries, and growing the stack again would cost more than the
# derivative of a small function.
const _KEPT_REFERENCES = 32
@inline function reset!(s::Stack{T}) where {T}
    if T <: Tape
        _holds_references(T) && _reset_entries!(s.data)
    elseif _holds_references(T)
        length(s.data) > _KEPT_REFERENCES && empty!(s.data)
    end
    s.ptr = 0
    return s
end
function _reset_entries!(tapes::Vector{<:Tape})
    for i in eachindex(tapes)
        isassigned(tapes, i) && reset!(@inbounds(tapes[i]))
    end
    return nothing
end
function _any_reference(@nospecialize(T))::Bool
    T <: Tape && return any(S -> _any_reference(eltype(fieldtype(S, :data))),
        fieldtypes(fieldtype(T, :stacks)))
    return !(T <: _ScratchArray || isbitstype(T) || Base.isbitsunion(T))
end
@generated _holds_references(::Type{T}) where {T} = _any_reference(T)

@inline function reset!(t::Tape{S}) where {S<:Tuple}
    _reset_tuple!(t.stacks)
    return t
end

@inline _reset_tuple!(::Tuple{}) = nothing
@inline @generated function _reset_tuple!(t::T) where {T<:Tuple}
    N = fieldcount(T)
    exprs = [:(reset!(getfield(t, $i))) for i in 1:N]
    return Expr(:block, exprs..., :(return nothing))
end

@inline get_stack(t::Tape, ::Val{I}) where {I} = getfield(t.stacks, I)

@inline checkpoint_ptrs(t::Tape) = _checkpoint_ptrs(t.stacks)
@inline _checkpoint_ptrs(::Tuple{}) = ()
@inline @generated function _checkpoint_ptrs(t::T) where {T<:Tuple}
    N = fieldcount(T)
    exprs = [:(getfield(getfield(t, $i), :ptr)) for i in 1:N]
    return Expr(:tuple, exprs...)
end

@inline function restore_ptrs!(t::Tape{S}, ptrs::NTuple{N,Int}) where {S<:Tuple,N}
    _restore_tuple!(t.stacks, ptrs)
    return t
end

@inline _restore_tuple!(::Tuple{}, ::Tuple{}) = nothing
@inline @generated function _restore_tuple!(
        stacks::St, ptrs::Pt) where {
        St<:Tuple,Pt<:Tuple}
    N = fieldcount(St)
    exprs = [:(setfield!(getfield(stacks, $i), :ptr, getfield(ptrs, $i))) for i in 1:N]
    return Expr(:block, exprs..., :(return nothing))
end

function add_slot!(layout::TapeLayout, eltype::TypeRef, kind::Symbol)::Int
    id = length(layout.slots) + 1
    push!(layout.slots, TapeSlot(id, eltype, kind))
    return id
end

function tape_type(layout::TapeLayout)
    isempty(layout.slots) && return Tape{Tuple{}}
    types = _map_types(s -> Stack{s.eltype.type}, layout.slots)
    return Tape{Tuple{_raw_types(types)...}}
end

function allocate_tape(layout::TapeLayout; initial_capacity::Int = 0)
    isempty(layout.slots) && return Tape(())
    stacks = Tuple(Stack{s.eltype.type}(initial_capacity) for s in layout.slots)
    return Tape(stacks)
end

# An empty tape of a known type, built without dynamic dispatch
@generated function _empty_tape(::Type{Tape{S}}) where {S}
    return :(Tape($(Expr(:tuple, (:($T(0)) for T in S.parameters)...))))
end
