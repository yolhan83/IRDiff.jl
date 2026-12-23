#=============================================================================
 Type-stable shadow creation (zero scalar GPU indexing, preserves view aliasing)
=============================================================================#

@inline make_shadow(::Nothing) = nothing
@inline make_shadow(::Integer) = nothing
@inline make_shadow(::Bool) = nothing
@inline make_shadow(::Symbol) = nothing
@inline make_shadow(::AbstractString) = nothing
@inline make_shadow(x::Union{Real,Complex}) = is_inactive_type(typeof(x)) ? nothing :
                                              zero(x)
@inline make_shadow(x::AbstractGPUArray{T}) where {T} = is_inactive_type(T) ? nothing :
                                                        fill!(similar(x), zero(T))
@inline make_shadow(x::Array{T}) where {T} = is_inactive_type(T) ? nothing : _zero_array(x)
# A range cannot be modified: its shadow holds the cotangent of each of its elements (`base_functions.jl`)
const _FloatRange{T<:Base.IEEEFloat} = Union{StepRangeLen{T},LinRange{T}}
@inline make_shadow(x::_FloatRange{T}) where {T} = zeros(T, length(x))
@inline make_shadow(x::SubArray) = view(make_shadow(parent(x)), parentindices(x)...)
@inline make_shadow(x::Base.ReshapedArray) = reshape(make_shadow(parent(x)), size(x))
@inline make_shadow(x::Transpose) = transpose(make_shadow(parent(x)))
@inline make_shadow(x::Adjoint) = adjoint(make_shadow(parent(x)))
# Two components that share their memory have shadows that share theirs, as the fields of a struct do
@inline make_shadow(x::Union{Tuple,NamedTuple}) = _may_share(typeof(x)) ?
                                                  _make_component_shadow(
    x, IdDict{Any,Any}()) : map(make_shadow, x)
function _make_component_shadow(x::Union{Tuple,NamedTuple}, seen::IdDict{Any,Any})
    map(
        y -> _make_component_shadow(y, seen), x)
end
function _make_component_shadow(x::T, seen::IdDict{Any,Any}) where {T}
    return is_inactive_type(T) ? nothing : _zero_field(x, seen)
end
# A `Ref{Real}` keeps its parameter, whatever it holds
@inline function make_shadow(x::Base.RefValue{T}) where {T}
    is_inactive_type(T) && return nothing
    T <: Number && Base.isconcretetype(T) && return Ref{T}(zero(x[]))
    return _may_share(typeof(x)) ? _zero_field(x, IdDict{Any,Any}()) :
           _zero_field_noshare(x)
end
@inline make_shadow(x::Core.GenericMemory{kind,T}) where {kind,T} = is_inactive_type(T) ?
                                                                    nothing :
                                                                    _zero_array(x)

"""
    _zero_array(x)

Shadow of an array, whatever its elements are: numbers, immutable structs holding numbers, or arrays.
"""
@inline _zero_array(x::AbstractArray{T}) where {T<:Number} = Base.isconcretetype(T) ?
                                                             fill!(similar(x), zero(T)) :
                                                             _zero_array(
    x, IdDict{Any,Any}())
@inline _zero_array(x::AbstractArray{T}) where {T} = _holds_only_numbers(T) ?
                                                     fill!(similar(x), _zero_bits(T)) :
                                                     _zero_array(x, IdDict{Any,Any}())
function _zero_array(x::AbstractArray, seen::IdDict{Any,Any})
    E = eltype(x)
    if _holds_only_numbers(E)
        y = fill!(similar(x), _zero_bits(E))
        seen[x] = y
        return y
    end
    y = similar(x)
    seen[x] = y
    for i in eachindex(x)
        if isassigned(x, i)
            y[i] = _zero_field(x[i], seen)
        elseif E <: Number
            y[i] = zero(E)
        end
    end
    return y
end
# Values without memory to share: an array of them has a shadow whose elements are all assigned
@generated function _holds_only_numbers(::Type{T}) where {T}
    return isbitstype(T) ||
           Base.isconcretetype(T) && !ismutabletype(T) && classify_type(T) == ACT_ACTIVE
end
@inline @generated function _zero_bits(::Type{T}) where {T}
    T <: Number && return :(zero(T))
    # A `Symbol` next to a number
    isbitstype(T) || !is_inactive_type(T) || return :(_arbitrary_value(T))
    return Expr(T <: Tuple ? :tuple : :new, (T <: Tuple ? () : (T,))...,
        (:(_zero_bits($F)) for F in fieldtypes(T))...)
end
@inline _zero_bits(::Type{T}) where {T<:Number} = zero(T)

# Whether two references held by a `T` can lead to the same memory (or form a cycle):
# their shadows/tangents must then share the same object via an `IdDict{Any,Any}`.
function _may_share!(found::Vector{Any}, @nospecialize(T))::Bool
    T isa Union && return _may_share!(found, T.a) || _may_share!(found, T.b)
    T isa TypeVar && return _may_share!(found, T.ub)
    T isa Type || return true
    T === Union{} && return false
    T <: Type && return false
    Base.has_free_typevars(T) && return true
    Base.isconcretetype(T) || return !is_inactive_type(T)
    (is_inactive_type(T) || T <: Number) && return false
    if ismutabletype(T)
        T in found && return true
        push!(found, T)
    end
    if T <: Union{Array,Core.GenericMemory,AbstractGPUArray}
        E = eltype(T)
        if T <: Array
            # `Vector{E}` and `Matrix{E}` can share the same underlying `Memory{E}` via `reshape`
            M = Memory{E}
            M in found && return true
            push!(found, M)
        end
        return !(isbitstype(E) || (E <: Number && Base.isconcretetype(E)))
    end
    return any(F -> _may_share!(found, F), fieldtypes(T))
end
@generated _may_share(::Type{T}) where {T} = _may_share!(Any[], T)

@inline function make_shadow(x::T) where {T}
    if is_inactive_type(T)
        return nothing
    end
    return (_may_share(T) ? _zero_field(x, IdDict{Any,Any}()) :
            _zero_field_noshare(x))::T
end

# Same location in the shadow of the memory
@inline _shadow_memoryref(x::T, dmem) where {T<:Core.GenericMemoryRef} = Core.memoryrefnew(
    Core.memoryrefnew(dmem), Core.memoryrefoffset(x), false)::T

@inline function _zero_field_noshare(x::T) where {T}
    is_inactive_type(T) && return x
    if x isa Number
        return zero(x)
    elseif x isa Union{Tuple,NamedTuple}
        return map(_zero_field_noshare, x)
    elseif x isa Union{Array,Core.GenericMemory}
        return _zero_array(x)::T
    elseif x isa AbstractGPUArray
        return make_shadow(x)::T
    elseif x isa Core.GenericMemoryRef
        return _shadow_memoryref(x, _zero_field_noshare(x.mem))
    end
    return _zero_struct_noshare(x)::T
end

@generated function _zero_struct_noshare(x::T) where {T}
    (isstructtype(T) && !isabstracttype(T)) ||
        return :(throw(ArgumentError(string(
            "IRDiff cannot create the shadow of a value of type ", T))))
    n = fieldcount(T)
    if !ismutabletype(T)
        n_min = Int(Core.Compiler.datatype_min_ninitialized(T))
        syms = [gensym(:f) for _ in 1:n]
        binds = [:($(syms[i]) = _zero_field_noshare(getfield(x, $i))) for i in 1:n_min]
        ex = Expr(:new, T, syms[1:n_min]...)
        for k in (n_min + 1):n
            ex = :(isdefined(x, $k) ?
                   ($(syms[k]) = _zero_field_noshare(getfield(x, $k));
            $(Expr(:new, T, syms[1:k]...))) : $ex)
        end
        return Expr(:block, binds..., ex)
    end
    sets = [:(isdefined(x, $i) && ccall(
                :jl_set_nth_field, Cvoid, (Any, Csize_t, Any), y, $(i - 1),
                _zero_field_noshare(getfield(x, $i))))
            for i in 1:n]
    return quote
        y = ccall(:jl_new_struct_uninit, Any, (Any,), T)::T
        $(sets...)
        return y
    end
end

# Shadow of a struct: same type, with the memory that holds active values replaced by zeros. `seen` keeps two
# references to the same object on the same shadow.
@generated function _zero_struct(x::T, seen::IdDict{Any,Any}) where {T}
    (isstructtype(T) && !isabstracttype(T)) ||
        return :(throw(ArgumentError(string(
            "IRDiff cannot create the shadow of a value of type ", T))))
    n = fieldcount(T)
    if !ismutabletype(T)
        # The last fields may be undefined (`du2` of a `Tridiagonal`)
        n_min = Int(Core.Compiler.datatype_min_ninitialized(T))
        syms = [gensym(:f) for _ in 1:n]
        binds = [:($(syms[i]) = _zero_field(getfield(x, $i), seen)) for i in 1:n_min]
        ex = Expr(:new, T, syms[1:n_min]...)
        for k in (n_min + 1):n
            ex = :(isdefined(x, $k) ?
                   ($(syms[k]) = _zero_field(getfield(x, $k), seen);
            $(Expr(:new, T, syms[1:k]...))) : $ex)
        end
        return Expr(:block, binds..., ex)
    end
    vals = [:(_zero_field(getfield(x, $i), seen)) for i in 1:n]
    sets = [:(isdefined(x, $i) && ccall(
                :jl_set_nth_field, Cvoid, (Any, Csize_t, Any), y, $(i - 1), $(vals[i])))
            for i in 1:n]
    return quote
        haskey(seen, x) && return seen[x]::T
        y = ccall(:jl_new_struct_uninit, Any, (Any,), T)::T
        seen[x] = y
        $(sets...)
        return y
    end
end
function _zero_field(x::T, seen::IdDict{Any,Any}) where {T}
    is_inactive_type(T) && return x
    if x isa Union{Number,Tuple,NamedTuple}
        return _zero_value(x, seen)
    elseif x isa Union{Array,Core.GenericMemory}
        haskey(seen, x) && return seen[x]::T
        E = eltype(T)
        return (_holds_only_numbers(E) ?
                (seen[x] = _zero_array(x)) : _zero_array(x, seen))::T
    elseif x isa AbstractGPUArray
        return get!(() -> make_shadow(x), seen, x)::T
    elseif x isa Core.GenericMemoryRef
        return _shadow_memoryref(x, _zero_field(x.mem, seen))
    end
    return _zero_struct(x, seen)::T
end
_zero_value(x::Number, seen) = zero(x)
_zero_value(x::Union{Tuple,NamedTuple}, seen) = map(y -> _zero_field(y, seen), x)

@generated function _zero_struct!(x::T) where {T}
    sets = map(1:fieldcount(T)) do i
        F = fieldtype(T, i)
        Base.isconcretetype(F) && is_inactive_type(F) && return nothing
        :(isdefined(x, $i) && _zero_nth_field!(x, $i, getfield(x, $i)))
    end
    return Expr(:block, sets..., :(return x))
end
function _zero_nth_field!(x, i::Int, v::V) where {V}
    is_inactive_type(V) && return nothing
    z = zero_shadow!(v)
    # Numbers are replaced, also those inside an immutable value; memory is zeroed in place
    zero_rgrad(V) === nothing ||
        ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), x, i - 1, z)
    return nothing
end

# An abstract field may hold memory, which belongs to another value
@inline _zero_number_field(v::V) where {V} = classify_type(V) == ACT_ACTIVE ?
                                             zero_shadow!(v) : v

# Set the numbers of a mutable struct to zero, and leave the memory that it references alone
@generated function zero_shadow_numbers!(x::T) where {T}
    sets = map(1:fieldcount(T)) do i
        classify_type(fieldtype(T, i)) == ACT_ACTIVE || return nothing
        :(isdefined(x, $i) && setfield!(x, $i, _zero_number_field(getfield(x, $i))))
    end
    return Expr(:block, sets..., :(return x))
end

"""
    MixedCotangent(rgrad, fshadow)

Cotangent of a value that holds both numbers and arrays: the gradient of the former, the shadow of the latter.
"""
struct MixedCotangent{R,S}
    rgrad::R
    fshadow::S
end

# Split the cotangent `dy` (`nothing` for zero) of `y`
mixed_cotangent(y, dy::MixedCotangent) = dy
mixed_cotangent(y, dy) = MixedCotangent(_rgrad_part(y, dy), _fshadow_part(y, dy))

@inline _field_or_nothing(::Nothing, i) = nothing
@inline _field_or_nothing(dy, i) = getfield(dy, i)

@generated function _rgrad_part(y::T, dy::D) where {T,D}
    k = classify_type(T)
    (k == ACT_CONST || k == ACT_DUPLICATED) && return nothing
    D <: Union{Nothing,AbstractZero} && return :(zero_rgrad(T))
    k == ACT_ACTIVE && return :(dy)
    vals = [:(_rgrad_part(getfield(y, $i), _field_or_nothing(dy, $i)))
            for i in 1:fieldcount(T)]
    tup = Expr(:tuple, vals...)
    return T <: Tuple ? tup :
           T <: NamedTuple ? :(NamedTuple{$(fieldnames(T))}($tup)) :
           :(_construct_rgrad(T, $tup))
end
@generated function _fshadow_part(y::T, dy::D) where {T,D}
    k = classify_type(T)
    (k == ACT_CONST || k == ACT_ACTIVE) && return nothing
    D <: Union{Nothing,AbstractZero} && return :(extract_fshadow(y))
    k == ACT_DUPLICATED && return :(dy)
    vals = [:(_fshadow_part(getfield(y, $i), _field_or_nothing(dy, $i)))
            for i in 1:fieldcount(T)]
    tup = Expr(:tuple, vals...)
    return T <: Tuple ? tup : :(NamedTuple{$(fieldnames(T))}($tup))
end

# Shadow of a struct `x` just built from fields whose shadows are `shs`
@inline @generated function shadow_of_new(x::T, shs::S, ::Val{act}) where {T,S<:Tuple,act}
    n = fieldcount(S)
    if act == ACT_MIXED && !ismutabletype(T) && !(T <: AbstractArray)
        vals = map(1:fieldcount(T)) do i
            k = classify_type(fieldtype(T, i))
            (k == ACT_CONST || k == ACT_ACTIVE) && return nothing
            fieldtype(S, i) === Nothing ? :(extract_fshadow(getfield(x, $i))) :
            :(getfield(shs, $i))
        end
        return T <: Tuple ? Expr(:tuple, vals...) :
               :(NamedTuple{$(fieldnames(T))}($(Expr(:tuple, vals...))))
    end
    all(i -> fieldtype(S, i) === Nothing, 1:n) && return :(make_shadow(x))
    vals = map(1:n) do i
        :(_shadow_like(getfield(x, $i), getfield(shs, $i)))
    end
    # The shadow of a `NamedTuple` has no component for what carries no derivative
    ex = Expr(:new, T, vals...)
    return T <: NamedTuple ? :(_as_shadow($ex, Val($act))) : ex
end

# Shadow of a tuple read from the shadow of a struct, where it has the type of the field
@inline _as_shadow(sh, ::Val) = sh
@inline _as_shadow(sh::Union{Tuple,NamedTuple}, ::Val{ACT_MIXED}) = extract_fshadow(sh)
@inline _as_shadow(sh::Union{Tuple,NamedTuple}, ::Val{ACT_DUPLICATED}) = map(
    _element_shadow, sh)
@inline _element_shadow(x::T) where {T} = is_inactive_type(T) ? nothing :
                                          _as_shadow(x, Val(ACT_DUPLICATED))

# Shadow of the same type as `x`: what the shadow `sh` leaves out (`nothing`) is taken from `x`
@inline _shadow_like(x::T, ::Nothing) where {T} = is_inactive_type(T) ? x :
                                                  _zero_field(x, IdDict{Any,Any}())
@inline _shadow_like(x::T, sh::T) where {T} = sh
@inline @generated function _shadow_like(x::T, sh::S) where {T,S}
    S <: T && return :(sh)
    S === Nothing && return is_inactive_type(T) ? :(x) : :(make_shadow(x))
    vals = [:(_shadow_like(getfield(x, $i), getfield(sh, $i))) for i in 1:fieldcount(T)]
    return T <: Tuple ? Expr(:tuple, vals...) : Expr(:new, T, vals...)
end

# Forward shadow creation respecting explicit ActivityKind (Nothing for Const/Active!)
@inline make_forward_shadow(::Val{ACT_CONST}, x) = nothing
@inline make_forward_shadow(::Val{ACT_ACTIVE}, x) = nothing
@inline make_forward_shadow(::Val{ACT_DUPLICATED}, x) = make_shadow(x)
@inline make_forward_shadow(::Val{ACT_MIXED}, x) = extract_fshadow(x)

# Aliasing-preserving shadow constructors for views & wrappers
@inline make_shadow_for_view(::Nothing, v) = nothing
# The view of a view is a view of the original array, with indices into this one
@inline function make_shadow_for_view(parent_shadow, v::SubArray)
    # A view of a transpose may be one of the original array, with its indices
    from = _undoes_transpose(parent_shadow, v) ? parent(parent_shadow) : parent_shadow
    return view(parent(v) isa SubArray ? from : _root_array(from), parentindices(v)...)
end
# Transposing twice gives back the original array, which is not a view of its transpose
const _Transposed = Union{Adjoint,Transpose}
@inline _undoes_transpose(::Any, v) = false
@inline _undoes_transpose(::_Transposed, v::AbstractArray) = !(v isa _Transposed)
@inline _undoes_transpose(::_Transposed, v::Union{SubArray,Base.ReshapedArray}) = !(parent(v) isa
                                                                                    _Transposed)
@inline _root_array(x) = x
@inline _root_array(x::SubArray) = parent(x)
@inline make_shadow_for_view(parent_shadow, v::Base.ReshapedArray) = _undoes_transpose(
    parent_shadow, v) ? parent(parent_shadow) : reshape(
    parent_shadow, size(v))
@inline make_shadow_for_view(parent_shadow, ::Transpose) = transpose(parent_shadow)
@inline make_shadow_for_view(parent_shadow, ::Adjoint) = adjoint(parent_shadow)
@inline function _tri_shadow_for_view(::Type{Tri}, parent_shadow, v) where {Tri}
    parent_shadow isa Tri && return parent_shadow
    if parent_shadow isa LinearAlgebra.AbstractTriangular
        if parent(v) isa Adjoint
            return adjoint(parent_shadow)
        elseif parent(v) isa Transpose || parent(parent_shadow) isa Transpose
            return transpose(parent_shadow)
        else
            return adjoint(parent_shadow)
        end
    end
    return Tri(parent_shadow)
end
for T in (UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular)
    @eval @inline make_shadow_for_view(parent_shadow, v::$T) = _tri_shadow_for_view(
        $T, parent_shadow, v)
end
# The transpose of one of these matrices is another one, that shares its memory
for T in (:Symmetric, :Hermitian, :Diagonal, :SymTridiagonal, :Tridiagonal, :Bidiagonal)
    @eval @inline make_shadow_for_view(parent_shadow::$T, ::$T{<:Real}) = adjoint(parent_shadow)
end
@inline make_shadow_for_view(parent_shadow, v::AbstractArray) = _undoes_transpose(
    parent_shadow, v) ? parent(parent_shadow) : reshape(
    parent_shadow, size(v))
for T in (SubArray, Base.ReshapedArray, Transpose, Adjoint,
    UpperTriangular, LowerTriangular, UnitUpperTriangular, UnitLowerTriangular,
    AbstractArray)
    @eval @inline make_shadow_for_view(::Nothing, ::$T) = nothing
end

# A contiguous view of a GPU array is not a `SubArray` but another GPU array, which does not hold its indices
@inline _view_shadow(parent_shadow, v, idx...) = make_shadow_for_view(parent_shadow, v)
@inline _view_shadow(parent_shadow::AbstractGPUArray, ::AbstractGPUArray, idx...) = view(
    parent_shadow, idx...)

#=============================================================================
 Type-stable zeroing (0 allocation on hot path, GPU-safe)
=============================================================================#

@inline zero_shadow!(::Nothing) = nothing
@inline zero_shadow!(x::Union{Real,Complex}) = zero(x)
@inline function zero_shadow!(dx::AbstractGPUArray{T}) where {T}
    fill!(dx, zero(T))
    return dx
end
@inline function zero_shadow!(dx::AbstractArray{T}) where {T}
    if T <: Number && Base.isconcretetype(T)
        fill!(dx, zero(T))
    elseif _holds_only_numbers(T)
        fill!(dx, _zero_bits(T))
    else
        for i in eachindex(dx)
            isassigned(dx, i) || continue
            if ismutable(dx[i])
                zero_shadow!(dx[i])
            else
                el = dx[i]
                dx[i] = _may_share(typeof(el)) ? _zero_field(el, IdDict{Any,Any}()) :
                        _zero_field_noshare(el)
            end
        end
    end
    return dx
end
function zero_shadow!(dx::Union{
        Diagonal,Symmetric,Hermitian,LinearAlgebra.AbstractTriangular})
    (
    zero_shadow!(parent(dx)); dx)
end
@inline function zero_shadow!(dx::Base.RefValue{T}) where {T}
    dx[] = zero_shadow!(dx[])
    return dx
end
# A location in an array: the shadow of the array itself is set to zero
@inline zero_shadow!(dx::Core.MemoryRef) = dx
# Memory is set to zero in place. An immutable value is returned with zeros for the numbers that it holds.
@inline zero_shadow!(dx::Tuple{}) = dx
@inline @generated function zero_shadow!(dx::T) where {T}
    is_inactive_type(T) && return :dx
    ismutabletype(T) && return :(_zero_struct!(dx))
    isstructtype(T) || return :dx
    if T <: Tuple
        return Expr(:tuple, (:(zero_shadow!(getfield(dx, $i))) for i in 1:fieldcount(T))...)
    end
    n, n_min = fieldcount(T), Base.datatype_min_ninitialized(T)
    zeroed(i) = :(_zero_kept(getfield(dx, $i)))
    # The last fields of a struct may be undefined
    ex = Expr(:new, T, (zeroed(i) for i in 1:n)...)
    for k in (n - 1):-1:n_min
        ex = :(isdefined(dx, $(k + 1)) ? $ex :
               $(Expr(:new, T, (zeroed(i) for i in 1:k)...)))
    end
    return ex
end
@inline _zero_kept(x::V) where {V} = is_inactive_type(V) ? x : zero_shadow!(x)::V
