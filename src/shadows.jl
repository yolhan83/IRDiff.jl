# Shadows, type classification, and activity propagation for IRDiff.jl
# Strictly type-stable via multiple dispatch (zero Union-splitting / zero scalar GPU indexing).

"""
    _is_value_array(T)

Immutable arrays stored in line (`StaticArrays.SVector`, `ForwardDiff.Partials`, ...). Reverse mode treats them
as structs holding numbers: they have a cotangent of the same type rather than a shadow that is mutated.
"""
Base.@assume_effects :foldable _is_value_array(@nospecialize(T))=T isa DataType &&
                                                                 T <: AbstractArray &&
                                                                 !(T <: AbstractRange) &&
                                                                 isbitstype(T) &&
                                                                 fieldcount(T) > 0

"""
    _is_recursive_type(T)

Whether a value of type `T` may hold others of the same type (lists, trees): looking at the types of the fields would
never end.
"""
Base.@assume_effects :foldable function _is_recursive_type(@nospecialize(T))
    seen = Base.IdSet{Type}()
    todo = _field_types(T)
    while !isempty(todo)
        S = pop!(todo).type
        S === T && return true
        S in seen && continue
        push!(seen, S)
        if S isa Union
            push!(todo, _extract_type(S.a), _extract_type(S.b))
        elseif S isa DataType &&
               S <: Union{AbstractArray,Core.GenericMemory,Core.GenericMemoryRef}
            push!(todo, _extract_type(_eltype(S)))
        elseif S isa DataType && Base.isconcretetype(S) && isstructtype(S)
            append!(todo, _field_types(S))
        end
    end
    return false
end

@inline @generated function _all_fields_inactive(::Type{T})::Bool where {T}
    fc = fieldcount(T)
    fc == 0 && return true
    ex = :(is_inactive_type($(fieldtype(T, 1))))
    for i in 2:fc
        ex = :($ex && is_inactive_type($(fieldtype(T, i))))
    end
    return ex
end

@inline function is_inactive_type(::Type{T})::Bool where {T}
    if T === Int || T <: Integer || T === Bool || T === Symbol || T === DataType ||
       T <: Type || T === UnionAll || T === Nothing || T === Missing || T === Module ||
       T <: IO || T <: AbstractString || T === Char || T <: CartesianIndex ||
       T <: AbstractUnitRange || T <: AbstractRange{<:Integer} || T === Colon ||
       T === Core.TypeName || T === Method || T === Core.MethodInstance ||
       T <: AbstractADPlan || T <: _AbstractForwardClosure ||
       T <: MistyClosure || T <: Core.OpaqueClosure ||
       T <: IRDiffConfig
        return true
    end
    EnzymeCore.EnzymeRules.inactive_type(T) && return true
    # Stateless functions / singleton types are inactive; closures with active fields are NOT!
    if T <: Function
        return Base.isconcretetype(T) && _all_fields_inactive(T)
    end
    if T <: Real || T <: Complex
        return T <: Union{Rational,AbstractIrrational,Complex{<:Union{Integer,Rational}}}
    end
    if T <: AbstractArray
        return is_inactive_type(eltype(T))
    end
    if T <: Core.GenericMemory || T <: Core.GenericMemoryRef
        return is_inactive_type(eltype(T))
    end
    if T <: Tuple || T <: NamedTuple
        # `Tuple`, `Tuple{Vararg{T}}`, `NamedTuple`...: the fields are only known at run time
        Base.isconcretetype(T) || return false
        return _all_fields_inactive(T)
    end
    if Base.isconcretetype(T) && isstructtype(T)
        fc = fieldcount(T)
        fc == 0 && return true
        # A task cannot be differentiated: `_lost_derivatives` finds the ones that depend on the arguments
        T === Task && return true
        _is_recursive_type(T) && return false
        return _all_fields_inactive(T)
    end
    return false
end

@inline @generated function _has_active_field(::Type{T})::Bool where {T}
    fc = fieldcount(T)
    fc == 0 && return false
    ex = :(classify_type($(fieldtype(T, 1))) != ACT_CONST)
    for i in 2:fc
        ex = :($ex || (classify_type($(fieldtype(T, i))) != ACT_CONST))
    end
    return ex
end

@inline @generated function _classify_struct_fields(::Type{T})::ActivityKind where {T}
    fc = fieldcount(T)
    fc == 0 && return :(ACT_CONST)
    stmts = Expr[:(has_active = false), :(has_dup = false)]
    for i in 1:fc
        ft = fieldtype(T, i)
        push!(stmts, quote
            k = classify_type($ft)
            if k == ACT_MIXED
                return ACT_MIXED
            elseif k == ACT_ACTIVE
                has_active = true
            elseif k == ACT_DUPLICATED
                has_dup = true
            end
        end)
    end
    push!(stmts, quote
        has_active && has_dup && return ACT_MIXED
        has_dup && return ACT_DUPLICATED
        has_active && return ACT_ACTIVE
        return ACT_CONST
    end)
    return Expr(:block, stmts...)
end

@inline function classify_type(::Type{T})::ActivityKind where {T}
    T === Union{} && return ACT_CONST
    T === Any && return ACT_ACTIVE
    if T isa Union
        k1 = classify_type(T.a)
        k2 = classify_type(T.b)
        return join_activity(k1, k2)
    end
    is_inactive_type(T) && return ACT_CONST
    if T <: Real || T <: Complex
        return ACT_ACTIVE
    end
    if T <: AbstractArray || T <: Core.GenericMemory || T <: Core.GenericMemoryRef
        is_inactive_type(eltype(T)) && return ACT_CONST
        return _is_value_array(T) ? ACT_ACTIVE : ACT_DUPLICATED
    end
    if T <: Base.RefValue
        return is_inactive_type(eltype(T)) ? ACT_CONST : ACT_DUPLICATED
    end
    if T <: Tuple || T <: NamedTuple
        if !Base.isconcretetype(T)
            return ACT_ACTIVE
        end
        fc = fieldcount(T)
        fc == 0 && return ACT_CONST
        return _classify_struct_fields(T)
    end
    if Base.isconcretetype(T) && isstructtype(T)
        fc = fieldcount(T)
        fc == 0 && return ACT_CONST
        _is_recursive_type(T) && return ACT_DUPLICATED
        if ismutabletype(T)
            return _has_active_field(T) ? ACT_DUPLICATED : ACT_CONST
        else
            return _classify_struct_fields(T)
        end
    end
    return ACT_CONST
end

@inline function join_activity(a::ActivityKind, b::ActivityKind)::ActivityKind
    a == b && return a
    a == ACT_CONST && return b
    b == ACT_CONST && return a
    return ACT_MIXED
end

@inline activity_of(::Const) = ACT_CONST
@inline activity_of(::Active) = ACT_ACTIVE
@inline activity_of(::Duplicated) = ACT_DUPLICATED
@inline activity_of(::DuplicatedNoNeed) = ACT_DUPLICATED
@inline activity_of(::MixedDuplicated) = ACT_MIXED
@inline activity_of(::Mixed) = ACT_MIXED

@inline default_activity(x) = classify_type(typeof(x))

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
    _undoes_transpose(parent_shadow, v) && return parent(parent_shadow)
    return view(
        parent(v) isa SubArray ? parent_shadow : _root_array(parent_shadow), parentindices(v)...)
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
@inline _accumulate(a::AbstractArray, b::AbstractArray) = a .+ b
@inline _accumulate(a::T, b::T) where {T<:AbstractArray} = _is_value_array(T) ?
                                                           _accumulate_fields(a, b) :
                                                           a .+ b
@inline _accumulate(a::Tuple, b::Tuple) = map(accumulate_tangent, a, b)
@inline _accumulate(a::NamedTuple{N}, b::NamedTuple{N}) where {N} = NamedTuple{N}(map(
    accumulate_tangent, values(a), values(b)))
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
    else
        dst .+= src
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
const PartialMatrix = Union{StructuredMatrix,SymTridiagonal,Tridiagonal,Bidiagonal}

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

_reflect(::Union{Symmetric,SymTridiagonal}, A) = transpose(A)
_reflect(::Hermitian, A) = adjoint(A)
_stored_part(S::Union{Symmetric,Hermitian}, A) = S.uplo == 'U' ? triu(A) : tril(A)
function _add_stored!(dst::Union{Symmetric,Hermitian}, src::AbstractMatrix)
    d = diag(src)
    full = src .+ _reflect(dst, src) .- Diagonal(dst isa Hermitian ? real.(d) : d)
    parent(dst) .+= _stored_part(dst, full)
    return dst
end
for (T, part) in ((:UpperTriangular, :triu), (:LowerTriangular, :tril),
    (:UnitUpperTriangular, :(A -> triu(A, 1))), (:UnitLowerTriangular, :(A -> tril(A, -1))))
    @eval function _add_stored!(dst::$T, src::AbstractMatrix)
        parent(dst) .+= $part(src)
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
    @inbounds parent(d)[p, q] += c
    return nothing
end
for (T, cond) in ((:UpperTriangular, :(i <= j)), (:LowerTriangular, :(i >= j)),
    (:UnitUpperTriangular, :(i < j)), (:UnitLowerTriangular, :(i > j)))
    @eval @inline function _add_entry!(d::$T, dy, i::Int, j::Int)
        $cond && (@inbounds parent(d)[i, j] += dy)
        return nothing
    end
end
@inline _add_entry!(d::Diagonal, dy, i::Int, j::Int) = (i == j &&
    (@inbounds d.diag[i] += dy);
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
