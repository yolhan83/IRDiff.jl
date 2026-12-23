module SilentTests

# A derivative is right or an error is thrown: it is never lost silently

using IRDiff, LinearAlgebra, Test
using IRDiff: ChainRulesCore
using IRDiff.EnzymeCore: EnzymeRules
import DifferentiationInterface as DI

# These tests check rules of ChainRules on purpose: no warning for them
const REV = AutoIRDiff(chainrules_warn = false)
const FWD = AutoIRDiffForward(chainrules_warn = false)
const X = [0.3, 1.2, 0.7]
const M = [2.0 1.0 0.0; 1.0 3.0 0.0; 0.0 0.0 1.0]
const SPD = [4.0 1 0; 1 5 1; 0 1 6]
scale::Float64 = 2.0
untyped, untyped_matrix = 3.0, copy(SPD)
mutable struct AtomicCounter
    @atomic v::Float64
end

function finite_differences(f, x)
    map(eachindex(x)) do i
        h = zero(x)
        h[i] = 1e-6
        (f(x .+ h) - f(x .- h)) / 2e-6
    end
end
function check(f, backend, x = X)
    isapprox(
        DI.gradient(f, backend, copy(x)), finite_differences(f, x); atol = 1e-5)
end

spd(x) = x * x' + I
gaps(x) = x * x' + Diagonal([1.0, 2.0, 3.0])
wipe(p) = ccall(:memset, Ptr{Cvoid}, (Ptr{Cvoid}, Cint, Csize_t), p, 0, 8)

write!(y, x, rest...) = (y .= x .^ 2; nothing)
const ANY_FUNCTION = Ref{Any}(write!)
const ANY_TUPLE = Ref{Any}(())
function boxed_variable()
    e = (1,)
    reassign() = (e = ())
    reassign()
    return x -> (y = zero(x); write!(y, x, e...); sum(y))
end
const HIDDEN = (x -> (y = zero(x); ANY_FUNCTION[](y, x); sum(y)),
    x -> (y = zero(x); write!(y, x, ANY_TUPLE[]...); sum(y)),
    x -> +(x[1]^2, x[2]^2, ANY_TUPLE[]...), boxed_variable())

# Writes that a called function makes, elsewhere than in its first argument or without `setindex!`
@noinline in_lmul!(s, v) = (lmul!(v, s); nothing)
@noinline in_axpy!(s, v) = (axpy!(v, [1.0, 2.0, 3.0], s); nothing)
@noinline in_axpby!(s, v) = (axpby!(v, [1.0, 2.0, 3.0], v, s); nothing)
@noinline in_two_calls!(s, v) = (in_lmul!(s, v); nothing)
@noinline by_pointer!(s, v) = (GC.@preserve s unsafe_store!(pointer(s, 2), v); nothing)
@noinline through_pointer!(p::Ptr, v) = (unsafe_store!(p, v); nothing)
@noinline by_wrapper!(s, v) = (GC.@preserve s (unsafe_wrap(Array, pointer(s), 3)[1]=v); nothing)
@noinline by_blas!(s, v) = (BLAS.axpy!(v, [1.0, 2.0, 3.0], s); nothing)
written_by(f!) = x -> (s = ones(3); f!(s, x[1]^2 + x[2]); sum(abs2, s))
const KNOWN_WRITES = (in_lmul!, in_axpy!, in_axpby!, in_two_calls!)
const RAW_WRITES = (by_pointer!, by_wrapper!, by_blas!,
    (s, v) -> GC.@preserve(s, through_pointer!(pointer(s), v)),
    (s, v) -> copy_bits!(s, Ref(v)), (s, v) -> BLAS.scal!(v, s),
    (s, v) -> BLAS.axpy!(v, [1.0, 2.0, 3.0], s),
    (s, v) -> BLAS.gemv!('N', v, M, [1.0, 2.0, 3.0], 1.0, s),
    (s, v) -> BLAS.gemv!('N', 1.0, M, [v, 2.0, 3.0], 1.0, s))

# Foreign code reads a constant array in a function that also receives a differentiated number, which it does not get
@noinline largest(s) = GC.@preserve s BLAS.iamax(length(s), pointer(s), 1)
@noinline scaled_largest(s, v) = largest(s) * v
@noinline scaled_largest!(y, s, v) = (y[1] = v * largest(s); nothing)
const FOREIGN_READS = (x -> (s = [1.0, 5.0, 2.0]; scaled_largest(s, x[1]^2) * sum(s)),
    x -> (s = [1.0, 5.0, 2.0];
    y = zeros(2);
    scaled_largest!(y, s, x[1]^2);
    sum(abs2, y) *
    s[2]))
# The number reaches foreign code through a reference, then a pointer
@noinline function copy_bits!(s, r)
    GC.@preserve s r ccall(:memcpy, Ptr{Cvoid}, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t),
        pointer(s), Base.unsafe_convert(Ptr{Float64}, r), 8)
    return nothing
end

# Broadcasts over tuples, whose elements may be arrays, and `map` over `x'`, which uses one
function written_in_tuple(x)
    y = copy(x)
    z = identity.((y,))
    z[1][1] = x[2]^2
    return sum(abs2, y)
end
const TUPLE_BROADCASTS = (x -> prod(sum.((x, x .^ 2))), x -> sum(parent.((x',))[1]),
    x -> sum(sum.(broadcast(*, (x, 2x), (x[1], x[2])))),
    x -> sum(sum.(broadcast(*, (x, 2x), x[3]))),
    x -> sum(sum.(broadcast((a, b) -> a .* b, (1.0, 2.0), Ref(x)))),
    x -> sum(first.(((x[1]^2, 1.0), (x[2], 2.0)))), written_in_tuple,
    x -> sum((x[1], x[2]) .^ 2 .* 3 .+ sin.((x[2], x[3]))),
    x -> sum(map(sin, x')), x -> sum(abs2, map(*, transpose(x), transpose(x))))

foreign_number(x) = ccall(:sin, Float64, (Float64,), x[1]) + x[2]
function foreign_pointer(x)
    y = 2 .* x
    GC.@preserve y wipe(pointer(y))
    return sum(y)
end
function foreign_shifted_pointer(x)
    y = 2 .* x
    GC.@preserve y wipe(Ptr{Cvoid}(pointer(y)) + 8)
    return sum(y)
end
function foreign_array(x)
    y = 2 .* x
    ccall(:memset, Ptr{Cvoid}, (Ptr{Float64}, Cint, Csize_t), y, 0, 8)
    return sum(y)
end
function llvm_array(x)
    y = 2 .* x
    GC.@preserve y Base.llvmcall(
        "store double 0.0, ptr %0\nret void", Cvoid, Tuple{Ptr{Float64}}, pointer(y))
    return sum(y)
end
bits(x) = reinterpret(Float64, reinterpret(UInt64, x[1]))^2

c_sin(x::Float64) = ccall(:sin, Float64, (Float64,), x)
function ChainRulesCore.rrule(::typeof(c_sin), x::Float64)
    (c_sin(x), dy -> (ChainRulesCore.NoTangent(), dy * cos(x)))
end
ChainRulesCore.frule((_, dx), ::typeof(c_sin), x::Float64) = (c_sin(x), cos(x) * dx)

cube!(y, x) = (y .= x .^ 3; nothing)
function EnzymeRules.augmented_primal(::EnzymeRules.RevConfig, ::Const{typeof(cube!)},
        ::Type{<:Const}, y::Duplicated, x::Duplicated)
    cube!(y.val, x.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, copy(x.val))
end
function EnzymeRules.reverse(
        ::EnzymeRules.RevConfig, ::Const{typeof(cube!)}, ::Type{<:Const},
        x_old, y::Duplicated, x::Duplicated)
    x.dval .+= 3 .* x_old .^ 2 .* y.dval
    y.dval .= 0
    return (nothing, nothing)
end
total_cube(x) = (y = similar(x); cube!(y, x); sum(y))

struct Pair2{A}
    a::A
    b::A
end
make_pair(x) = Pair2(2 .* x, x .^ 2)

struct Tree
    values::Vector{Float64}
    children::Vector{Tree}
end
function tree(x)
    t = Tree(2 .* x, [Tree(x .^ 2, Tree[])])
    return sum(t.values) + sum(t.children[1].values)
end
mutable struct Node
    next::Union{Nothing,Node}
    value::Float64
end
function list(x)
    b = Node(Node(nothing, x[1]), x[2])
    a = b.next
    return a === nothing ? 0.0 : a.value * b.value
end

# A function that uses again, at each call, a buffer kept in another object: its reverse reads this buffer
@noinline function through_buffer!(w, x, y, i)
    b = w[1]
    b[1] = x[i]
    b[2] = x[1]
    y[i] = sum(abs2, b)
    return nothing
end
@noinline function broadcast_buffer!(w, x, y, i)
    b = w[1]
    b .= x[i] .* x
    y[i] = sum(b .* b)
    return nothing
end
function with_buffer(call!::F, w, x) where {F}
    y = zeros(length(x))
    for i in eachindex(x)
        call!(w, x, y, i)
    end
    return sum(y)
end

# Functions that modify their arguments, with rules of ChainRules as packages write them: right when only the result is
# used. `RULE_CALLS` counts the uses of the rules.
const CRC = ChainRulesCore
const RULE_CALLS = Ref(0)
@noinline act!(x) = (x .= tanh.(x); x)
function CRC.rrule(::typeof(act!), x::Vector{Float64})
    RULE_CALLS[] += 1
    y = copy(act!(x))
    return x, d -> (CRC.NoTangent(), (1 .- y .^ 2) .* CRC.unthunk(d))
end
function CRC.frule((_, dx), ::typeof(act!), x::Vector{Float64})
    (act!(x); dx .*= 1 .- x .^ 2; (x, dx))
end
# This `frule` does not update the derivative that it receives
@noinline square!(x) = (x .= x .^ 2; x)
function CRC.frule((_, dx), ::typeof(square!), x::Vector{Float64})
    (d = 2 .* x .* dx; (square!(x), d))
end
# LAPACK overwrites its argument: IRDiff only sees a foreign call
@noinline eigenvalues!(A) = LAPACK.syev!('N', 'U', A)
function CRC.rrule(::typeof(eigenvalues!), A::Matrix{Float64})
    E = eigen(Symmetric(A))
    return eigenvalues!(A),
    d -> (CRC.NoTangent(), E.vectors * Diagonal(CRC.unthunk(d)) * E.vectors')
end
# BLAS only writes into `C`
@noinline product!(C, A, B) = (BLAS.gemm!('N', 'N', 1.0, A, B, 0.0, C); C)
function CRC.rrule(
        ::typeof(product!), C::Matrix{Float64}, A::Matrix{Float64}, B::Matrix{Float64})
    return product!(C, A, B),
    d -> (CRC.NoTangent(), CRC.ZeroTangent(), CRC.unthunk(d) * B', A' * CRC.unthunk(d))
end
inner_act!(y) = (act!(y); nothing)
# The argument is given away: the rule is used
const GIVEN_AWAY = (x -> sum(act!(x .* 2) .* X), x -> sum(act!(exp.(x)) .* X),
    x -> (y = x .* 2; sum(y .* act!(copy(y)))), x -> (y = zeros(3);
    y .= x .* 2;
    sum(act!(y) .*
        X)),
    x -> (s = 0.0;
    for i in 1:3
        s += sum(act!(x .* i))
    end;
    s), x -> (z = act!(x .* 2); z[1] = x[2]; sum(z .* X)))
# It is used elsewhere: the code of the function is differentiated
const USED_ELSEWHERE = (x -> (y = x .* 2; act!(y); sum(y .* X)),
    x -> (y = x .* 2; s = sum(abs2, y); s + sum(act!(y) .* X)),
    x -> (y = x .* 2; z = act!(y); y .= x; sum(z .* X)),
    x -> (y = x .* 2;
    for _ in 1:3
        act!(y)
    end;
    sum(y .* X)), x -> (y = x .* 2; x[1] > 0 && act!(y); sum(y .* X)),
    x -> (y = x .* 2; act!(reshape(y, 3)); sum(y .* X)), x -> (y = x .* 2;
    inner_act!(y);
    sum(y .*
        X)),
    x -> (v = [x .* 2, x .* 3]; act!(v[1]); sum(v[1] .* X)))
const OVERWRITTEN_MATRICES = (x -> sum(abs2, eigvals!(Symmetric(gaps(x)))),
    x -> sum(real, eigen!(gaps(x) .+ x .* [0.1 0.2 0.3]).values .^ 2),
    x -> logdet(lu!(gaps(x))), x -> sum(lu!(gaps(x), RowMaximum()).U),
    x -> sum(LinearAlgebra.inv!(lu(gaps(x)))), x -> sum(LinearAlgebra.exp!(gaps(x) ./
                                                                           5)))
# One function for each case, since each warning is given once
for f in (:warned!, :ignored!, :imported!)
    @eval begin
        @noinline $f(x) = (x .= tanh.(x); x)
        CRC.rrule(::typeof($f), x::Vector{Float64}) = (y = copy($f(x));
        (
            x, d -> (CRC.NoTangent(), (1 .- y .^ 2) .* d)))
    end
end
IRDiff.@ignore_rules ignored!(::Vector{Float64})
IRDiff.@import_chainrule imported!(::Vector{Float64})
only_result(f) = x -> sum(f(x .* 2))
read_again(f) = x -> (y = x .* 2; f(y); sum(y))

@testset "No silent loss of a derivative" begin
    @testset "Foreign calls: $f" for f in (foreign_number, foreign_pointer,
        foreign_shifted_pointer, foreign_array, llvm_array, bits)
        @test_throws ArgumentError DI.gradient(f, REV, copy(X))
        @test_throws ArgumentError DI.gradient(f, FWD, copy(X))
    end
    @testset "Rules of the user are found, even for small functions" begin
        for b in (REV, FWD)
            @test DI.derivative(x -> c_sin(x)^2, b, 0.5) ≈ 2 * sin(0.5) * cos(0.5)
        end
        @test DI.gradient(total_cube, REV, [1.0, 2.0]) ≈ [3.0, 12.0]
    end
    @testset "Foreign calls on constants" begin
        for f in (x -> (t = time(); sum(abs2, x) + 0 * t),
                x -> sum(M \ x), x -> sum(inv(M) * x),
                x -> logdet(cholesky(Symmetric(M))) * x[1]),
            b in (REV, FWD)

            @test check(f, b)
        end
    end
    @testset "Factorizations" begin
        both = (x -> logdet(cholesky(Symmetric(spd(x)))), x -> logdet(cholesky(spd(x))),
            x -> sum(cholesky(Symmetric(spd(x))).U), x -> sum(cholesky(Symmetric(spd(x))).L),
            x -> sum(cholesky(Symmetric(spd(x))) \ x), x -> det(cholesky(spd(x))),
            x -> sum(abs2, lu(spd(x)).U), x -> sum(abs2, lu(gaps(x) .+ M) \ x),
            x -> sum(abs2, lu(gaps(x) .+ M) \ (x * x')),
            x -> sum(abs2, ldiv!(lu(gaps(x) .+ M), 2 .* x)),
            x -> sum(abs2, ldiv!(cholesky(spd(x)), 2 .* x)))
        for f in both, b in (REV, FWD)
            @test check(f, b)
        end
        for f in (x -> sum(abs2, svdvals(gaps(x))),
                x -> sum(abs2, eigvals(Symmetric(gaps(x)))),
                x -> sum(abs2, eigen(Symmetric(gaps(x))).values), x -> logdet(lu(spd(x))),
                x -> abs2(eigen(Symmetric(gaps(x))).vectors[1, 2])),
            b in (REV, FWD)

            @test check(f, b)
        end
        @test check(x -> sum(svd(gaps(x)).S), REV)
    end
    @testset "Recursive types" begin
        for f in (tree, list), b in (REV, FWD)
            @test check(f, b)
        end
    end
    @testset "Accumulation in immutable structs" begin
        d = Pair2(zeros(2), ones(2))
        accumulate_tangent!(d, Pair2([1.0, 2.0], [3.0, 4.0]))
        @test d.a == [1, 2] && d.b == [4, 5]
        accumulate_tangent!(d, IRDiff.ChainRulesCore.Tangent{typeof(d)}(; b = [1.0, 1.0]))
        @test d.a == [1, 2] && d.b == [5, 6]
    end
    @testset "Buffer inside another object, used by each call" begin
        for b in (REV, FWD), w in (() -> [zeros(3)], () -> (zeros(3),))
            @test check(x -> with_buffer(through_buffer!, w(), x), b)
            @test check(x -> with_buffer(broadcast_buffer!, w(), x), b)
        end
    end
    @testset "Broadcasts over tuples" begin
        for f in TUPLE_BROADCASTS, b in (REV, FWD)
            @test check(f, b)
        end
    end
    @testset "Memory that a called function writes" begin
        for f in KNOWN_WRITES, b in (REV, FWD)
            @test check(written_by(f), b)
        end
        for f in RAW_WRITES
            @test_throws "cannot differentiate" DI.gradient(written_by(f), REV, X)
        end
        for f in FOREIGN_READS
            @test check(f, REV)
        end
    end
    @testset "Functions and arguments known when the program runs" begin
        for f in HIDDEN
            @test check(f, FWD)
            @test_throws "only known when the program runs" DI.gradient(f, REV, X)
        end
    end
    @testset "Rules of ChainRules that modify their arguments" begin
        for f in GIVEN_AWAY
            RULE_CALLS[] = 0
            @test check(f, REV) && RULE_CALLS[] > 0
        end
        for f in USED_ELSEWHERE
            RULE_CALLS[] = 0
            @test check(f, REV) && RULE_CALLS[] == 0
        end
        # One direction, then several from the same first values
        for f in (GIVEN_AWAY..., USED_ELSEWHERE..., x -> sum(square!(x .* 2) .* X),
            x -> (y = x .* 2; square!(y); sum(y .* X)), OVERWRITTEN_MATRICES...)
            @test check(f, FWD)
            @test DI.derivative(t -> f(X .+ t), FWD, 0.0)≈sum(finite_differences(f, X)) atol=1e-4
        end
        @test check(x -> sum(abs2, eigenvalues!(gaps(x))), REV)
        @test_throws "foreign call" DI.gradient(
            x -> (A = gaps(x); s = sum(abs2, A); s + sum(eigenvalues!(A))), REV, X)
        @test check(
            x -> (A = gaps(x); sum(product!(zeros(3, 3), A, A)) + sum(abs2, A)), REV)
        b = AutoIRDiff()
        @test_logs (:warn, r"uses the `rrule`.*@ignore_rules.*chainrules_warn = false") DI.gradient(
            only_result(warned!), b, X)
        @test_logs (
            :warn, r"does not use the `rrule`.*@ignore_rules.*chainrules_warn = false") DI.gradient(
            read_again(warned!), b, X)
        @test_logs DI.gradient(only_result(ignored!), b, X)
        @test_logs DI.gradient(read_again(ignored!), b, X)
        @test_logs DI.gradient(only_result(imported!), b, X)
    end
    @testset "Values kept by the task, in an `IdDict`" begin
        kept(x) = (task_local_storage(:silent_a, x[1]);
        task_local_storage(:silent_a)::Float64 *
        x[2])
        scoped(x) = task_local_storage(
            () -> 2 * task_local_storage(:silent_b)::Float64, :silent_b, x[1])
        for b in (REV, FWD), f in (kept, scoped)
            @test_throws ArgumentError DI.gradient(f, b, X)
        end
    end
    @testset "Values whose type is lost" begin
        @testset "Numbers in a `Vector{Any}`" for f in (
            x -> (v = Any[x[1], 2.0]; (v[1]::Float64)^2),
            x -> (v = Any[x[1], x[2]]; (v[2]::Float64)^2),
            x -> (v = Any[x[1], 3]; x[2] * (v[2]::Int)),
            x -> (v = Any[x[1], 2.0]; a = v[1]::Float64; v[1] = x[2]; a * (v[1]::Float64)))
            @test check(f, REV)
            @test check(f, FWD)
        end
        # The result of `ldiv!` is not used: Julia forgets its type
        @test check(x -> (y = x .* 2; ldiv!(lu(SPD), y); sum(abs2, y)), REV)
        @test check(
            x -> (y = x .* 2; ldiv!(cholesky(Symmetric(SPD)), y); sum(abs2, y)), REV)
        # A global that is not constant, read by the reverse pass too
        @test check(x -> sum(abs2, scale * x[1] .* x), REV)
        @test check(x -> sum(x) * (untyped::Float64), REV)
        @test_throws "Declare it `const`" DI.gradient(x -> sum(untyped_matrix * x), REV, X)
        @test_throws "concrete fields" DI.gradient(
            x -> (v = Any[x]; sum(v[1]::Vector{Float64})), REV, X)
    end
    @testset "Atomic fields" for f in (
        x -> (a = Threads.Atomic{Float64}(0.0); a[] = x[1]; a[]^2),
        x -> (a = Threads.Atomic{Float64}(0.0); a[] = x[1]; s = a[]; a[] = x[2]; s * a[]),
        x -> (a = AtomicCounter(0.0); @atomic(a.v=x[1]); @atomic(a.v)^2))
        @test check(f, REV)
        @test check(f, FWD)
    end
end

end # module
