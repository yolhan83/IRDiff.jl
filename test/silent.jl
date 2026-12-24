module SilentTests

# A derivative is right or an error is thrown: it is never lost silently

using IRDiff, JLArrays, LinearAlgebra, Random, SparseArrays, StaticArrays, Test
using IRDiff: ChainRulesCore
using IRDiff.EnzymeCore: EnzymeRules
import DifferentiationInterface as DI

# These tests check rules of ChainRules on purpose: no warning for them
const REV = AutoIRDiff(chainrules_warn = false, boxes_warn = false)
const FWD = AutoIRDiffForward(chainrules_warn = false, boxes_warn = false)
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
        # The numbers of a mutable object have no cotangent of their own: they are lost with its shadow
        @testset "Mutable objects in untyped containers" for f in (
            x -> (v = Any[Ref(x[1]^2)]; (v[1]::Base.RefValue{Float64})[]),
            x -> (v = Any[(x[1], Ref(x[1]^2))];
            t = v[1]::Tuple{Float64,Base.RefValue{Float64}};
            t[1] + t[2][]),
            x -> (d = Dict{Symbol,Any}(:a => Ref(x[1]^2));
            (d[:a]::Base.RefValue{Float64})[]))
            @test_throws "concrete fields" DI.gradient(f, REV, X)
            @test check(f, FWD)
        end
        @test check(x -> (v = [Ref(x[1]^2)]; v[1][]), REV)
    end
    @testset "Atomic fields" for f in (
        x -> (a = Threads.Atomic{Float64}(0.0); a[] = x[1]; a[]^2),
        x -> (a = Threads.Atomic{Float64}(0.0); a[] = x[1]; s = a[]; a[] = x[2]; s * a[]),
        x -> (a = AtomicCounter(0.0); @atomic(a.v=x[1]); @atomic(a.v)^2))
        @test check(f, REV)
        @test check(f, FWD)
    end
end

mutable struct MyRef{T}
    val::T
end
mutable struct CountingCall
    n::Int
end
(c::CountingCall)(v) = (c.n += 1; c.n * v)
const CALL_COUNTER = Ref(0)
const GLOBAL_WEIGHTS = [1.0, 2.0, 3.0]

# The reverse pass must not call again a function with a state: it would use other numbers than the primal
@testset "Broadcast of a function with a state" begin
    x = [0.1, 0.2, 0.3]
    counters = [
        "Ref" => () -> (n = Ref(0); v -> (n[] += 1; n[] * v)),
        "mutable struct" => () -> (n = MyRef(0); v -> (n.val += 1; n.val * v)),
        "callable object" => () -> CountingCall(0),
        "array" => () -> (n = [0]; v -> (n[1] += 1; n[1] * v)),
        "global" => () -> (CALL_COUNTER[] = 0;
        v -> (CALL_COUNTER[] += 1;
        CALL_COUNTER[] *
        v))]
    @testset "$name" for (name, counter) in counters,
        backend in (AutoIRDiff(), AutoIRDiffForward())

        for f in (
            x -> sum(counter().(x)), x -> (y = similar(x); y .= counter().(x); sum(y)),
            x -> sum(counter().((x[1], x[2], x[3]))), x -> sum(broadcast(counter(), x)))
            y, g = DI.value_and_gradient(f, backend, x)
            @test y ≈ 1.4
            @test g ≈ [1.0, 2.0, 3.0]
        end
        @test DI.gradient(x -> sum(2 .* counter().(x) .+ x), backend, x) ≈ [3.0, 5.0, 7.0]
    end
    # Linear in `x`: the gradient must use the random numbers of the primal
    @testset "random numbers" for backend in (AutoIRDiff(), AutoIRDiffForward())
        for f in (x -> sum((v -> v * rand()).(x)), x -> sum(x .* rand.()),
            x -> (y = similar(x); y .= (v -> v * randn()).(x); sum(y)),
            x -> sum((v -> v * rand()).(@view x[1:2])))
            y, g = DI.value_and_gradient(f, backend, x)
            @test y ≈ g' * x
        end
    end
    @testset "global array overwritten after the broadcast" for backend in (
        AutoIRDiff(), AutoIRDiffForward())
        GLOBAL_WEIGHTS .= [1.0, 2.0, 3.0]
        f(x) = (y = ((v, i) -> v * GLOBAL_WEIGHTS[i]).(x, 1:3); GLOBAL_WEIGHTS .= 7; sum(y))
        @test DI.gradient(f, backend, x) ≈ [1.0, 2.0, 3.0]
    end
end

@testset "Structured matrices and a function with a state" begin
    x, u = [0.1, 0.2, 0.3], [1.0 1.0 1.0]
    counted() = (n = MyRef(0); v -> (n.val += 1; n.val * v))
    @testset "$name" for (name, matrix) in (
        "Diagonal" => Diagonal, "Symmetric" => x -> Symmetric(x * u),
        "Hermitian" => x -> Hermitian(x * u), "UpperTriangular" => x -> UpperTriangular(x *
                                                                                        u),
        "UnitLowerTriangular" => x -> UnitLowerTriangular(x * u))
        f(x) = sum(abs2, counted().(matrix(x)))
        in_place(x) = (y = x * u; y .= counted().(matrix(x)); sum(abs2, y))
        function dense(x)
            (n = MyRef(0); sum(abs2, (v -> (n.val += 1; n.val * (v + 1))).(matrix(x))))
        end
        in_same(x) = (y = matrix(copy(x)); y .= counted().(matrix(x)); sum(abs2, y))
        # Base refuses to store such values in the others, and in a `Symmetric` before Julia 1.14
        stores = matrix(x) isa Union{Diagonal,UpperTriangular} ||
                 matrix(x) isa Symmetric && VERSION >= v"1.14-"
        if !stores && matrix(x) isa Symmetric
            @test_throws ArgumentError in_same(x)
            for backend in (REV, FWD)
                @test_throws ArgumentError DI.gradient(in_same, backend, x)
            end
        end
        programs = stores ? (f, dense, in_place, in_same) : (f, dense, in_place)
        for g in programs, backend in (REV, FWD)
            y, dx = DI.value_and_gradient(g, backend, x)
            @test y ≈ g(x)
            @test dx≈finite_differences(g, x) atol=1e-5
        end
        # A full matrix, although each part is symmetric
        random(x) = sum((v -> v * rand()).(matrix(x)) .- (v -> v * 0.0).(matrix(x)))
        name == "UnitLowerTriangular" && continue
        for backend in (REV, FWD)
            y, dx = DI.value_and_gradient(random, backend, x)
            @test y ≈ dx' * x
        end
    end
end

@testset "Arrays of packages and a function with a state" begin
    x = [0.4, 0.9, 1.3]
    # No dual number for `BigFloat`: the function has a plan of its own, here with a single active argument
    for backend in (REV, FWD)
        @test DI.gradient(x -> Float64(sum(sin.(big.(x)))), backend, x) ≈ cos.(x)
        @test check(x -> sum(sin.(Diagonal(big.(x)))), backend, x)
    end
    counted(x) = (n = MyRef(0); v -> (n.val += 1; n.val * v))
    @testset "$name" for (name, array) in (
        "sparse" => x -> sparse([1, 2, 3], [2, 1, 3], x),
        "Tridiagonal" => x -> Tridiagonal(x[1:2], x, x[2:3]),
        "Bidiagonal" => x -> Bidiagonal(x, x[1:2], :U), "MVector" => MVector{3},
        "SizedVector" => SizedVector{3}, "SVector" => SVector{3})
        in_place(x) = (y = zeros(size(array(x))); y .= counted(x).(array(x)); sum(abs2, y))
        for g in (x -> sum(abs2, counted(x).(array(x))), in_place), backend in (REV, FWD)
            @test check(g, backend, x)
        end
        for backend in (REV, FWD)
            y, dx = DI.value_and_gradient(
                x -> sum((v -> v * rand()).(array(x))), backend, x)
            @test y ≈ dx' * x
        end
    end
    @testset "adjoint" for wrap in (adjoint, transpose),
        array in (SVector{3}, sparse, identity),
        backend in (REV, FWD)

        @test check(x -> sum(abs2, counted(x).(wrap(array(x)))), backend, x)
        @test check(x -> sum(array(x) .* wrap(array(x))), backend, x)
    end
    @testset "GPU" for f in (x -> sum((v -> v * rand()).(x)), x -> sum(v -> v * rand(), x),
        x -> mapreduce(v -> v * rand(), +, x),
        x -> (y = similar(x); y .= (v -> v * rand()).(x); sum(y)))
        y, dx = DI.value_and_gradient(f, REV, JLArray(x))
        @test y ≈ Array(dx)' * x
        # Linear: the derivative along `x` is the value. A forward gradient would draw other numbers for each entry.
        y, dy = DI.value_and_pushforward(f, FWD, JLArray(x), (JLArray(x),))
        @test y ≈ only(dy)
    end
end

# The shadow of the destination is made with it, and an immutable array has none
@testset "Stores of static arrays, and new arrays of a GPU" begin
    @testset "static" for f in (
        x -> (y = zeros(3); y .= SVector{3}(x); sum(abs2, y)),
        x -> (y = ones(3); y .+= 2 .* SVector{3}(x); sum(abs2, y)),
        x -> (y = zeros(3, 2); y .= SVector{3}(x); sum(abs2, y)))
        @test check(f, REV)
        @test check(f, FWD)
    end
    @testset "GPU" for new in (similar, zero, x -> similar(x, 3), x -> typeof(x)(undef, 3)),
        backend in (REV, FWD)

        f(x) = (y = new(x); y .= 2 .* x; sum(abs2, y))
        @test Array(DI.gradient(f, backend, JLArray(X))) ≈ 8 .* X
    end
end

mutable struct Unset
    v::Any
    Unset() = new()
end
@testset "Objects made without a value" begin
    fill_later!(s, v) = (s.v = v; nothing)
    for f in (x -> (s = Unset(); s.v = x[1]^2; (s.v::Float64) * x[2]),
        x -> (s = Unset();
        s.v = 0.0;
        for v in x
            s.v = (s.v::Float64) + v^2
        end;
        s.v::Float64),
        x -> (s = Unset(); s.v = x[1]^2; y = s.v::Float64; s.v = 3; y * (s.v::Int)),
        x -> (s = Unset();
        fill_later!(s, x[1]^2);
        y = s.v::Float64;
        fill_later!(s, x[2]);
        y * (s.v::Float64)),
        x -> (a::Float64 = 1.0; a = a + x[1]; sum(map(v -> v * a, x))),
        x -> (n::Int = 0; sum(map(v -> (n += 1; n * v), x))))
        @test check(f, REV)
        @test check(f, FWD)
    end
end

# Its result has no derivative, what it writes does
write_square!(i, y, x) = (y[i] = x[i]^2; nothing)
@testset "Functions called for what they write: $(typeof(backend))" for backend in (
    REV, FWD)
    @testset "result $r" for r in (nothing, 1, true)
        into(call) = x -> (y = zeros(3); call(i -> (y[i] = x[i]^2; r)); sum(abs2, y))
        for call in (
            g -> map(g, 1:3), g -> foreach(g, 1:3), g -> g.(1:3), g -> map(g, (1, 2, 3)),
            g -> map(g, [1 2; 3 1]), g -> map(g, 1:1:3))
            @test check(into(call), backend)
        end
        r === nothing && continue
        for call in (g -> sum(g, 1:3), g -> sum(g, [1, 2, 3]), g -> sum(g, 1:1:3),
            g -> maximum(g, 1:3), g -> count(i -> g(i) == 1, 1:3),
            g -> map!(g, zeros(Int, 3), 1:3), g -> (zeros(Int, 3) .= g.(1:3)))
            @test check(into(call), backend)
        end
    end
    @test check(x -> (y = zeros(3); write_square!.(1:3, Ref(y), Ref(x)); sum(y)), backend)
end

@testset "Sums of functions that give arrays" for f in (
    x -> sum(abs2, sum(v -> [v, v * x[1]], x)), x -> sum(abs2, sum(i -> [x[i], 1.0], 1:3)),
    x -> sum(abs2, sum(v -> [v v^2], x)),
    x -> sum(abs2, sum(v -> [v, v * x[1]], x; init = zeros(2))))
    @test check(f, REV)
    @test check(f, FWD)
end

# What a called function modifies
in_loop!(a, b) = (for i in 1:3
    a[1] += 1
    a = i == 1 ? b : a
end;
nothing)
in_list!(a, b) = (l = [a, b];
for v in l
    v[1] = 0
end;
nothing)
in_copy!(a, b) = (l = copy([a]); l[1][1] = 0; nothing)
in_dict!(a, b) = (d = Dict(1 => a); d[2] = b; d[2][1] = 0; nothing)
in_task!(a, b) = (wait(Threads.@spawn (a[1] = 0.0)); nothing)
only_reads(a, b) = (s = copy(a);
for i in 1:3
    s[i] += b[i]
    s = 2 .* s
end;
s)
reads_in_task(a, b) = fetch(Threads.@spawn sum(a))
@testset "Arguments that a function modifies" begin
    modified(f) = IRDiff._call_params(
        IRDiff.TypeRef(Tuple{typeof(f),Vector{Float64},Vector{Float64}}),
        IRDiff.IRDiffConfig(), Base.get_world_counter()).mutated
    @test modified(in_loop!) == [2, 3]
    @test modified(in_list!) == [2, 3]
    @test 2 in modified(in_copy!)
    @test 3 in modified(in_dict!)
    @test 2 in modified(in_task!)
    @test isempty(modified(only_reads))
    @test isempty(modified(reads_in_task))
end

@noinline boxed_counter() = (n = 0; v -> (n += 1; n * v))
sum_of_calls(f, x) = (s = 0.0;
for v in x
    s += f(v)
end;
s)
mutable struct WithContents
    contents::Float64
end
# Julia does not know the type of a variable that a closure assigns: IRDiff finds it (`boxes.jl`)
@testset "Variables that a closure assigns" begin
    @testset "$name" for (name, f) in (
            "counter" => x -> (n = 0; sum(map(v -> (n += 1; n * v), x))),
            "counter, broadcast" => x -> (n = 0; sum((v -> (n += 1; n * v)).(x))),
            "counter, in place" => x -> (n = 0; y = zero(x); y .= (v -> (n += 1; n * v)).(x); sum(y)),
            "counter, Diagonal" => x -> (n = 0;
            sum(
                abs2, (v -> (n += 1; n * v)).(Diagonal(x)))),
            "sum" => x -> (s = 0.0; foreach(v -> (s += v^2), x); s),
            "sum in a sum" => x -> (c = 0.0; t = sum(v -> (c += v; c * v), x); t + c),
            "assigned before the closure" => x -> (a = 1.0;
            a = a + x[1];
            sum(map(
                v -> v * a, x))),
            "assigned in a branch" => x -> (a = x[1];
            if a < 1
                a = 2a
            end;
            sum(map(v -> v * a, x))),
            "same name outside" => x -> (r = map(v -> (s = v^2; s * 2), x); s = sum(r); s),
            "Int then Float64" => x -> (s = 0; foreach(v -> (s += v^2), x); s),
            "nothing then Float64" => x -> (m = nothing;
            foreach(v -> (m = m === nothing ? v : m * v), x);
            m::Float64),
            "array" => x -> (u = copy(x); g = () -> (u = 2 .* u); g(); g(); sum(abs2, u)),
            "tuple" => x -> (p = (0.0, 0);
            foreach(v -> (p = (p[1] + v^2, p[2] + 1)), x);
            p[1] *
            p[2]),
            "nested closures" => x -> (s = 0.0;
            foreach(
                v -> foreach(w -> (s += v * w), x), x);
            s),
            "variables that depend on each other" => x -> (a = x[1];
            b = 1.0;
            c = 1.0;
            f = () -> (a = a * 2);
            g = () -> (b = a + 1);
            h = () -> (c = b * a);
            f();
            g();
            h();
            f();
            g();
            h();
            c),
            "made by another function" => x -> sum_of_calls(boxed_counter(), x),
            "a field with the same name" => x -> (n = 0;
            m = WithContents(2.0);
            foreach(v -> (n += 1), x);
            Core.setfield!(m, :contents, x[1]^2);
            Core.getfield(m, :contents) * n),
            # A new type at each call: the search stops
            "types without end" => x -> (n = 1;
            g = () -> (n = (n, 1));
            g();
            g();
            g();
            sum(x) * (n isa Tuple ? 2.0 : 1.0)),
            "elements that write" => x -> (dU = zeros(3);
            s = 0.0;
            map(1:3) do e
                f = x[e]^2
                s = max(s, f)
                dU[e] += f
                dU[mod1(e + 1, 3)] -= f / 2
                nothing
            end;
            sum(abs2, dU) + s)), backend in (REV, FWD)
        y, dx = DI.value_and_gradient(f, backend, copy(X))
        @test y ≈ f(X)
        @test dx≈finite_differences(f, X) atol=1e-5
    end
    # Julia computes all the elements when it does not know their type
    @testset "boxed counter and captured number, $(typeof(array(X)))" for array in (
            x -> Bidiagonal(x, x[1:2], :U), x -> UpperTriangular(x * x'), x -> Symmetric(x *
                                                                                         x')),
        backend in (REV, FWD)

        f(x) = (n = 0; a = x[1]; sum((v -> (n += 1; n * v * a)).(array(x))))
        y, dx = DI.value_and_gradient(f, backend, X)
        @test y ≈ f(X)
        @test dx≈finite_differences(f, X) atol=1e-5
    end
    # A counter and a derivative of its own
    @testset "forward, counter and captured number, $(typeof(array(X)))" for array in (
        Diagonal, x -> Bidiagonal(x, x[1:2], :U), x -> UpperTriangular(x * x'))
        f(x) = (n = Ref(0); a = x[1]; sum((v -> (n[] += 1; n[] * v * a)).(array(x))))
        y, dx = DI.value_and_gradient(f, FWD, X)
        @test y ≈ f(X)
        @test dx≈finite_differences(f, X) atol=1e-5
    end
    # In reverse mode, the loop over all the elements would not make the calls of Julia
    @testset "refused, counter and captured number, $(typeof(array(X)))" for array in (
        Diagonal, x -> Bidiagonal(x, x[1:2], :U), x -> UpperTriangular(x * x'))
        for f in (
            x -> (n = Ref(0); a = x[1]; sum((v -> (n[] += 1; n[] * v * a)).(array(x)))),
            x -> (n = Ref(0);
            a = x[1];
            y = copy(array(x));
            y .= (v -> (n[] += 1;
            n[] * v *
            a)).(y);
            sum(y)))
            err = @test_throws ArgumentError DI.gradient(f, REV, X)
            @test occursin("modifies memory, such as a counter", err.value.msg)
        end
        # Without a counter, nothing is refused
        @test check(x -> (a = x[1]; sum((v -> v * a).(array(x)))), REV)
    end
    @testset "forward, counter, in place, $(typeof(array(X)))" for array in (
        Diagonal, x -> Bidiagonal(x, x[1:2], :U), x -> UpperTriangular(x * x'),
        x -> MVector{3}(x[1], x[2], x[3]))
        @test check(
            x -> (n = Ref(0);
            a = x[1];
            y = copy(array(x));
            y .= (v -> (n[] += 1;
            n[] * v *
            a)).(array(x));
            sum(y)),
            FWD)
    end
    @testset "refused, counter, sparse matrix" for backend in (REV, FWD),
        apply in (
            (g, A) -> sum(g.(A)), (g, A) -> sum(g, A), (g, A) -> mapreduce(g, +, A),
            (g, A) -> sum(abs2, sum(g, A; dims = 1)), (g, A) -> maximum(g, A), (g, A) -> prod(
                g, A))

        function f(x)
            (n = Ref(0);
            a = x[1];
            apply(
                v -> (n[] += 1; n[] * v * a), sparse([1, 2, 3], [2, 1, 3], x)))
        end
        @test_throws ArgumentError DI.gradient(f, backend, X)
    end
    # Base calls the function before the reduction. The products are large: the tolerance is relative.
    close_to_differences(f, backend) = isapprox(
        DI.gradient(f, backend, copy(X)), finite_differences(f, X); rtol = 1e-6)
    @testset "counter, reduction over `dims`" for backend in (REV, FWD),
        reduce in (sum, prod, maximum, minimum), d in (1, 2, (1, 2))

        @test close_to_differences(
            x -> (n = Ref(0);
            sum(abs2,
                reduce(v -> (n[] += 1; n[] * v),
                    [x[1] x[2] x[3]; x[2]^2 x[1] 2x[1]]; dims = d))),
            backend)
    end
    # LinearAlgebra reduces the parent of a transposed matrix, in the order of its elements
    @testset "counter, transposed matrix" for backend in (REV, FWD),
        reduce in (sum, prod, maximum, minimum),
        flip in (adjoint, transpose, A -> A isa Vector ? A : PermutedDimsArray(A, (2, 1)))

        m(x) = flip([x[1] x[2] x[3]; x[2]^2 x[1] 2x[1]])
        counter() = (n = Ref(0); v -> (n[] += 1; n[] * v))
        @test close_to_differences(x -> reduce(counter(), m(x)), backend)
        for d in (1, 2, (1, 2), 3)
            @test close_to_differences(
                x -> sum(abs2, reduce(counter(), m(x); dims = d)), backend)
        end
        @test close_to_differences(
            x -> sum(abs2, reduce(counter(), flip(x .^ 2); dims = 2)), backend)
    end
    @testset "transposed complex matrix" for backend in (REV, FWD),
        flip in (adjoint, transpose)

        function z(x)
            flip([complex(x[1], x[2]) complex(x[3], x[1]);
                  complex(x[2], 1.0) complex(x[1], x[3])])
        end
        @test close_to_differences(x -> mapreduce(v -> real(v) * imag(v), +, z(x)), backend)
        counted(x) = (n = Ref(0); sum(v -> (n[] += 1; n[] * (real(v) + 2imag(v))), z(x)))
        @test close_to_differences(counted, backend)
    end
    @testset "counter, several arrays with a structure" begin
        two(x) = (n = Ref(0);
        D = Diagonal(x);
        y = copy(D);
        map!(
            (v, w) -> (n[] += 1; n[] * v * w), y, D, D);
        sum(y))
        @test check(two, REV)
        @test_throws ArgumentError DI.gradient(two, FWD, X)
        one(x) = (n = Ref(0);
        sum(map(
            v -> (n[] += 1; n[] * v), sparse([1, 2, 3], [2, 1, 3], x))))
        @test_throws ArgumentError DI.gradient(one, REV, X)
        @test check(one, FWD)
    end
    # Not all the writes are known: forward mode still works, and reverse mode must not give another result
    hidden(x) = (n = 0; g = v -> (n = v * 1.0; n); Any[g][1](x[1]); n + x[2])
    @test check(hidden, FWD)
    @test_throws ArgumentError DI.gradient(hidden, REV, X)
    never(x) = (n = 1.0; g = () -> (n = "a"); n += x[1]; sum(map(v -> v * n, x)))
    @test check(never, FWD)
    @test_throws ArgumentError DI.gradient(never, REV, X)
end

@testset "a number or an array" begin
    choose(k) = k == 1 ? (:) : k == 2 ? 2 : k == 3 ? (1:2) : [1, 3]
    pick = Ref(1)
    @testset "index of type $(typeof(choose(k)))" for k in 1:4, backend in (REV, FWD)
        pick[] = k
        @test check(x -> sum(x[choose(pick[])]) * x[1], backend)
        @test check(
            x -> (i = pick[] == k ? choose(pick[]) : 1; sum(abs2, (x * x')[i, 1])), backend)
    end
    pick[] = 2
    @test check(x -> (i = pick[] == 1 ? (:) : 2; sum(x[i])), REV)
    @test check(x -> (s = 0.0;
        for k in 1:3
            i = k == 2 ? (:) : k
            s += k * sum(x[i])^2
        end;
        s), REV)
    # Base chooses the index of the first slice this way
    @test check(x -> sum(abs2, mapslices(sum, x * x'; dims = 1)), REV)
    @test check(x -> (a = x[2]; sum(abs2, mapslices(v -> v[1] * a, x * x'; dims = 2))), REV)
end

# Only the caller uses the object: the function that creates it takes back the cotangents of its numbers
mutable struct Mutable
    a::Float64
    b::NTuple{2,Float64}
end
@noinline new_ref(x) = Ref(2x[1])
@noinline new_mutable(x) = Mutable(x[1] * x[2], (3x[2], x[3]^2))
@noinline new_static(x) = MVector{3}(2x[1], x[2]^2, x[3])
@noinline new_either(x) = x[1] > 0 ? Ref(x[1] * x[2]) : Ref(x[3])
@testset "mutable object returned by a function" begin
    for f in (x -> new_ref(x)[]^2, x -> (m = new_mutable(x); m.a * m.b[1] + m.b[2]),
        x -> sum(abs2, new_static(x)),
        x -> sum(abs2, map(v -> 2v, MVector{3}(x[1], x[2], x[3]))), x -> new_either(x)[]^2,
        x -> (s = 0.0;
        for _ in 1:3
            r = new_ref(x)
            r[] *= x[2]
            s += r[]
        end;
        s))
        @test check(f, REV)
        @test check(f, FWD)
    end
end

# A `break` inside an `if` that other code of the iteration follows: the reverse pass used to run this code for the last
# iteration too
const COLUMNS = [1, 2, 3, 5]
function break_in_if(x)
    s = 0.0
    for c in 1:3
        k = COLUMNS[c]
        while true
            if k < 99
                k < COLUMNS[c + 1] || break
                v = x[k]
            else
                v = 2x[k]
            end
            k += 1
            s += v^2
        end
    end
    return s
end
function break_and_continue(x)
    s, k = 0.0, 0
    while true
        k += 1
        if isodd(k)
            k > 4 && break
            x[k] > 1.9 && continue
            v = x[k]
        else
            k > 4 && break
            v = 2x[k]
        end
        s += v^2
    end
    return s
end
function break_with_mutation(x)
    y, k = copy(x), 0
    while true
        k += 1
        if k > 1
            if k == 4
                y[1] *= 2
                break
            end
            y[k] *= y[k - 1]
        end
        y[k] = y[k]^2
    end
    return sum(y)
end
function return_in_loop(x)
    s, n = x[1], 0
    while true
        n += 1
        if s < 3
            n > 6 && break
            s = s * 1.5 + x[3]
        elseif s < 50
            s = s * s
        else
            return s * x[4]
        end
        s += sin(x[4])
    end
    return s^2
end
@testset "Exit from a loop inside an if" begin
    x = [0.6, 1.5, 2.0, 0.7]
    for f in (break_in_if, break_and_continue, break_with_mutation, return_in_loop),
        b in (REV, FWD)

        @test check(f, b, x)
    end
    for f in (break_in_if, break_and_continue)
        H = DI.hessian(f, DI.SecondOrder(FWD, REV), x)
        @test H ≈ DI.hessian(f, DI.SecondOrder(FWD, FWD), x)
    end
end

# Julia sorts numbers as integers with the same bits from 11 elements on
@testset "Sort" begin
    x = [-1.5 + 0.37 * mod(7i, 20) for i in 1:20]
    c = 1.0:20.0
    for f in (x -> dot(sort(x), c), x -> dot(sort(x; rev = true), c),
            x -> dot(sort(x; by = abs), c), x -> (y = copy(x); sort!(y); dot(y, c)),
            x -> (y = copy(x); sort!(view(y, 3:18)); dot(y, c)),
            x -> partialsort(x, 3), x -> (y = copy(x); dot(partialsort!(y, 3:6), 1:4)),
            x -> dot(sort(reshape(vcat(x, 2x), 20, 2); dims = 1), [c c])),
        b in (REV, FWD)

        @test check(f, b, x)
    end
end

@testset "Random numbers" begin
    x = [0.6, 1.5, 2.0]
    function sde(fill_random!, x)
        rng, dw, u = Xoshiro(1), zeros(3), copy(x)
        for _ in 1:3
            fill_random!(rng, dw)
            u .= 0.9 .* u .+ 0.3 .* u .* dw
        end
        return sum(abs2, u)
    end
    # The buffer has held differentiated numbers
    function reused(fill_random!, x)
        t = x .^ 2
        s = sum(t)
        fill_random!(Xoshiro(1), t)
        return s + dot(t, x)
    end
    for fill_random! in (randn!, rand!, randexp!), b in (REV, FWD)
        @test check(x -> sde(fill_random!, x), b, x)
        @test check(x -> reused(fill_random!, x), b, x)
    end
    f(x) = dot(x, randn(Xoshiro(3), 3))
    for b in (REV, FWD)
        y, g = DI.value_and_gradient(f, b, x)
        @test y == f(x) && g ≈ randn(Xoshiro(3), 3)
        @test check(x -> sum(x[1] .* rand(Xoshiro(1), 20)), b, x)
    end
    @test check(
        x -> sde(randn!, x), AutoIRDiff(checkpointing = Revolve(2)), x)
end

@testset "Sparse matrices made of active values" begin
    x = [0.6, 1.5, 2.0, 0.7, -1.2, 0.4]
    A(x) = sparse([1, 2, 3, 1], [1, 2, 3, 3], x[1:4])
    S = sparse([1.0 0 2; 0 3 0; 4 0 5])
    for f in (x -> sum(abs2, A(x) * x[4:6]), x -> sum(abs2, A(x)' * x[4:6]),
            x -> sum(abs2, A(x) * A(x)'), x -> sum(abs2, (x[1] * S + x[2] * I) * x[4:6]),
            x -> sum(A(x)) * x[1], x -> sum(abs2, view(A(x), :, 1:2) * x[1:2]),
            x -> sum(abs2, UpperTriangular(A(x)) * x[4:6]),
            x -> sum(abs2, Symmetric(A(x)) * x[4:6]),
            x -> sum(abs2, M * sparsevec([1, 3], x[1:2])),
            x -> (B = A(x); B[1, 3] = x[5]^2; B[2, 2] *= x[1]; sum(abs2, B * x[4:6]))),
        b in (REV, FWD)

        @test check(f, b, x)
    end
end

# Writes that change which entries are stored
@testset "New entries of a sparse array" begin
    x = [0.6, 1.5, 2.0, 0.7, -1.2, 0.4]
    A(x) = sparse([1, 2, 3, 1], [1, 2, 3, 3], x[1:4])
    q(B, x) = sum(abs2, B * x[4:6])
    function assembled(x)
        B, s = spzeros(3, 3), 0.0
        for i in 1:3, j in 1:3
            abs(i - j) <= 1 && (B[i, j] += x[i] * x[j + 3])
            i == j && (s += q(B, x))
        end
        return s
    end
    function used_before(x)
        B = A(x)
        s = q(B, x)
        B[2, 1] = x[5]
        B[3, 1] = x[6]^2
        B[2, 1] *= x[1]
        return s * q(B, x)
    end
    function in_vector(x)
        u = sparsevec([1], x[1:1], 3)
        u[3] = x[2]
        u[2] = x[3]
        return sum(abs2, u) + dot(u, x[4:6])
    end
    function into_constant(x)
        B = sparse([1.0 0 0; 0 2 0; 0 0 3])
        B[1, 2] = x[1]
        return q(B, x)
    end
    into(write!) = x -> (B = A(x); write!(B, x); q(B, x))
    writes = ((B, x) -> B[:, 1] = x[4:6], (B, x) -> B[2, :] = x[4:6],
        (B, x) -> B[1:2, 1:2] = x[1:2] * x[3:4]', (B, x) -> B[1:2, 2] .= x[5],
        (B, x) -> B[:, 1] .= x[4:6] .^ 2, (B, x) -> B[:, 1] .+= x[4:6],
        (B, x) -> B .= B .* x[5] .+ sparse(x[1:3] * x[4:6]'),
        (B, x) -> view(B, :, 1)[2] = x[5], (B, x) -> B[2] = x[5],
        (B, x) -> B[:, 1] = sparsevec([2], x[5:5], 3), (B, x) -> B[2, 1] = 5.0,
        # Through a transpose or a view of one
        (B, x) -> B'[3, 2] = x[5]^2, (B, x) -> transpose(B)[3, 2] = x[5]^2,
        (B, x) -> B'[4] = x[5], (B, x) -> B'[:, 1] = x[4:6],
        (B, x) -> B'[1:2, 2:3] = x[1:2] * x[3:4]', (B, x) -> B' .= x[1:3] .* x[4:6]',
        (B, x) -> B' .= x[5], (B, x) -> view(B', :, 2)[3] = x[5]^2,
        (B, x) -> view(B', :, 2) .= x[4:6], (B, x) -> view(B, :, 2:3)'[2, 2] = x[5]^2,
        (B, x) -> view(B, :, 2)[1:2] = x[4:5])
    for f in (assembled, used_before, in_vector, into_constant, map(into, writes)...),
        b in (REV, FWD)

        @test check(f, b, x)
    end
    # Complex numbers and vectors
    f1 = x -> (B = spzeros(ComplexF64, 2, 2);
    B'[1, 2] = Complex(x[1], x[2]);
    abs2(sum(B .* [1 2im; 3im 4]) + x[3]))
    f2 = x -> (v = sparsevec([1], x[1:1], 3); v'[1, 3] = x[2]^2; sum(abs2, v) * x[3])
    @test all(check(f, b) for f in (f1, f2), b in (REV, FWD))
    @test_throws DimensionMismatch DI.gradient(into((B, x) -> B'[:, 1] = x[4:5]), REV, x)
    for f in (assembled, used_before)
        @test DI.hessian(f, DI.SecondOrder(FWD, REV), x) ≈
              DI.hessian(f, DI.SecondOrder(FWD, FWD), x)
    end
end

# A lazy broadcast that holds an active number, made elsewhere than where it is used
@noinline lazy_product(x) = Base.Broadcast.broadcasted(*, x[1], x)
@noinline of_lazy(bc) = Base.Broadcast.materialize(bc)
@noinline copy_of_lazy(bc) = copy(Base.Broadcast.instantiate(bc))
@noinline sum_of_lazy(bc) = sum(Base.Broadcast.instantiate(bc))
@noinline into_buffer(bc) = (y = zeros(3); y .= bc; y)
@testset "Lazy broadcast given to a function" begin
    for f in (
            x -> sum(abs2, of_lazy(lazy_product(x))), x -> sum_of_lazy(lazy_product(x))^2,
            x -> sum(abs2, copy_of_lazy(lazy_product(x))),
            x -> sum(abs2, into_buffer(lazy_product(x))),
            x -> sum(abs2, of_lazy(Base.Broadcast.broadcasted(+, lazy_product(x), x[2])))),
        b in (REV, FWD)

        @test check(f, b)
    end
end

@testset "Reductions with an active init" begin
    for f in (x -> sum(x[2:3]; init = x[1]^2), x -> sum(sin, x[2:3]; init = x[1]^2),
            x -> maximum(x[2:3]; init = 10x[1]), x -> prod(x[2:3]; init = x[1]^2),
            x -> sum([1.0, 2.0]; init = x[1]^2),
            x -> abs2(sum(abs2, x[2:3]; init = complex(x[1], x[2]^2))),
            x -> abs2(prod(x[2:3]; init = complex(x[1], x[2]^2))),
            x -> (t = extrema(x[2:3]; init = (x[1], 10x[1])); t[1] * t[2])),
        b in (REV, FWD)

        @test check(f, b)
    end
    @test DI.derivative(t -> sum([1.0, 2.0]; init = t^2), FWD, 3.0) == 6
    # Numbers in another object
    pair(t) = SVector(t, t^2)
    objects = (x -> sum(abs2, mapreduce(pair, +, x; init = SVector(x[1], 2x[2]))),
        x -> sum(abs2, sum(pair, x; init = SVector(x[1], 0.0))),
        x -> sum(abs2, mapreduce(pair, +, x; init = SVector(1.0, 2.0))),
        x -> sum(abs2, mapreduce(t -> [t, t^2], +, x; init = [x[1], 0.0])),
        x -> sum(abs2,
            mapreduce(t -> (t, t^2, 1.0), (p, q) -> p .+ q, x;
                init = (x[1], x[2], 0.0))),
        x -> (r = mapreduce(t -> (a = t, b = t^2),
            (p, q) -> (a = p.a + q.a, b = p.b * q.b), x; init = (a = x[1], b = x[2]));
        r.a * r.b))
    for f in objects, b in (REV, FWD)
        @test check(f, b)
        @test first(DI.value_and_gradient(f, b, X)) === f(X)
    end
    @test check(
        x -> sum(
            sum, mapreduce(pair, +, reshape(x, 1, 3); dims = 2,
                init = SVector(x[1], 0.0))), FWD)
end

@testset "Views of a transpose" begin
    x = [1.0, 2.0, 3.0, 4.0]
    for f in (x -> sum(abs2, view(x', :, 2)), x -> sum(abs2, view(transpose(x), 1, :)),
            x -> sum(abs2, view(x', 1:2, 1)), x -> sum(abs2, view(view(x, 1:2, 1:2)', :, 2)),
            x -> sum(abs2, (view(x, :, 2)')'),
            x -> (B = x .* 1; view(B', :, 2)[1] = x[1, 1]^2; sum(abs2, B))),
        b in (REV, FWD)

        @test check(x -> f(reshape(x, 2, 2)), b, x)
    end
end

struct OneArray
    a::Vector{Float64}
end
mutable struct ArrayAndNumber
    a::Vector{Float64}
    s::Float64
    n::Int
end
@testset "Cotangents of tuples and structs" begin
    o = ones(3)
    pb(f, s) = only(DI.pullback(f, REV, X, (s,)))
    @test pb(x -> (2x, x .^ 2), (o, o)) ≈ 2 .+ 2X
    @test pb(x -> (x[1]^2, x[2:3]), (1.0, [1.0, 2.0])) ≈ [2X[1], 1, 2]
    @test pb(x -> (a = x .^ 2, b = x[1]), (a = o, b = 1.0)) ≈ 2X + [1, 0, 0]
    @test pb(x -> OneArray(2x), OneArray(o)) ≈ 2o
    @test pb(x -> ((x .^ 2,), x), ((o,), o)) ≈ 2X .+ 1
    f!(y, x) = (y.a .= 2 .* x; y.s = x[1]^2; nothing)
    dx = DI.pullback(f!, ArrayAndNumber(zeros(3), 0.0, 7), REV, X,
        (ArrayAndNumber(o, 1.0, 0),))
    @test only(dx) ≈ [2 + 2X[1], 2, 2]
end

@testset "Hessians at zeros and of unit triangular matrices" begin
    for b in (REV, DI.SecondOrder(FWD, REV))
        @test DI.hessian(prod, b, [0.0, 2.0, 3.0]) ≈ [0 3 2; 3 0 0; 2 0 0]
        @test DI.hessian(prod, b, [0.0, 0.0, 3.0]) ≈ [0 3 0; 3 0 0; 0 0 0]
        # Only the entry (2, 1) counts
        H = DI.hessian(
            x -> sum(abs2, UnitLowerTriangular(reshape(x, 2, 2)) * [1.0, 2.0]), b, ones(4))
        @test H ≈ Diagonal([0, 2, 0, 0])
    end
end

# The rules of a function must be followed in a broadcast and in a reduction as in a plain call
triple(x) = x^2
function ChainRulesCore.rrule(::typeof(triple), x::Float64)
    (triple(x),
        dy -> (ChainRulesCore.NoTangent(), 100dy))
end
ChainRulesCore.frule((_, dx), ::typeof(triple), x::Float64) = (triple(x), 100dx)
stopped(x) = 3x
EnzymeRules.inactive(::typeof(stopped), args...) = nothing
@testset "Rules of broadcast functions" begin
    c = fill(100.0, 3)
    for b in (REV, FWD)
        for f in (
            x -> sum(triple.(x)), x -> sum((t -> triple(t)).(x)), x -> sum(triple, x),
            x -> (y = zeros(3); y .= triple.(x); sum(y)), x -> sum(map(triple, x)),
            x -> sum(triple.(Diagonal(x))), x -> mapreduce(triple, +, x),
            x -> (y = zeros(3); map!(triple, y, x); sum(y)),
            x -> sum(sum(triple, reshape(x, 1, 3); dims = 2)))
            @test DI.gradient(f, b, X) ≈ c
        end
        @test DI.gradient(x -> maximum(triple, x), b, X) ≈ [0, 100, 0]
        @test DI.gradient(x -> sum(stopped.(x) .* x), b, X) ≈ 3X
        @test DI.gradient(
            x -> sum(ChainRulesCore.ignore_derivatives.(x) .* x), b, X) ≈ X
    end
end

# Rules that differ from the derivative of the code, and between the two modes
of_mode(x) = x^2
function ChainRulesCore.rrule(::typeof(of_mode), x::Number)
    (of_mode(x), d -> (ChainRulesCore.NoTangent(), 10d))
end
ChainRulesCore.frule((_, d), ::typeof(of_mode), x::Number) = (of_mode(x), 20d)
by_code(x) = x^3
function ChainRulesCore.rrule(::typeof(by_code), x::Number)
    (by_code(x), d -> (ChainRulesCore.NoTangent(), 3x^2 * d))
end
only_reverse(x) = x^2
function ChainRulesCore.rrule(::typeof(only_reverse), x::Number)
    return (only_reverse(x), d -> (ChainRulesCore.NoTangent(), 3x * d))
end
by_enzyme(x) = x^2
function EnzymeRules.forward(
        c::EnzymeRules.FwdConfig, ::Const{typeof(by_enzyme)}, ::Type, x::Duplicated)
    d = 100x.dval
    return EnzymeRules.needs_primal(c) ? Duplicated(by_enzyme(x.val), d) : d
end
function EnzymeRules.augmented_primal(
        ::EnzymeRules.RevConfig, ::Const{typeof(by_enzyme)}, ::Type, x::Active)
    return EnzymeRules.AugmentedReturn(by_enzyme(x.val), nothing, nothing)
end
function EnzymeRules.reverse(
        ::EnzymeRules.RevConfig, ::Const{typeof(by_enzyme)}, d::Active, _, x::Active)
    return (100d.val,)
end
product(x, y) = x * y
function ChainRulesCore.rrule(::typeof(product), x::Number, y::Number)
    return (product(x, y), d -> (ChainRulesCore.NoTangent(), 7d, 5d))
end
function ChainRulesCore.frule((_, a, b), ::typeof(product), x::Number, y::Number)
    (
        product(x, y), 7a + 5b)
end
@testset "Functions of a broadcast on a GPU" begin
    x = Float32[0.6, 1.5, 2.0]
    c, k = JLArray(Float32[1, 2, 3]), JLArray(Int32[1, 2, 3])
    gradient(f, b) = Array(DI.gradient(f, b, JLArray(x)))
    a = 2.0f0
    square(t) = t^2
    @testset "$(typeof(b))" for b in (REV, FWD)
        slope = b === REV ? 10 : 20
        for f in (x -> sum(of_mode.(x)), x -> sum(of_mode, x), x -> sum(map(of_mode, x)),
            x -> (y = similar(x); y .= of_mode.(x); sum(y)),
            x -> (y = similar(x); map!(of_mode, y, x); sum(y)),
            x -> sum(sum(of_mode, x; dims = 1)), x -> mapreduce(of_mode, +, x))
            @test gradient(f, b) ≈ fill(slope, 3)
        end
        @test gradient(x -> maximum(of_mode, x), b) ≈ [0, 0, slope]
        @test gradient(x -> sum(only_reverse.(x)), b) ≈ (b === REV ? 3x : 2x)
        @test gradient(x -> sum(by_enzyme.(x)), b) ≈ fill(100, 3)
        @test gradient(x -> sum(stopped.(x) .* x), b) ≈ 3x
        @test gradient(x -> sum((t -> ChainRulesCore.ignore_derivatives(t) * t).(x)), b) ≈ x
        @test gradient(x -> sum((t -> t > 1 ? of_mode(t) : t).(x)), b) ≈ [1, slope, slope]
        @test gradient(x -> sum(sin.(x) .* of_mode.(2 .* x)), b) ≈
              @. cos(x) * 4x^2 + sin(x) * 2slope
        # A number that is active inside of the tree
        v = JLArray(x)
        for (f, expected) in ((t -> sum(of_mode.(v .* t)), slope * sum(x)),
            (t -> sum((z -> t * of_mode(z)).(v .* t)), 2slope * sum(x) + 4sum(abs2, x)),
            (t -> (y = v .* t; y .+= of_mode.(y .* t); sum(y)), (1 + 4slope) * sum(x)))
            @test DI.derivative(f, b, 2.0f0) ≈ expected
        end
        # Several arguments
        for (f, expected) in (
            (x -> sum(product.(x, c)), 7), (x -> sum(product.(x, x)), 12),
            (x -> sum(product.(x, 3.0f0)), 7), (x -> sum(product.(x, k)), 7),
            (x -> sum(map(product, x, x)), 12), (x -> sum(product.(x, sum(x))), 22))
            @test gradient(f, b) ≈ fill(expected, 3)
        end
        # Functions that capture a number, constant or not, with a rule or without
        for (g, dg) in ((of_mode, fill(slope, 3)), (square, 2x))
            for f in (x -> sum((t -> a * g(t)).(x)), x -> sum(t -> a * g(t), x),
                x -> (y = similar(x); y .= (t -> a * g(t)).(x); sum(y)),
                x -> mapreduce(t -> a * g(t), +, x))
                @test gradient(f, b) ≈ 2dg
            end
            @test gradient(x -> (s = sum(x); sum((t -> s * g(t)).(x))), b) ≈
                  sum(x) .* dg .+ sum(abs2, x)
            @test gradient(x -> (s = sum(x); sum(t -> s * g(t), x)), b) ≈
                  sum(x) .* dg .+ sum(abs2, x)
        end
        @test gradient(x -> maximum(square, x), b) ≈ [0, 0, 4]
        z = ComplexF32[1 + 2im, 3 - im]
        @test Array(DI.gradient(z -> sum(abs2, of_mode.(z)), REV, JLArray(z))) ≈
              20 .* z .^ 2
    end
    hvp(f, b) = Array(only(DI.hvp(
        f, DI.SecondOrder(FWD, b), JLArray(x), (JLArray(ones(Float32, 3)),))))
    @test hvp(x -> sum(of_mode.(x) .^ 2), REV) ≈ fill(2 * 10 * 20, 3)
    @test hvp(x -> sum(of_mode.(x) .^ 2), FWD) ≈ fill(2 * 20 * 20, 3)
    @test hvp(x -> sum(only_reverse.(x) .^ 2), REV) ≈ 18 .* x .^ 2
    # A third derivative
    cubic(b) = t -> DI.derivative(t -> sum((z -> a * by_code(z)).(JLArray(x) .* t)), b, t)
    second(b) = t -> DI.derivative(cubic(b), FWD, t)
    @test DI.derivative(second(REV), FWD, 1.0f0) ≈ 12sum(x .^ 3)
    @test Array(DI.hessian(
        x -> sum(of_mode.(x) .^ 2), DI.SecondOrder(FWD, REV), JLArray(x))) ≈
          400I(3)
end

@noinline copy_first!(r) = (r[1] = r[2]; nothing)
@testset "Writes through pointers and bits" begin
    # A constant buffer that the reverse of an earlier statement reads
    function written_buffer(write!, x)
        b, s = [1.0, 2.0, 3.0], 0.0
        for t in 1:3
            write!(b, t)
            s += dot(x, b)
        end
        return s
    end
    by_store!(b, t) = GC.@preserve b unsafe_store!(pointer(b), Float64(t))
    by_copy!(b, t) = unsafe_copyto!(b, 1, [t, 2.0t, 3.0], 1, 3)
    by_read!(b, t) = read!(IOBuffer(collect(reinterpret(UInt8, [t, 2.0t, 3.0]))), b)
    for write! in (by_store!, by_copy!, by_read!), b in (REV, FWD)
        @test check(x -> written_buffer(write!, x), b)
    end
    for f in (x -> (y = copy(x); r = reinterpret(Int64, y); r[1] = r[2]; sum(y)),
            x -> (y = copy(x); copy_first!(reinterpret(Int64, y)); sum(y))),
        b in (REV, FWD)

        @test_throws "through their bits" DI.gradient(f, b, X)
    end
    @test check(x -> sum(x) * (sum(reinterpret(UInt64, x)) > 0), REV)
    for b in (REV, FWD)
        @test_throws ArgumentError DI.gradient(
            x -> sum(fetch.([Threads.@spawn x[i]^2 for i in 1:3])), b, X)
    end
end

# The eigenvectors of a symmetric matrix have no derivative when eigenvalues are equal, but its functions have one
@testset "Functions of a symmetric matrix" begin
    x, W = [0.6, 1.5, 2.0], [1.0 2 0; 0 3 1; 4 0 5]
    equal(x) = x * x' + 3I
    close(x) = x * x' + Diagonal([3, 3 + 1e-9, 3 + 1e-7])
    apart(x) = x * x' + Diagonal([1.0, 3.0, 6.0])
    scaled(f) = A -> f(A / 20)
    functions = (A -> A^2.5, A -> A^-0.5, A -> A^2.0, cbrt, scaled(exp), scaled(cos),
        scaled(tan), scaled(atan), scaled(tanh))
    # Julia 1.13 has no `abs` of a matrix
    hasmethod(abs, Tuple{Symmetric{Float64,Matrix{Float64}}}) &&
        (functions = (functions..., abs))
    for f in functions, matrix in (equal, close, apart), b in (REV, FWD)
        @test check(x -> sum(W .* f(Symmetric(matrix(x)))), b, x)
    end
    for b in (REV, FWD)
        @test check(x -> sum(W .* Symmetric(equal(x), :L)^2.5), b, x)
        @test check(x -> sum(W .* Hermitian(equal(x))^2.5), b, x)
        # The power too, also when it is an integer
        for p in (1.3, 2.0)
            @test check(x -> sum(W .* Symmetric(equal(x[1:3]))^x[4]), b, [x; p])
        end
    end
    # A complex result
    complex_functions = (x -> sum(abs2, Symmetric(x * x' - I)^2.5),
        x -> sum(W .* imag(Symmetric(x * x' - I)^2.5)),
        x -> sum(W .* imag(Hermitian(x * x' - I)^x[1])),
        x -> sum(W .* real(cis(Symmetric(equal(x) / 20)))),
        x -> abs2(sum((W .+ im) .* cis(Symmetric(equal(x) / 20)))))
    for f in complex_functions, b in (REV, FWD)
        @test check(f, b, x)
    end
    for f in (A -> A^2.5, cbrt, scaled(exp), scaled(cos)), matrix in (equal, apart)
        g = x -> sum(W .* f(Symmetric(matrix(x))))
        H = DI.hessian(g, DI.SecondOrder(FWD, REV), x)
        @test H ≈ DI.hessian(g, DI.SecondOrder(FWD, FWD), x)
        reference = map(1:3) do i
            h = 1e-5 .* (1:3 .== i)
            (DI.gradient(g, REV, x + h) - DI.gradient(g, REV, x - h)) / 2e-5
        end
        @test H≈reduce(hcat, reference) rtol=1e-5
    end
end

# The cotangents of elements that hold both a number and an array: each array of the shadow belongs to another value too, and
# was replaced by the sum instead of receiving it
@testset "Cotangent of a vector of tuples with an array" begin
    f(x) = [(x[i], x[1:i]) for i in 1:3]
    @test IRDiff.pullback(f, [1.0, 2.0, 3.0], [(1.0, ones(i)) for i in 1:3]) ==
          [4.0, 3.0, 2.0]
end

end # module
