# Container mutations, repeated indices, copyto!, splatted blocks, mapslices, placeholders, and GPU reductions.
module ContainersMutationsTests
include("helpers/containers.jl")

@testset "deleteat! follows Base, including partial compaction on errors" begin
    loss(x, idx) = (v = copy(x); deleteat!(v, idx); sum(abs2, v))
    remove!(x, idx) = (deleteat!(x, idx); sum(x))
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    for b in (F, R)
        for idx in (2, 2:4, [1, 4], Int[], Bool[0, 1, 0, 0, 1], trues(5))
            expected = 2x
            fill!(view(expected, idx), 0)
            y, g = DI.value_and_gradient(loss, b, x, DI.Constant(idx))
            @test y == loss(x, idx)
            @test g == expected
        end
        for idx in ([2, 2], [3, 1], [1, 3, 3], [1, 3, 8], [0], [true], falses(6))
            v, reference = copy(x), copy(x)
            err = try
                deleteat!(reference, idx)
            catch e
                e
            end
            @test err isa Union{ArgumentError,BoundsError}
            @test_throws typeof(err) DI.value_and_gradient(remove!, b, v, DI.Constant(idx))
            @test v == reference
        end
    end
end

@testset "filter! predicates observe the compacted prefix" begin
    function selected(x)
        v = copy(x)
        filter!(e -> e > v[1], v)
        return sum(v)
    end
    function interrupted(x)
        filter!(e -> e == 3 ? error("stop filtering") : e > 0, x)
        return sum(x)
    end
    for b in (F, R)
        x = [-1.0, 2.0, 3.0]
        @test DI.value_and_gradient(selected, b, x) == (selected(x), zeros(3))
        v, reference = copy(x), copy(x)
        @test_throws "stop filtering" interrupted(reference)
        @test_throws "stop filtering" DI.value_and_gradient(interrupted, b, v)
        @test v == reference
    end
end

@testset "Refused forward stores leave constant buffers intact" begin
    x = [3.0, 4.0]
    for tx in ((ones(2),), (zeros(2), ones(2)))
        for store in ((v, a) -> (a[1] = v[1]), (v, a) -> fill!(a, v[1]),
            (v, a) -> push!(a, v[1]), (v, a) -> pushfirst!(a, v[1]),
            (v, a) -> insert!(a, 2, v[1]), (v, a) -> append!(a, v),
            (v, a) -> prepend!(a, v), (v, a) -> copyto!(a, v),
            (v, a) -> (a .= sin.(v)), (v, a) -> map!(sin, a, v),
            (v, a) -> copyto!(a, 2, v, 1, 1))
            a = [10.0, 11.0]
            f = (v, a) -> (store(v, a); sum(a))
            @test_throws "constant" DI.pushforward(f, F, x, tx, DI.Constant(a))
            @test a == [10.0, 11.0]
        end
        a = [10.0, 11.0]
        update = (v, a) -> (a .= a .+ 0 .* v .+ 1; v[1])
        @test DI.pushforward(update, F, x, tx, DI.Constant(a)) == map(first, tx)
        @test a == [11.0, 12.0]
        r = Ref(10.0)
        field = (v, a) -> (a[] = v[1]; a[])
        @test_throws "declared constant" DI.pushforward(field, F, x, tx, DI.Constant(r))
        @test r[] == 10.0
    end
    # The compiler can refuse a write before calling the rule. Exercise the rules
    # directly too, with the nonzero derivative in the last lane.
    for prefix in ((), (Val(2),))
        lanes(d) = isempty(prefix) ? d : IRDiff.TangentBatch((zero(d), d))
        a = [10.0, 11.0]
        for op in (push!, pushfirst!, fill!)
            @test_throws "declared constant" IRDiff.forward_rule(prefix..., op,
                (a, 8.0), (nothing, lanes(1.0)))
        end
        for op in (append!, prepend!, copyto!)
            @test_throws "declared constant" IRDiff.forward_rule(prefix..., op,
                (a, x), (nothing, lanes(x)))
        end
        @test_throws "declared constant" IRDiff.forward_rule(prefix..., insert!,
            (a, 1, 8.0), (nothing, nothing, lanes(1.0)))
        @test a == [10.0, 11.0]
    end
    table = IdDict(:a => 10.0)
    @test_throws "declared constant" IRDiff.forward_rule(IRDiff._dict_set!,
        (table, 8.0, :a), (nothing, 1.0, nothing))
    @test table[:a] == 10.0
    a = [10.0, 11.0]
    part = (v, a) -> (copyto!(a, 2, v, 1, 1); v[2])
    @test DI.pushforward(part, F, x, ([0.0, 1.0],), DI.Constant(a)) == (1.0,)
    @test a == [10.0, 3.0]
end

# The reverse of a branch that only modifies memory was dropped: `push!` gives `nothing` once rewritten
@noinline set_first!(v, x) = (v[1] = x; nothing)
@noinline set_key!(d, x) = (d[:a] = x; nothing)
@testset "Branches that only modify memory" begin
    @test same_as_forwarddiff(x -> (z = x .^ 2;
    y = eltype(x)[];
    for i in 1:2
        e = z[i]
        e > 0 && push!(y, e)
    end;
    y[1] * y[2]))
    @test same_as_forwarddiff(x -> (
    d = Dict(:a => x[1]); e = x[2]; e > 0 && (d[:a] = e; true); d[:a]^2))
    @test same_as_forwarddiff(x -> (
    d = IdDict(:a => x[1]); e = x[2]; e > 0 && (d[:a] = e; true); d[:a]^2))
    @test same_as_forwarddiff(x -> (
    d = Dict(:a => x[1]); e = x[2]; e > 0 && set_key!(d, e); d[:a]^2))
    @test same_as_forwarddiff(x -> (
    v = [x[1]]; e = x[2]; e > 0 && set_first!(v, e); v[1]^2))
    @test same_as_forwarddiff(x -> (
    v = [x[1], x[2], x[1] * x[2]]; x[2] > 0 && (pop!(v); true); v[end]^2))
    @test same_as_forwarddiff(x -> (v = [x[1], x[1]^2];
    e = x[2];
    if e > 2
        push!(v, e)
    else
        pop!(v)
    end;
    v[end]^2))
end

@testset "Repeated destinations and in-place permutations" begin
    function indexed(x)
        v = sin.(x)
        v[[1, 1, 2]] .+= x[2:4]
        w = view(v, [2, 1, 2])
        w .*= x[1:3]
        return sum(abs2, v)
    end
    function writes(x)
        v = copy(x)
        w = view(v, [1, 1, 2])
        copyto!(w, x[2:4])
        s = sum(abs2, v)
        fill!(w, x[2])
        return s + sum(abs2, v)
    end
    function permute(x)
        v = sin.(x)
        reverse!(v, 2, length(x))
        v[1:2:end] .*= x[1]
        return sum(abs2, v) + sum(v .* x)
    end
    x = [0.713, -0.437, 1.291, 0.253]
    for f in (indexed, writes, permute), b in (R, F, AutoIRDiffForward(; chunksize = 1))
        p = DI.prepare_gradient(f, b, x)
        for y in (x, reverse(x), x)
            @test DI.gradient(f, p, b, y) ≈ ForwardDiff.gradient(f, y)
        end
    end
end

@noinline function overwrite_entry!(v, x)
    v[2] = x[1]
    return v
end
@noinline function overwrite_view!(v, x)
    overwrite_entry!(view(v, 2:4), x)
    return nothing
end
@noinline overwrite_fill!(v, x) = (fill!(v, x[1]); nothing)
@noinline overwrite_broadcast!(v, x) = (v .= x[1]; nothing)
@noinline overwrite_copy!(v, x) = (copyto!(v, x); nothing)

@testset "Reads before a mutating call" begin
    x = [0.713, -0.437, 1.291, 0.253]
    for change! in (overwrite_entry!, overwrite_view!, overwrite_fill!,
        overwrite_broadcast!, overwrite_copy!, (v, x) -> reverse!(v, 2, length(x)))
        f = x -> begin
            v = sin.(x)
            s = sum(abs2, v)
            change!(v, x)
            return s + sum(x .* v)
        end
        p = DI.prepare_gradient(f, R, x)
        for y in (x, reverse(x))
            @test DI.gradient(f, p, R, y) ≈ ForwardDiff.gradient(f, y)
        end
    end
end

@testset "Forward over reverse through a dictionary lookup in a branch" begin
    function lookup(x)
        d = Dict(:a => x[1] * x[3])
        v = [x[1]]
        if d[:a] > 0.2
            empty!(v)
            push!(v, cos(d[:a]))
        end
        return sum(v) + d[:a]
    end
    for b in (F, AutoIRDiffForward(; chunksize = 1)), t in (0.713, -0.713)
        x = [t, 0.437, 1.291]
        @test DI.hessian(lookup, DI.SecondOrder(b, R), x) ≈ ForwardDiff.hessian(lookup, x)
    end
end

@testset "Reverse over forward through sorting and filtering" begin
    function selected(x)
        v = copy(x)
        filter!(t -> t > x[1] / 2, v)
        append!(v, reverse(v))
        return sum(abs2, v)
    end
    ordered(x) = sum(sort(x; by = abs, rev = true) .* x)
    for f in (selected, ordered),
        x in ([0.713, -0.437, 1.291, 0.253], [-0.9, 0.8, 0.2, 0.6])

        @test DI.hessian(f, RF, x) ≈ ForwardDiff.hessian(f, x)
    end
end

@testset "Changing repeated indices across prepared calls" begin
    function updates(x, idx)
        a = sin.(x)
        w = view(a, idx)
        s = sum(abs2, a)
        w .*= cos.(x)
        s += sum(abs2, a)
        copyto!(w, 2, x, 1, length(x) - 1)
        s += sum(abs2, w)
        fill!(w, x[2])
        reverse!(a, 2, length(a))
        return s + sum(a .* x)
    end
    for n in (4, 13), b in (R, F, AutoIRDiffForward(; chunksize = 1))
        rng = Random.Xoshiro(75621)
        idx = ones(Int, n)
        f = x -> updates(x, idx)
        p = DI.prepare_gradient(f, b, randn(rng, n))
        for _ in 1:32
            idx .= rand(rng, 1:n, n)
            x = randn(rng, n)
            @test DI.gradient(f, p, b, x) ≈ ForwardDiff.gradient(f, x)
        end
    end
end

@testset "Splatting dense blocks and mapping matrix slices" begin
    x = [1.0 2.0; 3.0 4.0]
    q = reshape(collect(1.0:8.0), 2, 2, 2) ./ 10
    diffs = reshape(collect(1.0:12.0), 2, 2, 3)
    input(xs) = sum(hcat(xs...))
    repeated(x) = sum(hcat(fill(x, 2)...))
    function products(q)
        blocks = map(i -> q[:, :, i] * diffs[:, i, :], 1:size(q, 3))
        return sum(hcat(blocks...))
    end
    traces(q) = sum(mapslices(s -> sum(diag(s)), q; dims = [1, 2]))
    function expdiags(q)
        return sum(mapslices(q; dims = [1, 2]) do s
            s[diagind(s)] .= exp.(s[diagind(s)])
            s
        end)
    end
    @test IRDiff.gradient(input, [x, 2x]) == [ones(2, 2), ones(2, 2)]
    @test IRDiff.gradient(repeated, x) == fill(2.0, 2, 2)
    @test IRDiff.gradient(products, q) == [15.0 18.0; 15.0 18.0;;; 21.0 24.0; 21.0 24.0]
    @test IRDiff.gradient(traces, q) == [1.0 0.0; 0.0 1.0;;; 1.0 0.0; 0.0 1.0]
    before = copy(q)
    @test IRDiff.gradient(expdiags, q) ≈ [exp(0.1) 1.0; 1.0 exp(0.4);;;
           exp(0.5) 1.0; 1.0 exp(0.8)]
    @test q == before

    weighted(xs) = sum(abs2, hcat(xs...))
    xs = [x, 2x, x[:, 1:1]]
    p = IRDiff.prepare_gradient(weighted, xs)
    for blocks in (xs, map(-, xs), xs)
        @test IRDiff.gradient(p, weighted, blocks) ≈ 2 .* blocks
    end
    # Blocks of other sizes than those of the preparation
    @test IRDiff.gradient(p, weighted, reverse(xs)) ≈ 2 .* reverse(xs)
    @test IRDiff.gradient(weighted, reverse(xs)) ≈ 2 .* reverse(xs)
    middle(q) = sum(abs2, mapslices(s -> sin.(s), q; dims = [1, 3]))
    for f in (traces, expdiags, middle), b in (R, F)
        p = DI.prepare_gradient(f, b, q)
        for z in (q, -q)
            @test DI.gradient(f, p, b, z) ≈ ForwardDiff.gradient(f, z)
        end
    end
end

@testset "Computed copy ranges and concatenated arrays" begin
    function copied(x)
        dst = zeros(size(x))
        src = 2 .* x
        copyto!(dst, 1, src, 1, length(x))
        return sum(dst)
    end
    function shifted(x)
        dst = zeros(size(x))
        n = length(x) - 2
        copyto!(dst, length(x) - n, x, length(x) - n + 1, n)
        return sum(abs2, dst)
    end
    x = [0.7, 1.3, -0.5, 2.0]
    for b in (R, F)
        for f in (copied, x -> sum(hcat([x, x]...)), x -> sum(reduce(hcat, [x, x])),
            x -> sum(sum(reduce(hcat, [[x], [x]]))))
            @test DI.gradient(f, b, x) == fill(2.0, length(x))
        end
        @test DI.gradient(shifted, b, x) == [0.0, 0.0, -1.0, 4.0]
        g = x -> sum(abs2, sum([x, 2x, x]))
        p = DI.prepare_gradient(g, b, x)
        for y in (x, reverse(x))
            @test DI.gradient(g, p, b, y) ≈ 32y
        end
    end
end

@testset "copyto! from a shorter array" begin
    @test same_as_forwarddiff(x -> (v = [x[1], x[2]]; copyto!(v, [x[2]^2]); v[1] * v[2]))
    @test same_as_forwarddiff(x -> (v = [x[1], x[2]]; copyto!(v, [3.0]); v[1] * v[2]))
    @test same_as_forwarddiff(x -> (
    v = [x[1] x[2]; x[2] x[1]];
    copyto!(v, [x[2]^2, x[1]^3]);
    v[1, 1] * v[2, 1]^2 * v[1, 2]))
    @test same_as_forwarddiff(x -> sum(circshift(x .^ 2, 1) .* [1.0, 2.0]))
end

struct MixedElement
    v::Vector{Float64}
    a::Float64
    b::Float64
end

@testset "Array elements with shared storage and scalar gradients" begin
    backend = AutoIRDiff(chainrules_fallback = false)
    x = [1.0, 2.0]
    function fields(x)
        xs = [MixedElement(x, sum(x), 0.0), MixedElement(2x, prod(x), 0.0)]
        return xs[1].a + xs[2].b
    end
    function overwrite(x)
        xs = [MixedElement(x, sum(x), 0.0)]
        y = xs[1].a + sum(xs[1].v)
        xs[1] = MixedElement(2x, 0.0, prod(x))
        return y + xs[1].b + xs[1].b + sum(xs[1].v)
    end
    @test IRDiff.gradient(fields, x; backend) == [1.0, 1.0]
    @test IRDiff.gradient(overwrite, x; backend) == [8.0, 6.0]
    @test IRDiff.gradient(x -> mapreduce(sum, +, [x, 2x]), x; backend) == [3.0, 3.0]
end

struct RepeatedValue <: AbstractVector{Float64}
    value::Float64
    n::Int
end
Base.size(v::RepeatedValue) = (v.n,)
Base.getindex(v::RepeatedValue, i::Int) = v.value

@testset "Broadcast with an immutable vector" begin
    x = [0.7, 1.3, 0.2]
    for n in (1, 3)
        f = x -> sum(abs2, x .- RepeatedValue(x[1], n))
        @test DI.gradient(f, R, x) ≈ [-0.2, 1.2, -1.0]
    end
end

@testset "sum(f, x)" begin
    f = x -> sum(e -> e^2 + sin(e), x)
    x = collect(range(0.1, 1; length = 100))
    @test same_as_forwarddiff(f, x)
    @test DI.hessian(f, FR, x[1:3]) ≈ ForwardDiff.hessian(f, x[1:3])
    # One preparation for all the elements
    p, g = DI.prepare_gradient(f, R, x), zero(x)
    alloc(f, g, p, x) = (
    DI.gradient!(f, g, p, R, x); @allocated DI.gradient!(f, g, p, R, x))
    @test alloc(f, g, p, x) <= 64
end

@testset "Loops, orders and GPU" begin
    # An array that goes from the condition of a `while` to its body
    @test same_as_forwarddiff(x -> sum((x * x')^5))
    @test same_as_forwarddiff(x -> (A = x * x';
    B = A;
    i = 0;
    while i < 3
        B = B * A
        i += 1
    end;
    sum(B)))
    @test same_as_forwarddiff(x -> (v = sort(x .^ 2; by = abs, rev = true); v[1] * v[2]^2))
    @test same_as_forwarddiff(x -> (v = x .^ 2; sort!(v; rev = true); v[1] * v[2]^2))
    @test DI.gradient(x -> sum(map(y -> y > 0.5 ? y : 1, x)), R, [0.3, 0.7]) == [0.0, 1.0]
    X = [0.3 1.2; 0.7 0.5]
    @testset "$r, dims = $d" for r in (sum, prod, maximum, minimum), d in (1, (1, 2))
        h = x -> sum(abs2, r(x; dims = d))
        @test Array(DI.gradient(h, R, jl(X))) ≈ DI.gradient(h, F, X)
    end
end

# A variable that is not assigned yet: never an object with null fields
abstract type Unknown end
struct Known <: Unknown end
struct HoldsUnknown
    t::Unknown
    v::Vector{Float64}
end
struct Tree
    children::Vector{Tree}
    v::Vector{Float64}
end
@testset "Placeholders" begin
    for T in (AI, NA, Tree, Box{AI}, Tuple{Symbol,AI}, Dict{Symbol,AI}, Base.RefValue{AI},
        MemoryRef{AI}, @NamedTuple{a::Vector{AI}, b::Type{Int}})
        @test IRDiff._has_placeholder(T)
        x = IRDiff._arbitrary_value(T)
        @test x isa T && all(i -> isdefined(x, i), 1:Base.datatype_min_ninitialized(T))
    end
    f = x -> (v = [HoldsUnknown(Known(), x .* i) for i in 1:2]; v[1].v[1] * v[2].v[2])
    @test_throws "first assigned inside a loop" DI.gradient(f, R, [0.7, 1.3])
end
end # module
