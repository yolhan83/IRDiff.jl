# Every way to store a value, with every type of value: numbers or arrays, alone, next to an `Int` or a `Symbol`, nested.
# And the programs that gave a wrong derivative without any error (see `fuzz_vectors.jl` for random ones).
module ContainerTests

using IRDiff, LinearAlgebra, Test, FiniteDifferences, ForwardDiff, JLArrays
import DifferentiationInterface as DI
import Random

const R, F = AutoIRDiff(), AutoIRDiffForward()
const FR, RF = DI.SecondOrder(F, R), DI.SecondOrder(R, F)
const FDM = central_fdm(5, 1)

# `mk` builds a value from `x`, `rd` gives a number from it
struct FI
    a::Float64
    n::Int
end
struct FS
    a::Float64
    s::Symbol
end
struct P2
    a::Float64
    b::Float64
end
struct AI
    v::Vector{Float64}
    n::Int
end
struct A1
    v::Vector{Float64}
end
struct AA
    v::Vector{Float64}
    w::Vector{Float64}
end
struct NS
    p::FI
    q::P2
end
struct NA
    p::AI
    q::A1
end
mutable struct Box{T}
    e::T
    k::Int
end
mk(::Val{:FI}, x, i) = FI(x[i]^2, i)
rd(e::FI) = e.a * e.n
mk(::Val{:FS}, x, i) = FS(x[i]^2, :s)
rd(e::FS) = e.a^2
mk(::Val{:P2}, x, i) = P2(x[i]^2, x[1])
rd(e::P2) = e.a * e.b
mk(::Val{:AI}, x, i) = AI(x .* i, i)
rd(e::AI) = sum(abs2, e.v) * e.n
mk(::Val{:A1}, x, i) = A1(x .* i)
rd(e::A1) = sum(abs2, e.v)
mk(::Val{:AA}, x, i) = AA(x .* i, x .+ i)
rd(e::AA) = dot(e.v, e.w)
mk(::Val{:NS}, x, i) = NS(FI(x[i]^2, i), P2(x[1], x[i]))
rd(e::NS) = e.p.a * e.p.n * e.q.b + e.q.a
mk(::Val{:NA}, x, i) = NA(AI(x .* i, i), A1(x .+ i))
rd(e::NA) = dot(e.p.v, e.q.v) * e.p.n
mk(::Val{:tFI}, x, i) = (x[i]^2, i)
rd(e::Tuple{Float64,Int}) = e[1] * e[2]
mk(::Val{:tAI}, x, i) = (x .* i, i)
rd(e::Tuple{Vector{Float64},Int}) = sum(abs2, e[1]) * e[2]
mk(::Val{:tAS}, x, i) = (x .* i, :u)
rd(e::Tuple{Vector{Float64},Symbol}) = sum(abs2, e[1])
mk(::Val{:nAI}, x, i) = (v = x .* i, n = i)
rd(e::@NamedTuple{v::Vector{Float64}, n::Int}) = sum(abs2, e.v) * e.n
mk(::Val{:nFI}, x, i) = (a = x[i]^2, n = i)
rd(e::@NamedTuple{a::Float64, n::Int}) = e.a * e.n
mk(::Val{:ttA}, x, i) = ((x .* i, i), (x[:],))
function rd(e::Tuple{Tuple{Vector{Float64},Int},Tuple{Vector{Float64}}})
    dot(e[1][1], e[2][1]) * e[1][2]
end
mk(::Val{:V}, x, i) = x .* i
rd(e::Vector{Float64}) = sum(abs2, e)
mk(::Val{:F}, x, i) = x[i]^2
rd(e::Real) = e^2
@noinline _ni(t, x) = mk(t, x, 2)
@noinline _id(e) = (e, 1)[1]
const CONTAINERS = Pair{Symbol,Any}[
    :lit => (t, x) -> (v = [mk(t, x, 1), mk(t, x, 2)]; rd(v[1]) * rd(v[2])),
    :compr => (t, x) -> (v = [mk(t, x, i) for i in 1:2]; rd(v[1]) * rd(v[2])),
    :undef => (t, x) -> (e = mk(t, x, 1);
    v = Vector{typeof(e)}(undef, 2);
    v[1] = e;
    v[2] = mk(t, x, 2);
    v[1] = mk(t, x, 2);
    rd(v[1]) * rd(v[2])),
    :push => (t, x) -> (v = [mk(t, x, 1)];
    for i in 1:2
        push!(v, mk(t, x, i))
    end;
    e = pop!(v);
    rd(v[1]) * rd(v[2]) * rd(e)),
    :map => (t, x) -> (v = map(i -> mk(t, x, i), [1, 2]); sum(rd, v)),
    :vcat => (t, x) -> (v = vcat([mk(t, x, 1)], [mk(t, x, 2)]); rd(v[1]) * rd(v[2])),
    :append => (t, x) -> (v = append!([mk(t, x, 1)], [mk(t, x, 2)]); rd(v[1]) * rd(v[2])),
    :copy => (t, x) -> (
    v = copy([mk(t, x, 1), mk(t, x, 2)]); w = v[2:2]; rd(v[1]) * rd(w[1])),
    :matrix => (t, x) -> (
    v = reshape([mk(t, x, 1), mk(t, x, 2)], 1, 2); rd(v[1, 1]) * rd(v[1, 2])),
    :dict => (t, x) -> (e = mk(t, x, 1);
    d = Dict{Symbol,typeof(e)}();
    d[:a] = e;
    d[:b] = mk(t, x, 2);
    d[:a] = mk(t, x, 2);
    rd(d[:a]) * rd(d[:b])),
    :dictlit => (t, x) -> (d = Dict(:a => mk(t, x, 1), :b => mk(t, x, 2));
    s = 0.0;
    for (k, v) in d
        s += rd(v)
    end;
    s * rd(d[:a])),
    :dictbig => (t, x) -> (
    d = Dict(i => mk(t, x, 1 + i % 2) for i in 1:40); rd(d[3]) * rd(d[40])),
    :iddict => (t, x) -> (e = mk(t, x, 1);
    d = IdDict{Symbol,typeof(e)}();
    d[:a] = e;
    d[:b] = mk(t, x, 2);
    d[:a] = mk(t, x, 2);
    rd(d[:a]) * rd(d[:b])),
    :ref => (t, x) -> (r = Ref(mk(t, x, 1)); a = rd(r[]); r[] = mk(t, x, 2); a * rd(r[])),
    :box => (t, x) -> (
    r = Box(mk(t, x, 1), 3); a = rd(r.e); r.e = mk(t, x, 2); a * rd(r.e) * r.k),
    :tuple => (t, x) -> (r = (mk(t, x, 1), x[1], mk(t, x, 2)); rd(r[1]) * r[2] * rd(r[3])),
    :branch => (t, x) -> (e = x[1] > 100 ? mk(t, x, 1) : mk(t, x, 2); rd(e)),
    :loopvar => (t, x) -> (e = mk(t, x, 1);
    s = 0.0;
    for i in 1:2
        s += rd(e)
        e = mk(t, x, i)
    end;
    s * rd(e)),
    :late => (t, x) -> (s = 0.0;
    local e;
    for i in 1:3
        i > 1 && (s += rd(e))
        e = mk(t, x, 1 + i % 2)
    end;
    s),
    :whilev => (t, x) -> (e = mk(t, x, 1);
    i = 1;
    while rd(e) < 50 && i < 4
        e = mk(t, x, 1 + i % 2)
        i += 1
    end;
    rd(e) * i),
    :deepcopy => (t, x) -> (v = deepcopy([mk(t, x, 1), mk(t, x, 2)]); rd(v[1]) * rd(v[2])),
    :sliceset => (t, x) -> (v = [mk(t, x, 1), mk(t, x, 1), mk(t, x, 2)];
    v[2:3] = v[1:2];
    v[1] = mk(t, x, 2);
    rd(v[1]) * rd(v[2]) * rd(v[3])),
    :appendself => (t, x) -> (v = [mk(t, x, 1), mk(t, x, 2)];
    append!(v, v);
    v[1] = mk(t, x, 2);
    rd(v[1]) * rd(v[3]) + rd(v[4])),
    :prepend => (t, x) -> (
    v = prepend!([mk(t, x, 1)], [mk(t, x, 2)]); rd(v[1]) * rd(v[2])^2),
    :insert => (t, x) -> (v = [mk(t, x, 1), mk(t, x, 2)];
    insert!(v, 2, mk(t, x, 2));
    rd(v[1]) * rd(v[2]) + rd(v[3])),
    :pushfirst => (t, x) -> (
    v = [mk(t, x, 1)]; pushfirst!(v, mk(t, x, 2)); rd(v[1]) * rd(v[2])^2),
    :popfirst => (t, x) -> (
    v = [mk(t, x, 1), mk(t, x, 2)]; e = popfirst!(v); rd(v[1]) * rd(e)^2),
    :deleteat => (t, x) -> (
    v = [mk(t, x, 1), mk(t, x, 2), mk(t, x, 2)]; deleteat!(v, 1); rd(v[1]) * rd(v[2])),
    :resize => (t, x) -> (v = [mk(t, x, 1), mk(t, x, 2)];
    resize!(v, 1);
    push!(v, mk(t, x, 2));
    rd(v[1]) * rd(v[2])),
    :emptyb => (t, x) -> (v = [mk(t, x, 1), mk(t, x, 2)];
    e = v[1];
    empty!(v);
    push!(v, mk(t, x, 2));
    rd(v[1]) * rd(e)),
    :reducevcat => (t, x) -> (
    v = reduce(vcat, [[mk(t, x, 1)], [mk(t, x, 2)]]); rd(v[1]) * rd(v[2])),
    :hcat => (t, x) -> (v = hcat([mk(t, x, 1)], [mk(t, x, 2)]); rd(v[1, 1]) * rd(v[1, 2])),
    :reverse => (t, x) -> (
    v = reverse([mk(t, x, 1), mk(t, x, 2)]); rd(v[1]) * rd(v[2])^2),
    :filter => (t, x) -> (
    v = filter(e -> rd(e) > 0, [mk(t, x, 1), mk(t, x, 2)]); rd(v[1]) * rd(v[2])),
    :copyto => (t, x) -> (
    v = [mk(t, x, 1), mk(t, x, 1)]; copyto!(v, [mk(t, x, 2)]); rd(v[1]) * rd(v[2])),
    :copyto5 => (t, x) -> (v = [mk(t, x, 1), mk(t, x, 1)];
    copyto!(v, 2, [mk(t, x, 1), mk(t, x, 2)], 2, 1);
    rd(v[1]) * rd(v[2])),
    :view => (t, x) -> (v = @view([mk(t, x, 1), mk(t, x, 2)][1:2]);
    w = copy(v);
    v[1] = mk(t, x, 2);
    rd(v[1]) * rd(w[1])),
    :fill => (t, x) -> (
    v = fill(mk(t, x, 1), 3); v[2] = mk(t, x, 2); rd(v[1]) * rd(v[2]) * rd(v[3])),
    :fillb => (t, x) -> (
    v = [mk(t, x, 1), mk(t, x, 1)]; fill!(v, mk(t, x, 2)); rd(v[1]) * rd(v[2])),
    :bcast => (t, x) -> (v = mk.(Ref(t), Ref(x), 1:2); sum(rd.(v))),
    :bcasteq => (t, x) -> (
    v = [mk(t, x, 1), mk(t, x, 1)]; v .= mk.(Ref(t), Ref(x), 1:2); sum(rd.(v))),
    :cat3 => (t, x) -> (
    v = cat([mk(t, x, 1)], [mk(t, x, 2)]; dims = 1); rd(v[1]) * rd(v[2])),
    :perm => (t, x) -> (
    v = permutedims([mk(t, x,1) mk(t, x,2)]); rd(v[1]) * rd(v[2])^2),
    :collect => (t, x) -> (v = collect(mk(t, x, i) for i in 1:2); rd(v[1]) * rd(v[2])),
    :sortby => (t, x) -> (
    v = sort([mk(t, x, 1), mk(t, x, 2)]; by = rd); rd(v[1]) * rd(v[2])^2),
    :mapdict => (t, x) -> (d = Dict(i => mk(t, x, i) for i in 1:2);
    delete!(d, 1);
    d[3] = d[2];
    w = collect(values(d));
    rd(w[1]) * rd(d[3])),
    :foldl => (t, x) -> foldl((s, e) -> s * rd(e), [mk(t, x, 1), mk(t, x, 2)]; init = 1.0),
    :noinl => (t, x) -> (e = _ni(t, x); rd(_id(e)))
]

const ELEMENTS = (:FI, :FS, :AI, :tAI, :nAI, :ttA, :V, :F)
# The others are only different by their shadows: one container of each kind
const OTHERS = (:P2, :A1, :AA, :NS, :NA, :tFI, :tAS, :nFI)
const SOME = (:compr, :push, :dict, :iddict, :ref, :late, :insert, :vcat)

# The same buffers are used twice, at two points
function check(g, backend)
    p = DI.prepare_gradient(g, backend, [0.7, 1.3])
    return all(([0.7, 1.3], [1.1, 0.4], [0.7, 1.3])) do x
        isapprox(copy(DI.gradient(g, p, backend, x)),
            grad(FDM, g, x)[1]; rtol = 1e-6, atol = 1e-7)
    end
end
function same_as_forwarddiff(f, x = [0.7, 1.3])
    all((R, F)) do b
        isapprox(DI.gradient(f, b, x), ForwardDiff.gradient(f, x); rtol = 1e-10)
    end
end

@testset "Containers" begin
    @testset "$c of $e" for (c, f) in CONTAINERS, e in (ELEMENTS..., OTHERS...)
        e in OTHERS && !(c in SOME) && continue
        t = Val(e)
        @test check(x -> f(t, x), R)
        c in SOME && @test check(x -> f(t, x), F)
    end
    @testset "second order, $c of $e" for (c, f) in CONTAINERS, e in (:FI, :AI, :F)
        c in SOME || continue
        t = Val(e)
        g = x -> f(t, x)
        x = [0.7, 1.3]
        H = jacobian(FDM, y -> DI.gradient(g, F, y), x)[1]
        @test DI.hessian(g, FR, x)≈H rtol=1e-6
    end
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

end
