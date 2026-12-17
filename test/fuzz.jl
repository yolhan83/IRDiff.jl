# Random programs (branches, loops, `while`, `break`, arrays, slices, views) against ForwardDiff.
# Not part of `runtests.jl`.
#     julia --project=test test/fuzz.jl 1 100            # seeds 1 to 100, first and second derivatives
#     SO=0 REV=1 julia --project=test test/fuzz.jl 1 100 # first derivatives only, with `Revolve` too
#     SLICES=1 julia --project=test test/fuzz.jl 1 100   # include slice/view/mul!/copyto! programs (default 1)
using IRDiff, ForwardDiff, LinearAlgebra, Random
import DifferentiationInterface as DI
const V = [:a, :b, :c]
# scalar expression over the variables; bounded so that values stay moderate
function ex(r, d = 2)
    (d == 0 || rand(r) < 0.25) &&
        return rand(r) < 0.75 ? rand(r, [V; :p; :q]) : rand(r, [0.5, 1.5, -0.7])
    k = rand(r, 1:8)
    x = ex(r, d - 1)
    k == 1 ? :(sin($x)) :
    k == 2 ? :(tanh($x)) :
    k == 3 ? :($x + $(ex(r, d - 1))) :
    k == 4 ? :(tanh($x) * $(ex(r, d - 1))) :
    k == 5 ? :($x - $(ex(r, d - 1))) :
    k == 6 ? :(exp(-($x)^2)) :
    k == 7 ? :(cos($x) * $(ex(r, d - 1))) : :($x / (2 + ($(ex(r, d - 1)))^2))
end
cnt = Ref(0)
function st(r, d, arr, inloop)
    k = rand(r, 1:(d == 0 ? 4 : 10))
    v = rand(r, V)
    k <= 2 && return :($v = $(ex(r)))
    k == 3 && return (arr ? :(w[$(rand(r, 1:3))] = $(ex(r))) : :($v = $(rand(r, V))))
    k == 4 &&
        return (arr ? :($v = tanh($v + w[$(rand(r, 1:3))])) : :($v = $(rand(r, [:p, :q]))))
    B() = bl(r, d - 1, arr, inloop)
    k <= 6 && return Expr(:if, :($(ex(r, 1)) > $(rand(r, [0.0, 0.3]))),
        B(), (rand(r, Bool) ? B() : Expr(:block)))
    i = Symbol(:i, cnt[] += 1)
    BL(x) = bl(r, d - 1, arr, x)
    k <= 8 && return :(for $i in 1:($(rand(r, 1:4)))
        $(BL(false))
        $v = tanh($v + 0.1 * $i * $(rand(r, V)))
    end)
    k == 9 && return :($i = 0;
    while $i < $(rand(r, 1:4))
        $i += 1
        $(BL(false))
    end)
    return :(for $i in 1:($(rand(r, 2:5)))
        $(BL(false))
        ($(ex(r, 1)) > $(rand(r, [0.2, 0.6]))) && break
        $(BL(false))
    end)
end
bl(r, d, arr, l) = Expr(:block, (st(r, d, arr, l) for _ in 1:rand(r, 1:3))...)
function prog(seed)
    r = Xoshiro(seed)
    cnt[] = 0
    arr = rand(r, Bool)
    quote
        x -> begin
            p = x[1]
            q = x[2]
            a = p
            b = q
            c = p * q
            $(arr ? :(w = [p, q, a * b]) : nothing)
            $(bl(r, 3, arr, false))
            $(bl(r, 2, arr, false))
            a + 2b - c + $(arr ? :(w[1] * w[2] - w[3]) : 0.0)
        end
    end
end
const SLICE_STMTS = [
    "a[2:4] = b[1:3] .* c",
    "@views a[2:4] .= b[1:3] .* c",
    "@views a[1:3] .= a[2:4] .* c",
    "@views a[2:4] .= a[1:3] .^ 2",
    "a[1:3] = a[2:4] .+ b[2:4]",
    "b .= a .* c .+ b",
    "b = a .* b",
    "a = sin.(b) .+ a",
    "a[2] = b[3] * c",
    "c = sum(a) * 0.1 + c",
    "c = a[1] * b[2]",
    "for i in 2:4; a[i] = a[i-1] * c + b[i]; end",
    "for i in 1:3; b[i] += a[i+1]^2; end",
    "for k in 1:2; @views b[1:2] .= b[3:4] .+ a[1:2] .* c; end",
    "M[:, 1] = a[1:2]",
    "@views M[:, 2] .= M[:, 1] .* c",
    "mul!(view(b, 1:2), M, view(a, 1:2))",
    "a[1:2] = M * b[3:4]",
    "b[3:4] = M[2, :]",
    "copyto!(b, a)",
    "copyto!(view(a, 2:4), view(a, 1:3))",
    "fill!(view(a, 1:2), c)",
    "axpy!(c, view(a, 1:3), view(b, 2:4))",
    "axpby!(c, b, a[1], a)",
    "c = dot(a, b) * 0.1",
    "if c > 0.5; a .= a .* 2; else; b .= b .+ a; end",
    "M .= M .+ a[1]",
    "v = view(a, 2:3); v .*= c",
    "a .+= b",
    "b[[1, 1, 3]] = a[1:3]",
    "w2 = reshape(a, 2, 2); M .= M .+ w2"
]

function prog_slices(seed)
    rng = MersenneTwister(seed)
    ks = rand(rng, 1:length(SLICE_STMTS), rand(rng, 1:4))
    body = join(SLICE_STMTS[ks], "\n")
    ex_str = """
    x -> begin
        a = x[1:4] .* 1.0
        b = x[5:8] .* 1.0
        M = reshape(x[1:4], 2, 2) .+ 0.2
        c = x[3] + 0.1
        $body
        sum(a .* [1.0, 2.0, 3.0, 4.0]) + sum(abs2, b) + sum(M .* [0.3 0.2; 0.7 0.1]) + c^2
    end
    """
    return Meta.parse(ex_str), rand(rng, 8) .* 0.6 .+ 0.3
end

nb = 0;
R = AutoIRDiff();
F = AutoIRDiffForward();
SO = get(ENV, "SO", "1") == "1";
SLICES = get(ENV, "SLICES", "1") == "1";
t0 = time()
for s in parse(Int, ARGS[1]):parse(Int, ARGS[2])
    e = Base.remove_linenums!(prog(s))
    f = Base.eval(Main, e)
    x = [0.37, -0.81]
    Base.invokelatest() do
        g = ForwardDiff.gradient(f, x)
        h = ForwardDiff.hessian(f, x)
        bad = String[]
        function chk(n, ref, g!)
            try
                y = g!()
                isapprox(y, ref; rtol = 1e-7, atol = 1e-9) ||
                    push!(bad, "$n WRONG $y vs $ref")
            catch er
                push!(bad,
                    "$n ERR " * first(replace(sprint(showerror, er), "\n" => " "), 150))
            end
        end
        chk("rev", g, () -> DI.gradient(f, R, x))
        chk("fwd", g, () -> DI.gradient(f, F, x))
        if haskey(ENV, "REV")
            chk("rvl", g,
                () -> DI.gradient(f, AutoIRDiff(checkpointing = IRDiff.Revolve(2)), x))
        end
        if SO
            chk("for", h, () -> DI.hessian(f, DI.SecondOrder(F, R), x))
        end
        if !isempty(bad)
            global nb += 1
            println("seed $s len ", length(string(e)))
            foreach(b -> println("   ", b), bad)
            flush(stdout)
        end
    end
    if SLICES
        es, xs = prog_slices(s)
        fs = Base.eval(Main, es)
        Base.invokelatest() do
            ref = DI.gradient(fs, F, xs)
            bad = String[]
            try
                gr = DI.gradient(fs, R, xs)
                isapprox(gr, ref; rtol = 1e-7, atol = 1e-9) ||
                    push!(bad, "slice rev WRONG $gr vs $ref")
            catch er
                push!(bad,
                    "slice rev ERR " *
                    first(replace(sprint(showerror, er), "\n" => " "), 150))
            end
            try
                gf = ForwardDiff.gradient(fs, xs)
                isapprox(ref, gf; rtol = 1e-7, atol = 1e-9) ||
                    push!(bad, "slice fwd WRONG $ref vs $gf")
            catch er
                push!(bad,
                    "slice fwd ERR " *
                    first(replace(sprint(showerror, er), "\n" => " "), 150))
            end
            if !isempty(bad)
                global nb += 1
                println("slice seed $s")
                foreach(b -> println("   ", b), bad)
                flush(stdout)
            end
        end
    end
end
println("bad=$nb time=", round(time() - t0))
