# Build and execute real `juliac --experimental --trim=safe` binaries for IRDiff preparations.
#
# Slow (~2-3 minutes): kept out of the default `test/runtests.jl` run. Invoke directly:
#     julia --project=test test/juliac.jl [program...]
# or via:
#     julia --project=test test/runtests.jl juliac
#
# Requires the `juliac` app (package JuliaC) in `~/.julia/bin` or `PATH`.
# Works in a temporary directory with a local copy of ChainRules stripped of `Distributed`
# (never modifies `~/.julia/packages`).
module JuliacTests

using Test
using Pkg

const ROOT = dirname(@__DIR__)
const JULIAC = let p = joinpath(first(DEPOT_PATH), "bin", "juliac")
    isfile(p) ? p : something(Sys.which("juliac"), p)
end

# Strip `Distributed` from a local copy of ChainRules: loading `Distributed` alone makes
# `juliac --trim=safe` fail on `Base.errormonitor`, and ChainRules only uses it for two
# `@non_differentiable` declarations.
function patch_chainrules(src::AbstractString, dir::AbstractString)
    cp(src, dir)
    run(`chmod -R u+w $dir`)
    for (file, drop) in (
        ("src/ChainRules.jl", r"^(using Distributed|include\(\"rulesets/Distributed/.*)$"),
        ("Project.toml", r"^Distributed = "))
        path = joinpath(dir, file)
        lines = filter(l -> !occursin(drop, l), readlines(path))
        write(path, join(lines, "\n") * "\n")
    end
    return dir
end

const REVERSE_AND_FORWARD_PROGRAMS = [
    "scalar" => "h(x) = sin(x[1]) * x[2]",
    "matvec" => "h(x) = (A = [1.0 2.0; 3.0 4.0]; sum(abs2, A * x))",
    "while" => "function h(x); s = x[1]; while s < 10.0; s = s * x[2] + 1.0; end; s; end",
    "alloc" => "function h(x); y = similar(x); for i in eachindex(x); y[i] = x[i]^2; end; sum(y); end",
    "call" => "@noinline k(a, b) = a * exp(b) + b\nh(x) = k(x[1], x[2]) * k(x[2], x[1])",
    "broadcast" => "h(x) = sum(sin.(x) .* x .+ 1.0)",
    "det" => "using LinearAlgebra\nh(x) = det([x[1] 1.0; 2.0 x[2]])",
    "dict" => "h(x) = (d = Dict(1 => x[1]); d[2] = x[2]^2; d[1] * d[2])",
    "solve" => "using LinearAlgebra\nh(x) = (A = [4.0 x[1]; 1.0 3.0]; sum(abs2, A \\ x))",
    "cholesky" => "using LinearAlgebra\nh(x) = sum(cholesky(x * x' + I).U)",
    "spectral" => "using LinearAlgebra\nh(x) = (A = [4.0 x[1]; x[2] 3.0]; S = Symmetric(A' * A); sum(svd(A).S) + opnorm(A) + sum(eigen(S).values))",
    "matrix_functions" => "using LinearAlgebra\nh(x) = (A = [4.0 x[1]; x[2] 3.0]; sum(exp(A)) + sum(sqrt(Symmetric(A' * A))))",
    "dense_lu" => "using LinearAlgebra\nh(x) = (A = [4.0 x[1]; x[2] 3.0]; sum(lu(A).U) + logdet(A) + sum(inv(A)))",
    "least_squares" => "using LinearAlgebra\nh(x) = (A = [4.0 x[1]; 1.0 3.0; x[2] 1.0]; sum(abs2, A \\ [1.0, 2.0, 3.0]))"
]

function reverse_program(src::AbstractString)
    return """
    module App
    using IRDiff
    $src
    const P = static_prep(prepare_gradient(h, [1.0, 2.0]))
    function (@main)(args::Vector{String})::Cint
        for x in ([1.0, 2.0], [0.5, -1.5])
            y, d = value_and_gradient(P, h, x)
            foreach(v -> println(Core.stdout, v), (y, d[1], d[2]))
        end
        return 0
    end
    end
    using .App: main
    """
end

function forward_program(src::AbstractString)
    return """
    module App
    using IRDiff
    $src
    const P = static_prep(prepare_pushforward(h, [1.0, 2.0]))
    function (@main)(args::Vector{String})::Cint
        for (x, dx) in (([1.0, 2.0], [1.0, 0.0]), ([0.5, -1.5], [0.0, 1.0]))
            y, d = value_and_pushforward(P, h, x, dx)
            foreach(v -> println(Core.stdout, v), (y, d))
        end
        return 0
    end
    end
    using .App: main
    """
end

# Complete programs: `setup` runs while the binary is built, `body` in the binary
function program(setup::AbstractString, body::AbstractString)
    return """
    module App
    using IRDiff, LinearAlgebra
    $setup
    show_all(v::Number) = println(Core.stdout, v)
    show_all(v::AbstractArray) = foreach(show_all, v)
    show_all(v::Tuple) = (show_all(v[1]); show_all(Base.tail(v)))
    show_all(::Tuple{}) = nothing
    function (@main)(args::Vector{String})::Cint
        for x in ([1.0, 2.0], [0.5, -1.5])
            $body
        end
        return 0
    end
    end
    using .App: main
    """
end

const GRADIENT = "grad(x, P) = value_and_gradient(P, h, x)[2]\n" *
                 "const P = static_prep(prepare_gradient(h, [1.0, 2.0]))"
const HVP = "const Q = static_prep(prepare_pushforward(grad, [1.0, 2.0], P))"
const HVP_BODY = "show_all(value_and_pushforward(Q, grad, x, [1.0, -0.5], P))"
const DI_SETUP = "import DifferentiationInterface as DI\nconst B = AutoIRDiff()"

const OTHER_PROGRAMS = [
    "hvp_broadcast" => ("h(x) = sum(sin.(x) .* x) + x[1] * x[2]\n$GRADIENT\n$HVP", HVP_BODY),
    "hvp_loop" => (
        "function h(x); s = 0.0; for i in eachindex(x); s += x[i]^3 * x[1]; end; s; end\n$GRADIENT\n$HVP",
        HVP_BODY),
    "hvp_solve" => (
        "h(x) = (A = [4.0 x[1]; 1.0 3.0]; sum(abs2, A \\ x))\n$GRADIENT\n$HVP", HVP_BODY),
    "hessian_batched" => (
        "h(x) = sum(sin.(x) .* x) + x[1] * x[2]\n$GRADIENT\n" *
        "const Q = static_prep(prepare_pushforward(grad, [1.0, 2.0], P; width = 2))",
        "show_all(value_and_pushforward_batch(Q, grad, x, ([1.0, 0.0], [0.0, 1.0]), P))"),
    "revolve" => (
        "function h(x); s = x[1]; for i in 1:25; s = 0.8 * sin(s) + 0.6 * s * x[2]; end; s; end\n" *
        "const P = static_prep(prepare_gradient(h, [1.0, 2.0]; " *
        "backend = AutoIRDiff(checkpointing = Revolve(3))))",
        "show_all(value_and_gradient(P, h, x))"),
    "pullback_inplace" => (
        "h!(y, x) = (y .= x .^ 2 .* x[1]; nothing)\n" *
        "const P = static_prep(IRDiff.prepare_pullback_inplace(h!, zeros(2), [1.0, 2.0]))",
        "show_all(value_and_pullback(P, h!, zeros(2), x, [1.0, 0.5]))"),
    "pushforward_inplace" => (
        "h!(y, x) = (y .= x .^ 2 .* x[1]; nothing)\n" *
        "const P = static_prep(prepare_pushforward_inplace(h!, zeros(2), [1.0, 2.0]))",
        "show_all(value_and_pushforward(P, h!, zeros(2), x, [1.0, 0.5]))"),
    "threads" => (
        "function h(x); a = x[1]^2; y = similar(x); Threads.@threads for i in eachindex(x); " *
        "y[i] = a * x[i]^3 * x[2]; end; sum(y); end\n$GRADIENT\n$HVP\n" *
        "const F = static_prep(prepare_pushforward(h, [1.0, 2.0]))",
        "show_all(value_and_gradient(P, h, x)); $HVP_BODY; " *
        "show_all(value_and_pushforward(F, h, x, [1.0, 0.5]))"),
    "float32" => (
        "h(x) = sum(sin.(x) .* x)\nconst P = static_prep(prepare_gradient(h, Float32[1, 2]))",
        "show_all(value_and_gradient(P, h, Float32.(x)))"),
    "overwritten" => (
        "h(x) = (c = [2.0, 3.0]; y = x .* c; c .= 0; sum(abs2, y))\n" *
        "const P = static_prep(prepare_gradient(h, [1.0, 2.0]))",
        "show_all(value_and_gradient(P, h, x))"),
    "division" => (
        "h(x) = sum(abs2, [x[1] x[2]] / [4.0 x[1]; x[2] 3.0])\n" *
        "const P = static_prep(prepare_gradient(h, [1.0, 2.0]))",
        "show_all(value_and_gradient(P, h, x))"),
    "di_gradient" => (
        "$DI_SETUP\nh(x) = sum(sin.(x) .* x) + x[1] * x[2]\n" *
        "const P = static_prep(DI.prepare_gradient(h, B, [1.0, 2.0]))",
        "show_all(DI.value_and_gradient(h, P, B, x))"),
    "di_second" => (
        "$DI_SETUP\nh(t) = sin(t)^2\n" *
        "const P = static_prep(DI.prepare_second_derivative, h, B, 0.3)",
        "show_all(DI.value_derivative_and_second_derivative(h, P, B, x[1]))"),
    "dict_hessian" => (
        "$DI_SETUP\nh(x) = (d = Dict(1 => x[1]); d[2] = x[2]^2; d[1] * d[2])\n" *
        "const P = static_prep(DI.prepare_hessian(h, B, [1.0, 2.0]))",
        "show_all(DI.hessian(h, P, B, x))"),
    "nested" => (
        "h(x) = x[1] * x[2]^2\ng(x, p) = value_and_gradient(p, h, x)[2]\n" *
        "const P = prepare_gradient(h, [1.0, 2.0])\n" *
        "const Q = static_prep(prepare_pushforward(g, [1.0, 2.0], P))",
        "show_all(value_and_pushforward(Q, g, x, [0.5, 1.0], P))"),
    "di_hvp" => (
        "$DI_SETUP\nh(x) = sum(sin.(x) .* x) + x[1] * x[2]\n" *
        "const P = static_prep(DI.prepare_hvp, h, B, [1.0, 2.0], ([1.0, 0.0],))",
        "show_all(DI.hvp(h, P, B, x, ([1.0, -0.5],)))"),
    "di_hessian" => (
        "$DI_SETUP\nh(x) = sum(sin.(x) .* x) + x[1] * x[2]\n" *
        "const P = static_prep(DI.prepare_hessian, h, B, [1.0, 2.0])",
        "show_all(DI.hessian(h, P, B, x))"),
    "di_jacobian" => (
        "$DI_SETUP\nh(x) = x .^ 2 .* x[1]\n" *
        "const P = static_prep(DI.prepare_jacobian(h, B, [1.0, 2.0]))",
        "show_all(DI.jacobian(h, P, B, x))")
]

function run_juliac_case(dir::String, env::String, name::String, mode::String, code::String)
    exe = joinpath(dir, "$(name)_$(mode)")
    file = joinpath(dir, "$(name)_$(mode).jl")
    log = joinpath(dir, "$(name)_$(mode).log")
    write(file, code)
    expected = read(`$(Base.julia_cmd()) --project=$env $file`, String)
    cmd = `$JULIAC --output-exe $(basename(exe)) --project $env --experimental --trim=safe $file`
    ok = success(pipeline(Cmd(cmd; dir); stdout = log, stderr = log))
    if !ok || !isfile(exe)
        println(stderr, "juliac failed for $name ($mode):\n", read(log, String))
        return (ok = false, match = false, size_kb = 0)
    end
    actual = read(`$exe`, String)
    return (ok = true, match = (actual == expected), size_kb = filesize(exe) ÷ 1024)
end

@testset "juliac --trim=safe executables" begin
    if !isfile(JULIAC)
        error("juliac binary not found at $JULIAC (install JuliaC app first)")
    end
    selected = Set(filter(a -> a != "juliac", ARGS))

    mktempdir() do dir
        prev_project = Base.active_project()
        try
            Pkg.activate(joinpath(ROOT, "test"); io = devnull)
            cr_src = only(filter(
                p -> p.name == "ChainRules", collect(values(Pkg.dependencies())))).source
            chainrules = patch_chainrules(cr_src, joinpath(dir, "ChainRules"))
            env = joinpath(dir, "env")
            Pkg.activate(env; io = devnull)
            Pkg.develop(
                [PackageSpec(path = ROOT), PackageSpec(path = chainrules)]; io = devnull)
            Pkg.add("DifferentiationInterface"; io = devnull)

            for (name, src) in REVERSE_AND_FORWARD_PROGRAMS
                isempty(selected) || name in selected || continue
                @testset "$name reverse" begin
                    r = run_juliac_case(dir, env, name, "reverse", reverse_program(src))
                    @test r.ok
                    @test r.match
                end
                @testset "$name forward" begin
                    r = run_juliac_case(dir, env, name, "forward", forward_program(src))
                    @test r.ok
                    @test r.match
                end
            end
            for (name, (setup, body)) in OTHER_PROGRAMS
                isempty(selected) || name in selected || continue
                @testset "$name" begin
                    r = run_juliac_case(dir, env, name, "program", program(setup, body))
                    @test r.ok
                    @test r.match
                end
            end
        finally
            Pkg.activate(prev_project; io = devnull)
        end
    end
end

end # module JuliacTests
