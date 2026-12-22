# Unit tests for `static_prep` (trim-compatible preparations without invoking `juliac`).
# For building and running real `juliac --trim=safe` executables, see `test/juliac.jl`.
module StaticPrepTests

using Test
using LinearAlgebra
using IRDiff
using FiniteDifferences
import DifferentiationInterface as DI
import ForwardDiff

@noinline _sp_helper(a::Float64, b::Float64) = a * exp(b) + b

const _SP_PROGRAMS = [
    ("scalar", x -> sin(x[1]) * x[2]),
    ("matvec", x -> (A = [1.0 2.0; 3.0 4.0]; sum(abs2, A * x))),
    ("while", function (x)
        s = x[1]
        while s < 10.0
            s = s * x[2] + 1.0
        end
        return s
    end),
    ("alloc", function (x)
        y = similar(x)
        for i in eachindex(x)
            y[i] = x[i]^2
        end
        return sum(y)
    end),
    ("call", x -> _sp_helper(x[1], x[2]) * _sp_helper(x[2], x[1])),
    ("broadcast", x -> sum(sin.(x) .* x .+ 1.0)),
    ("det", x -> det([x[1] 1.0; 2.0 x[2]])),
    ("dict", x -> (d = Dict(1 => x[1]); d[2] = x[2]^2; d[1] * d[2]))
]

function _sp_inplace!(y::Vector{Float64}, x::Vector{Float64})
    for i in eachindex(y, x)
        y[i] = sin(x[i]) + 2.0 * x[i]
    end
    return nothing
end

function _sp_revolve(x::Float64)
    s = x
    for _ in 1:12
        s = 0.8 * sin(s) + 0.6 * s
    end
    return s
end

_sp_rec(x::Float64, n::Int) = n <= 0 ? x : sin(_sp_rec(x, n - 1))

const _SP_DYN_REF = Ref{Any}(sin)
_sp_dyn(x::Float64) = _SP_DYN_REF[](x)

_sp_call_oc(x::Float64, g) = g(x)

@testset "static_prep (reverse & forward)" begin
    x1 = [1.0, 2.0]
    x2 = [0.7, -1.3]
    dx1 = [1.0, 0.0]
    dx2 = [0.0, 1.0]

    @testset "Reverse & forward parity + reuse ($name)" for (name, f) in _SP_PROGRAMS
        p_rev = prepare_gradient(f, x1)
        sp_rev = static_prep(p_rev)
        @test sp_rev.plan isa StaticADPlan
        @test static_prep(sp_rev) === sp_rev

        # Run at two different points to check tape & shadow reset
        for x in (x1, x2)
            y_ref, g_ref = value_and_gradient(p_rev, f, x)
            y_sp, g_sp = @inferred value_and_gradient(sp_rev, f, x)
            g_fd = grad(central_fdm(5, 1), f, x)[1]
            @test y_sp ≈ y_ref
            @test g_sp ≈ g_ref
            @test g_sp≈g_fd rtol=1e-6

            g_buf = similar(x)
            y_ip, g_ip = @inferred value_and_gradient!(sp_rev, g_buf, f, x)
            @test y_ip ≈ y_ref
            @test g_ip === g_buf
            @test g_ip ≈ g_ref
        end

        p_fwd = prepare_pushforward(f, x1)
        sp_fwd = static_prep(p_fwd)
        @test sp_fwd.plan isa StaticForwardADPlan
        @test static_prep(sp_fwd) === sp_fwd

        for (x, dx) in ((x1, dx1), (x2, dx2))
            y_ref, dy_ref = value_and_pushforward(p_fwd, f, x, dx)
            y_sp, dy_sp = @inferred value_and_pushforward(sp_fwd, f, x, dx)
            g_fd = grad(central_fdm(5, 1), f, x)[1]
            @test y_sp ≈ y_ref
            @test dy_sp ≈ dy_ref
            @test dy_sp≈dot(g_fd, dx) rtol=1e-6
        end
    end

    @testset "In-place pullback & pushforward + contexts + Revolve" begin
        y = zeros(3)
        x = [0.5, 1.2, -0.8]
        dy = [1.0, -2.0, 0.5]
        dx = [0.3, -0.7, 1.1]

        sp_pb = static_prep(IRDiff.prepare_pullback_inplace(_sp_inplace!, y, x))
        @inferred value_and_pullback(sp_pb, _sp_inplace!, copy(y), x, ones(length(y)))
        @test sp_pb.plan isa StaticADPlan
        @inferred IRDiff.execute_inplace_ad!(sp_pb, dy, _sp_inplace!, copy(y), x)
        y_out, g_out = value_and_pullback(sp_pb, _sp_inplace!, copy(y), x, dy)
        @test y_out ≈ sin.(x) .+ 2.0 .* x
        @test g_out ≈ dy .* (cos.(x) .+ 2.0)

        sp_pf = static_prep(prepare_pushforward_inplace(_sp_inplace!, y, x))
        @test sp_pf.plan isa StaticForwardADPlan
        dy_out = similar(y)
        y_f, dy_f = @inferred value_and_pushforward!(
            sp_pf, dy_out, _sp_inplace!, copy(y), x, dx)
        @test y_f ≈ sin.(x) .+ 2.0 .* x
        @test dy_f ≈ dx .* (cos.(x) .+ 2.0)

        # Constant context
        f_ctx(v, c) = sum(abs2, v) + c * sum(v)
        sp_ctx_r = static_prep(prepare_gradient(f_ctx, x, Const(3.0)))
        yr, gr = @inferred value_and_gradient(sp_ctx_r, f_ctx, x, 3.0)
        @test yr ≈ f_ctx(x, 3.0) && gr ≈ 2.0 .* x .+ 3.0

        sp_ctx_f = static_prep(prepare_pushforward(f_ctx, x, Const(3.0)))
        yf, df = @inferred value_and_pushforward(sp_ctx_f, f_ctx, x, dx, 3.0)
        @test yf ≈ f_ctx(x, 3.0) && df ≈ dot(2.0 .* x .+ 3.0, dx)

        # Revolve checkpointing
        sp_ck = static_prep(prepare_gradient(
            _sp_revolve, 0.7; backend = AutoIRDiff(; checkpointing = Revolve(3))))
        y_ck, g_ck = @inferred value_and_gradient(sp_ck, _sp_revolve, 0.7)
        y_ref, g_ref = value_and_gradient(_sp_revolve, 0.7)
        @test y_ck ≈ y_ref
        @test g_ck≈g_ref rtol=1e-12
    end

    @testset "Zero allocations on static hot paths" begin
        f_s(x::Float64) = sin(x) * x + exp(x)
        sp_r = static_prep(prepare_gradient(f_s, 1.5))
        sp_f = static_prep(prepare_pushforward(f_s, 1.5))
        _alloc_r(p, f::F, x::Float64) where {F} = (
        value_and_gradient(p, f, x); @allocated value_and_gradient(p, f, x))
        _alloc_f(p, f::F, x::Float64, dx::Float64) where {F} = (
        value_and_pushforward(p, f, x, dx); @allocated value_and_pushforward(p, f, x, dx))
        @test _alloc_r(sp_r, f_s, 1.5) == 0
        @test _alloc_f(sp_f, f_s, 1.5, 1.0) == 0
    end

    @testset "Build-time rejection of dynamic & recursive closures" begin
        # Recursive forward-mode closure (`_RecursiveClosure`)
        p_rec = prepare_pushforward(_sp_rec, 0.5, Const(3))
        err_rec = try
            static_prep(p_rec)
            nothing
        catch e
            e
        end
        @test err_rec isa ArgumentError
        @test occursin("_RecursiveClosure", sprint(showerror, err_rec))

        # Dynamic dispatch (`forward_call`)
        p_dyn = prepare_pushforward(_sp_dyn, 0.5)
        err_dyn = try
            static_prep(p_dyn)
            nothing
        catch e
            e
        end
        @test err_dyn isa ArgumentError
        @test occursin("forward_call", sprint(showerror, err_dyn))

        # Opaque closure (`_call_opaque`)
        oc = Base.Experimental.@opaque (t::Float64) -> sin(t) * t
        p_oc = prepare_pushforward(_sp_call_oc, 0.5, Const(oc))
        err_oc = try
            static_prep(p_oc)
            nothing
        catch e
            e
        end
        @test err_oc isa ArgumentError
        @test occursin("_call_opaque", sprint(showerror, err_oc))
    end

    @testset "Second order ($name)" for (name, f) in _SP_PROGRAMS
        grad(x, P) = value_and_gradient(P, f, x)[2]
        x = [0.7, 1.3]
        P = static_prep(prepare_gradient(f, x))
        H = jacobian(central_fdm(5, 1), x -> grad(x, P), x)[1]
        Q = static_prep(prepare_pushforward(grad, x, P))
        @test Q.plan isa StaticForwardADPlan
        @test (@inferred value_and_pushforward(Q, grad, x, [1.0, -0.5], P))[2]≈
        H * [1.0, -0.5] rtol=1e-6
        Q2 = static_prep(prepare_pushforward(grad, x, P; width = 2))
        @test hcat((@inferred value_and_pushforward_batch(
            Q2, grad, x, ([1.0, 0.0], [0.0, 1.0]), P))[2]...)≈H rtol=1e-6
        # An existing preparation can also be converted after the outer one was built.
        raw = prepare_gradient(f, x)
        converted = static_prep(prepare_pushforward(grad, x, raw))
        @test (@inferred value_and_pushforward(
            converted, grad, x, [1.0, -0.5], raw))[2]≈H * [1.0, -0.5] rtol=1e-6
        # A preparation captured by the function is constant memory
        h = x -> value_and_gradient(P, f, x)[2]
        @test_throws "declared constant" value_and_pushforward(
            prepare_pushforward(h, x), h, x, [1.0, 0.0])
    end

    @testset "Second order through dictionary growth" begin
        function grow(x)
            d = Dict(1 => x[1])
            for i in 2:64
                d[i] = i * x[2]^2
            end
            return d[1] * d[64]
        end
        x = [0.7, 1.3]
        b = AutoIRDiff()
        prep = static_prep(DI.prepare_hessian(grow, b, x))
        for z in (x, reverse(x))
            @test DI.hessian(grow, prep, b, z) ≈ 128 .* [0.0 z[2]; z[2] z[1]]
        end
    end

    @testset "DifferentiationInterface" begin
        f(x) = sum(sin.(x) .* x) + x[1] * x[2]
        g(x) = [x[1]^2 * x[2], sin(x[2])]
        x, dx = [0.5, 2.0], [1.0, -1.0]
        for b in (AutoIRDiff(), AutoIRDiffForward())
            @test DI.gradient(f, static_prep(DI.prepare_gradient(f, b, x)), b, x) ≈
                  ForwardDiff.gradient(f, x)
            @test DI.jacobian(g, static_prep(DI.prepare_jacobian(g, b, x)), b, x) ≈
                  ForwardDiff.jacobian(g, x)
        end
        b = AutoIRDiff()
        H = ForwardDiff.hessian(f, x)
        @test DI.hvp(f, static_prep(DI.prepare_hvp, f, b, x, (dx,)), b, x, (dx,))[1] ≈
              H * dx
        @test DI.hessian(f, static_prep(DI.prepare_hessian, f, b, x), b, x) ≈ H
        p = static_prep(DI.prepare_hvp(f, b, x, (dx,)))
        @test DI.hvp(f, p, b, x, (dx,))[1] ≈ H * dx
        @test DI.hessian(f, static_prep(DI.prepare_hessian(f, b, x)), b, x) ≈ H
        scaled(t, a) = a * sin(t)^2
        scale = DI.Constant(2.0)
        qq = static_prep(DI.prepare_second_derivative, scaled, b, 0.3, scale)
        @test DI.second_derivative(scaled, qq, b, 0.3, DI.Constant(3.0)) ≈ 6cos(0.6)
        scalar(t) = sin(t)^2
        q = static_prep(DI.prepare_second_derivative, scalar, b, 0.3)
        for t in (0.3, 0.7)
            @test DI.second_derivative(scalar, q, b, t) ≈ 2cos(2t)
            y, d, dd = DI.value_derivative_and_second_derivative(scalar, q, b, t)
            @test [y, d, dd] ≈ [scalar(t), sin(2t), 2cos(2t)]
        end
    end
end

# ---------------------------------------------------------------------------
# A2: agent fix A — STATIC-1. Reverse `static_prep` for scalar plans whose
# `gradient_mc` variant returns a typed zero: eager opaque-closure compilation
# hoists that constant return into the OpaqueClosure `captures`; the lowered
# source never references the environment slot, so the captures are unobservable
# hoisting artifacts and `static_prep` now ignores them (real captures — a source
# referencing its environment slot — are still refused).
# ---------------------------------------------------------------------------

@testset "A2: static_prep reverse const-return forms (STATIC-1)" begin
    # The 16-form scalar map (breaker probe2d): 12 forms failed on main with
    # "OpaqueClosure with captured variables", 4 passed; all 16 must pass now with
    # correct value AND gradient.
    forms = [
        ("x*x", x -> x * x, 1.0, 2.0),
        ("x*x*x", x -> x * x * x, 1.0, 3.0),
        ("x+x", x -> x + x, 2.0, 2.0),
        ("2x", x -> 2.0 * x, 2.0, 2.0),
        ("x+1", x -> x + 1.0, 2.0, 1.0),
        ("sin(x)", x -> sin(x), sin(1.0), cos(1.0)),
        ("sin(x)*x", x -> sin(x) * x, sin(1.0), cos(1.0) + sin(1.0)),
        ("x^2", x -> x^2, 1.0, 2.0),
        ("identity", x -> x, 1.0, 1.0),
        ("const 1.0", x -> 1.0, 1.0, 0.0),
        ("const 0.0", x -> 0.0, 0.0, 0.0),
        ("abs(x)", x -> abs(x), 1.0, 1.0),
        ("max(x,0)", x -> max(x, 0.0), 1.0, 1.0),
        # dérivée de la branche prise après suppression de la passe RB : à x=1.0 la
        # branche then (0.0 constant) est prise, donc g=0.0 — plus d'élimination RB qui
        # lissait vers la branche else. La forme reste dans la carte pour vérifier que
        # le plan statique et le plan dynamique donnent le même résultat (static ≡ dynamic).
        ("branched", x -> x == 1.0 ? 0.0 : 2.0 * (x - 1.0), 0.0, 0.0),
        ("x/x", x -> x / x, 1.0, 0.0),
        ("exp(x)", x -> exp(x), exp(1.0), exp(1.0)),
    ]
    for (name, f, v1, g1) in forms
        p = IRDiff.prepare_gradient(f, 1.0)
        sp = IRDiff.static_prep(p)
        v, g = IRDiff.value_and_gradient(sp, f, 1.0)
        # A2 bit-exact contract for non-NaN results: `===` (bits), not `≈` —
        # static plan ≡ dynamic plan ≡ literal expectation. NaN sign/payload bits
        # are explicitly not contractual; the NaN checks below use `isnan`.
        vd, gd = IRDiff.value_and_gradient(p, f, 1.0)
        @test v === vd
        @test g === gd
        @test v === v1
        @test g === g1
        # A2-ATK-1: execution at a point different from preparation — nothing baked.
        v3, g3 = IRDiff.value_and_gradient(sp, f, 3.0)
        v3d, g3d = IRDiff.value_and_gradient(p, f, 3.0)
        @test v3 === v3d
        @test g3 === g3d
        @test v3 === f(3.0)               # primal === direct call
        # idempotence
        @test IRDiff.static_prep(sp) === sp
    end
    # signed zero / NaN at execution (bits)
    f_xx(x) = x * x
    sp_xx = IRDiff.static_prep(IRDiff.prepare_gradient(f_xx, 1.0))
    v, g = IRDiff.value_and_gradient(sp_xx, f_xx, -0.0)
    @test reinterpret(UInt64, v) == 0x0000000000000000
    @test reinterpret(UInt64, g) == 0x8000000000000000
    v, g = IRDiff.value_and_gradient(sp_xx, f_xx, NaN)
    @test isnan(v) && isnan(g)
    # F2 (parent arbitration): NaN sign and payload are not contractual between
    # static and dynamic plans. In particular, do not compare their bits here.
    f_recip(x) = 2.0 / x
    p_recip = IRDiff.prepare_gradient(f_recip, 1.0)
    sp_recip = IRDiff.static_prep(p_recip)
    for z in (NaN, -NaN, reinterpret(Float64, 0x7ff8000000000042))
        vs, gs = IRDiff.value_and_gradient(sp_recip, f_recip, z)
        vd, gd = IRDiff.value_and_gradient(p_recip, f_recip, z)
        @test isnan(vs) && isnan(gs) && isnan(vd) && isnan(gd)
        @test isnan(f_recip(z))
    end
    # A2-ATK-5: zero allocations on the static reverse hot path (after warmup)
    IRDiff.value_and_gradient(sp_xx, f_xx, 1.0)
    IRDiff.value_and_gradient(sp_xx, f_xx, 1.0)
    IRDiff.value_and_gradient(sp_xx, f_xx, 1.0)
    @test (@allocated IRDiff.value_and_gradient(sp_xx, f_xx, 1.0)) == 0
    @test (@allocated IRDiff.gradient(sp_xx, f_xx, 1.0)) == 0
    # value_and_gradient! and value_and_pullback on a corrected form
    buf = Ref(0.0)
    IRDiff.value_and_gradient!(sp_xx, buf, f_xx, 2.0)
    @test buf[] === 4.0
    pb = IRDiff.static_prep(IRDiff.prepare_pullback(f_xx, 1.0))
    v, pbk = IRDiff.value_and_pullback(pb, f_xx, 2.0, 1.0)
    @test v === 4.0
    @test pbk === 4.0
    # A2-ATK-3: world-age — the static plan is baked on the method it was built
    # from, exactly like the forward baseline (documented behavior, not a mix).
    f_wa(x) = x * x
    sp_wa = IRDiff.static_prep(IRDiff.prepare_gradient(f_wa, 1.0))
    @eval f_wa(x) = x * x * x
    v, g = IRDiff.value_and_gradient(sp_wa, f_wa, 1.0)
    @test (v, g) == (1.0, 2.0)   # old method baked, as in forward mode
    # Captures: the sound contract (A2+A3 integrated). A fully substitutable isbits
    # constant capture is inlined as a literal — bit-exact, because the capture is a
    # constant of the OC object and the static closure is memoized per OC. This is
    # REQUIRED by A3: the rebuilt gradient_mc variant carries its typed zero as a
    # referenced isbits capture, and static_prep must convert it (the 16-form map
    # above exercises exactly that path). Anything NOT substitutable keeps the
    # refusal: a non-isbits capture cannot be inlined as a literal.
    function make_captured()
        y = 42.0
        return Base.Experimental.@opaque (x::Float64) -> x + y
    end
    oc = make_captured()
    @test !isempty(oc.captures)
    @test IRDiff._oc_source_references_env(oc)   # detector sees the real capture
    sc = IRDiff._to_static_closure(oc)           # substitutable: converted bit-exactly
    @test sc(1.0) === 43.0
    @test sc(-0.0) === 42.0                      # signed zero preserved
    @test oc(1.0) === sc(1.0)                    # same value as the original OC
    function make_captured_ref()
        y = Ref(42.0)
        return Base.Experimental.@opaque (x::Float64) -> x + y[]
    end
    ocr = make_captured_ref()
    @test IRDiff._oc_source_references_env(ocr)
    @test_throws ArgumentError IRDiff._to_static_closure(ocr)   # non-isbits: still refused
    # F-2 (reviewer addendum): quoted-capture OCs. A QuoteNode is quoted DATA,
    # never an evaluated slot read, and Julia's lowering never places a slot
    # reference inside one — such OCs have EMPTY captures (the quote reads no
    # capture), the detector correctly answers false, and the conversion is
    # correct. Frozen here as the invariant unit test (== is structural: freshly
    # built Exprs are not ===).
    function make_quoted()
        y = 42.0
        return Base.Experimental.@opaque (x::Float64) -> :(y)
    end
    ocq = make_quoted()
    @test ocq.captures === ()
    @test !IRDiff._oc_source_references_env(ocq)
    scq = IRDiff._to_static_closure(ocq)
    @test scq(1.0) == ocq(1.0)
    function make_quoted2()
        y = 42.0
        return Base.Experimental.@opaque (x::Float64) -> :(x + y)
    end
    ocq2 = make_quoted2()
    @test ocq2.captures === ()
    @test !IRDiff._oc_source_references_env(ocq2)
    scq2 = IRDiff._to_static_closure(ocq2)
    @test scq2(1.0) == ocq2(1.0)
end

end # module StaticPrepTests
