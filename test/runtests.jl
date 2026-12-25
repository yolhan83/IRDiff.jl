using Test
using Random
using LinearAlgebra
using IRDiff
using IRStructurizer
using ADTypes
import EnzymeCore
import ChainRulesCore
import ChainRules
import DifferentiationInterface as DI
import DifferentiationInterfaceTest as DIT
using FiniteDifferences
using GPUArrays
using JLArrays

# Enforce strict zero scalar indexing on GPU arrays throughout the entire test suite (AUDIT §6.2)
GPUArrays.allowscalar(false)

# DifferentiationInterfaceTest 0.11.0 calls `gradient_and_hvp`, which DifferentiationInterface 0.7.22 deprecates, at
# each test of `hvp`: only these warnings are dropped (DifferentiationInterfaceTest no longer calls it on its `main`)
import Base.CoreLogging as CL
struct DropOldHVP{L<:CL.AbstractLogger} <: CL.AbstractLogger
    logger::L
end
CL.min_enabled_level(l::DropOldHVP) = CL.min_enabled_level(l.logger)
CL.shouldlog(l::DropOldHVP, args...) = CL.shouldlog(l.logger, args...)
CL.catch_exceptions(l::DropOldHVP) = CL.catch_exceptions(l.logger)
function CL.handle_message(l::DropOldHVP, level, message, args...; kwargs...)
    m = string(message)
    occursin("deprecated", m) && occursin("gradient_and_hvp", m) && return nothing
    return CL.handle_message(l.logger, level, message, args...; kwargs...)
end
CL.global_logger(DropOldHVP(CL.global_logger()))

#=============================================================================
 Helper types & custom rule functions (defined at top-level for compilation)
=============================================================================#

struct CacheTestNumber <: Real end

struct Point2D
    x::Float64
    y::Float64
end

mutable struct MutableState
    x::Float64
    y::Float64
end

struct HybridLayer
    w::Vector{Float64}
    b::Float64
end

struct NestedHybrid
    layer::HybridLayer
    scale::Float64
end

# Custom EnzymeRules function (Active scalar)
_custom_enzyme_scalar(x::Float64) = x^3 + 2.0 * x
function EnzymeCore.EnzymeRules.augmented_primal(
        ::EnzymeCore.EnzymeRules.RevConfig,
        ::EnzymeCore.Const{typeof(_custom_enzyme_scalar)},
        ::Type{<:EnzymeCore.Active},
        x::EnzymeCore.Active{Float64}
)
    return EnzymeCore.EnzymeRules.AugmentedReturn(
        _custom_enzyme_scalar(x.val), nothing, x.val)
end
function EnzymeCore.EnzymeRules.reverse(
        ::EnzymeCore.EnzymeRules.RevConfig,
        ::EnzymeCore.Const{typeof(_custom_enzyme_scalar)},
        dret::EnzymeCore.Active{Float64},
        tape::Float64,
        ::EnzymeCore.Active{Float64}
)
    return ((3.0 * tape^2 + 2.0) * dret.val,)
end

# Custom EnzymeRules function (Duplicated array)
_custom_enzyme_arr(x::Vector{Float64}) = sum(abs2, x) + 1.0
function EnzymeCore.EnzymeRules.augmented_primal(
        ::EnzymeCore.EnzymeRules.RevConfig,
        ::EnzymeCore.Const{typeof(_custom_enzyme_arr)},
        ::Type{<:EnzymeCore.Active},
        x::EnzymeCore.Duplicated{Vector{Float64}}
)
    return EnzymeCore.EnzymeRules.AugmentedReturn(
        _custom_enzyme_arr(x.val), nothing, nothing)
end
function EnzymeCore.EnzymeRules.reverse(
        ::EnzymeCore.EnzymeRules.RevConfig,
        ::EnzymeCore.Const{typeof(_custom_enzyme_arr)},
        dret::EnzymeCore.Active{Float64},
        ::Nothing,
        x::EnzymeCore.Duplicated{Vector{Float64}}
)
    x.dval .+= (2.0 * dret.val) .* x.val
    return (nothing,)
end

# Custom @import_chainrule scalar & InplaceableThunk array
_custom_cr_scalar(x::Float64) = exp(2.0 * x)
function ChainRulesCore.rrule(::typeof(_custom_cr_scalar), x::Float64)
    y = exp(2.0 * x)
    return y, dy -> (ChainRulesCore.NoTangent(), 2.0 * y * dy)
end
IRDiff.@import_chainrule _custom_cr_scalar(Float64)

const _INPLACE_THUNK_USED = Ref(false)
_custom_cr_inplace_vec(x::Vector{Float64}) = 3.0 .* x
function ChainRulesCore.rrule(::typeof(_custom_cr_inplace_vec), x::Vector{Float64})
    y = 3.0 .* x
    function pb(dy)
        dy_u = ChainRulesCore.unthunk(dy)
        dx = ChainRulesCore.InplaceableThunk(
            dst -> begin
                _INPLACE_THUNK_USED[] = true
                dst .+= 3.0 .* dy_u
                dst
            end,
            ChainRulesCore.@thunk(3.0 .* dy_u)
        )
        return (ChainRulesCore.NoTangent(), dx)
    end
    return y, pb
end
IRDiff.@import_chainrule _custom_cr_inplace_vec(Vector{Float64})

# Helper function for recursive AD compilation test
@noinline _nested_helper(a::Float64, b::Float64) = sin(a * b) + a * a

# Non-structurable function for diagnostic test
const _SCOPED_FACTOR = Base.ScopedValues.ScopedValue(1.0)
_unstructured_scope(x::Float64) = Base.ScopedValues.@with _SCOPED_FACTOR=>2.0 sin(x)

#=============================================================================
 Test Suite
=============================================================================#

# One line on `stderr` when each group starts, visible at once even when the output goes to a file. The results are on
# `stdout`, which is flushed at the same time.
const START = time()
function progress(message::String)
    flush(stdout)
    println(stderr, "[", lpad(round(Int, time() - START), 4), " s] ", message)
    flush(stderr)
    return nothing
end

include("groups.jl")
const SELECTED = ARGS == ["juliac"] ? String[] : selected_tests(ARGS)
isempty(ARGS) && check_ci_groups()
progress(i::Int, name::String) = progress("$i/$(length(SELECTED)) $name")

if ARGS == ["juliac"]
    progress("juliac.jl")
    include("juliac.jl")
else
    "modules" in SELECTED && progress(1, "modules 1 to 8")
    "modules" in SELECTED && @testset "IRDiff.jl" begin
        @testset "Module 1 & 7: Shadows, Activity, Tape & Cache" begin
            # Activity classification
            @test is_inactive_type(Int)
            @test is_inactive_type(Bool)
            @test is_inactive_type(Symbol)
            @test is_inactive_type(Nothing)
            @test is_inactive_type(CartesianIndex{2})
            @test is_inactive_type(typeof(sin))
            @test !is_inactive_type(Float64)
            @test !is_inactive_type(Vector{Float64})
            @test !is_inactive_type(Point2D)

            @test classify_type(Int) == ACT_CONST
            @test classify_type(Float64) == ACT_ACTIVE
            @test classify_type(ComplexF64) == ACT_ACTIVE
            @test classify_type(Point2D) == ACT_ACTIVE
            @test classify_type(Vector{Float64}) == ACT_DUPLICATED
            @test classify_type(Vector{Int}) == ACT_CONST
            @test classify_type(MutableState) == ACT_DUPLICATED
            @test classify_type(HybridLayer) == ACT_MIXED
            @test classify_type(NestedHybrid) == ACT_MIXED
            @test classify_type(JLVector{Float32}) == ACT_DUPLICATED

            # Shadows & view aliasing
            x = [1.0, 2.0, 3.0, 4.0]
            dx = @inferred make_shadow(x)
            @test dx == zeros(4)
            v = view(x, 2:3)
            dv = @inferred IRDiff.make_shadow_for_view(dx, v)
            dv[1] = 7.5
            @test dx[2] == 7.5
            @inferred zero_shadow!(dx)
            @test all(iszero, dx)

            # GPU shadow stays on device without scalar indexing
            xj = jl(Float32[1.0, 2.0, 3.0])
            dxj = @inferred make_shadow(xj)
            @test dxj isa JLVector{Float32}
            @test Array(dxj) == zeros(Float32, 3)
            @inferred zero_shadow!(dxj)

            # Stack & Tape zero-allocation operations
            s = Stack{Float64}(4)
            push_tape!(s, 1.5)
            push_tape!(s, 2.5)
            @test IRDiff.length_tape(s) == 2
            @test pop_tape!(s) == 2.5
            @test pop_tape!(s) == 1.5
            @test IRDiff.isempty_tape(s)

            layout = TapeLayout()
            id1 = IRDiff.add_slot!(layout, IRDiff.TypeRef(Float64), :value)
            id2 = IRDiff.add_slot!(layout, IRDiff.TypeRef(Bool), :cond)
            tape = IRDiff.allocate_tape(layout; initial_capacity = 8)
            function _test_tape_zero_alloc(t)
                reset!(t)
                s1 = get_stack(t, Val(1))
                s2 = get_stack(t, Val(2))
                push_tape!(s1, 3.14)
                push_tape!(s2, true)
                ptrs = checkpoint_ptrs(t)
                v2 = pop_tape!(s2)
                v1 = pop_tape!(s1)
                restore_ptrs!(t, ptrs)
                return v1, v2
            end
            _test_tape_zero_alloc(tape)
            @test (@inferred _test_tape_zero_alloc(tape)) == (3.14, true)
            @test (@allocated _test_tape_zero_alloc(tape)) == 0

            # Plan cache reuse per MethodInstance across different array sizes & thread safety
            clear_plan_cache!()
            f_cache_test(v::Vector{Float64}) = sum(v)
            p_small = prepare_gradient(f_cache_test, randn(4))
            n1 = IRDiff.plan_cache_size()
            p_large = prepare_gradient(f_cache_test, randn(32))
            n2 = IRDiff.plan_cache_size()
            @test n1 == n2
            @test p_small.plan === p_large.plan
            @test IRDiff.is_plan_valid(p_small.plan)
            @test p_small.tape !== p_large.tape || isempty(p_small.plan.tape_layout.slots)
            tt = Tuple{Vector{CacheTestNumber}}
            world = Base.get_world_counter()
            @test IRDiff._cached_number_types(tt, world).type === CacheTestNumber
            @eval EnzymeCore.EnzymeRules.inactive_type(::Type{CacheTestNumber}) = true
            @test IRDiff._cached_number_types(tt, Base.get_world_counter()).type === Union{}
            clear_plan_cache!()
            @test isempty(IRDiff._NUMBER_TYPES)

            # Thread-safety: share immutable CompiledADPlan across separate ADPreps
            function f_ts(v::Vector{Float64})
                acc = 0.0
                for i in 1:length(v)
                    acc += sin(v[i]) + v[i] * v[i]
                end
                return acc
            end
            xs_ts = [randn(20) for _ in 1:4]
            preps_ts = [prepare_gradient(f_ts, xs_ts[t]) for t in 1:4]
            @test all(p -> p.plan === preps_ts[1].plan, preps_ts)
            outs_ts = Vector{Vector{Float64}}(undef, 4)
            Threads.@threads for t in 1:4
                _, g = value_and_gradient(preps_ts[t], f_ts, xs_ts[t])
                outs_ts[t] = g
            end
            for t in 1:4
                @test outs_ts[t] ≈ cos.(xs_ts[t]) .+ 2.0 .* xs_ts[t]
            end
        end

        @testset "Module 2 & 3: IRDiffInterpreter, ForOp Preservation, Analyses & Diagnostics" begin
            # ForOp preservation non-regression (AUDIT §4)
            function f_for_check(x::Vector{Float64})
                s = 0.0
                for i in 1:length(x)
                    s += x[i] * x[i]
                end
                return s
            end
            _, sci_for, _ = IRDiff.capture_structured_ir(
                f_for_check, Tuple{Vector{Float64}})
            @test length(IRDiff.find_for_ops(sci_for)) >= 1

            # Read-only vs mutating overwrite detection
            p_ro = prepare_gradient(f_for_check, randn(5))
            @test !p_ro.plan.has_overwrites

            # TBR minimality: linear f(x, y) = x + y does not need x or y recorded
            f_lin(x::Float64, y::Float64) = x + y
            _, sci_lin, _ = IRDiff.capture_structured_ir(f_lin, Tuple{Float64,Float64})
            an_lin = IRDiff.analyze_structured_ir(
                sci_lin, [ACT_CONST, ACT_ACTIVE, ACT_ACTIVE])
            @test isempty(an_lin.tbr_ssas)

            # Unstructured control flow diagnostic (the scope of a `ScopedValue`)
            @test_throws IRDiffStructurizationError IRDiff.capture_structured_ir(
                _unstructured_scope, Tuple{Float64}
            )
        end

        @testset "Module 4: Structured Control Flow, Primitives, Mutations & Checkpointing" begin
            # Comprehensive scalar math primitives
            f_math(x) = sin(x) + cos(x) + tan(0.3 * x) + exp(0.2 * x) +
                        log(abs(x) + 1.5) +
                        sqrt(x * x + 1.0) + inv(x + 3.0) + abs2(x) + sinh(0.4 * x) +
                        cosh(0.4 * x) + tanh(x) + x^3 + (x + 1.0)^1.7 +
                        muladd(x, 2.5, 1.0)
            for xv in (0.7, 1.3, -0.4)
                y, g = value_and_gradient(f_math, xv)
                g_fd = grad(central_fdm(5, 1), f_math, xv)[1]
                @test y ≈ f_math(xv)
                @test g≈g_fd rtol=1e-6
            end

            # Float32 precision preservation & type stability
            f32(x::Float32) = sin(x) * x + exp(x)
            p32 = prepare_gradient(f32, 1.2f0)
            y32, g32 = @inferred value_and_gradient(p32, f32, 1.2f0)
            @test y32 isa Float32 && g32 isa Float32
            @test g32≈cos(1.2f0) * 1.2f0 + sin(1.2f0) + exp(1.2f0) rtol=1e-5

            # max, min, clamp, ifelse, atan2, hypot
            f_subgrad(x) = max(x, 0.5) + min(x, 1.5) + clamp(x, 0.2, 1.2) +
                           ifelse(x > 0.0, 2.0 * x, -3.0 * x) + atan(x, 1.5) +
                           hypot(x, 2.0)
            for xv in (0.8, -0.6, 1.8)
                y, g = value_and_gradient(f_subgrad, xv)
                g_fd = grad(central_fdm(5, 1), f_subgrad, xv)[1]
                @test y ≈ f_subgrad(xv)
                @test g≈g_fd rtol=1e-6
            end

            # IfOp (both ReturnNode & YieldOp branches)
            f_if_ret(x) = x > 0 ? sin(x) * x : cos(x) + x^2
            @test value_and_gradient(f_if_ret, 1.5)[2] ≈ cos(1.5) * 1.5 + sin(1.5)
            @test value_and_gradient(f_if_ret, -1.5)[2] ≈ -sin(-1.5) - 3.0

            function f_if_yield(x::Float64)
                z = x > 0.0 ? x * x : -x * x * x
                return exp(z) + z
            end
            for xv in (0.7, -0.7)
                y, g = value_and_gradient(f_if_yield, xv)
                @test y ≈ f_if_yield(xv)
                @test g≈grad(central_fdm(5, 1), f_if_yield, xv)[1] rtol=1e-6
            end

            # Nested ForOp
            function f_nested_for(A::Matrix{Float64})
                s = 0.0
                m, n = size(A)
                for j in 1:n
                    for i in 1:m
                        s += sin(A[i, j]) + A[i, j]^2
                    end
                end
                return s
            end
            A = randn(4, 3)
            yA, gA = value_and_gradient(f_nested_for, A)
            @test yA ≈ f_nested_for(A)
            @test gA ≈ cos.(A) .+ 2.0 .* A

            # WhileOp
            function f_while(x::Float64)
                s = x
                while s < 5.0
                    s = s * 1.5 + 0.1
                end
                return s * s
            end
            yw, gw = value_and_gradient(f_while, 1.0)
            @test yw ≈ f_while(1.0)
            @test gw≈grad(central_fdm(5, 1), f_while, 1.0)[1] rtol=1e-6

            # LoopOp with early break
            function f_break(x::Vector{Float64})
                s = 0.0
                for i in 1:length(x)
                    if x[i] < 0.0
                        break
                    end
                    s += x[i] * x[i]
                end
                return s
            end
            xb = [1.0, 2.0, -1.0, 4.0]
            yb, gb = value_and_gradient(f_break, xb)
            @test yb ≈ 5.0
            @test gb ≈ [2.0, 4.0, 0.0, 0.0]

            # Recursive helper compilation
            f_rec(x::Float64) = _nested_helper(x, 2.0) + x
            yr, gr = value_and_gradient(f_rec, 0.9)
            @test yr ≈ f_rec(0.9)
            @test gr≈2.0 * cos(1.8) + 2.0 * 0.9 + 1.0 rtol=1e-6

            # Self-overwrite loop (TBR + Overwrite restoration + shadow zeroing!)
            function f_overwrite(x::Vector{Float64})
                buf = copy(x)
                for i in 1:length(buf)
                    buf[i] = buf[i] * buf[i]
                    buf[i] = sin(buf[i]) + buf[i]
                end
                return sum(buf)
            end
            xo = [0.4, 0.9, 1.3]
            yo, go = value_and_gradient(f_overwrite, xo)
            @test yo ≈ f_overwrite(xo)
            @test go≈grad(central_fdm(5, 1), f_overwrite, xo)[1] rtol=1e-6

            # Mutable struct setfield! with shadow zeroing & overwrite restoration
            function f_mutstruct(x::Float64)
                st = MutableState(x, 2.0 * x)
                st.x = st.x * st.y
                st.x = sin(st.x) + st.x
                return st.x + st.y
            end
            yms, gms = value_and_gradient(f_mutstruct, 0.8)
            @test yms ≈ f_mutstruct(0.8)
            @test gms≈grad(central_fdm(5, 1), f_mutstruct, 0.8)[1] rtol=1e-6

            # SubArray view aliasing + reshape/transpose/adjoint
            function f_view(x::Vector{Float64})
                v = view(x, 2:4)
                s = 0.0
                for i in 1:length(v)
                    s += v[i] * v[i]
                end
                return s
            end
            @test value_and_gradient(f_view, [1.0, 2.0, 3.0, 4.0, 5.0])[2] ≈
                  [0.0, 4.0, 6.0, 8.0, 0.0]

            # Pure immutable struct (Point2D, ACT_ACTIVE)
            f_pt(p::Point2D) = p.x * p.y + sin(p.x) + p.y^2
            pt = Point2D(1.2, 0.7)
            ypt, gpt = value_and_gradient(f_pt, pt)
            @test ypt ≈ f_pt(pt)
            @test gpt.x ≈ pt.y + cos(pt.x)
            @test gpt.y ≈ pt.x + 2.0 * pt.y

            # Hybrid struct (ACT_MIXED: Vector{Float64} + Float64)
            function f_hybrid(L::HybridLayer)
                s = 0.0
                for i in 1:length(L.w)
                    s += L.w[i] * L.w[i] + L.b * L.w[i]
                end
                return s + L.b * L.b
            end
            L = HybridLayer([1.0, 2.0, 3.0], 0.5)
            yh, gh = value_and_gradient(f_hybrid, L)
            @test yh ≈ f_hybrid(L)
            @test gh.w ≈ 2.0 .* L.w .+ L.b
            @test gh.b ≈ sum(L.w) + 2.0 * L.b

            # Revolve binomial checkpointing on ForOp
            for n_steps in (1, 5, 12, 25), c in (1, 2, 4, 0)
                sched = IRDiff.revolve_schedule(n_steps, c)
                rev_steps = [a for (op, a, _) in sched if op === :reverse]
                @test rev_steps == collect((n_steps - 1):-1:0)
                max_slot = maximum((a for (op, a, _) in sched if op === :store); init = 0)
                eff_c = c <= 0 ? max(1, isqrt(n_steps)) : c
                @test max_slot <= eff_c
            end

            function f_revolve(x::Float64)
                s = x
                for i in 1:25
                    s = 0.8 * sin(s) + 0.6 * s
                end
                return s
            end
            y_std, g_std = value_and_gradient(f_revolve, 0.7; backend = AutoIRDiff())
            for ckpt in (Revolve(2), Revolve(4), Revolve())
                y_ck, g_ck = value_and_gradient(
                    f_revolve, 0.7; backend = AutoIRDiff(checkpointing = ckpt))
                @test y_ck ≈ y_std
                @test g_ck≈g_std rtol=1e-12
            end
        end

        @testset "Module 5: EnzymeRules & ChainRulesCore Bridge" begin
            # Custom EnzymeRules (scalar)
            f_enz1(x) = _custom_enzyme_scalar(x) * 2.0
            ye1, ge1 = value_and_gradient(f_enz1, 2.5)
            @test ye1 ≈ f_enz1(2.5)
            @test ge1 ≈ 2.0 * (3.0 * 2.5^2 + 2.0)

            # Custom EnzymeRules (array Duplicated)
            f_enz2(x::Vector{Float64}) = _custom_enzyme_arr(x) * 3.0
            x2 = [1.0, -2.0, 0.5]
            ye2, ge2 = value_and_gradient(f_enz2, x2)
            @test ye2 ≈ f_enz2(x2)
            @test ge2 ≈ 6.0 .* x2

            # @import_chainrule (scalar)
            f_cr1(x) = _custom_cr_scalar(x) + x
            ycr1, gcr1 = value_and_gradient(f_cr1, 0.8)
            @test ycr1 ≈ f_cr1(0.8)
            @test gcr1 ≈ 2.0 * exp(1.6) + 1.0

            # @import_chainrule with InplaceableThunk (must call thunk.add! directly!)
            _INPLACE_THUNK_USED[] = false
            f_cr2(x::Vector{Float64}) = sum(_custom_cr_inplace_vec(x))
            xcr2 = [1.0, 2.0, 3.0]
            ycr2, gcr2 = value_and_gradient(f_cr2, xcr2)
            @test ycr2 ≈ 18.0
            @test gcr2 ≈ [3.0, 3.0, 3.0]
            @test _INPLACE_THUNK_USED[]

            # LinearAlgebra ops (dot, norm, *, mul!, tr)
            A = [2.0 0.5; 0.3 3.0]
            v = [1.0, -1.5]
            f_la(x) = dot(A * x, x) + norm(x)
            yla, gla = value_and_gradient(f_la, v)
            @test yla ≈ f_la(v)
            @test gla≈grad(central_fdm(5, 1), f_la, v)[1] rtol=1e-6

            f_mat(M) = tr(M * M) + sum(M)
            ym, gm = value_and_gradient(f_mat, A)
            @test ym ≈ f_mat(A)
            @test gm≈grad(central_fdm(5, 1), f_mat, A)[1] rtol=1e-6
        end

        @testset "Module 6: GPU High-Level Rules (JLArrays, allowscalar=false)" begin
            # Fused broadcast out-of-place
            fb_gpu(x) = sum(sin.(x) .+ 2.0f0 .* x .* x)
            xg = jl(Float32[0.5, 1.0, 1.5, 2.0])
            yg, gg = value_and_gradient(fb_gpu, xg)
            @test gg isa JLVector{Float32}
            @test yg ≈ fb_gpu(xg)
            @test Array(gg)≈cos.(Array(xg)) .+ 4.0f0 .* Array(xg) rtol=1e-5

            # Broadcast with unbroadcasting (matrix .+ column vector)
            M_gpu = jl(Float32[1.0 2.0 3.0; 4.0 5.0 6.0])
            b_gpu = jl(Float32[0.5, -1.0])
            f_unb(b) = sum(sin.(M_gpu .+ b))
            yu, gu = value_and_gradient(f_unb, b_gpu)
            @test gu isa JLVector{Float32}
            @test Array(gu)≈vec(sum(cos.(Array(M_gpu) .+ Array(b_gpu)); dims = 2)) rtol=1e-5

            # In-place broadcast y .= ... and y .+= ...
            function f_bcast_ip!(y, x)
                y .= sin.(x) .+ 2.0f0 .* x
                return nothing
            end
            yg_ip = jl(zeros(Float32, 4))
            ty_gpu = (jl(Float32[1.0, 2.0, -1.0, 0.5]),)
            _, tx_gpu = DI.value_and_pullback(f_bcast_ip!, yg_ip, AutoIRDiff(), xg, ty_gpu)
            @test tx_gpu[1] isa JLVector{Float32}
            @test Array(tx_gpu[1])≈Array(ty_gpu[1]) .* (cos.(Array(xg)) .+ 2.0f0) rtol=1e-5

            # GPU reductions: sum, prod, maximum (with ties!), minimum (with ties!)
            xp_gpu = jl(Float32[2.0, 3.0, 4.0])
            _, gp_gpu = value_and_gradient(prod, xp_gpu)
            @test gp_gpu isa JLVector{Float32}
            @test Array(gp_gpu)≈Float32[12.0, 8.0, 6.0] rtol=1e-5

            xt_gpu = jl(Float32[1.0, 5.0, 5.0, 2.0])
            _, gmax_gpu = value_and_gradient(maximum, xt_gpu)
            @test gmax_gpu isa JLVector{Float32}
            @test Array(gmax_gpu) ≈ Float32[0.0, 0.5, 0.5, 0.0]

            _, gmin_gpu = value_and_gradient(minimum, xt_gpu)
            @test gmin_gpu isa JLVector{Float32}
            @test Array(gmin_gpu) ≈ Float32[1.0, 0.0, 0.0, 0.0]

            # GPU LinearAlgebra: matmul, dot, norm, tr, det, logdet
            Ag = jl(Float32[3.0 0.5; 0.2 2.5])
            vg = jl(Float32[0.5, -1.5])
            f_gmv(x) = sum(Ag * x) + norm(x) + dot(x, x)
            ygmv, ggmv = value_and_gradient(f_gmv, vg)
            @test ggmv isa JLVector{Float32}
            gmv_fd = grad(
                central_fdm(5, 1), xv -> sum(Array(Ag) * xv) + norm(xv) +
                                         dot(xv, xv), Array(vg))[1]
            @test Array(ggmv)≈gmv_fd rtol=1e-4

            f_gtr(M) = tr(M) + sum(M * M)
            ygtr, ggtr = value_and_gradient(f_gtr, Ag)
            @test ggtr isa JLMatrix{Float32}
            gtr_fd = grad(central_fdm(5, 1), M -> tr(M) + sum(M * M), Array(Ag))[1]
            @test Array(ggtr)≈gtr_fd rtol=1e-4

            # LinearAlgebra det / logdet / ldiv rules (CPU Matrix since JLArrays has no GPU lu)
            A_cpu = [3.0 0.5; 0.2 2.5]
            b_cpu = [1.0, -0.5]
            f_det_logdet(M) = det(M) + logdet(M) + sum(M \ b_cpu)
            ydl, gdl = value_and_gradient(f_det_logdet, A_cpu)
            @test ydl ≈ f_det_logdet(A_cpu)
            @test gdl≈grad(central_fdm(5, 1), f_det_logdet, A_cpu)[1] rtol=1e-5

            # GPU slicing & indirect gather with duplicate indices (gpu_scatter_add!)
            x_sl = jl(Float32[1.0, 2.0, 3.0, 4.0, 5.0])
            f_slice(x) = sum(x[2:4] .* x[2:4])
            _, gsl = value_and_gradient(f_slice, x_sl)
            @test gsl isa JLVector{Float32}
            @test Array(gsl) ≈ Float32[0.0, 4.0, 6.0, 8.0, 0.0]

            idx_gpu = jl(Int[2, 2, 4, 2])
            f_gather(x) = sum(x[idx_gpu])
            _, ggath = value_and_gradient(f_gather, x_sl)
            @test ggath isa JLVector{Float32}
            @test Array(ggath) ≈ Float32[0.0, 3.0, 0.0, 1.0, 0.0]
        end

        @testset "Module 8: DifferentiationInterface Extension & Official DIT" begin
            backend = AutoIRDiff()
            @test ADTypes.mode(backend) == ADTypes.ReverseMode()
            @test DI.check_available(backend)
            @test DI.inplace_support(backend) == DI.InPlaceSupported()
            @test DI.pullback_performance(backend) == DI.PullbackFast()

            # Constant & Cache contexts
            x = [1.0, 2.0, 3.0]
            f_ctx_const(v, c) = sum(v .* v) + c * sum(v)
            p_c = DI.prepare_gradient(f_ctx_const, backend, x, DI.Constant(4.0))
            yc, gc = @inferred DI.value_and_gradient(
                f_ctx_const, p_c, backend, x, DI.Constant(4.0))
            @test yc ≈ 38.0 && gc ≈ [6.0, 8.0, 10.0]

            function f_ctx_cache(v, buf)
                for i in eachindex(v)
                    buf[i] = sin(v[i]) + v[i] * v[i]
                end
                return sum(buf)
            end
            buf = similar(x)
            p_ca = DI.prepare_gradient(f_ctx_cache, backend, x, DI.Cache(buf))
            yca, gca = @inferred DI.value_and_gradient(
                f_ctx_cache, p_ca, backend, x, DI.Cache(buf))
            @test gca ≈ cos.(x) .+ 2.0 .* x

            # Multi-tangent pullback (1-arg & 2-arg) + derived DI.jacobian & DI.derivative
            f_vec(v) = sin.(v) .+ 2.0 .* v
            ty = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
            ym, tx = DI.value_and_pullback(f_vec, backend, x, ty)
            @test ym ≈ f_vec(x)
            @test tx[1] ≈ [cos(1.0) + 2.0, 0.0, 0.0]
            @test tx[2] ≈ [0.0, cos(2.0) + 2.0, 0.0]
            @test tx[3] ≈ [0.0, 0.0, cos(3.0) + 2.0]

            J = DI.jacobian(f_vec, backend, x)
            @test J ≈ Diagonal(cos.(x) .+ 2.0)

            f_d(t) = sin(t) * exp(0.5 * t)
            @test DI.derivative(f_d, backend, 1.1) ≈
                  cos(1.1) * exp(0.55) + 0.5 * sin(1.1) * exp(0.55)

            # Two-arg f!(y, x) multi-tangent pullback!
            function f_twoarg!(y, v)
                for i in eachindex(v)
                    y[i] = cos(v[i]) + 3.0 * v[i]
                end
                return nothing
            end
            y2 = similar(x)
            tx2 = (similar(x), similar(x))
            ty2 = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
            p2 = DI.prepare_pullback(f_twoarg!, y2, backend, x, ty2)
            DI.value_and_pullback!(f_twoarg!, y2, tx2, p2, backend, x, ty2)
            @test y2 ≈ cos.(x) .+ 3.0 .* x
            @test tx2[1] ≈ [-sin(1.0) + 3.0, 0.0, 0.0]
            @test tx2[2] ≈ [0.0, -sin(2.0) + 3.0, 0.0]

            # Second order is tested in `second_order.jl`
            DIT.test_differentiation(
                backend, DIT.default_scenarios(); excluded = DIT.SECOND_ORDER, logging = false)
            # `getindex.(Ref(x), 1:n)` over a GPU array has no derivative in reverse mode: it throws
            reads_by_index(s) = s.f in (DIT.mat_to_vec!, DIT.mat_to_mat!)
            gpu = DIT.gpu_scenarios()
            # Julia 1.14: `stack`, with which DifferentiationInterface builds a Jacobian, reads a `JLArray` by index
            gpu_excluded = VERSION >= v"1.14-" ? [DIT.SECOND_ORDER; :jacobian] :
                           DIT.SECOND_ORDER
            DIT.test_differentiation(backend, filter(!reads_by_index, gpu);
                excluded = gpu_excluded, logging = false)
            by_index(x) = sum(sin.(getindex.(Ref(x), 1:length(x))))
            @test_throws "calar indexing" DI.gradient(by_index, backend, jl([1.0, 2.0]))
        end

        @testset "Strict Type Stability (@inferred) & Zero Hot-Path Allocations (@allocated == 0)" begin
            # 1. Scalar hot path
            f_s(x::Float64) = sin(x) * x + exp(x)
            ps = prepare_gradient(f_s, 1.5)
            function _alloc_scalar(p, f::F, x::Float64) where {F}
                value_and_gradient(p, f, x)
                return @allocated value_and_gradient(p, f, x)
            end
            @inferred value_and_gradient(ps, f_s, 1.5)
            @test _alloc_scalar(ps, f_s, 1.5) == 0

            # 2. IfOp hot path
            f_if(x::Float64) = x > 0.0 ? sin(x) * x : cos(x) + x * x
            pif = prepare_gradient(f_if, 1.5)
            @inferred value_and_gradient(pif, f_if, 1.5)
            @test _alloc_scalar(pif, f_if, 1.5) == 0
            @test _alloc_scalar(pif, f_if, -1.5) == 0

            # 3. ForOp vector loop hot path (IRDiff + DI)
            function f_v(x::Vector{Float64})
                s = 0.0
                for i in 1:length(x)
                    s += x[i] * x[i] + sin(x[i])
                end
                return s
            end
            xv = randn(128)
            gv = similar(xv)
            pv = prepare_gradient(f_v, xv)
            function _alloc_vec(p, g, f::F, x) where {F}
                value_and_gradient!(p, g, f, x)
                return @allocated value_and_gradient!(p, g, f, x)
            end
            @inferred value_and_gradient!(pv, gv, f_v, xv)
            @test _alloc_vec(pv, gv, f_v, xv) == 0

            backend = AutoIRDiff()
            di_p = DI.prepare_gradient(f_v, backend, xv)
            function _alloc_di(f::F, g, p, b, x) where {F}
                DI.value_and_gradient!(f, g, p, b, x)
                return @allocated DI.value_and_gradient!(f, g, p, b, x)
            end
            @inferred DI.value_and_gradient!(f_v, gv, di_p, backend, xv)
            @test _alloc_di(f_v, gv, di_p, backend, xv) == 0

            # 4. In-place f!(y, x) pullback! hot path (0 alloc!)
            function f_ip!(y::Vector{Float64}, x::Vector{Float64})
                for i in 1:length(x)
                    y[i] = sin(x[i]) + 2.0 * x[i]
                end
                return nothing
            end
            yv = similar(xv)
            dyv = randn(128)
            dxv = similar(xv)
            di_p2 = DI.prepare_pullback(f_ip!, yv, backend, xv, (dyv,))
            function _alloc_di_pb2(f!::F, y, tx, p, b, x, ty) where {F}
                DI.value_and_pullback!(f!, y, tx, p, b, x, ty)
                return @allocated DI.value_and_pullback!(f!, y, tx, p, b, x, ty)
            end
            @inferred DI.value_and_pullback!(f_ip!, yv, (dxv,), di_p2, backend, xv, (dyv,))
            @test _alloc_di_pb2(f_ip!, yv, (dxv,), di_p2, backend, xv, (dyv,)) == 0
        end
    end

    # The files of the selection (see `test/groups.jl`)
    files = filter(!=("modules"), SELECTED)
    for (i, file) in enumerate(files)
        progress(i + length(SELECTED) - length(files), file)
        include(file)
    end
end
progress("all the tests have passed")
