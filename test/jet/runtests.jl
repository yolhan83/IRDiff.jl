using Test
using JET
using IRDiff
import ComponentArrays, DifferentiationInterface, OhMyThreads
include("extensions.jl")

function _is_concrete_oc_call(r)
    r isa JET.RuntimeDispatchReport || return false
    tt = r.sig.tt
    tt isa DataType && length(tt.parameters) >= 1 || return false
    T = tt.parameters[1]
    return T <: Core.OpaqueClosure && isconcretetype(T)
end

function _non_oc_opt_reports(f, argtypes)
    res = JET.report_opt(f, argtypes; target_modules = (IRDiff,))
    return filter(!_is_concrete_oc_call, JET.get_reports(res))
end

@testset "JET.jl Static Type Stability & Zero Dynamic Dispatch (Julia 1.13)" begin
    # 1. Core runtime primitives & tape
    s = Stack{Float64}(8)
    JET.@test_call target_modules=(IRDiff,) push_tape!(s, 1.5)
    JET.@test_opt target_modules=(IRDiff,) push_tape!(s, 1.5)
    JET.@test_opt target_modules=(IRDiff,) pop_tape!(s)
    JET.@test_opt target_modules=(IRDiff,) reset!(s)

    layout = TapeLayout()
    IRDiff.add_slot!(layout, IRDiff.TypeRef(Float64), :value)
    IRDiff.add_slot!(layout, IRDiff.TypeRef(Int), :counter)
    tape = IRDiff.allocate_tape(layout; initial_capacity = 8)
    JET.@test_opt target_modules=(IRDiff,) reset!(tape)
    JET.@test_opt target_modules=(IRDiff,) checkpoint_ptrs(tape)
    ptrs = checkpoint_ptrs(tape)
    JET.@test_opt target_modules=(IRDiff,) restore_ptrs!(tape, ptrs)

    # 2. Shadows & accumulation
    v = randn(16)
    dv = make_shadow(v)
    JET.@test_opt target_modules=(IRDiff,) zero_shadow!(dv)
    JET.@test_opt target_modules=(IRDiff,) accumulate_tangent!(dv, v)
    JET.@test_opt target_modules=(IRDiff,) accumulate_tangent(1.0, 2.0)

    # 3. Math primitives
    JET.@test_opt target_modules=(IRDiff,) IRDiff.prim_unary_rev(sin, 1.2, 1.0)
    JET.@test_opt target_modules=(IRDiff,) IRDiff.prim_binary_rev(*, 1.2, 3.4, 1.0)
    JET.@test_opt target_modules=(IRDiff,) IRDiff.prim_ternary_rev(
        muladd, 1.2, 3.4, 5.6, 1.0)

    # 4. Prepared AD hot paths (scalar, IfOp & ForOp vector)
    f_scalar(x::Float64) = sin(x) * x + exp(x)
    p_s = prepare_gradient(f_scalar, 1.5)
    JET.@test_call target_modules=(IRDiff,) value_and_gradient(p_s, f_scalar, 1.5)
    @test isempty(_non_oc_opt_reports(
        value_and_gradient, (
            typeof(p_s), typeof(f_scalar), Float64)))
    @inferred value_and_gradient(p_s, f_scalar, 1.5)

    f_if(x::Float64) = x > 0.0 ? sin(x) * x : cos(x) + x * x
    p_if = prepare_gradient(f_if, 1.5)
    JET.@test_call target_modules=(IRDiff,) value_and_gradient(p_if, f_if, 1.5)
    @test isempty(_non_oc_opt_reports(
        value_and_gradient, (
            typeof(p_if), typeof(f_if), Float64)))
    @inferred value_and_gradient(p_if, f_if, 1.5)

    function f_vec(x::Vector{Float64})
        s_acc = 0.0
        for i in 1:length(x)
            s_acc += x[i] * x[i] + sin(x[i])
        end
        return s_acc
    end
    xv = randn(32)
    gv = similar(xv)
    p_v = prepare_gradient(f_vec, xv)
    JET.@test_call target_modules=(IRDiff,) value_and_gradient!(p_v, gv, f_vec, xv)
    @test isempty(_non_oc_opt_reports(
        value_and_gradient!, (typeof(p_v), typeof(gv), typeof(f_vec), typeof(xv))))
    @inferred value_and_gradient!(p_v, gv, f_vec, xv)

    # 5. Forward mode hot paths
    for (f, x, dx) in ((f_scalar, 1.5, 1.0), (f_if, 1.5, 1.0), (f_vec, xv, gv))
        p_f = prepare_pushforward(f, x)
        JET.@test_call target_modules=(IRDiff,) value_and_pushforward(p_f, f, x, dx)
        @test isempty(_non_oc_opt_reports(
            value_and_pushforward, (typeof(p_f), typeof(f), typeof(x), typeof(dx))))
        @inferred value_and_pushforward(p_f, f, x, dx)
    end
end

# The compiler part handles operands, types and functions that are only known as `Any`: none of them may choose a method
# at run time. The few calls that must (rules and types of other packages, compiler of Julia, closures and plans) are
# all in the last section of `src/core/static.jl`.
@testset "The compiler part has no dynamic call" begin
    SC, Types, Config = IRDiff.StructuredIRCode, IRDiff.TypeList, IRDiff.IRDiffConfig
    Activities = Tuple{Vararg{ActivityKind}}
    Mask = Tuple{Vararg{Bool}}
    @testset "$f" for (f, argtypes) in (
        (IRDiff.analyze_structured_ir, Tuple{SC,Vector{ActivityKind}}),
        (IRDiff.differentiate_structured_ir,
            Tuple{SC,IRDiff.AnalysisResult,Vector{ActivityKind},Types,Types,Type,Config}),
        (IRDiff.compile_ad_plan_by_type, Tuple{Type{<:Tuple},Activities,Config}),
        (IRDiff.get_or_compile_plan_by_type, Tuple{Type{<:Tuple},Activities,Config}),
        (IRDiff.compile_forward_plan, Tuple{Type{<:Tuple},Mask,Config}),
        (IRDiff.get_or_compile_forward_plan, Tuple{Type{<:Tuple},Mask,Config}),
        (IRDiff.should_block_inlining,
            Tuple{IRDiff.IRDiffInterpreter,Core.MethodInstance}),
        (IRDiff.lower_to_ir, Tuple{SC}))
        res = JET.report_opt(f, argtypes; target_modules = (IRDiff,))
        @test isempty(JET.get_reports(res))
    end

    # JET does not follow `invokelatest`: it would hide a dynamic call anywhere else. The three calls of
    # `run_time_calls.jl` are those of `forward_call`, which runs with the differentiated code. Every spelling counts, also in the extension.
    latest = r"(invokelatest|_call_latest|invoke_in_world|_call_in_world\w*)\("
    counts = Dict{String,Int}()
    for dir in ("src", "ext"), (path, _, files) in walkdir(joinpath(pkgdir(IRDiff), dir)),
        file in files

        endswith(file, ".jl") || continue
        full = joinpath(path, file)
        n = count(latest, read(full, String))
        n > 0 && (counts[replace(relpath(full, pkgdir(IRDiff)), '\\' => '/')] = n)
    end
    # In `static.jl`, all of them are in the last section
    static = read(joinpath(pkgdir(IRDiff), "src", "core", "static.jl"), String)
    @test !occursin(latest, first(split(static, "Boundary with open code")))
    # Both files are pinned: the boundary of `static.jl` must not grow silently either
    # (it was previously excluded from the count — audit §5.4, hole T1). The last six: `modifies`, `behaves_like`, `is_opaque`, `reads_back`, `is_of_the_item`, and the
    # calls that a kernel cannot make (`kernel_derivative`).
    @test counts == Dict(
        "src/forward/run_time_calls.jl" => 3, "src/core/static.jl" => 30)
end

# Those for kernels are checked in `test/kernels`
@testset "The extensions" begin
    @testset "$name" for (name, package) in (
        :IRDiffDifferentiationInterfaceExt => DifferentiationInterface,
        :IRDiffOhMyThreadsExt => OhMyThreads,
        :IRDiffComponentArraysExt => ComponentArrays)
        (; reports, checked) = extension_reports(name, package)
        foreach(r -> println(name, ": ", r), reports)
        @test checked > 0
        @test isempty(reports)
    end
end

# `target_modules = (IRDiff,)` throughout this file scopes the reports to this package.
# IRStructurizer is a separate package (own uuid, own test suite) that manipulates the
# same open IR; dispatch inside it is delegated to its own tests rather than asserted
# here. Documented scope choice (audit §5.4), not an oversight.
