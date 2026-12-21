using Test
using JET
using IRDiff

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
# all in the last section of `src/static.jl`.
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

    # JET does not follow `invokelatest`: it would hide a dynamic call anywhere else. The three calls of `forward.jl` are
    # those of `forward_call`, which runs with the differentiated code. Every spelling counts, also in the extension.
    latest = r"(invokelatest|_call_latest|invoke_in_world|_call_in_world\w*)\("
    counts = Dict{String,Int}()
    for dir in ("src", "ext"), file in readdir(joinpath(pkgdir(IRDiff), dir))
        n = count(latest, read(joinpath(pkgdir(IRDiff), dir, file), String))
        n > 0 && (counts[file] = n)
    end
    # In `static.jl`, all of them are in the last section
    static = read(joinpath(pkgdir(IRDiff), "src", "static.jl"), String)
    @test !occursin(latest, first(split(static, "Boundary with open code")))
    # Both files are pinned: the boundary of `static.jl` must not grow silently either
    # (it was previously excluded from the count — audit §5.4, hole T1).
    @test counts == Dict("forward.jl" => 3, "static.jl" => 24)
end

# `target_modules = (IRDiff,)` throughout this file scopes the reports to this package.
# IRStructurizer is a separate package (own uuid, own test suite) that manipulates the
# same open IR; dispatch inside it is delegated to its own tests rather than asserted
# here. Documented scope choice (audit §5.4), not an oversight.
@testset "Redundant-branch pass: runtime dispatch confined to a pinned allowlist" begin
    # The pass runs behind the `invoke_in_world` boundary of `src/static.jl`, which
    # NEITHER `test/static.jl` (its visitor skips `Core.Builtin` callees) NOR JET (which
    # does not follow `invoke_in_world`) can see: this direct report is the only static
    # net over `src/redundant_branches.jl` (audit §4.2). The pass manipulates open IR
    # (`stmt::Any`, `inst[:type]::Any`, symbolic values) and pattern-matches whitelisted
    # intrinsics on `Any` constants (zero patterns, bit selections via `reinterpret`),
    # so a bounded amount of runtime dispatch is intentional. What must not happen is a
    # NEW dispatch elsewhere — e.g. in the structural helpers (`_rb_splice!`,
    # `_rb_collect_uses!`, …), which have none today. Every report must be a
    # RuntimeDispatchReport sitting in this file; the per-function counts are pinned
    # per Julia version (measured on the real 1.13.5 and 1.14.0-rc1 binaries, v5:
    # the BigFloat/host-fold machinery of v4 is gone, hence fewer reports than the
    # old pin of 36). Any report outside the exact multiset fails.
    res = JET.report_opt(IRDiff._eliminate_redundant_branches!,
        Tuple{IRDiff.StructuredIRCode,Bool}; target_modules = (IRDiff,))
    counts = Dict{String,Int}()
    n_reports = 0
    for r in JET.get_reports(res)
        n_reports += 1
        # Only runtime-dispatch reports are expected; any other report type (e.g. a real
        # inference error) fails here.
        @test r isa JET.RuntimeDispatchReport
        r isa JET.RuntimeDispatchReport || continue
        fr = r.vst[end]
        # The report must sit in the pass's own file, attributed to its innermost
        # function (closure names normalized to their enclosing function).
        @test basename(string(fr.file)) == "redundant_branches.jl"
        name = replace(string(fr.linfo.def.name), r"^#|##\d+$" => "")
        counts[name] = get(counts, name, 0) + 1
    end
    known = ("_rb_bitselect_fold", "_rb_float_zero_fold", "_rb_try_rewrite_if!",
        "_rb_analyze_condition", "_rb_verify_maps!", "_rb_exec_entries",
        "_rb_note_splice!", "_rb_pred_kinds")
    if VERSION >= v"1.14.0-rc1"
        # Measured on Julia 1.14.0-rc1 (aarch64), v6 bytes (src 528bfc17…): the v6
        # exact-type zero construction adds 2 reports in `_rb_float_zero_fold`.
        # (Gate on the rc: a prerelease sorts BEFORE the final release, so
        # `VERSION >= v"1.14"` would miss 1.14.0-rc1.)
        @test n_reports == 20
        @test counts == Dict(
            "_rb_bitselect_fold" => 11,      # bit manipulation on Any constants
            "_rb_analyze_condition" => 2,    # AbstractFloat dispatch on IR-typed values
            "_rb_float_zero_fold" => 2,      # zero-pattern queries on Any constants (v6)
            "_rb_exec_entries" => 1,         # open IR values (stmt args)
            "_rb_note_splice!" => 1,         # open IR operand values
            "_rb_pred_kinds" => 1,           # Dict{Any,…} predicate registry
            "_rb_try_rewrite_if!" => 1,      # open IR values at the rewrite site
            "_rb_verify_maps!" => 1         # debug-only map checker (Any reads)
        )
    elseif VERSION >= v"1.13"
        # Measured on Julia 1.13.5 (aarch64), v6 bytes (src 528bfc17…): the v6 exact-type
        # zero construction (`_rb_zero`, `zero(T)`/`-zero(T)`) adds 7 reports in
        # `_rb_float_zero_fold` (11 → 18); every other function is unchanged.
        @test n_reports == 39
        @test counts == Dict(
            "_rb_bitselect_fold" => 11,      # bit manipulation on Any constants
            "_rb_float_zero_fold" => 18,     # zero-pattern queries on Any constants (v6)
            "_rb_try_rewrite_if!" => 3,      # open IR values at the rewrite site
            "_rb_analyze_condition" => 2,    # AbstractFloat dispatch on IR-typed values
            "_rb_verify_maps!" => 2,         # debug-only map checker (Any reads)
            "_rb_exec_entries" => 1,         # open IR values (stmt args)
            "_rb_note_splice!" => 1,         # open IR operand values
            "_rb_pred_kinds" => 1           # Dict{Any,…} predicate registry
        )
    else
        # Unpinned Julia version: every report must still be a RuntimeDispatchReport in
        # this file (asserted above) and stay inside the known function set, so a new
        # dispatch in a NEW function fails; a count change inside a known function only
        # warns. Re-pin when a new Julia version is supported.
        @warn "JET allowlist for the redundant-branch pass is not pinned for Julia $VERSION; falling back to a function-set check"
        @test isempty(setdiff(collect(keys(counts)), collect(known)))
    end
end
