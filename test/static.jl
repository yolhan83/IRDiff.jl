# The compiler part of IRDiff must be analysable like a program in a static language: the fields of its structs and the variables
# of its functions have concrete types, or unions of concrete types (tested with `isa` before any call: `test/jet`).
# The exceptions are listed below, with their reason. Visited: every function reached from the entry points of the compiler, also
# through a closure given to a function of Base; not the code that runs with the differentiated program.
#     julia --project=test test/static.jl          # prints what is abstract and not listed
module StaticTests

using IRDiff, Test
const D = IRDiff
const CC = Base.Compiler
const SC, C = D.StructuredIRCode, D.IRDiffConfig
const ENTRIES = Any[
    (D.analyze_structured_ir, Tuple{SC,Vector{D.ActivityKind}}),
    (D.differentiate_structured_ir,
        Tuple{SC,D.AnalysisResult,Vector{D.ActivityKind},D.TypeList,D.TypeList,Type,C}),
    (D.compile_forward_plan, Tuple{Type{<:Tuple},Tuple{Vararg{Bool}},C}),
    (D.get_or_compile_forward_plan, Tuple{Type{<:Tuple},Tuple{Vararg{Bool}},C}),
    (D.compile_ad_plan_by_type, Tuple{Type{<:Tuple},Tuple{Vararg{ActivityKind}},C}),
    (D.get_or_compile_plan_by_type, Tuple{Type{<:Tuple},Tuple{Vararg{ActivityKind}},C}),
    (D.lower_to_ir, Tuple{SC}),
    (D.should_block_inlining, Tuple{D.IRDiffInterpreter,Core.MethodInstance})]
function closed(@nospecialize T)
    # Julia 1.14: `Type{X}` is a `Core.TypeEq`, no longer a `DataType`
    T === Union{} || T isa Union && closed(T.a) && closed(T.b) || Base.isType(T) ||
        T isa DataType && Base.isconcretetype(T) && inner(T)
end
function inner(T)
    T <: Union{Array,Memory,AbstractDict,AbstractSet,Tuple,NamedTuple,Base.RefValue} ||
        return true
    all(p -> !(p isa Type) || closed(p), T.parameters)
end
function short(T)
    first(replace(string(T), "IRStructurizer." => "", "IRDiff." => "", "Core." => ""), 70)
end
fields = String[]
for n in names(D; all = true)
    isdefined(D, n) && !startswith(string(n), '#') || continue
    T = getfield(D, n)
    T isa Type || continue
    U = Base.unwrap_unionall(T)
    U isa DataType && parentmodule(U) === D && isstructtype(U) || continue
    for i in 1:fieldcount(U)
        F = fieldtype(U, i)
        (F isa TypeVar || Base.has_free_typevars(F) || closed(F)) ||
            push!(fields, "$n.$(fieldname(U, i))::$(short(F))")
    end
end
unique!(fields)
seen = Set{Any}()
# Calls with too many methods to visit them all
const unvisited = Set{Any}()
vars = Dict{Any,Any}()
# Comparisons and look-ups that give a wrapper and the value that it wraps: always false, and no error. Wrappers placed in an `Expr`.
const W = Union{D.TypeRef,D.FuncRef,D.Operand}
const silent = Set{String}()
wraps(@nospecialize T) = T !== Union{} && T <: W
function some(@nospecialize T)
    T !== Union{} && any(u -> u <: W || u <: AbstractArray{<:W}, Base.uniontypes(T))
end
function silent_error(@nospecialize(f), ts)
    n = length(ts)
    f === Core._expr && return any(some, ts[2:end])
    n == 3 && f in (===, ==, !=, !==, <:) &&
        return wraps(ts[2]) != wraps(ts[3]) && ts[2] !== Union{} && ts[3] !== Union{}
    n == 3 && f === isa &&
        return wraps(ts[2]) && Base.isType(ts[3]) &&
               typeintersect(D._params(ts[3])[1], ts[2]) === Union{}
    if n == 3 && f === in
        (ts[2] === Union{} || ts[3] === Union{}) && return false
        ts[3] <: Union{AbstractArray,AbstractSet} || return wraps(ts[2])
        return wraps(ts[2]) != (eltype(ts[3]) <: W)
    end
    n >= 3 && f in (haskey, get, getindex, delete!) && wraps(ts[3]) &&
        return !(ts[2] <: D.IRMap || Base.isType(ts[2]) ||
                 ts[2] <: AbstractDict && keytype(ts[2]) <: W)
    n == 3 && f === push! && ts[2] <: AbstractSet &&
        return wraps(ts[3]) != (eltype(ts[2]) <: W)
    return false
end
# Every method wants a wrapper where the call gives a value that may not be one (the type of a variable is checked elsewhere, and
# may be narrowed by an `isa` that is not visible here)
function unwrapped(ms, args, ts)
    isempty(ms) && return false
    all(mm -> mm.method.module === D, ms) || return false
    any(2:length(ts)) do i
        (args[i] isa Union{Core.SlotNumber,Core.Argument} || ts[i] === Union{} ||
         ts[i] <: W) && return false
        all(ms) do mm
            ps = Base.unwrap_unionall(mm.method.sig).parameters
            i <= length(ps) && ps[i] isa Type && ps[i] <: W
        end
    end
end
function closure(@nospecialize T)
    T isa DataType && T <: Function && parentmodule(T) === D &&
        occursin('#', string(nameof(T))) ||
        T isa DataType &&
            T <: Union{Base.Generator,Base.Iterators.Filter,Base.Fix2,ComposedFunction} &&
            any(closure, T.parameters)
end
# Julia 1.14 names the temporaries of lowering `tmp` and the keyword arguments that it collects `kws`: in Julia 1.13, they
# have no name
const NEW_LOWERING = VERSION >= v"1.14-"
lowered(nm) = NEW_LOWERING && nm in ("tmp", "kws")
# Julia 1.14 added the field `ssadef` to `VarState`
function varstate(@nospecialize(t))
    fieldcount(CC.VarState) == 2 ? CC.VarState(t, false) :
    CC.VarState(t, 0, false)
end
function visit(@nospecialize(sig))
    sig in seen && return
    push!(seen, sig)
    length(seen) > 20000 && error("trop")
    r = Base.code_typed_by_type(sig; optimize = false)
    for (ci, _) in r
        ci isa Core.CodeInfo || continue
        m = ci.parent isa Core.MethodInstance ? ci.parent.def : nothing
        if m isa Method && m.module === D
            f = basename(string(m.file))
            for (i, T0) in enumerate(something(ci.slottypes, []))
                T = CC.widenconst(T0)
                nm = string(ci.slotnames[i])
                (i == 1 || isempty(nm) || startswith(nm, '#') || startswith(nm, '@') ||
                 lowered(nm)) &&
                    continue
                k = (f, Int(m.line), string(m.name), nm)
                vars[k] = haskey(vars, k) ? Union{vars[k],T} : T
            end
        end
        for st in ci.code
            st isa Expr && st.head === :(=) && (st = st.args[2])
            st isa Expr && st.head === :call || continue
            ts = Any[]
            for a in st.args
                # Julia 1.14: a global is a `Core.BindingPartition`
                D._is_const_partition(a) && (a = D._resolve_gr_val(a))
                T = try
                    CC.widenconst(CC.argextype(
                        a, ci, CC.VarState[varstate(t) for t in ci.slottypes]))
                catch
                    Any
                end
                push!(ts, T)
            end
            g = try
                CC.singleton_type(CC.argextype(D._resolve_gr_val(st.args[1]), ci,
                    CC.VarState[varstate(t) for t in ci.slottypes]))
            catch
                nothing
            end
            g !== nothing && m isa Method && m.module === D && silent_error(g, ts) &&
                push!(silent,
                    string(basename(string(m.file)), ":", m.line, " ",
                        m.name, "  ", g, short(Tuple{ts[2:end]...})))
            F = ts[1]
            F isa DataType || Base.isType(F) || continue
            F <: Core.Builtin && continue
            s2 = try
                Tuple{ts...}
            catch
                continue
            end
            ms = Base._methods_by_ftype(s2, 8, Base.get_world_counter())
            if ms === nothing
                m isa Method && m.module === D && push!(unvisited, CC.singleton_type(F))
                continue
            end
            m isa Method && m.module === D && unwrapped(ms, st.args, ts) &&
                push!(silent,
                    string(basename(string(m.file)), ":", m.line, " ",
                        m.name, " passes a bare value to ", short(F)))
            for mm in ms
                # Also the functions of Base that receive a closure of IRDiff, such as `any(x -> ..., xs)`
                (mm.method.module === D || any(closure, ts)) && visit(mm.spec_types)
            end
        end
    end
end
foreach(e -> visit(Tuple{typeof(e[1]),e[2].parameters...}), ENTRIES)

#=============================================================================
 What may be abstract
=============================================================================#

# function => variables
allowed(pairs...) = Dict{String,Set{String}}(k => Set(split(v)) for (k, v) in pairs)
const ALLOWED = mergewith(union,
    # 1. Where a type, a function or a constant of the differentiated program gets its wrapper, or is looked at
    allowed("TypeRef" => "T", "FuncRef" => "f", "Constant" => "value",
        "Operand" => "x", "_operands" => "xs",
        "_operand_lists" => "l lists", "_statement" => "x", "CallParts" => "mi", "_int" => "v", "_barg_type" => "v",
        "get" => "default", "TypeList" => "Ts", "getindex" => "Ts", "push!" => "T", "setindex!" => "T",
        "TypedIndex" => "T", "_resolve_callee" => "f", "_resolve_fn_obj" => "fn_expr", "_unwrap_quote" => "x",
        "_symbol_name" => "t", "_is_own_call" => "g", "_is_stored_field" => "name",
        "_rewritten_qr_call" => "name",
        "IRDiffStructurizationError" => "argtypes func"),
    # 2. Functions on types, which the code that runs also calls on types that are known
    allowed("cotangent_type" => "T names", "forward_tangent_type" => "T",
        "widen_type" => "T", "number_types" => "T found seen",
        "_is_fwd_inactive" => "T", "_is_value_array" => "T", "_union_number" => "N T", "_has_placeholder" => "T",
        "_duplicated_shadow_type" => "names", "_mixed_fshadow_type" => "names", "_forward_closure_type" => "R mask",
        "is_gpu_array_type" => "p", "_is_active_ref" => "T", "resolve_forward_rule" => "argtypes",
        "infer_return_type" => "tt", "has_primitive_rule" => "argtypes", "_is_scalar_unary_func" => "f",
        "_is_scalar_binary_func" => "f", "_save_rule_arrays!" => "ts"),
    # 3. Entry points: the signature and the activities of the call to differentiate
    allowed("analyze_structured_ir" => "numbers",
        "differentiate_structured_ir" => "ret_type fwd_argtypes rev_argtypes",
        "compile_ad_plan_by_type" => "tt full_acts act_tup argtypes fwds_mc rev_mc",
        "get_or_compile_plan_by_type" => "tt full_acts argtypes cached plan",
        "compile_forward_plan" => "tt mask in_progress", "get_or_compile_forward_plan" => "tt mask in_progress cached plan",
        "capture_structured_ir_by_type" => "tt argtypes e inferred", "_active_numbers" => "activities"),
    # 4. Plans and closures: each has its own type, which is what makes the code that runs fast
    allowed("_CachedPlan" => "plan", "_store_plan!" => "plan",
        "store_plan!" => "plan", "lookup_plan" => "activities",
        "register_closure_source!" => "oc", "closure_source" => "oc", "DiffContext" => "sub_plan_cache",
        "_differentiate_block_fwd!" => "child_plan", "_differentiate_block_rev!" => "child_plan arg_acts",
        "_capture_reverse" => "dummy_args", "FwdBuilder" => "in_progress", "_flags" => "mask",
        "_opaque_plan" => "cached in_progress mask oc plan", "_child_closure" => "mask rec tt",
        "_compile_forward_plan" => "closure in_progress mask mc rec", "_forward_closure_source" => "mask plan tt",
        "_forward_function!" => "callee", "_forward_opaque!" => "callee mask", "_opaque_closure" => "plan",
        "_Key" => "parts", "_put!" => "d v value"),
    # 5. Tables of methods and code of Julia, whose elements are `Any`
    allowed("_scan_rule_world" => "fn",
        "resolve_method_instance" => "match matches tt", "_collect_memory_args" => "argtypes",
        "_check_while_loops" => "vals", "_collect_ir_locations" => "stmt", "_resolve_static_parameters!" => "stmt",
        "_position_of_parameter" => "tv", "_has_foreigncall" => "s", "_calls_foreign_code" => "s",
        "_should_block_inlining_forward" => "u", "should_block_inlining" => "u", "_call_params" => "e",
        "_enzyme_arg_matches" => "target", "_enzyme_params_match_args" => "elem_p p sig", "_has_concrete_rrule" => "mm ms u",
        "_is_concrete_rrule_method" => "pf", "has_enzyme_rule" => "p_cfg p_func", "_matches_inactive" => "mm ms p2",
        "_has_concrete_frule" => "pf", "has_enzyme_forward_rule" => "p_func",
        "_replace_globals!" => "a args nv s stmts vals", "_resolve_gr_val" => "x", "_as_ir_value" => "v",
        "_is_const_partition" => "x", "_resolve_nested_partitions!" => "a args",
        "_push_if!" => "RT a b cond", "_lift_nested_returns!" => "RT", "_tail_needs_lift" => "st",
        "_if_slots" => "T", "_prefix_yield!" => "RT slots vals",
        "_lift_block!" => "G RT T inner s slots st tail",
        "_nested_return" => "st", "_take_after!" => "t tail",
        "_shift_getfields!" => "st", "_is_getfield_callee" => "f", "_set_parents!" => "op", "_child_blocks" => "op",
        "_walk_child_blocks" => "op"),
    # 8. The configuration of a rule of `EnzymeRules` (its type holds an entry of `overwritten` for each argument), and
    # the function called with keyword arguments
    allowed("_differentiate_block_fwd!" => "er_cfg", "_kw_enzyme_rule" => "F"),
    # 9. The redundant-branch pass (`redundant_branches.jl`): its symbolic values, IR entries and
    # use owners wrap values of the differentiated program, so they are `Any` by construction
    allowed("_RBConst" => "v", "_RBSym" => "f args", "_RBEntry" => "stmt typ",
        "_rb_splice!" => "stmts types", "_rb_region_ok" => "stmt",
        "_rb_each_operand" => "a v x", "_rb_collect_uses!" => "stmt v",
        "_rb_value_type" => "T", "_rb_is_const_literal" => "c",
        "_rb_pred_kinds" => "args f stmt", "_rb_pred_call" => "args stmt",
        "_rb_analyze_condition" => "Tv args c cfalse cond ctrue dest stmt var",
        "_rb_sym" => "env syms v", "_rb_is_subnormal" => "x",
        "_rb_exec_entries" => "a args argsyms constants env f r syms yield_syms",
        "_rb_equiv" => "a b x y", "_rb_results_equiv" => "a b",
        "_rb_path_result" => "env syms v yield_syms",
        "_rb_try_rewrite_if!" => "cond entry env kept_yields res_drop res_keep s",
        "_rb_rewrite_block!" => "stmt",
        # The host-fold policy dispatches on `Any`-typed literal vectors (values of the
        # differentiated program), so these locals are `Any` by construction
        "_rb_fold_allowed" => "constants r", "_rb_float_exact" => "constants r a ba exact"),
    # 7. Julia 1.14 no longer infers that `Core.Typeof` gives a type
    NEW_LOWERING ?
    allowed("has_enzyme_rule" => "FT",
        "has_enzyme_forward_rule" => "FT", "has_chainrule" => "FT", "has_frule" => "FT") :
    allowed())
# Exceptions that Julia 1.14 does not need: it infers these types better
const ONLY_113 = NEW_LOWERING ?
                 [
    "_child_closure => tt", "_position_of_parameter => tv", "_valtype", "_field_types"] :
                 String[]
# Calls with too many methods to visit them all, beyond `getproperty` and `isempty`: in Julia 1.14, on values of the
# temporaries of lowering, calls of functions of Julia (which ones depends on the machine), never of IRDiff.
# On Julia 1.13 the BigFloat arithmetic of `_rb_float_exact` (redundant_branches.jl) also cannot be visited: it
# dispatches on `Any`-typed literal vectors; these are pure MPFR operations on constants.
const ESCAPED_113 = (getproperty, isempty, BigFloat, setprecision, +, -, *, ==, convert)
function escapes(f)
    NEW_LOWERING ? f isa Function && parentmodule(f) === D :
    !(f in ESCAPED_113)
end
# 6. The boundary with open code, in the last section of `src/static.jl`
const BOUNDARY = Set(split("_activity _among _check_strict _closure _construct _convert _eltype _error_string _extract_type _field_types _fieldnames \
    _has_inactive_rule _inactive _is_registered_chainrule _has_ignored_rules _has_inactive_kwarg _is_type_below _is_type_kind _keytype _known_global _map_types _params \
    _params_from _promote_op _raw_field_types _return_type _show_string _type_list _type_params _valtype _widenconst _wrapper _zero_of"))
const ALLOWED_FIELDS = Set(split("Constant.value FuncRef.f TypeRef.type IRDiffStructurizationError.func \
    IRDiffStructurizationError.argtypes DiffContext.sub_plan_cache ForwardADPlan.mc FwdBuilder.in_progress _CachedPlan.plan _Key.parts \
    _RBConst.v _RBSym.f _RBSym.args _RBEntry.stmt _RBEntry.typ"))

# `#f#12` (body of a function with keyword arguments) and `#f##0` (closure) are parts of `f`
base_name(name) = (m = match(r"^#([^#]+)#", name); m === nothing ? name : String(m[1]))
function is_allowed(file, name, var)
    f = base_name(name)
    return file == "static.jl" && f in BOUNDARY || var in get(ALLOWED, f, Set{String}())
end

@testset "Static types in the compiler part" begin
    @test length(vars) > 3000      # the visit has reached the whole compiler
    abstract = sort!(["$f:$line $name  $nm::$(short(T))"
                      for ((f, line, name, nm), T) in vars
                      if !closed(T) && !is_allowed(f, name, nm)])
    @test abstract == String[]
    @test filter(x -> !(first(split(x, "::")) in ALLOWED_FIELDS), fields) == String[]
    @test sort!(collect(silent)) == String[]
    # Nothing escapes the visit, except reading an open value
    @test filter(escapes, unvisited) == Set()
    # No exception is out of date
    used = Set((f, base_name(name), nm)
    for ((f, _, name, nm), T) in vars if !closed(T))
    unused = ["$f => $v"
              for (f, vs) in ALLOWED for v in vs if !any(u -> u[2:3] == (f, v), used)]
    append!(unused, filter(b -> !any(u -> u[1:2] == ("static.jl", b), used), BOUNDARY))
    append!(unused, setdiff(ALLOWED_FIELDS, first.(split.(fields, "::"))))
    @test setdiff(unused, ONLY_113) == String[]
end

end
