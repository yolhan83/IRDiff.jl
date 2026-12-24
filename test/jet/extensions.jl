# JET on the extensions, which it does not see from IRDiff alone. Their rules receive objects of any type, so dynamic calls are
# expected. What is looked for here are errors: a name or a method that does not exist, a wrong number of arguments. The functions
# that only throw, to refuse a call, are left out.
#
# `extended`: the packages whose functions have methods in the extension, beside those of IRDiff.
function extension_reports(name::Symbol, extended::Module...)
    ext = Base.get_extension(IRDiff, name)
    ext === nothing && error("the extension $name is not loaded")
    functions = Base.IdSet{Any}()
    for owner in (ext, IRDiff, extended...), n in names(owner; all = true)
        isdefined(owner, n) && getglobal(owner, n) isa Union{Function,Type} &&
            push!(functions, getglobal(owner, n))
    end
    reports, checked = Any[], 0
    for f in functions, m in methods(f)
        # The code of a generated function is only known for concrete types
        m.module === ext && !Base.hasgenerator(m) || continue
        checked += 1
        res = JET.report_call(m.sig; target_modules = (ext,))
        append!(
            reports, filter(
                r -> !(r isa JET.UncaughtExceptionReport), JET.get_reports(res)))
    end
    return (; reports, checked)
end
