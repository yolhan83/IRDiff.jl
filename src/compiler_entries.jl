# The border between the code that runs and the compiler of IRDiff, for a derivative inside another one, at any order.
#
# A plan only depends on types and on code: looking one up, or preparing it, has no derivative. The code that runs enters the
# compiler through these functions only, so that no analysis reads what is behind them. The other internal functions
# have a rule, or are differentiated as the code of the user. A run-time call goes through a function without keywords
# (`_forward_plan`, `_plan_of_opaque`): Julia inlines the one that fills in the keywords, and its body has another name.
for f in (:get_or_compile_plan, :get_or_compile_plan_by_type, :get_or_compile_forward_plan,
    :_reverse_plan, :_checked_forward_plan, :_forward_plan, :_entry_forward_plan, :_plan_of_opaque)
    @eval EnzymeRules.inactive(::typeof($f), args...) = nothing
    @eval EnzymeRules.inactive_kwarg(::typeof($f), args...; kwargs...) = nothing
end
