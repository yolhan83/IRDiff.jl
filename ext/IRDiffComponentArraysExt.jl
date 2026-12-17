module IRDiffComponentArraysExt

using IRDiff, ComponentArrays

# The rules of ComponentArrays for ChainRules are written for Zygote, which does not differentiate a write in an array:
# `getproperty` and `getdata` give the memory of the array itself, and the rules do not see what the code writes in
# it. IRDiff differentiates the code of these functions instead.
IRDiff.@ignore_rules getproperty(::ComponentArray, ::Any)
IRDiff.@ignore_rules ComponentArrays.getdata(::ComponentArray)
IRDiff.@ignore_rules ComponentArrays.__setproperty!(::Any, ::Any, ::Any)
IRDiff.@ignore_rules ComponentArray(::Any, ::Any)
IRDiff.@ignore_rules ComponentArray(::NamedTuple)

end
