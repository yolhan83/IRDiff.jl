#=============================================================================
 What the extensions may use, beside the exported functions

 A function of this list keeps its arguments and its meaning when the code that it belongs to is rewritten; a test
 checks that the extensions use nothing else of IRDiff.
=============================================================================#

const _EXTENSION_INTERFACE = (
    # Reverse mode: one forward pass, then one reverse pass for each cotangent of the result
    :_prepare_reverse,          # plan and fresh workspace for explicit activities
    :_execute_prepared!,        # one sweep with active workspace and a constant plan
    :_reverse_workspace,        # shadows and tape of an input and its output seeds
    :_reverse_buffer,           # extra scratch memory owned by a preparation
    :_map_seeds,                 # ordered calls with explicit workspace for each seed
    :execute_multi_pullback!,    # the same with several cotangents, read by a function given by the caller
    :_start_shadows!,            # sets the shadows to zero, and allocates them again when they do not suit the arguments
    :_fits,                      # whether they do
    :_call_ad,                   # runs a closure of a plan
    :_fit_dret,                  # the cotangent that the reverse pass takes, from that of the caller
    :_can_reverse_again,         # whether the reverse pass can run several times after one forward pass
    :_check_forward_buffers,  # validate all lanes before a sequence of single-direction calls
    :_check_input,               # throws for an argument that has no derivative, such as an integer
    :cotangent_type,             # type of the gradient with respect to an argument of this type
    :_input_activity,            # activity of the argument to differentiate
    :_with_discarded_result,     # configuration of a plan whose caller does not use the result of the function
    :_extract_arg_grad,          # gradient of an argument, from its cotangent and its shadow
    :_store_grad!,               # the same, written in an array of the caller
    # The rules, see `rules/rule_system.jl`
    :augmented_rule, :reverse_rule, :forward_rule,
    :ReverseConfig, :by_value, :must_restore,
    :result_shadow,              # shadow of the result of a call
    :behaves_like, :SimilarCall, # what a function modifies, when it depends on a function that it receives
    # A rule that differentiates a function that it receives, see `rules/called_functions.jl`
    :called_plan, :record_call, :replay_call, :CalledRecord,
    :argument_activity, :passed_shadow, :private_shadow, :add_shadow!, :add_cotangent,
    :called_effects,             # what this function writes
    :called_derivative, :forward_call,
    :PartialMatrix, :accumulate_natural!,
    :full_tangents, :full_tangent, :directions, :from_directions,
    :_check_const_write,         # throws for a derivative written in an array that has none
    # Kernels, see `compiler/kernels.jl`
    :KernelArray, :_UNKNOWN, :kernel_arrays, Symbol("@kernel_table"),
    :_unknown, :kernel_derivative, :device_derivative,
    :ForwardKernel, :argument_tangents,
    :hold_types, :wrapped_tangent, :kernel_memory, :calls_any,
    :new_memory, :new_tangents, :KernelWithMemory,
    :call_with_memory, :with_launch, :local_array, :private_array, :device_item, :device_group,
    :kernel_barrier, :depends_on_groups, :is_of_the_item,
    :kernel_passes, :device_passes, :kernel_call, Symbol("@kernel_rules"), :record_kernel,
    :atomic_add!, :device_atomic_add!, :device_overflow!, :_linear_index, :device_array,
    :_may_alias,
    :scatter!, :has_scatter, :is_gpu_array, # `dx[idx...] .+= dy` on a GPU, see `rules/arrays/indexing.jl`
    :_is_ignored_rule,           # a function whose rules of other packages are not used
    :modifies, :reads_back, :is_opaque,
    # Forward mode
    :zero_tangent, :zero_tangent_batch,
    :_is_fwd_inactive,           # whether a type has no derivative
    :_new_from_components,       # an object like another one, with other fields
    :_tangent_prep,              # preparation that computes the tangent without the value
    :_copy_tangent!,             # writes a derivative in an array of the caller, zeros when there is none
    :_AUTO_FORWARD_LIMIT,        # largest number of directions chosen automatically
    :EnzymeWidthError,           # a rule of `EnzymeRules` does not take this number of directions
    # Binaries made by `juliac`
    :_static_tangent, :_context_type,
    # Functions compiled when the package is installed
    :_Workload
)
