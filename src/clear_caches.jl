# The caches that depend on the methods defined so far. The schedules of `Revolve` are not among them: they only depend on
# the number of steps.
function clear_plan_cache!()
    lock(_PLAN_CACHE_LOCK)
    try
        _clear_plans!()
        _clear_call_effects!()
        _clear_called_effects!()
        _clear_memory_summaries!()
        _clear_forward_plans!()
        _clear_opaque_plans!()
        _clear_opaque_codes!()
        _clear_forward_rules!()
        _clear_static_closures!()
        _clear_device_code!()
        _clear_known_kernels!()
    finally
        unlock(_PLAN_CACHE_LOCK)
    end
    return nothing
end
