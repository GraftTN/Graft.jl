"""Execution policy for proposal-level shared-memory work."""
abstract type AbstractProposalExecution end

"""
    SerialProposals()

Keep proposal execution serial so each proposal may use its inner operator
channels without nesting another proposal-level thread pool.
"""
struct SerialProposals <: AbstractProposalExecution end

"""
    ThreadedProposals()

Use bounded outer proposal fan-out. BLAS, Strided, and TensorKit transformer threading
must be disabled while multiple Julia threads are available; this policy
checks the live runtime and never changes process-global settings.
"""
struct ThreadedProposals <: AbstractProposalExecution end

_proposal_outer_threading(::SerialProposals) = false
_proposal_outer_threading(::ThreadedProposals) = true

function _check_proposal_threading_runtime()
    runtime = parallel_runtime_config()
    runtime.julia_threads == 1 && return nothing
    runtime.blas_threads == 1 && runtime.strided_threads == 1 &&
        runtime.transformer_threads == 1 ||
        throw(ArgumentError(
            "ThreadedProposals requires BLAS, Strided, and TensorKit transformer " *
            "thread counts to be 1 when multiple Julia threads are available " *
            "(got BLAS=$(runtime.blas_threads), Strided=$(runtime.strided_threads), " *
            "transformer=$(runtime.transformer_threads))",
        ))
    return nothing
end

"""
    proposal_foreach(f, items, policy::AbstractProposalExecution;
        retained_memory_bytes=0,
        item_memory_bytes=0,
        item_id=(index, item) -> index,
        memory_cap_bytes=nothing) -> BoundedFanoutDiagnostics

Execute proposal items serially or with bounded outer Julia-thread fan-out.
`ThreadedProposals` delegates admission, cancellation, deterministic failure
selection, and single-Julia-thread fallback to [`bounded_threaded_foreach`](@ref).
It only starts outer threading when an explicit memory cap is supplied. The
serial policy leaves inner operator-channel threading available.
"""
function proposal_foreach(
    f,
    items,
    policy::AbstractProposalExecution;
    retained_memory_bytes::Integer=0,
    item_memory_bytes=0,
    item_id=(index, item) -> index,
    memory_cap_bytes::Union{Nothing,Integer}=nothing,
)
    threaded = _proposal_outer_threading(policy)
    threaded && _check_proposal_threading_runtime()
    return bounded_threaded_foreach(
        f,
        items;
        threaded,
        retained_memory_bytes,
        item_memory_bytes,
        item_id,
        memory_cap_bytes,
    )
end
