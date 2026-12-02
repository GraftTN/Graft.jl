"""Execution policy for proposal-level shared-memory work."""
abstract type AbstractProposalExecution end

"""Execute immutable node proposals in deterministic topology order."""
struct SerialProposals <: AbstractProposalExecution end

"""Run serial proposals with explicit memory admission and indexed failures."""
function proposal_foreach(f, items, ::SerialProposals;
        retained_memory_bytes::Integer=0, item_memory_bytes=0,
        item_id=(index, item) -> index,
        memory_cap_bytes::Union{Nothing,Integer}=nothing)
    return bounded_threaded_foreach(f, items; threaded=false,
        retained_memory_bytes, item_memory_bytes, item_id, memory_cap_bytes)
end
