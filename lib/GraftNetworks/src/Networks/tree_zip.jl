"""
    ZipOperator(H::TTNO; memory_cap_bytes::Int)

Prepare a read-only copy of `H` by exact tree QR with both physical legs
on the row side. Reuse it for every action in one fixed-H build. The
caller keeps the original gauge. `storage_bytes` is the retained payload;
`peak_bytes` estimates peak storage during preparation, not process RSS.
"""
struct ZipOperator{S<:ElementarySpace,T<:Number}
    operator::TTNO{S,T}
    storage_bytes::Int
    peak_bytes::Int

    function ZipOperator(H::TTNO{S,T}; memory_cap_bytes::Int) where {S,T}
        error("not implemented")
    end
end

"""
One `(coefficient, operator, state)` term of a tree zip. Use `nothing` for
the identity and a prepared [`ZipOperator`](@ref) for an action.
"""
const ZipSource = Tuple{Number,Union{Nothing,ZipOperator},TTNS}

"""
One non-root cut, identified by its child node index. `zip_rank` precedes
the canonical sweep; `retained_rank` is the returned bond dimension.
`discarded_raw_channels` counts removed columns, including redundant ones.
`range_clipped` says the work cap actually cut the local map's span, not
that the target necessarily lost weight.

`weighted_tail_norm` is the discarded 2-norm with projected descendants
and the original exterior, not a global error. It is `nothing` for a direct
span or an unresolved tail; `tail_unresolved` flags the latter. The separate
`sweep_discarded_norm` comes from the subsequent center-crossing SVD.
"""
struct ZipCutReport
    child::Int
    raw_channels::Int
    zip_rank::Int
    retained_rank::Int
    discarded_raw_channels::Int
    range_clipped::Bool
    weighted_tail_norm::Union{Nothing,Float64}
    tail_unresolved::Bool
    sweep_discarded_norm::Float64
end

"""
Estimated live bytes for one compression, not RSS. Component peaks need
not coincide. Caller-retained inputs (including the prepared operator,
Krylov basis and GSE copies) are outside this workspace budget.
"""
struct ZipMemoryEstimate
    memory_cap_bytes::Int
    peak_bytes::Int
    max_panel_bytes::Int
    peak_sibling_bytes::Int
    peak_exterior_bytes::Int
    peak_double_layer_bytes::Int
    peak_factorization_bytes::Int
    peak_transfer_bytes::Int
    aligned_source_bytes::Int
    staged_output_bytes::Int
end

"""Allocation refused before the indicated zip stage at a named tree node."""
struct ZipMemoryError <: Exception
    node::Symbol
    stage::Symbol
    requested_bytes::BigInt
    memory_cap_bytes::Int
end

"""
Two-pass diagnostics from [`zip_compress`](@ref). `target_norm_sq` comes
from the state Gram or available action contractions; it is `nothing` if
not measured. `target_unresolved` flags cancellation in the target Gram.
`zip_norm_sq` is measured at the root **before** the sweep. When resolved,
`zip_loss_sq = target_norm_sq - zip_norm_sq` and `zip_residual_norm` is its
square root. Both are `nothing` if unmeasured or below the cancellation
floor; `zip_loss_unresolved` flags the latter.

`sweep_discarded_bound` sums only the canonical sweep's discarded norms.
The contraction counts are directed node contractions in the bottom-up
and top-down passes; `exterior_seconds` covers both passes.
"""
struct ZipReport
    cuts::Vector{ZipCutReport}
    target_norm_sq::Union{Nothing,Float64}
    target_unresolved::Bool
    zip_norm_sq::Float64
    zip_loss_sq::Union{Nothing,Float64}
    zip_residual_norm::Union{Nothing,Float64}
    zip_loss_unresolved::Bool
    sweep_discarded_bound::Float64
    sibling_contractions::Int
    exterior_contractions::Int
    exterior_seconds::Float64
    memory::ZipMemoryEstimate
end

"""
    zip_compress(sources; metrics, zip_maxdim, trunc, memory_cap_bytes,
                 gram=nothing) -> (TTNS, ZipReport)

Compress a tuple of [`ZipSource`](@ref) terms on one tree. Skip zero
coefficients; at most one active term may carry an operator. Align inputs
at the root without mutating them. Pass `GraftContractions.zip_exterior_metrics`
as `metrics`. For a state-only sum, `gram[i,j] = ⟨xᵢ|xⱼ⟩` in the original
source order may be supplied instead of recomputing these overlaps.

Span each local range directly when it fits; otherwise select the joint
sector range using the exterior Gram under `zip_maxdim >= trunc.maxdim`.
Propagate unweighted transfers and combine coefficients once at the root.
Apply [`truncate_sweep!`](@ref) with `trunc` and return the unnormalized,
root-centered state in the input scalar type and charge sector.
Exceeding the live workspace budget raises [`ZipMemoryError`](@ref);
no rank reduction or exact-product fallback is attempted.
"""
function zip_compress(
        sources::Tuple{Vararg{ZipSource}};
        metrics::F, zip_maxdim::Int, trunc::TruncationScheme,
        memory_cap_bytes::Int,
        gram::Union{Nothing,AbstractMatrix{<:Number}}=nothing) where {F<:Function}
    error("not implemented")
end
