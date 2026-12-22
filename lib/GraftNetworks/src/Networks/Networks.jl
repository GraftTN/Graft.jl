"""
L3 — Network types: TTNS / TTNO / TTNDO (architecture §3).

Types live *below* Contractions in the include order (the conceptual L2/L3
layering of the architecture document is unchanged: Contractions operates on
these types, nothing here contracts environments).
"""
module Networks

using LinearAlgebra: Hermitian, axpy!, diag, dot, eigen!, svdvals
using ..Backend
using ..Backend: SpaceMismatch, scalartype, spacetype
using ..Trees

export TTNS, TTNO, TTNDO, topology, center, hasphys, physleg, parentleg,
    physspace, virtualspace, check_arrows, move_center!, update_tensor!,
    normalize!, apply, fit!, exact_linear_combination,
    truncated_linear_combination, truncate_sweep!, global_subspace_expand!,
    ZipOperator, ZipSource, zip_compress, ZipCutReport, ZipReport,
    ZipMemoryEstimate, ZipMemoryError, GSEMemoryEstimate,
    apply_local, ishermitian,
    invalidate_node!, invalidate_edge!, pivotal_link, compress!,
    TTNOCompressionSectorReport,
    TTNOCompressionEdgeReport, TTNOCompressionReport,
    TTNOExactChannelRelation, TTNOExactProvenance, TTNOExactWitness,
    BUGFrameUnion, BUGStructuredCore, BUGCoreMemoryError, BUGTruncationEdge,
    BUGTruncationReport, bug_enlarge_frame, bug_leg_frame, bug_restore_leg_frame,
    bug_transform_legs, bug_prolongate_leg, bug_materialize_core, bug_truncate!

"Variationally fit a target state to one or more source states."
function fit! end

include("ttns.jl")
include("ttno.jl")
include("ttno_compression.jl")
include("apply.jl")
include("linear_combination.jl")
include("tree_zip.jl")
include("global_subspace_expansion.jl")
include("bug_frames.jl")

# ---------------------------------------------------------------------------
# Generic operations implemented here: `apply(O::TTNO, ψ::TTNS)` and
# `fit!(φ, sources; Hs, coeffs)` (§3/§11.6). Future extensions should build on
# these public primitives rather than adding private compression paths.
# ---------------------------------------------------------------------------

end # module Networks
