module GraftNetworks

import GraftFoundation
import GraftPlanning

const Backend = GraftFoundation.Backend
const Trees = GraftFoundation.Trees
const Planning = GraftPlanning.Planning

include("Networks/Networks.jl")

using .Networks: TTNS, TTNO, TTNDO, topology, center, hasphys, physleg,
    parentleg, physspace, virtualspace, check_arrows, move_center!,
    update_tensor!, normalize!, apply, fit!, exact_linear_combination,
    truncated_linear_combination, truncate_sweep!, global_subspace_expand!,
    ZipOperator, ZipSource, zip_compress, ZipCutReport, ZipReport,
    ZipMemoryEstimate, ZipMemoryError, GSEMemoryEstimate,
    apply_local, ishermitian,
    invalidate_node!, invalidate_edge!, pivotal_link, compress!,
    TTNOCompressionSectorReport, TTNOCompressionEdgeReport,
    TTNOCompressionReport, TTNOExactChannelRelation, TTNOExactProvenance,
    TTNOExactWitness, BUGFrameUnion, BUGStructuredCore, BUGCoreMemoryError,
    BUGTruncationEdge, BUGTruncationReport, bug_enlarge_frame, bug_leg_frame,
    bug_restore_leg_frame, bug_transform_legs, bug_prolongate_leg,
    bug_materialize_core, bug_truncate!

export Backend, Trees, Planning, Networks
export TTNS, TTNO, TTNDO, topology, center, hasphys, physleg,
    parentleg, physspace, virtualspace, check_arrows, move_center!,
    update_tensor!, normalize!, apply, fit!, exact_linear_combination,
    truncated_linear_combination, truncate_sweep!, global_subspace_expand!,
    ZipOperator, ZipSource, zip_compress, ZipCutReport, ZipReport,
    ZipMemoryEstimate, ZipMemoryError, GSEMemoryEstimate,
    apply_local, ishermitian,
    invalidate_node!, invalidate_edge!, pivotal_link, compress!,
    TTNOCompressionSectorReport, TTNOCompressionEdgeReport,
    TTNOCompressionReport, TTNOExactChannelRelation, TTNOExactProvenance,
    TTNOExactWitness, BUGFrameUnion, BUGStructuredCore, BUGCoreMemoryError,
    BUGTruncationEdge, BUGTruncationReport, bug_enlarge_frame, bug_leg_frame,
    bug_restore_leg_frame, bug_transform_legs, bug_prolongate_leg,
    bug_materialize_core, bug_truncate!

include("precompile.jl")

end # module GraftNetworks
