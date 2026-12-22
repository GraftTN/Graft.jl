"""
Per-edge diagnostics for paper-style global subspace expansion.

Ranks describe the installed bond. Of the `rank_tentative` selected directions,
`capacity_loss` were removed because a row space at one end of a final bond
cannot hold them, and `reselection_loss` because the installed frame, which
points to the promised center, had no direction left for them.
`arbitrary_completions` counts zero-weight columns of the input rank that the
ancillaries could not determine, and state columns kept although their weight is
within roundoff of a large state norm. `selection_error` is the distance of the
ancillaries' parts along the directions selected here from the installed
manifold, as a 2-norm over all ancillaries; it can be nonzero without any rank
loss, when another direction took the place. `selected_from` is the end (`:child` or
`:parent`) at which directions were selected, `direction` the orientation of
the selection. `ancillary_projection_error` is the largest ancillary 2-norm lost at
this edge; compare it with `ancillary_complement_norm`, the largest ancillary
norm outside the state basis before selection.
"""
struct GlobalSubspaceEdgeInfo
    edge::Pair{Symbol,Symbol}
    direction::Symbol
    rank_before::Int
    rank_after::Int
    rank_added::Int
    state_embedding_error::Float64
    ancillary_projection_error::Float64
    selected_from::Symbol
    rank_tentative::Int
    capacity_loss::Int
    reselection_loss::Int
    arbitrary_completions::Int
    selection_error::Float64
    ancillary_complement_norm::Float64
end

"""
Diagnostics for one complete global-subspace expansion after its ranks were
reconciled. The projection errors are the total 2-norm each ancillary lost to
the installed bonds; the compression error made while generating an ancillary
is reported separately in `GSEInfo.ancillary_compression`.
`target` is the node where the orthogonality center was left. The rank losses
are sums over edges, `state_embedding_error` bounds the 2-norm change of the
state, `replaced_seed_norm` is the part of it that was treated as zero weight
and replaced (at most 1e-13 in total), `sweeps` counts installation sweeps, and `memory` is the planned payload
of the enrichment sweeps.
"""
struct GlobalSubspaceExpansionInfo
    reverse::Bool
    target::Symbol
    edges::Vector{GlobalSubspaceEdgeInfo}
    state_embedding_error::Float64
    replaced_seed_norm::Float64
    ancillary_projection_error::Float64
    ancillary_projection_errors::Vector{Float64}
    capacity_loss::Int
    reselection_loss::Int
    sweeps::Int
    memory::GSEMemoryEstimate
end

"""
Diagnostics from ancillary construction, GSE enrichment, and TDVP1.

`ancillary_compression[n]` is the two-pass zip report of auxiliary `n`,
relative to the action on the *stored* auxiliary `n - 1`: range clipping and
zip residual under `zip_maxdim`, then the canonical sweep under
`ancillary_trunc`. An unmeasured or numerically unresolved loss is `nothing`
there, never zero. What the installed bonds then cannot hold is reported
separately in `expansion`.

`action_count` counts applications of `H`: zero when the shift is zero, in which
case the operator is not prepared either.

The memory fields are payload sizes held outside the per-compression workspace
estimate in `ancillary_compression[n].memory`: the prepared operator, its peak
during preparation, and all stored auxiliaries. The enrichment sweeps are
estimated in `expansion.memory`. None of these is process RSS.
"""
struct GSEInfo{S<:Number}
    ancillary_order::Int
    ancillary_shift::S
    action_count::Int
    ancillary_compression::Vector{ZipReport}
    operator_bytes::Int
    operator_peak_bytes::Int
    ancillary_bytes::Int
    expansion::GlobalSubspaceExpansionInfo
    initial_bond_dimensions::Vector{Int}
    enriched_bond_dimensions::Vector{Int}
    final_bond_dimensions::Vector{Int}
    ancillary_generation_seconds::Float64
    enrichment_seconds::Float64
    propagation_seconds::Float64
end

"""
    TDVP1_GSE(; ancillary_shift, zip_maxdim, memory_cap_bytes,
              ancillary_order=2, ancillary_trunc=TruncationScheme(maxdim=100),
              trunc=TruncationScheme(maxdim=100), max_add=8,
              eager=true, ...)

Yang--White global-subspace-expansion TDVP. Before each TDVP1 step, generate
`ancillary_order` auxiliaries `u[n+1] = C(u[n] - ancillary_shift * H * u[n])`
from `u[0] = psi`, select their bond complements in synchronous tree sweeps,
and embed `psi` in the common enlarged manifold. The enlarged ranks fit the
row spaces at both ends of every bond; a state whose own bonds do not fit is
rejected (see `GraftNetworks.global_subspace_expand!`). `ancillary_shift` is an
explicit caller-owned parameter, never inferred from the propagation step `dz`.
The auxiliaries are not normalized or orthogonalized. `reverse` selects
directions at the parent instead of the child end of every bond. It does not
decide where the center ends: `step!` always enriches toward the first
postorder leaf, where TDVP1 starts.

`C` is one `GraftNetworks.zip_compress` of the combined sum: no exact operator
product or block sum of the whole tree is formed. `zip_maxdim` caps the working
rank of the zip and must be at least `ancillary_trunc.maxdim`, the retained rank
of an auxiliary. Neither limits the directions admitted into the state, which
`max_add` and `trunc` control. `memory_cap_bytes` bounds the estimated workspace
of the operator preparation, of each compression, and of the enrichment sweeps
separately, each before it allocates. A larger request raises `ZipMemoryError`;
ranks are never lowered to fit. The cap does not cover the stored auxiliaries,
which `GSEInfo.ancillary_bytes` reports, or TDVP1.

`krylovdim` is the local exponential dimension of TDVP1. The entire enrichment
and propagation are staged on a copy of the state and committed only after both
complete successfully.
"""
Base.@kwdef mutable struct TDVP1_GSE{S<:Number} <: Evolver
    ancillary_order::Int = 2
    ancillary_shift::S
    zip_maxdim::Int
    memory_cap_bytes::Int
    ancillary_trunc::TruncationScheme = TruncationScheme(; maxdim=100)
    trunc::TruncationScheme = TruncationScheme(; maxdim=100)
    max_add::Int = 8
    enrichment_atol::Float64 = 1e-12
    enrichment_rtol::Float64 = 1e-10
    reverse::Bool = false
    order::Int = 2
    krylovdim::Int = 30
    tol::Float64 = 1e-12
    eager::Bool = true
    threaded_channels::Bool = false
    channel_slices::Int = 2
    channel_minbatch::Int = 2
    channel_min_flops::Real = 1_000_000
    channel_memory_cap_bytes::Union{Nothing,Real} = nothing
    distributed::Union{Nothing,AbstractDistributedContext} = nothing
    verbose::Bool = true
    cache::Union{Nothing,EnvCache} = nothing
    last_info::Union{Nothing,GSEInfo} = nothing
end

"""
    gse_enrich!(ev, psi, H; target=topology(psi).root) -> (psi, info)

Generate the shifted auxiliaries, synchronously enrich every tree edge, and
return typed diagnostics. This operation performs no time propagation;
[`step!`](@ref) follows it with TDVP1.

The orthogonality center is left at node `target`, for either value of
`ev.reverse`. It must be the node where the consumer starts, because a later
QR move replaces the new directions on its way. The default is the root, where
[`BUG`](@ref) starts; `TDVP1` starts at the first postorder leaf.
"""
function gse_enrich!(ev::TDVP1_GSE, psi::TTNS, H::TTNO;
                     target::Int=topology(psi).root)
    staged = copy(psi)
    info = _gse_enrich_staged!(ev, staged, H, target)
    _replace_state!(psi, staged)
    ev.last_info = info
    ev.cache = nothing
    return psi, info
end

function _gse_enrich_staged!(ev::TDVP1_GSE, psi::TTNS, H::TTNO, target::Int)
    _check_gse(ev, psi, H)
    initial_bonds = _gse_bond_dimensions(psi)
    ancillary_started = time_ns()
    ancillaries, compression, prepared = _gse_ancillaries(ev, psi, H)
    ancillary_seconds = (time_ns() - ancillary_started) / 1.0e9
    enrichment_started = time_ns()
    _, raw_report = global_subspace_expand!(
        psi,
        ancillaries;
        target,
        trunc=ev.trunc,
        max_add=ev.max_add,
        atol=ev.enrichment_atol,
        rtol=ev.enrichment_rtol,
        reverse=ev.reverse,
        memory_cap_bytes=ev.memory_cap_bytes,
    )
    enrichment_seconds = (time_ns() - enrichment_started) / 1.0e9
    expansion = _gse_expansion_info(topology(psi), raw_report)
    enriched_bonds = _gse_bond_dimensions(psi)
    info = GSEInfo(
        ev.ancillary_order,
        ev.ancillary_shift,
        prepared === nothing ? 0 : ev.ancillary_order,
        compression,
        prepared === nothing ? 0 : prepared.storage_bytes,
        prepared === nothing ? 0 : prepared.peak_bytes,
        sum(_gse_payload_bytes, ancillaries),
        expansion,
        initial_bonds,
        enriched_bonds,
        copy(enriched_bonds),
        ancillary_seconds,
        enrichment_seconds,
        0.0,
    )
    return info
end

function step!(ev::TDVP1_GSE, psi::TTNS, H::TTNO, dz::Number)
    staged = copy(psi)
    # TDVP1 opens its first sweep at this leaf.
    enrichment_info = _gse_enrich_staged!(
        ev, staged, H, first(postorder(topology(staged))))
    base = TDVP1(
        order=ev.order,
        krylovdim=ev.krylovdim,
        tol=ev.tol,
        eager=ev.eager,
        threaded_channels=ev.threaded_channels,
        channel_slices=ev.channel_slices,
        channel_minbatch=ev.channel_minbatch,
        channel_min_flops=ev.channel_min_flops,
        channel_memory_cap_bytes=ev.channel_memory_cap_bytes,
        distributed=ev.distributed,
        verbose=ev.verbose,
        cache=nothing,
    )
    propagation_started = time_ns()
    step!(base, staged, H, dz)
    propagation_seconds = (time_ns() - propagation_started) / 1.0e9
    final_bonds = _gse_bond_dimensions(staged)
    final_info = GSEInfo(
        enrichment_info.ancillary_order,
        enrichment_info.ancillary_shift,
        enrichment_info.action_count,
        enrichment_info.ancillary_compression,
        enrichment_info.operator_bytes,
        enrichment_info.operator_peak_bytes,
        enrichment_info.ancillary_bytes,
        enrichment_info.expansion,
        enrichment_info.initial_bond_dimensions,
        enrichment_info.enriched_bond_dimensions,
        final_bonds,
        enrichment_info.ancillary_generation_seconds,
        enrichment_info.enrichment_seconds,
        propagation_seconds,
    )

    _replace_state!(psi, staged)
    ev.cache = base.cache
    ev.last_info = final_info
    return psi
end

function _check_gse(ev::TDVP1_GSE, psi::TTNS, H::TTNO)
    topology(psi) == topology(H) ||
        throw(ArgumentError("TDVP1_GSE: H and psi have mismatched topologies"))
    psi.hasphys == H.hasphys ||
        throw(ArgumentError("TDVP1_GSE: H and psi have mismatched physical layout"))
    spacetype(psi) == spacetype(H) ||
        throw(ArgumentError("TDVP1_GSE: H and psi have mismatched spacetype"))
    promote_type(eltype(psi), eltype(H)) == eltype(psi) ||
        throw(ArgumentError(
            "TDVP1_GSE: H action would promote the TTNS eltype; " *
            "convert the input state explicitly"))
    ev.ancillary_order >= 1 ||
        throw(ArgumentError("TDVP1_GSE: ancillary_order must be positive"))
    ev.max_add >= 0 ||
        throw(ArgumentError("TDVP1_GSE: max_add must be nonnegative"))
    ev.enrichment_atol >= 0 ||
        throw(ArgumentError("TDVP1_GSE: enrichment_atol must be nonnegative"))
    ev.enrichment_rtol >= 0 ||
        throw(ArgumentError("TDVP1_GSE: enrichment_rtol must be nonnegative"))
    1 <= ev.ancillary_trunc.maxdim <= ev.zip_maxdim ||
        throw(ArgumentError(
            "TDVP1_GSE: need 1 <= ancillary_trunc.maxdim <= zip_maxdim, got " *
            "$(ev.ancillary_trunc.maxdim) and $(ev.zip_maxdim)"))
    ev.memory_cap_bytes >= 1 ||
        throw(ArgumentError("TDVP1_GSE: memory_cap_bytes must be positive"))
    ev.order in (1, 2) ||
        throw(ArgumentError("TDVP1_GSE: order must be 1 or 2"))
    _gse_finite(ev.ancillary_shift) ||
        throw(ArgumentError("TDVP1_GSE: ancillary_shift must be finite"))
    T = eltype(psi)
    if !(T <: Complex) &&
       ((ev.ancillary_shift isa Complex && !isreal(ev.ancillary_shift)) ||
        eltype(H) <: Complex)
        throw(ArgumentError(
            "TDVP1_GSE: a real state cannot represent complex ancillaries"))
    end
    try
        convert(T, ev.ancillary_shift)
    catch error
        (error isa InexactError || error isa MethodError) || rethrow()
        throw(ArgumentError(
            "TDVP1_GSE: ancillary_shift is not representable by $T"))
    end
    return nothing
end

_gse_finite(value::Number) = isfinite(real(value)) && isfinite(imag(value))

"""Shifted powers of `psi`, one combined zip each, with their reports."""
function _gse_ancillaries(ev::TDVP1_GSE, psi::TTNS, H::TTNO)
    T = eltype(psi)
    shift = convert(T, ev.ancillary_shift)
    # Without a shift the recurrence never applies the operator.
    prepared = iszero(shift) ? nothing :
        ZipOperator(H; memory_cap_bytes=ev.memory_cap_bytes)
    current = psi
    ancillaries = TTNS[]
    reports = ZipReport[]
    for _ in 1:ev.ancillary_order
        identity_term = (one(T), nothing, current)
        current, report = zip_compress(
            prepared === nothing ? (identity_term,) :
                (identity_term, (-shift, prepared, current));
            metrics=zip_exterior_metrics,
            zip_maxdim=ev.zip_maxdim,
            trunc=ev.ancillary_trunc,
            memory_cap_bytes=ev.memory_cap_bytes,
        )
        push!(ancillaries, current)
        push!(reports, report)
    end
    return ancillaries, reports, prepared
end

_gse_payload_bytes(state::TTNS) =
    sum(A -> dim(space(A)), state.tensors) * sizeof(eltype(state))

function _gse_expansion_info(t::TreeTopology, report)
    edges = GlobalSubspaceEdgeInfo[
        GlobalSubspaceEdgeInfo(
            nodeid(t, edge.child) => nodeid(t, edge.parent),
            edge.direction,
            edge.rank_before,
            edge.rank_after,
            edge.rank_added,
            edge.state_embedding_error,
            edge.ancillary_projection_error,
            edge.selected_from,
            edge.rank_tentative,
            edge.capacity_loss,
            edge.reselection_loss,
            edge.arbitrary_completions,
            edge.selection_error,
            edge.ancillary_complement_norm,
        )
        for edge in report.edges
    ]
    return GlobalSubspaceExpansionInfo(
        report.reverse,
        nodeid(t, report.target),
        edges,
        report.state_embedding_error,
        report.replaced_seed_norm,
        report.ancillary_projection_error,
        report.ancillary_projection_errors,
        report.capacity_loss,
        report.reselection_loss,
        report.sweeps,
        report.memory,
    )
end

function _gse_bond_dimensions(psi::TTNS)
    t = topology(psi)
    return Int[
        dim(virtualspace(psi, child))
        for child in 1:nnodes(t) if t.parent[child] != 0
    ]
end
