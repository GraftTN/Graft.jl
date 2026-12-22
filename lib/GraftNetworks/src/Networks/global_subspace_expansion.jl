"""
    global_subspace_expand!(psi, ancillaries;
                            trunc=TruncationScheme(maxdim=100),
                            max_add=8, atol=1e-12, rtol=1e-10,
                            reverse=false) -> (psi, report)

Enlarge the tree bonds of `psi` with directions selected from global
`ancillaries`, without changing the represented vector.

`reverse=false` finishes with the orthogonality center at the root and
`reverse=true` at the first postorder leaf. Every edge is crossed once, toward
that center, so the legs entering a frame (sibling branches included) have
already been given one basis shared by the state and all ancillaries. At a
crossing with state basis `B` and complement `N`, the leading left singular
vectors of `[N' F_1 ... N' F_p]` are appended to `B`, limited by `max_add` and
the room below `trunc.maxdim`. Singular values at the roundoff level of the
ancillary frames are never admitted.

The final ranks fit the row spaces at *both* ends of every edge in every
sector. The first sweep determines all tentative ranks. If they do not fit,
the largest fitting profile between the original and the tentative ranks is
found, and the sweep is repeated from the input with those sector ranks as
upper limits, dropping the weakest new directions first. Old directions are
never dropped: an input whose own bonds do not fit raises an `ArgumentError`.

`psi` is replaced only after everything succeeded; the caller's ancillaries are
never changed. The named-tuple report describes the installed result:

- `edges`, in crossing order: `rank_before`, `rank_tentative` (first sweep),
  `rank_after`, `rank_added`, `capacity_loss = rank_tentative - rank_after`,
  `selected_from` (`:child` or `:parent`, the endpoint whose frame was
  enlarged), `state_embedding_error`, `ancillary_projection_error` and
  `ancillary_complement_norm`. The last two are maxima over the ancillaries of
  the norm lost at this edge and of the norm outside the state basis before
  selection. Compare them with each other: an error that is tiny relative to
  the whole ancillary can still be its entire useful complement.
- `state_embedding_error`: sum over edges, a bound on the 2-norm change made
  by the enrichment (not the QR roundoff of first moving the center).
- `ancillary_projection_errors`: total 2-norm lost by each ancillary, and
  `ancillary_projection_error`, their maximum.
- `capacity_loss`: sum over edges; `sweeps`: selection sweeps performed.
"""
function global_subspace_expand!(
        psi::TTNS,
        ancillaries::AbstractVector{<:TTNS};
        trunc::TruncationScheme=TruncationScheme(; maxdim=100),
        max_add::Int=8,
        atol::Float64=1e-12,
        rtol::Float64=1e-10,
        reverse::Bool=false)
    max_add >= 0 ||
        throw(ArgumentError("global_subspace_expand!: max_add must be nonnegative"))
    atol >= 0 ||
        throw(ArgumentError("global_subspace_expand!: atol must be nonnegative"))
    rtol >= 0 ||
        throw(ArgumentError("global_subspace_expand!: rtol must be nonnegative"))
    _gse_check_sources(psi, ancillaries)
    _gse_check_rank_cap(psi, trunc)

    t = topology(psi)
    original = map(n -> virtualspace(psi, n), 1:nnodes(t))
    _gse_fit_profile(psi, original, original)

    target = reverse ? first(postorder(t)) : t.root
    order, inward = _gse_inward_order(t, target)
    seed = move_center!(copy(psi), target)
    policy = (; trunc, max_add, atol, rtol)

    enriched, edges, lost = _gse_sweep(
        seed, ancillaries, order, inward, nothing; policy...)
    tentative = [edge.rank_after for edge in edges]
    sweeps = 1
    while true
        installed = map(n -> virtualspace(enriched, n), 1:nnodes(t))
        fitted = _gse_fit_profile(psi, original, installed)
        fitted == installed && break
        # Each repeat strictly lowers an integer rank bounded below by the seed.
        enriched, edges, lost = _gse_sweep(
            seed, ancillaries, order, inward, fitted; policy...)
        sweeps += 1
    end

    direction = reverse ? :reverse : :forward
    edge_reports = map(edges, tentative) do edge, rank_tentative
        capacity_loss = rank_tentative - edge.rank_after
        return (; edge..., direction, rank_tentative, capacity_loss)
    end
    report = (;
        reverse,
        edges=edge_reports,
        state_embedding_error=sum(
            (edge.state_embedding_error for edge in edges); init=0.0),
        ancillary_projection_error=maximum(lost),
        ancillary_projection_errors=lost,
        capacity_loss=sum(
            (edge.capacity_loss for edge in edge_reports); init=0),
        sweeps,
    )
    copyto!(psi.tensors, enriched.tensors)
    psi.center = enriched.center
    return psi, report
end

function _gse_check_sources(psi::TTNS, ancillaries::AbstractVector{<:TTNS})
    isempty(ancillaries) &&
        throw(ArgumentError("global_subspace_expand!: at least one ancillary is required"))
    t = topology(psi)
    for ancillary in ancillaries
        topology(ancillary) == t ||
            throw(ArgumentError(
                "global_subspace_expand!: source topologies differ"))
        ancillary.hasphys == psi.hasphys ||
            throw(ArgumentError(
                "global_subspace_expand!: source physical layouts differ"))
        spacetype(ancillary) == spacetype(psi) ||
            throw(ArgumentError(
                "global_subspace_expand!: source spacetypes differ"))
        eltype(ancillary) == eltype(psi) ||
            throw(ArgumentError(
                "global_subspace_expand!: source eltypes differ"))
        for node in 1:nnodes(t)
            hasphys(psi, node) || continue
            physspace(ancillary, node) == physspace(psi, node) ||
                throw(ArgumentError(
                    "global_subspace_expand!: physical spaces differ at " *
                    string(nodeid(t, node))))
        end
        domain(ancillary.tensors[t.root])[1] ==
            domain(psi.tensors[t.root])[1] ||
            throw(ArgumentError(
                "global_subspace_expand!: root charge spaces differ"))
    end
    return nothing
end

function _gse_check_rank_cap(psi::TTNS, trunc::TruncationScheme)
    t = topology(psi)
    for (child, _) in edges(t)
        rank = dim(virtualspace(psi, child))
        rank <= trunc.maxdim ||
            throw(ArgumentError(
                "global_subspace_expand!: trunc.maxdim=$(trunc.maxdim) is " *
                "below rank $rank on edge $(nodeid(t, child))"))
    end
    return nothing
end

"""
Depth-first order ending at `target` in which every node follows all nodes
behind it, and the neighbour of each node on its path to `target`.
"""
function _gse_inward_order(t::TreeTopology, target::Int)
    order = Int[]
    inward = zeros(Int, nnodes(t))
    function visit(n::Int, toward::Int)
        inward[n] = toward
        for m in (t.children[n]..., t.parent[n])
            (m == 0 || m == toward) || visit(m, n)
        end
        push!(order, n)
        return nothing
    end
    visit(target, 0)
    return order, inward
end

"""
Largest bond profile between `original` and `proposed` whose sector ranks fit
the row spaces at both ends of every edge. Only space dimensions enter; Schmidt
values do not. The capacities grow with the neighbouring ranks, so repeated
clipping has a unique limit. Fails if that would remove an original direction.
"""
function _gse_fit_profile(
        psi::TTNS{S}, original::Vector{S}, proposed::Vector{S}) where {S}
    t = topology(psi)
    fitted = copy(proposed)
    node_space(n) = ProductSpace{S}((
        (fitted[c] for c in t.children[n])...,
        (hasphys(psi, n) ? (physspace(psi, n),) : ())...,
    )) ← fitted[n]
    changed = true
    while changed
        changed = false
        for (child, parent) in edges(t)
            space_ = fitted[child]
            below = fuse(codomain(node_space(child)))
            above = _structural_corange(
                node_space(parent), childslot(t, parent, child))
            ranks = map(collect(sectors(space_))) do q
                q => min(dim(space_, q), dim(below, q), dim(above, dual(q)))
            end
            all(((q, rank),) -> rank == dim(space_, q), ranks) && continue
            for (q, rank) in ranks
                rank >= dim(original[child], q) || throw(ArgumentError(
                    "global_subspace_expand!: original rank " *
                    "$(dim(original[child], q)) in sector $q on edge " *
                    "$(nodeid(t, child)) exceeds the adjacent row space ($rank)"))
            end
            flipped = isdual(space_)
            fitted[child] = S(
                ((flipped ? dual(q) : q) => rank for (q, rank) in ranks);
                dual=flipped)
            changed = true
        end
    end
    return fitted
end

"""
One synchronous selection sweep. `seed` is canonical at `last(order)` and its
isometries are kept as the leading columns of the new frames, so only their
incoming legs need embedding; the ancillaries carry their weight along. With
`limits`, the rank of each sector is capped by that bond profile.
"""
function _gse_sweep(
        seed::TTNS{S,T}, ancillaries, order, inward, limits;
        trunc, max_add, atol, rtol) where {S,T}
    t = topology(seed)
    state = copy(seed.tensors)
    sources = [move_center!(copy(source), first(order)) for source in ancillaries]
    seed_norm = Float64(norm(seed))
    lost = zeros(Float64, length(sources))
    reports = NamedTuple[]
    for index in 1:(length(order) - 1)
        segment = path_between(t, order[index], order[index + 1])
        for (from, to) in zip(segment, Iterators.drop(segment, 1))
            if inward[from] == to
                report, losses = _gse_cross_edge!(
                    state, sources, t, from, to, limits;
                    trunc, max_add, atol, rtol, seed_norm)
                push!(reports, report)
                # Successive projections of one source are orthogonal.
                lost .= hypot.(lost, losses)
            else
                foreach(source -> move_center!(source, to), sources)
            end
        end
    end
    all(source -> isfinite(norm(source)), sources) ||
        throw(ArgumentError("global_subspace_expand!: non-finite ancillary"))
    return TTNS(t, state, last(order)), reports, lost
end

function _gse_cross_edge!(
        state, sources, t::TreeTopology, from::Int, to::Int, limits;
        trunc, max_add, atol, rtol, seed_norm)
    all(source -> center(source) == from, sources) ||
        throw(ArgumentError(
            "global_subspace_expand!: sources lost their synchronized center"))
    upward = t.parent[from] == to
    child, parent = upward ? (from, to) : (to, from)
    slot = childslot(t, parent, child)
    prototype = state[from]
    frame(A) = upward ? A : bug_leg_frame(A, slot)
    restore(A) = upward ? A : bug_restore_leg_frame(A, prototype, slot)
    absorb(A, link) = upward ? absorb_on_leg(A, pivotal_link(link), slot) :
        A * pivotal_link(transpose(link))

    retained = frame(prototype)
    old = only(domain(retained))
    T = scalartype(retained)
    defect = norm(retained' * retained - id(T, old))
    defect <= sqrt(eps(real(T))) ||
        throw(ArgumentError(
            "global_subspace_expand!: state is not canonical at its center " *
            "(edge $(nodeid(t, child)), defect $defect)"))
    active = [frame(source.tensors[from]) for source in sources]
    rank_before = dim(old)
    room = min(max_add, max(trunc.maxdim - rank_before, 0))
    # The frame's domain is the edge space or, from the parent side, its dual.
    limit = limits === nothing ? nothing :
        q -> dim(limits[child], upward ? q : dual(q)) - dim(old, q)
    enrichment, complement_norm = _gse_select(
        retained, active, room, limit;
        atol, rtol, discarded_weight=trunc.discarded_weight)

    basis, embedding = if enrichment === nothing
        retained, nothing
    else
        catdomain(retained, enrichment),
        first(_direct_sum_embeddings(T, [old, only(domain(enrichment))]))
    end
    links = [basis' * F for F in active]
    losses = Float64[norm(F - basis * link) for (F, link) in zip(active, links)]
    embedding_error = embedding === nothing ? 0.0 :
        seed_norm * Float64(norm(retained - basis * embedding))
    all(isfinite, losses) && isfinite(embedding_error) ||
        throw(ArgumentError(
            "global_subspace_expand!: non-finite embedding error"))

    installed = restore(basis)
    state[from] = installed
    embedding === nothing || (state[to] = absorb(state[to], embedding))
    for (source, link) in zip(sources, links)
        source.tensors[from] = installed
        source.tensors[to] = absorb(source.tensors[to], link)
        source.center = to
    end

    rank_after = dim(only(domain(basis)))
    report = (;
        child,
        parent,
        selected_from=upward ? :child : :parent,
        rank_before,
        rank_after,
        rank_added=rank_after - rank_before,
        state_embedding_error=embedding_error,
        ancillary_projection_error=maximum(losses),
        ancillary_complement_norm=complement_norm,
    )
    return report, losses
end

"""
Orthonormal new columns outside the isometric `retained`, strongest first in
each sector, or `nothing`; and the largest ancillary norm outside `retained`.
"""
function _gse_select(
        retained, active, room::Int, limit; atol, rtol, discarded_weight)
    complement = left_null(retained)
    dim(only(domain(complement))) == 0 && return nothing, 0.0
    projected = [complement' * F for F in active]
    complement_norm = Float64(maximum(norm, projected))
    # Below this level a direction is contraction roundoff, not signal.
    resolution = 100 * eps(real(scalartype(retained))) * maximum(norm, active)
    (room == 0 || complement_norm <= resolution) &&
        return nothing, complement_norm

    selected, values, _ = split_svd(
        reduce(catdomain, projected),
        TruncationScheme(;
            # The first sweep already fitted the sector limits into `room`.
            maxdim=limit === nothing ? room : typemax(Int),
            atol=max(atol, Float64(resolution)),
            rtol,
            discarded_weight,
        ),
    )
    limit === nothing ||
        (selected = _gse_limit_columns(selected, values, limit))
    dim(only(domain(selected))) == 0 && return nothing, complement_norm
    enrichment = complement * selected
    if isdual(only(domain(retained))) != isdual(only(domain(enrichment)))
        enrichment = flip(enrichment, numind(enrichment))
    end
    return enrichment, complement_norm
end

"Keep at most `limit(q)` columns per sector, those with the largest `values`."
function _gse_limit_columns(
        selected::AbstractTensorMap, values::AbstractTensorMap, limit)
    space_ = only(domain(selected))
    S = spacetype(selected)
    flipped = isdual(space_)
    kept = S(
        ((flipped ? dual(q) : q) => min(dim(space_, q), limit(q))
         for q in sectors(space_));
        dual=flipped)
    result = zeros(scalartype(selected), codomain(selected) ← kept)
    for (q, B) in blocks(result)
        strongest = sortperm(diag(block(values, q)); rev=true)
        copyto!(B, view(block(selected, q), :, strongest[axes(B, 2)]))
    end
    return result
end
