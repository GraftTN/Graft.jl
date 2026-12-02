# Fully parallel BUG: only the proposals solve ODEs. The preparatory and
# reconciliation passes transport nested frames by local tensor operations.

struct _BUGPreparation{O<:AbstractParallelBUGOrder,S<:ElementarySpace,T<:Number}
    order::O
    snapshot::TTNS{S,T}
    operator::TTNO{S,T}
    basis::Vector{AbstractTensorMap{T,S}}
    old_coframes::Vector{Union{Nothing,AbstractTensorMap{T,S}}}
    coframes::Vector{Union{Nothing,AbstractTensorMap{T,S}}}
    basis_embeddings::Vector{Union{Nothing,AbstractTensorMap{T,S}}}
    co_embeddings::Vector{Union{Nothing,AbstractTensorMap{T,S}}}
    basis_errors::Vector{Union{Nothing,Float64}}
    co_errors::Vector{Union{Nothing,Float64}}
    initials::Vector{AbstractTensorMap{T,S}}
    maps::Vector{EffectiveMap}
    postorder::Vector{Int}
    subtrees::Vector{UnitRange{Int}}
end

struct _BUGProposal{T<:Number,S<:ElementarySpace}
    node::Int
    endpoint::AbstractTensorMap{T,S}
    outcome::BUGODEOutcome
    dz::T
end

struct _BUGSectorRanks{Q}
    sector::Q
    old_rank::Int
    basis_rank::Int
    co_range_rank::Int
    new_rank::Int
    endpoint_rank::Int
end

struct _BUGEdgeGeometry{Q}
    edge::Tuple{Int,Int}
    old_rank::Int
    basis_rank::Int
    co_range_rank::Int
    new_rank::Int
    endpoint_rank::Int
    sectors::Vector{_BUGSectorRanks{Q}}
    basis_pre_augmentation_defect::Union{Nothing,Float64}
    co_range_pre_augmentation_defect::Union{Nothing,Float64}
    endpoint_block_defect::Float64
    orthogonalization_defect::Float64
    nested_frame_closure_defect::Float64
end

struct _BUGNodeGeometry
    node::Int
    ode_outcome::BUGODEOutcome
    base_blocks::Int
    single_new_blocks::Int
    implicit_zero_multi_new_blocks::BigInt
    single_new_block_norms::Vector{Union{Nothing,Float64}}
    orthogonalization_defect::Union{Nothing,Float64}
    rank_r_normal_component::Nothing
    omitted_multi_new_estimate::Nothing
    sharp_normal_component::Nothing
    co_range_compression_defect::Nothing
end

function _bug_local_admission(limit::Int, ::Type{T}, elements::Integer) where {T}
    bytes = sizeof(T) * widen(elements)
    bytes <= limit || throw(BUGCoreMemoryError(Int(min(bytes, typemax(Int))), limit))
    return nothing
end

function _bug_subtrees(t::TreeTopology, order::Vector{Int})
    ranges = Vector{UnitRange{Int}}(undef, length(order))
    for (j, n) in pairs(order)
        first_index = isempty(t.children[n]) ? j : first(ranges[first(t.children[n])])
        ranges[n] = first_index:j
    end
    return ranges
end

# A downward QR supplies the old co-range gauge even in zero-weight columns.
# Do not truncate it, and keep the original subtree cores separately.
function _bug_old_coranges(snapshot::TTNS{S,T}, memory_cap::Int) where {S,T}
    t = topology(snapshot)
    coframes = Vector{Union{Nothing,AbstractTensorMap{T,S}}}(nothing, nnodes(t))
    weighted = similar(snapshot.tensors)
    weighted[t.root] = snapshot[t.root]
    for n in preorder(t), (slot, child) in enumerate(t.children[n])
        _bug_local_admission(memory_cap, T, 4 * widen(dim(space(weighted[n]))))
        frame, link = left_orth(bug_leg_frame(weighted[n], slot))
        old = virtualspace(snapshot, child)
        co = dual(only(domain(frame)))
        all(q -> dim(co, q) == dim(old, q), sectors(old)) ||
            throw(ArgumentError("BUG edge $(nodeid(t, child)) has insufficient complementary space for its declared rank"))
        coframes[child] = frame
        weighted[child] = snapshot[child] * pivotal_link(transpose(link))
    end
    return coframes, weighted
end

# A reference centered at n represents the insertion map for its local ODE or
# a rectangular field projection. Its center entries are never contracted.
# Each path ancestor is oriented toward n; every off-path subtree points up.
function _bug_reference(snapshot::TTNS{S,T}, basis, coframes, n::Int,
                        order, subtrees, memory_cap::Int;
                        descendants=nothing, old_child::Int=0) where {S,T}
    t = topology(snapshot)
    tensors = copy(basis)
    if descendants !== nothing
        for j in first(subtrees[n]):(last(subtrees[n]) - 1)
            v = order[j]
            tensors[v] = descendants[v]
        end
    end
    if old_child != 0
        for j in subtrees[old_child]
            v = order[j]
            tensors[v] = snapshot[v]
        end
    end
    child_spaces = map(c -> only(domain(tensors[c])), t.children[n])
    outputs = hasphys(snapshot, n) ? (child_spaces..., physspace(snapshot, n)) :
                                   Tuple(child_spaces)
    outgoing = n == t.root ? virtualspace(snapshot, n) : dual(only(domain(coframes[n])))
    target = ProductSpace{S}(outputs) ← outgoing
    _bug_local_admission(memory_cap, T, dim(target))
    tensors[n] = zeros(T, target)
    child = n
    while child != t.root
        parent = t.parent[child]
        slot = childslot(t, parent, child)
        tensors[parent] = bug_restore_leg_frame(coframes[child], snapshot[parent], slot)
        child = parent
    end
    return TTNS(t, tensors, n)
end

function _bug_prepare(snapshot::TTNS{S,T}, H::TTNO{S,T},
                      order_policy::ParallelBUG1;
                      frame_atol, memory_cap_bytes::Int, contraction_optimize::Bool) where {S,T}
    t = topology(snapshot)
    center(snapshot) == t.root || throw(ArgumentError("BUG preparation requires a root-centered snapshot"))
    dim(virtualspace(snapshot, t.root)) == 1 ||
        throw(ArgumentError("BUG requires a one-dimensional root boundary"))
    order = postorder(t)
    subtrees = _bug_subtrees(t, order)
    old_coframes, weighted = _bug_old_coranges(snapshot, memory_cap_bytes)
    basis = copy(snapshot.tensors)
    coframes = copy(old_coframes)
    basis_embeddings = similar(old_coframes)
    co_embeddings = similar(old_coframes)
    fill!(basis_embeddings, nothing)
    fill!(co_embeddings, nothing)
    basis_errors = Vector{Union{Nothing,Float64}}(nothing, nnodes(t))
    co_errors = similar(basis_errors)
    fill!(co_errors, nothing)
    initials = similar(snapshot.tensors)
    maps = EffectiveMap[]
    storage = (snapshot, H, basis, old_coframes, coframes, basis_embeddings,
               co_embeddings, basis_errors, co_errors, weighted)
    # References contain restored ancestor cores but are not needed once their
    # insertion map is frozen. Stream them instead of retaining O(N²) frames.
    for n in 1:nnodes(t)
        retained = Base.summarysize((storage, maps, @view(initials[1:n-1])))
        remaining = memory_cap_bytes - retained
        remaining > 0 || throw(BUGCoreMemoryError(retained, memory_cap_bytes))
        reference = _bug_reference(snapshot, basis, coframes, n, order, subtrees, remaining)
        transient = remaining - Base.summarysize(reference)
        transient > 0 || throw(BUGCoreMemoryError(
            memory_cap_bytes - transient, memory_cap_bytes))
        initials[n] = weighted[n]
        push!(maps, bug_reduced_field(reference, H, n;
            optimize=contraction_optimize, memory_cap_bytes=transient))
    end
    return _BUGPreparation(order_policy, snapshot, H, basis, old_coframes, coframes,
        basis_embeddings, co_embeddings, basis_errors, co_errors, initials,
        maps, order, subtrees)
end

_bug_proposals(prepared::_BUGPreparation{O,S,T}) where {O,S,T} =
    Vector{_BUGProposal{T,S}}(undef, nnodes(prepared.snapshot))

function _bug_proposal(prepared::_BUGPreparation{O,S,T}, H::TTNO{S,T}, n::Int,
                       dz::Number, ode::BUGKrylov) where {O,S,T}
    step = convert(T, dz)
    endpoint, outcome = _bug_solve(prepared.maps[n], step, prepared.initials[n], ode)
    return _BUGProposal(n, endpoint, outcome, step)
end

function _bug_first_order_block(prepared::_BUGPreparation, n::Int, child::Int,
                                complement::AbstractTensorMap, frames, dz, memory_cap::Int)
    snapshot = prepared.snapshot
    tensors = copy(snapshot.tensors)
    for j in prepared.subtrees[child]
        v = prepared.postorder[j]
        tensors[v] = frames[v].frame
    end
    tensors[child] = complement
    reference = _bug_reference(snapshot, tensors, prepared.coframes, n,
                               prepared.postorder, prepared.subtrees, memory_cap)
    return dz * bug_project_field(reference, snapshot, prepared.operator, n;
                                  memory_cap_bytes=memory_cap)
end

function _bug_edge_geometry(prepared::_BUGPreparation, n, frame, kept, child_embeddings)
    snapshot = prepared.snapshot
    t = topology(snapshot)
    old = virtualspace(snapshot, n)
    basis = only(domain(kept))
    co = dual(only(domain(prepared.coframes[n])))
    new = only(domain(frame.complement))
    final = only(domain(frame.frame))
    ranks = [_BUGSectorRanks(q, dim(old, q), dim(basis, q), dim(co, q), dim(new, q), dim(final, q))
             for q in union(sectors(old), sectors(basis), sectors(co), sectors(new), sectors(final))]
    for r in ranks
        r.old_rank <= r.basis_rank <= 2 * r.old_rank &&
        r.old_rank <= r.co_range_rank <= 2 * r.old_rank &&
        0 <= r.new_rank <= r.co_range_rank &&
        r.endpoint_rank == r.basis_rank + r.new_rank ||
            throw(ArgumentError("BUG sector-rank bound violated on edge $(nodeid(t, n)), sector $(r.sector)"))
    end
    ortho = norm(frame.frame' * frame.frame - id(scalartype(frame.frame), final))
    closure = norm(frame.frame * frame.old_embedding - bug_transform_legs(kept, child_embeddings))
    return _BUGEdgeGeometry((n, t.parent[n]), dim(old), dim(basis), dim(co), dim(new), dim(final), ranks,
        prepared.basis_errors[n], prepared.co_errors[n], Float64(frame.error), Float64(ortho), Float64(closure))
end

function _bug_reconcile(prepared::_BUGPreparation{O,S,T}, proposals::Vector{_BUGProposal{T,S}};
                        frame_atol, memory_cap_bytes::Int) where {O,S,T}
    snapshot = prepared.snapshot
    t = topology(snapshot)
    frames = Vector{BUGFrameUnion}(undef, nnodes(t))
    output = similar(snapshot.tensors)
    edges = _BUGEdgeGeometry{sectortype(S)}[]
    nodes = Vector{_BUGNodeGeometry}(undef, nnodes(t))
    for n in prepared.postorder
        proposal = proposals[n]
        children = t.children[n]
        old_embeddings = [frames[c].old_embedding for c in children]
        new_embeddings = [frames[c].new_embedding for c in children]
        singles = Vector{Union{Nothing,AbstractTensorMap{T,S}}}(nothing, length(children))
        for (slot, c) in enumerate(children)
            child_frame = frames[c]
            iszero(dim(domain(child_frame.complement))) && continue
            singles[slot] = _bug_first_order_block(prepared, n, c, child_frame.complement, frames,
                                                   proposal.dz, memory_cap_bytes)
        end
        active = count(!isnothing, singles)
        blocks = BUGStructuredCore(proposal.endpoint, singles, old_embeddings, new_embeddings)
        ortho = nothing
        if n == t.root
            output[n] = iszero(active) ? proposal.endpoint :
                bug_materialize_core(blocks; max_bytes=memory_cap_bytes)
        else
            kept = prepared.basis[n]
            frame = if isempty(children)
                _bug_local_admission(memory_cap_bytes, T,
                    8 * (widen(dim(space(kept))) + widen(dim(space(proposal.endpoint)))))
                bug_enlarge_frame(kept, proposal.endpoint; atol=frame_atol)
            else
                bug_enlarge_frame(kept, blocks; atol=frame_atol, max_bytes=memory_cap_bytes)
            end
            frames[n] = frame
            output[n] = frame.frame
            edge = _bug_edge_geometry(prepared, n, frame, kept, old_embeddings)
            push!(edges, edge)
            ortho = edge.orthogonalization_defect
        end
        single_norms = Union{Nothing,Float64}[A === nothing ? nothing : Float64(norm(A)) for A in singles]
        nodes[n] = _BUGNodeGeometry(n, proposal.outcome, 1, active,
            (big(1) << active) - 1 - active, single_norms, ortho, nothing, nothing, nothing, nothing)
    end
    sort!(edges; by=report -> first(report.edge))
    return TTNS(t, output, t.root), edges, nodes
end
