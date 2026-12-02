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

function _bug_basis_pass!(basis, embeddings, errors, snapshot::TTNS{S,T}, H,
                          coframes, order, subtrees, frame_atol, memory_cap) where {S,T}
    t = topology(snapshot)
    for n in order
        n == t.root && continue
        reference = _bug_reference(snapshot, snapshot.tensors, coframes, n,
            order, subtrees, memory_cap; descendants=basis)
        target_size = dim(space(reference[n]))
        _bug_local_admission(memory_cap, T, 16 * widen(target_size))
        kept = bug_transform_legs(snapshot[n], map(c -> embeddings[c], t.children[n]))
        field = bug_project_field(reference, snapshot, H, n; memory_cap_bytes=memory_cap)
        result = bug_enlarge_frame(kept, field; atol=frame_atol)
        basis[n] = result.frame
        embeddings[n] = result.old_embedding
        errors[n] = Float64(result.error)
    end
    return nothing
end

function _bug_corange_pass!(coframes, embeddings, errors, old_coframes,
                            snapshot::TTNS{S,T}, H, basis, basis_embeddings,
                            order, subtrees, frame_atol, memory_cap) where {S,T}
    t = topology(snapshot)
    root_children = t.children[t.root]
    matrix_case = length(root_children) == 2 && !hasphys(snapshot, t.root) &&
        dim(virtualspace(snapshot, root_children[1])) == dim(virtualspace(snapshot, root_children[2]))
    for n in preorder(t), (slot, child) in enumerate(t.children[n])
        old = old_coframes[child]
        # After moving child slot to the domain, the parent's co-range mode
        # is the last codomain factor. The physical mode has no embedding.
        maps = ntuple(numout(old)) do j
            j == numout(old) && return embeddings[n]
            flat_slot = j < slot ? j : j + 1
            return flat_slot <= length(t.children[n]) ? basis_embeddings[t.children[n][flat_slot]] : nothing
        end
        lifted_space = space(old)
        for (j, M) in pairs(maps)
            M === nothing || (lifted_space = transform_leg_space(lifted_space, only(codomain(M)), j))
        end
        _bug_local_admission(memory_cap, T, 16 * widen(dim(lifted_space)))
        kept = bug_transform_legs(old, maps)
        if matrix_case && n == t.root
            # With no physical root leg the full complementary coordinate is
            # the opposite child's B space (with the fixed root charge leg).
            coordinate = fuse(codomain(kept))
            frame = isometry(T, codomain(kept) ← coordinate)
            overlap = frame' * kept
            coframes[child] = frame
            embeddings[child] = overlap
            errors[child] = Float64(norm(kept - frame * overlap))
        else
            reference = _bug_reference(snapshot, basis, coframes, n, order, subtrees,
                                       memory_cap; old_child=child)
            field = bug_project_field(reference, snapshot, H, n; memory_cap_bytes=memory_cap)
            result = bug_enlarge_frame(kept, bug_leg_frame(field, slot); atol=frame_atol)
            coframes[child] = result.frame
            embeddings[child] = result.old_embedding
            errors[child] = Float64(result.error)
        end
    end
    return nothing
end

function _bug_prepare(snapshot::TTNS{S,T}, H::TTNO{S,T},
                      order_policy::Union{ParallelBUG1,ParallelBUG2V2};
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
    if order_policy isa ParallelBUG2V2
        _bug_basis_pass!(basis, basis_embeddings, basis_errors, snapshot, H,
            old_coframes, order, subtrees, frame_atol, memory_cap_bytes)
        _bug_corange_pass!(coframes, co_embeddings, co_errors, old_coframes,
            snapshot, H, basis, basis_embeddings, order, subtrees, frame_atol, memory_cap_bytes)
    end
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
        initials[n] = order_policy isa ParallelBUG1 ? weighted[n] :
            bug_project_state(reference, snapshot, n; memory_cap_bytes=transient)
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
            singles[slot] = if prepared.order isa ParallelBUG1
                _bug_first_order_block(prepared, n, c, child_frame.complement, frames,
                                       proposal.dz, memory_cap_bytes)
            else
                # The residual factor is already the evolved endpoint. A
                # second step scale, or an adjoint of Qhat, is incorrect.
                bug_prolongate_leg(child_frame.factor, prepared.coframes[c], proposal.endpoint, slot)
            end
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
