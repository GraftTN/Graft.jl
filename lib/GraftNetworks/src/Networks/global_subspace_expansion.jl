"""
    global_subspace_expand!(psi, ancillaries;
                            target=topology(psi).root,
                            trunc=TruncationScheme(maxdim=100),
                            max_add=8, atol=1e-12, rtol=1e-10,
                            reverse=false,
                            memory_cap_bytes=typemax(Int)) -> (psi, report)

Enlarge the tree bonds of `psi` with directions selected from global
`ancillaries`, without changing the represented vector. The orthogonality
center finishes at node `target`. Pass the node where the next algorithm
starts: a QR move of the center afterwards replaces new directions, which
carry no state weight, by arbitrary ones.

`reverse` chooses the end of every edge at which directions are selected,
independently of `target`:

- `false`: the child side, from the leaves up. The rows are the children's
  already enlarged bonds and the physical leg.
- `true`: the parent side, from the root down. The rows are the already
  enlarged bond above, the physical leg and all *sibling* bonds, the latter in
  an exact basis shared by the state and all ancillaries. A change confined to
  one branch therefore selects nothing on the edge to that branch.

With state basis `B` at the selecting end, the leading left singular vectors of
`(1 - B B')[F_1 ... F_p]` are appended, limited by `max_add` and the room below
`trunc.maxdim`. All state content, and columns lying in frames that the input
gauge defines, count as `B`; state columns are replaced only if their weight is
roundoff of the state norm, and all replaced weight together is at most 1e-13.
The remaining declared rank is filled from the ancillaries first
and does not count toward `max_add`. `Networks._gse_resolution` states the one
rule by which roundoff is recognized.

The selected ranks are then reduced to the largest profile that fits the row
spaces at both ends of every edge, and frames pointing to `target` are
installed. A frame at the selecting end keeps the selected directions,
re-expressed in the installed neighbouring bonds, weakest dropped first. A frame
at the opposite end must serve several selections at once: the directions paired
with those selected on its own edge, and those needed by the selections on the
edges next to it. Nodes without a physical leg that join just two bonds do not
separate edges here, since both bonds are the same cut of the physical sites.
They compete by weight within each sector; what the ancillaries pair with old
state directions only comes afterwards. A selection on an edge farther away does
not compete: it can be displaced, which its `selection_error` shows, and the
result is not claimed to be the best one of its rank. Selections whose rank does
not survive have no say: ranks for which no direction is left are given up, and
all frames are then chosen again. The rank of the input is never reduced: an
input whose own bonds do not fit raises an `ArgumentError`.

`memory_cap_bytes` bounds the planned payload of the sweep, see
[`GSEMemoryEstimate`](@ref). The plan uses only bond spaces; a larger one raises
[`ZipMemoryError`](@ref) before anything is copied.

All tensors must be canonical at their stated center. `psi` is replaced only
after everything succeeded; the caller's ancillaries are never changed. The
report describes the installed result:

- `edges`, ordered by child node: `rank_before`, `rank_tentative` (selected),
  `rank_after`, `rank_added`; `capacity_loss`, ranks removed because an
  adjacent row space is too small; `reselection_loss`, ranks given up because
  the installed end had no direction for them, so that
  `rank_tentative - rank_after = capacity_loss + reselection_loss`;
  `arbitrary_completions`, zero-weight columns of the input rank for which the
  ancillaries offered no direction and an arbitrary one was used, plus state
  columns kept although their weight is within roundoff of a large state norm,
  so that their direction may be arbitrary;
  `selection_error`, the distance of the ancillaries' parts along the
  directions selected here (`rank_tentative`) from the installed manifold, as a
  2-norm over all ancillaries. It covers every cause at every node: a rank given
  up as well as a direction displaced by another one at equal rank;
  `selected_from` (`:child` or `:parent`), `state_embedding_error`,
  `ancillary_projection_error` and `ancillary_complement_norm`. The last two
  are maxima over the ancillaries of the norm lost at this edge and of the norm
  outside the state basis before selection. Compare them with each other: an
  error that is tiny relative to the whole ancillary can still be its entire
  useful complement.
- `state_embedding_error`: sum over edges, a bound on the 2-norm change.
- `replaced_seed_norm`: root-sum-square of all state weight that was treated as
  zero and replaced, over all edges and sectors; at most 1e-13.
- `ancillary_projection_errors`: 2-norm distance of each ancillary from the
  installed manifold, and `ancillary_projection_error`, their maximum.
- `capacity_loss`, `reselection_loss`: sums over edges; `sweeps`: number of
  installation sweeps; `memory`: the [`GSEMemoryEstimate`](@ref).
"""
function global_subspace_expand!(
        psi::TTNS,
        ancillaries::AbstractVector{<:TTNS};
        target::Int=topology(psi).root,
        trunc::TruncationScheme=TruncationScheme(; maxdim=100),
        max_add::Int=8,
        atol::Float64=1e-12,
        rtol::Float64=1e-10,
        reverse::Bool=false,
        memory_cap_bytes::Int=typemax(Int))
    max_add >= 0 ||
        throw(ArgumentError("global_subspace_expand!: max_add must be nonnegative"))
    atol >= 0 ||
        throw(ArgumentError("global_subspace_expand!: atol must be nonnegative"))
    rtol >= 0 ||
        throw(ArgumentError("global_subspace_expand!: rtol must be nonnegative"))
    t = topology(psi)
    1 <= target <= nnodes(t) ||
        throw(ArgumentError("global_subspace_expand!: target is not a node"))
    _gse_check_sources(psi, ancillaries)
    _gse_check_rank_cap(psi, trunc)
    memory = _gse_plan_memory(psi, ancillaries; trunc, max_add, reverse, memory_cap_bytes)
    foreach(state -> _gse_check_canonical(state), (psi, ancillaries...))

    original = map(n -> virtualspace(psi, n), 1:nnodes(t))
    _gse_fit_profile(psi, original, original)

    problem = _gse_problem(psi, ancillaries, original; target)
    policy = (; trunc, max_add, atol, rtol)
    selection = reverse ? _gse_select_parents(problem; policy...) :
        _gse_select_children(problem; policy...)

    tentative = [dim(V) for V in selection.spaces]
    capacity_loss = zeros(Int, nnodes(t))
    proposed = selection.spaces
    sweeps = 0
    local installed
    while true
        limits = _gse_fit_profile(psi, original, proposed)
        capacity_loss .+= dim.(proposed) .- dim.(limits)
        installed = _gse_install(problem, selection, limits, target; atol, rtol)
        sweeps += 1
        proposed = map(n -> virtualspace(installed.state, n), 1:nnodes(t))
        # Otherwise some selection had influence but got no rank: choose again
        # without it. Each repeat strictly lowers a rank bounded by the seed.
        proposed == limits && break
    end
    selection_errors = _gse_selection_errors(problem, selection, installed)

    edge_losses, lost = _gse_projection_losses(
        installed.state, problem.canonical[2:end])
    edge_reports = map(sort!(first.(edges(t)))) do child
        rank_before = dim(original[child])
        rank_after = dim(virtualspace(installed.state, child))
        removed = tentative[child] - rank_after
        return (;
            child,
            parent=t.parent[child],
            direction=reverse ? :reverse : :forward,
            selected_from=reverse ? :parent : :child,
            rank_before,
            rank_tentative=tentative[child],
            rank_after,
            rank_added=rank_after - rank_before,
            capacity_loss=capacity_loss[child],
            reselection_loss=removed - capacity_loss[child],
            arbitrary_completions=installed.completed[child],
            selection_error=selection_errors[child],
            state_embedding_error=installed.embedding_errors[child] +
                problem.gauge_errors[child],
            ancillary_projection_error=edge_losses[child],
            ancillary_complement_norm=selection.complement_norms[child],
        )
    end
    total(field) = sum(edge -> getproperty(edge, field), edge_reports; init=0)
    report = (;
        reverse,
        target,
        edges=edge_reports,
        state_embedding_error=Float64(total(:state_embedding_error)),
        replaced_seed_norm=hypot(problem.replaced, installed.replaced),
        ancillary_projection_error=maximum(lost),
        ancillary_projection_errors=lost,
        capacity_loss=total(:capacity_loss),
        reselection_loss=total(:reselection_loss),
        sweeps,
        memory,
    )
    isfinite(report.state_embedding_error) && all(isfinite, lost) ||
        throw(ArgumentError("global_subspace_expand!: non-finite embedding error"))
    copyto!(psi.tensors, installed.state.tensors)
    psi.center = installed.state.center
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
Planned payload of one `global_subspace_expand!`, from bond spaces alone.

- `source_copy_bytes`: root-centered copies of the state and all ancillaries,
  their frames in the opposite direction, their center links, and the copy moved
  while the final losses are measured.
- `joint_frame_bytes`: exact shared bases of sibling subtrees and the
  coordinates in them. Zero for child-side selection. Their ranks can reach the
  sum of the ranks of all vectors.
- `selection_bytes`: provisional frames, overlaps and pushed tensors.
- `installation_bytes`: installed frames, overlaps and loss operators.
- `workspace_bytes`: largest temporary storage at one node.
- `peak_bytes`: their sum, because all but the workspace are held together.

The ranks are upper bounds: input rank plus admissible additions, or the
adjacent row space if that is smaller. These are payload sizes, not process RSS.
The caller's input tensors are not included.
"""
struct GSEMemoryEstimate
    memory_cap_bytes::Int
    peak_bytes::Int
    source_copy_bytes::Int
    joint_frame_bytes::Int
    selection_bytes::Int
    installation_bytes::Int
    workspace_bytes::Int
end

function _gse_plan_memory(
        psi::TTNS{S,T}, ancillaries; trunc, max_add, reverse, memory_cap_bytes) where {S,T}
    memory_cap_bytes >= 1 || throw(ArgumentError(
        "global_subspace_expand!: memory_cap_bytes must be positive"))
    t = topology(psi)
    nodes = nnodes(t)
    vectors = (psi, ancillaries...)
    # Only dimensions matter, so every space is replaced by its non-dual form.
    bond = [[fuse(virtualspace(x, n)) for n in 1:nodes] for x in vectors]
    combine(f, V, W) = S((q => f(dim(V, q), dim(W, q))
                          for q in union(collect(sectors(V)), collect(sectors(W))))...)
    meet(V, W) = combine(min, V, W)
    total(spaces) = reduce((V, W) -> combine(+, V, W), spaces)
    legs(n, bonds; skip=0) = S[(bonds[c] for c in t.children[n] if c != skip)...,
        (hasphys(psi, n) ? (physspace(psi, n),) : ())...]
    rows(spaces) = isempty(spaces) ? oneunit(S) : fuse(ProductSpace{S}(spaces...))
    bytes(spaces, V) = BigInt(sizeof(T)) *
        sum(q -> BigInt(dim(rows(spaces), q)) * dim(V, q) * dim(q), sectors(V); init=big(0))

    sources = [total([bond[i][n] for i in 2:length(vectors)]) for n in 1:nodes]
    largest = map(1:nodes) do n
        room = clamp(trunc.maxdim - dim(bond[1][n]), 0, max_add)
        # Zero-weight state columns are filled without using up `room`.
        combine(+, bond[1][n], S((q => min(room, dim(sources[n], q))
                                  for q in sectors(sources[n]))...))
    end
    installed = copy(largest)
    joint = [total((bond[1][n], sources[n])) for n in 1:nodes]
    for n in postorder(t)
        n == t.root && continue
        installed[n] = meet(largest[n], rows(legs(n, installed)))
        joint[n] = meet(joint[n], rows(legs(n, joint)))
    end
    provisional = copy(installed)
    if reverse
        for n in Base.reverse(postorder(t)), child in t.children[n]
            above = legs(n, joint; skip=child)
            push!(above, dual(n == t.root ? bond[1][n] : provisional[n]))
            corange = rows(above)
            available = S((q => dim(corange, dual(q)) for q in sectors(largest[child]))...)
            provisional[child] = meet(largest[child], available)
        end
    end

    needed = _gse_joint_nodes(t)
    copies = joint_bytes = selection = installation = workspace = big(0)
    source_sizes = [sum(n -> bytes(legs(n, b), b[n]), 1:nodes) for b in bond]
    copies += 2 * sum(source_sizes) + maximum(source_sizes)
    several = length(vectors)
    for n in 1:nodes
        everything = total((bond[1][n], sources[n]))
        repeated = total(fill(provisional[n], several))
        near = total((provisional[n], joint[n]))
        overlap(V) = bytes(S[V], everything)
        copies += sum(b -> bytes(S[b[n]], b[n]), bond)
        installation += bytes(legs(n, installed), installed[n]) + overlap(installed[n]) +
            2 * (overlap(near) + bytes(S[near], near)) +
            sum(b -> bytes(S[b[n]], b[n]), bond)
        if reverse
            needed[n] && (joint_bytes += bytes(legs(n, joint), joint[n]) + overlap(joint[n]))
            if n != t.root
                p = t.parent[n]
                above = push!(legs(p, joint; skip=n),
                              dual(p == t.root ? bond[1][p] : provisional[p]))
                available = dual(total((provisional[n], everything)))
                selection += bytes(above, available) + 2 * overlap(provisional[n])
            end
            selection += sum(b -> bytes(legs(n, b), provisional[n]), bond)
        else
            selection += bytes(legs(n, provisional), total((provisional[n], everything))) +
                2 * overlap(provisional[n])
        end
        # Panels opened at each leg of the node, with intermediate absorptions
        # covered by the larger of old and new child bonds.
        wide = [foldl((V, W) -> combine(max, V, W),
                      (b[m] for b in bond);
                      init=reverse && needed[m] ? joint[m] : provisional[m]) for m in 1:nodes]
        outward = n == t.root ? bond[1][n] : total((everything, repeated))
        panels = [bytes(legs(n, wide), outward)]
        for child in t.children[n]
            others = push!(legs(n, wide; skip=child),
                           dual(n == t.root ? bond[1][n] : wide[n]))
            push!(panels, bytes(others, dual(total((bond[1][child], sources[child],
                fill(provisional[child], several)...)))))
        end
        # Residuals and the factorization itself, and one candidate list for each
        # edge competing with the current one.
        lists = maximum(m -> length(_gse_competing_edges(psi, n, m)),
                        _gse_neighbours(t, n); init=0)
        workspace = max(workspace, (12 + lists) * maximum(panels))
    end
    peak = copies + joint_bytes + selection + installation + workspace
    peak <= memory_cap_bytes || throw(ZipMemoryError(
        nodeid(t, t.root), :gse_sweep, peak, memory_cap_bytes))
    return GSEMemoryEstimate(memory_cap_bytes, peak, copies, joint_bytes, selection,
                             installation, workspace)
end

"Require isometric frames on every edge toward the stated center."
function _gse_check_canonical(state::TTNS)
    t = topology(state)
    path = path_between(t, t.root, center(state))
    for (child, parent) in edges(t)
        frame = child in path ? _gse_coframe(state[parent], t, child) : state[child]
        defect = norm(frame' * frame - id(scalartype(frame), domain(frame)))
        defect <= sqrt(eps(real(scalartype(frame)))) ||
            throw(ArgumentError(
                "global_subspace_expand!: a source is not canonical at its " *
                "center (edge $(nodeid(t, child)), defect $defect)"))
    end
    return nothing
end

"""
    _gse_resolution(scale)

The rule for telling content from roundoff: `16 eps * scale`, where
`scale` is the norm of the *whole* tensor before anything was projected out or
cancelled. For every weighted tensor this is the norm of the state or ancillary
it belongs to; for the isometric subtree frames of `_gse_joint_frames`, which
carry no weights, it is the norm of the frame. Each vector has its own scale.

- *Why this scale.* Vectors are canonical, so a center tensor has the norm of its
  vector at every node, edge and end, and unitary changes of any bond basis leave
  it alone. Contractions of such tensors have errors of a few eps of it (zero-weight
  columns reached 7.5 eps on chains of 24 nodes after random gauges and moves). The norm
  of a column is no substitute: if the column vanishes by cancellation, its
  computed norm is 0 or 1e-17 depending on the gauge, and nothing in it reveals
  that it is roundoff.
- *What it is compared with.* Singular values, or norms, of the tensor or of what
  remains of it outside a basis; never individual columns, which mix under a
  change of the bond basis.
- *What it can drop.* Only parts below `16 eps` (3.6e-15 in double precision) of
  their own vector, the size of the errors that gauge changes make anyway. A large
  ancillary cannot hide a small one, since scales are not shared.

For the state this is necessary but not sufficient. Preserving it is a hard
contract with an absolute tolerance, whereas `16 eps` of a large norm can exceed
it, and so can many small weights together. All singular values that are treated
as zero and replaced in one enrichment, over all edges and sectors, therefore share
the budget `_GSE_SEED_FLOOR` for their root-sum-square. They are admitted in
increasing order (`_gse_plan_replacements`); the others are kept, whether they are
content or roundoff. Next to 1000, for example, a true Schmidt value
2^-39 = 1.8e-12 is within 16 eps of the norm, but over the budget. If a kept column
is roundoff, its direction depends on the gauge, so covariance of zero-weight
columns is given up there, and the column is counted in `arbitrary_completions`.
This can happen once the norm exceeds about 28, or with many columns.

`atol` and `rtol` of the caller are separate: they decide which resolved new
directions are worth a rank, and never act on the state.
"""
_gse_resolution(scale::Real) = 16 * eps(typeof(float(scale))) * scale

"""
Largest total state weight, as a root-sum-square, that one enrichment may replace:
ten times below the tolerance 1e-12 to which the state is preserved. It is
absolute, deliberately independent of the state norm, precision and tree size.
"""
const _GSE_SEED_FLOOR = 1e-13

# ---------------------------------------------------------------------------
# Frames and coordinates
#
# All vectors are kept canonical at the root: `canonical[1]` is the state, the
# others are the ancillaries. No center is moved while frames are chosen.
# Instead, `up[i][n]` expresses the subtree frame `n` of vector `i` in a common
# basis of that subtree.
# ---------------------------------------------------------------------------

"Columns of `A` at node `t.parent[child]` with the leg to `child` left open."
_gse_coframe(A, t::TreeTopology, child::Int) =
    bug_leg_frame(A, childslot(t, t.parent[child], child))

"Move the open column leg of a coframe back; `prototype` has the leg layout."
_gse_uncoframe(F, prototype, t::TreeTopology, child::Int) =
    bug_restore_leg_frame(F, prototype, childslot(t, t.parent[child], child))

"Apply the maps of all child bonds of `n`, except that of child `skip`."
function _gse_lift(A, maps, t::TreeTopology, n::Int; skip::Int=0)
    for (slot, child) in enumerate(t.children[n])
        child == skip || (A = absorb_on_leg(A, pivotal_link(maps[child]), slot))
    end
    return A
end

"Apply a coframe overlap to the parent leg."
_gse_push(A, link) = A * pivotal_link(transpose(link))

"Give the open column space the requested dual orientation."
_gse_orient(F, flipped::Bool) =
    isdual(only(domain(F))) == flipped ? F : flip(F, numind(F))

_gse_neighbours(t::TreeTopology, n::Int) =
    t.parent[n] == 0 ? t.children[n] : [t.children[n]; t.parent[n]]

"Matrix from the bond between `n` and its neighbour `to` to the other legs of `A`."
_gse_open(A, t::TreeTopology, n::Int, to::Int) =
    to == t.parent[n] ? A : _gse_coframe(A, t, to)

"Apply `M`, a map between column spaces of frames at `from`, to the leg toward `from`."
_gse_attach(A, t::TreeTopology, n::Int, from::Int, M) = from == t.parent[n] ?
    _gse_push(A, M) : absorb_on_leg(A, pivotal_link(M), childslot(t, n, from))

_gse_append(frame, columns) = dim(only(domain(columns))) == 0 ? frame :
    catdomain(frame, _gse_orient(columns, isdual(only(domain(frame)))))

struct _GSEProblem{S,A<:TTNS}
    topology::TreeTopology
    canonical::Vector{A}
    # `weight[i][n]`: `canonical[i][n] * weight` has the center of `i` at `n`.
    weight::Vector{Vector{Any}}
    # `coframes[i][n]`: isometry of `i` on the parent side of the edge above `n`.
    coframes::Vector{Vector{Any}}
    resolution::Vector{Float64}
    original::Vector{S}
    # State tensors on the path from the root to the input center (exclusive).
    # Their coframes are fixed by the input gauge, zero-weight columns included.
    fixed::Dict{Int,Any}
    fixed_edges::Set{Int}
    gauge_errors::Vector{Float64}
    # Columns of `canonical[1][n]` on that path kept within roundoff of the norm.
    unresolved::Vector{Int}
    # Seed weight that may be replaced at each edge, and that replaced on that path.
    allowance::Vector{Float64}
    replaced::Float64
end

function _gse_problem(psi::TTNS, ancillaries, original; target::Int=topology(psi).root)
    t = topology(psi)
    path = path_between(t, t.root, center(psi))
    fixed = Dict{Int,Any}(n => psi[n] for n in path[1:(end - 1)])
    gauge_errors = zeros(Float64, nnodes(t))
    unresolved = zeros(Int, nnodes(t))
    allowance = _gse_plan_replacements(psi, target)
    replaced = 0.0
    seed = copy(psi)
    for (child, parent) in zip(Base.reverse(path), Base.reverse(path[1:(end - 1)]))
        # Zero-weight columns have no partner below the edge. Drop them here
        # rather than let a QR invent partners; the declared rank is restored
        # when the frames are installed.
        A = seed.tensors[child]
        Q, unresolved[child], dropped = _gse_range(A, allowance[child])
        replaced = hypot(replaced, dropped)
        link = Q' * A
        gauge_errors[child] = norm(A - Q * link)
        seed.tensors[child] = Q
        seed.tensors[parent] = absorb_on_leg(
            seed.tensors[parent], pivotal_link(link), childslot(t, parent, child))
    end
    seed.center = t.root
    canonical = [seed; [move_center!(copy(a), t.root) for a in ancillaries]]
    all(state -> isfinite(norm(state)), canonical) ||
        throw(ArgumentError("global_subspace_expand!: non-finite source"))
    coframes = [Vector{Any}(nothing, nnodes(t)) for _ in canonical]
    weight = map(canonical, coframes) do state, isometries
        links = Vector{Any}(nothing, nnodes(t))
        for n in Base.reverse(postorder(t))
            centered = n == t.root ? state[n] : state[n] * links[n]
            for child in t.children[n]
                isometries[child], link = left_orth(_gse_coframe(centered, t, child))
                links[child] = pivotal_link(transpose(link))
            end
        end
        links
    end
    resolution = [_gse_resolution(Float64(norm(state[t.root]))) for state in canonical]
    return _GSEProblem(t, canonical, weight, coframes, resolution, original, fixed,
                       Set{Int}(path[2:end]), gauge_errors, unresolved, allowance,
                       replaced)
end

"""
Split the columns of `F`, a center tensor of the state opened at one leg, by
sector: orthonormal `columns` whose weight exceeds [`_gse_resolution`](@ref) of the
norm of `F`, and the singular vectors `tail` and `weights` of what remains. The
former come from pivoted Gram-Schmidt instead of the SVD, because that keeps small
columns accurate relative to themselves.
"""
function _gse_seed_spectrum(F)
    isfinite(norm(F)) ||
        throw(ArgumentError("global_subspace_expand!: non-finite source"))
    roundoff = _gse_resolution(norm(F))
    return map(collect(blocks(F))) do (q, B)
        rest = Matrix(B)
        columns = Vector{scalartype(F)}[]
        while length(columns) < minimum(size(rest))
            k = argmax(norm.(eachcol(rest)))
            v = rest[:, k]
            sqrt(dim(q)) * norm(v) > roundoff || break
            v /= norm(v)
            for u in columns
                v -= u * (u' * v)
            end
            v /= norm(v)
            push!(columns, v)
            for _ in 1:2
                rest -= v * (v' * rest)
            end
            # Only rounding is left of this column.
            rest[:, k] .= 0
        end
        tail = svd(rest)
        possible = 1:(minimum(size(rest)) - length(columns))
        (; q, columns, tail=tail.U[:, possible],
           weights=Float64.(sqrt(dim(q)) .* tail.S[possible]))
    end
end

"Indices of the smallest `weights` whose root-sum-square stays within `budget`, and that sum."
function _gse_smallest(weights, budget)
    order = sortperm(weights)
    sums = accumulate(hypot, weights[order])
    n = searchsortedlast(sums, budget)
    return order[1:n], n == 0 ? 0.0 : sums[n]
end

"""
Largest seed weight that may be replaced at each edge, such that everything
replaced in one enrichment stays within `_GSE_SEED_FLOOR`.

Seed columns are replaced at most once per edge: on the way from the input center
to the root, and on the way from there to `target` where the input gauge does not
fix them. The Schmidt values of all these edges are admitted jointly in increasing
order. What is then left of the budget is less than the next value; it is divided
evenly, only to absorb rounding when the same values are computed again. On other
edges a small weight only affects the selection and nothing is replaced, so the
whole budget serves as the threshold.
"""
function _gse_plan_replacements(psi::TTNS, target::Int)
    t = topology(psi)
    allowance = fill(_GSE_SEED_FLOOR, nnodes(t))
    path = path_between(t, t.root, center(psi))
    fixed = Set(path[2:end])
    moving = copy(psi)
    places, weights = Int[], Float64[]
    function record!(edge, F)
        roundoff = _gse_resolution(norm(F))
        allowance[edge] = 0
        for part in _gse_seed_spectrum(F), w in part.weights
            w <= roundoff || continue
            push!(places, edge)
            push!(weights, w)
        end
        return edge
    end
    replacing = Int[]
    for (child, parent) in zip(Base.reverse(path), Base.reverse(path[1:(end - 1)]))
        push!(replacing, record!(child, moving[child]))
        move_center!(moving, parent)
    end
    outward = path_between(t, t.root, target)
    for (parent, child) in zip(outward, outward[2:end])
        child in fixed ||
            push!(replacing, record!(child, _gse_coframe(moving[parent], t, child)))
        move_center!(moving, child)
    end
    isempty(replacing) && return allowance
    admitted, used = _gse_smallest(weights, _GSE_SEED_FLOOR)
    for k in admitted
        allowance[places[k]] = hypot(allowance[places[k]], weights[k])
    end
    # The factor keeps the sum of the rounded shares within the budget.
    spare = (1 - 1e-9) * sqrt(max(_GSE_SEED_FLOOR^2 - used^2, 0) / length(replacing))
    for edge in replacing
        allowance[edge] = hypot(allowance[edge], spare)
    end
    return allowance
end

"""
Orthonormal basis of the columns of `F`, a center tensor of the state opened at one
leg. The smallest singular values within roundoff are left out as long as their
root-sum-square stays within `allowance`. Also returns how many vectors are kept
although they are within roundoff, and the weight left out.
"""
function _gse_range(F, allowance::Real)
    S, T = spacetype(F), scalartype(F)
    parts = _gse_seed_spectrum(F)
    roundoff = _gse_resolution(norm(F))
    small = [(p, k) for (p, part) in enumerate(parts) for k in eachindex(part.weights)
             if part.weights[k] <= roundoff]
    dropped, weight = _gse_smallest(Float64[parts[p].weights[k] for (p, k) in small],
                                    allowance)
    left_out = Set(small[dropped])
    unresolved = 0
    for (p, part) in enumerate(parts), k in eachindex(part.weights)
        (p, k) in left_out && continue
        v = part.tail[:, k]
        for _ in 1:2, u in part.columns
            v -= u * (u' * v)
        end
        push!(part.columns, v / norm(v))
        part.weights[k] <= roundoff && (unresolved += dim(part.q))
    end
    basis = zeros(T, codomain(F) ← S((part.q => length(part.columns) for part in parts)...))
    for part in parts, (k, v) in enumerate(part.columns)
        block(basis, part.q)[:, k] = v
    end
    return basis, unresolved, weight
end

"""
Column frame of the state on the parent side of the edge above `child`, in the
coordinates of `maps` and `fixed_link` (the bond above the parent), and the counts
returned by `_gse_range`.
"""
function _gse_state_coframe(problem::_GSEProblem, weighted, child, maps, fixed_link)
    t = problem.topology
    child in problem.fixed_edges ||
        return _gse_range(weighted, problem.allowance[child])
    parent = t.parent[child]
    A = _gse_lift(problem.fixed[parent], maps, t, parent; skip=child)
    return _gse_coframe(parent == t.root ? A : _gse_push(A, fixed_link), t, child), 0, 0.0
end

# ---------------------------------------------------------------------------
# Column selection
# ---------------------------------------------------------------------------

"""
Left singular vectors and values of the candidates outside `basis`, or
`nothing`; and the largest candidate norm outside `basis`. What remains of
`candidates[i]` below `resolutions[i]` is roundoff, see [`_gse_resolution`](@ref).

One SVD resolves only the singular values near its largest. The joint
factorization therefore proceeds by scale: the large ones are removed and the
rest is factorized again, so that candidates of very different norm stay apart.
"""
function _gse_complement(basis, candidates, resolutions)
    parts = Tuple{Any,Float64}[]
    complement_norm = 0.0
    for (F, resolution) in zip(candidates, resolutions)
        isfinite(norm(F)) ||
            throw(ArgumentError("global_subspace_expand!: non-finite source"))
        residual = _bug_remove_frame(F, basis)
        complement_norm = max(complement_norm, Float64(norm(residual)))
        push!(parts, (residual, resolution))
    end
    scales = Tuple{Any,Any}[]
    while true
        resolved = Any[]
        for (F, resolution) in parts
            norm(F) <= resolution && continue
            U, S, _ = split_svd(F, TruncationScheme(; atol=resolution))
            dim(only(domain(U))) == 0 || push!(resolved, _gse_orient(U * S, false))
        end
        isempty(resolved) && break
        U, S, _ = split_svd(reduce(catdomain, resolved),
            TruncationScheme(; rtol=Float64(cbrt(eps(real(scalartype(basis)))))))
        push!(scales, (_gse_orient(U, false), S))
        parts = [(_bug_remove_frame(F, U), resolution) for (F, resolution) in parts]
    end
    isempty(scales) && return nothing, complement_norm
    return _gse_join_scales(scales), complement_norm
end

"Concatenate `(vectors, values)` pairs into one pair with diagonal values."
function _gse_join_scales(scales)
    U = reduce(catdomain, first.(scales))
    values = zeros(scalartype(U), domain(U) ← domain(U))
    for (q, W) in blocks(values)
        k = 0
        for (_, S) in scales, sigma in diag(block(S, q))
            k += 1
            W[k, k] = sigma
        end
    end
    return U, values
end

"""
Split off, in every sector `q`, the `required(q)` strongest columns, and give
the others above `tol` with at most `allowed(q)` columns in total. Returns two
pairs `(columns, values)`.
"""
function _gse_split_columns(U, values, required, allowed, tol)
    space_ = only(domain(U))
    T = spacetype(U)
    flipped = isdual(space_)
    function columns(range)
        picked = Dict(map(collect(sectors(space_))) do q
            sigma = real(diag(block(values, q)))
            q => sortperm(sigma; rev=true)[range(q, sort(sigma; rev=true))]
        end)
        kept = T(((flipped ? dual(q) : q) => length(index)
                  for (q, index) in picked); dual=flipped)
        isometry = zeros(scalartype(U), codomain(U) ← kept)
        weights = zeros(scalartype(U), kept ← kept)
        for (q, B) in blocks(isometry)
            index = picked[q]
            copyto!(B, view(block(U, q), :, index))
            W = block(weights, q)
            for (k, column) in enumerate(index)
                W[k, k] = block(values, q)[column, column]
            end
        end
        return isometry, weights
    end
    first_part = columns((q, sigma) -> 1:min(required(q), length(sigma)))
    second_part = columns(
        (q, sigma) -> (min(required(q), length(sigma)) + 1):min(
            allowed(q), count(>(tol), sigma)))
    return first_part, second_part
end

"Append candidate columns after removing what roundoff left inside `basis`."
function _gse_extend(basis, columns)
    dim(only(domain(columns))) == 0 && return basis
    frame, _ = left_orth(_bug_remove_frame(columns, basis))
    return _gse_append(basis, frame)
end

function _gse_tolerance(values, atol, rtol)
    largest = maximum(maximum(real, diag(B); init=0.0) for (_, B) in blocks(values); init=0.0)
    return max(atol, rtol * Float64(largest))
end

"""
Provisional enlargement of the state frame `basis`. `declared(q)` is the input
rank in sector `q`: columns filling it are not additions. Returns the frame,
whose leading columns are `basis` and whose others are ordered by weight, and
the complement norm.
"""
function _gse_provisional(
        basis, candidates, resolutions, declared, room; trunc, atol, rtol)
    found, complement_norm = _gse_complement(basis, candidates, resolutions)
    found === nothing && return basis, complement_norm
    U, values = found
    old = only(domain(basis))
    (filling, _), (rest, weight) = _gse_split_columns(
        U, values, q -> max(declared(q) - dim(old, q), 0), _ -> typemax(Int), -1.0)
    added = filling
    if room > 0 && dim(only(domain(rest))) > 0
        # The columns are singular vectors already; only the values are cut.
        choice, _, _ = split_svd(
            weight,
            TruncationScheme(; maxdim=room, atol=_gse_tolerance(values, atol, rtol),
                             discarded_weight=trunc.discarded_weight))
        added = _gse_append(filling, rest * choice)
    end
    return _gse_extend(basis, added), complement_norm
end

"Copy of the overlap `link` with every frame column outside `range(q)` set to zero."
function _gse_keep_rows(link, range)
    kept = zero(link)
    for (q, B) in blocks(kept)
        index = intersect(axes(B, 1), range(q))
        copyto!(view(B, index, :), view(block(link, q), index, :))
    end
    return kept
end

"""
Extend `frame` to at most `limit(q)` columns by the directions of several
candidate lists, heaviest first in every sector. The weight of a direction is the
largest singular value it has in any one list. Lists are not summed, so a
direction needed by many of them gains no weight from that. Columns beyond the
input rank `declared(q)` must exceed the caller's tolerances.
"""
function _gse_compete(frame, lists, resolutions, declared, limit; atol, rtol)
    tolerance = nothing
    while true
        found = [first(_gse_complement(frame, list, resolutions)) for list in lists]
        found = filter(!isnothing, found)
        isempty(found) && return frame
        tolerance === nothing &&
            (tolerance = maximum(_gse_tolerance(values, atol, rtol) for (_, values) in found))
        space_ = only(domain(frame))
        spectra = [Dict(q => sort(real(diag(B)); rev=true) for (q, B) in blocks(values))
                   for (_, values) in found]
        # Removing accepted directions can only lower the other lists, so the
        # leading list may place all columns that outweigh the best of the others.
        accepted = [Dict{sectortype(frame),Int}() for _ in found]
        for q in union(keys.(spectra)...)
            sigmas = [get(spectrum, q, Float64[]) for spectrum in spectra]
            tops = [isempty(sigma) ? 0.0 : first(sigma) for sigma in sigmas]
            lead = argmax(tops)
            bar = maximum(tops[k] for k in eachindex(tops) if k != lead; init=0.0)
            needed = max(declared(q) - dim(space_, q), 0)
            accepted[lead][q] = count(enumerate(sigmas[lead])) do (k, sigma)
                sigma >= bar && k <= limit(q) - dim(space_, q) &&
                    (k <= needed || sigma > tolerance)
            end
        end
        all(counts -> all(iszero, values(counts)), accepted) && return frame
        for ((U, values), counts) in zip(found, accepted)
            (columns, _), _ = _gse_split_columns(
                U, values, q -> get(counts, q, 0), _ -> 0, 0.0)
            frame = _gse_extend(frame, columns)
        end
    end
end

"""
Installed frame of at most `limit(q)` columns: the state frame, then the
directions of each group in turn. A group is a function returning candidate
lists, which compete, and is evaluated only while there is room. Rank below
`declared(q)` that no group can fill is completed arbitrarily; the count is
returned.
"""
function _gse_installed(basis, groups, resolutions, declared, limit; atol, rtol)
    frame = basis
    ambient = fuse(codomain(frame))
    for group in groups
        space_ = only(domain(frame))
        any(q -> min(limit(q), dim(ambient, q)) > dim(space_, q),
            sectors(ambient)) || break
        frame = _gse_compete(frame, group(), resolutions, declared, limit; atol, rtol)
    end
    space_ = only(domain(frame))
    completed = sum(
        q -> dim(q) * max(declared(q) - dim(space_, q), 0), sectors(ambient); init=0)
    if completed > 0
        rest = _gse_orient(left_null(frame), false)
        S = spacetype(frame)
        kept = S((q => max(declared(q) - dim(space_, q), 0)
                  for q in sectors(ambient))...)
        columns = zeros(scalartype(frame), codomain(frame) ← kept)
        for (q, B) in blocks(columns)
            copyto!(B, view(block(rest, q), :, axes(B, 2)))
        end
        frame = _gse_append(frame, columns)
    end
    return frame, completed
end

# ---------------------------------------------------------------------------
# Provisional selection
#
# `columns[n]` is the enlarged state frame at the selecting end of the edge above
# `n`, `old_spaces[n]` the space of its leading columns that belong to the state,
# and `links[n][i]` the overlap of `columns[n]` with vector `i` centered there.
# `near` holds the frames in whose coordinates `columns` are expressed.
# ---------------------------------------------------------------------------

"""
Isometric tensors of one vector or basis: `up[n]` at node `n` toward its parent,
`down[n]` at the parent of `n` toward `n`, opened at that leg.
"""
struct _GSEFrames
    up::Vector{Any}
    down::Vector{Any}
end

function _gse_declared(problem::_GSEProblem, child::Int, upward::Bool)
    space_ = problem.original[child]
    return q -> dim(space_, upward ? q : dual(q))
end

"Bond space of the edge above `child` holding `frame` and the input rank."
function _gse_bond_space(problem::_GSEProblem, child::Int, frame, upward::Bool)
    space_ = problem.original[child]
    columns = only(domain(frame))
    S = typeof(space_)
    flipped = isdual(space_)
    charges = union(collect(sectors(space_)),
                    [upward ? q : dual(q) for q in sectors(columns)])
    return S(((flipped ? dual(q) : q) =>
              max(dim(space_, q), dim(columns, upward ? q : dual(q)))
              for q in charges); dual=flipped)
end

function _gse_select_children(problem::_GSEProblem; trunc, max_add, atol, rtol)
    t = problem.topology
    nodes = nnodes(t)
    up = [Vector{Any}(nothing, nodes) for _ in problem.canonical]
    frames = Vector{Any}(nothing, nodes)
    links = Vector{Any}(nothing, nodes)
    old_spaces = Vector{Any}(nothing, nodes)
    spaces = copy(problem.original)
    complement_norms = zeros(Float64, nodes)
    for n in postorder(t)
        n == t.root && continue
        lifted = [_gse_lift(state[n], maps, t, n)
                  for (state, maps) in zip(problem.canonical, up)]
        basis = _gse_orient(lifted[1], isdual(problem.original[n]))
        candidates = [lifted[i] * problem.weight[i][n] for i in 2:length(lifted)]
        old_spaces[n] = only(domain(basis))
        frames[n], complement_norms[n] = _gse_provisional(
            basis, candidates, problem.resolution[2:end], _gse_declared(problem, n, true),
            min(max_add, trunc.maxdim - dim(problem.original[n])); trunc, atol, rtol)
        spaces[n] = _gse_bond_space(problem, n, frames[n], true)
        foreach((maps, F) -> maps[n] = frames[n]' * F, up, lifted)
        links[n] = [up[i][n] * problem.weight[i][n] for i in eachindex(up)]
    end
    near = _GSEFrames(frames, Vector{Any}(nothing, nodes))
    return (; upward=true, spaces, complement_norms, columns=frames, near, old_spaces, links)
end

function _gse_select_parents(problem::_GSEProblem; trunc, max_add, atol, rtol)
    t = problem.topology
    nodes = nnodes(t)
    vectors = eachindex(problem.canonical)
    frames, up = _gse_joint_frames(problem)
    down = [Vector{Any}(nothing, nodes) for _ in vectors]
    coframes = Vector{Any}(nothing, nodes)
    links = Vector{Any}(nothing, nodes)
    old_spaces = Vector{Any}(nothing, nodes)
    fixed_link = Vector{Any}(nothing, nodes)
    spaces = copy(problem.original)
    complement_norms = zeros(Float64, nodes)
    foreach(i -> down[i][t.root] = problem.canonical[i][t.root], vectors)
    for n in Base.reverse(postorder(t)), child in t.children[n]
        opened = [_gse_coframe(_gse_lift(down[i][n], up[i], t, n; skip=child), t, child)
                  for i in vectors]
        fixed, _, _ = _gse_state_coframe(problem, opened[1], child, up[1], fixed_link[n])
        basis = _gse_orient(fixed, !isdual(problem.original[child]))
        old_spaces[child] = only(domain(basis))
        frame, complement_norms[child] = _gse_provisional(
            basis, opened[2:end], problem.resolution[2:end],
            _gse_declared(problem, child, false),
            min(max_add, trunc.maxdim - dim(problem.original[child]));
            trunc, atol, rtol)
        spaces[child] = _gse_bond_space(problem, child, frame, false)
        coframes[child] = frame
        fixed_link[child] = frame' * fixed
        links[child] = [frame' * F for F in opened]
        for i in vectors
            down[i][child] = _gse_push(problem.canonical[i][child], links[child][i])
        end
    end
    near = _GSEFrames(frames, coframes)
    return (; upward=false, spaces, complement_norms, columns=coframes, near, old_spaces,
            links)
end

"Nodes in a subtree that has a sibling."
function _gse_joint_nodes(t::TreeTopology)
    needed = falses(nnodes(t))
    for n in Base.reverse(postorder(t))
        n == t.root && continue
        needed[n] = length(t.children[t.parent[n]]) > 1 || needed[t.parent[n]]
    end
    return needed
end

"""
Exact joint bases, state first, of the subtrees that appear as siblings, with
the coordinates of every vector in them. A chain needs none.
"""
function _gse_joint_frames(problem::_GSEProblem)
    t = problem.topology
    nodes = nnodes(t)
    needed = _gse_joint_nodes(t)
    frames = Vector{Any}(nothing, nodes)
    up = [Vector{Any}(nothing, nodes) for _ in problem.canonical]
    for n in postorder(t)
        needed[n] || continue
        lifted = [_gse_lift(state[n], maps, t, n)
                  for (state, maps) in zip(problem.canonical, up)]
        found, _ = _gse_complement(lifted[1], lifted[2:end],
            [_gse_resolution(Float64(norm(F))) for F in lifted[2:end]])
        frames[n] = found === nothing ? lifted[1] : _gse_extend(lifted[1], found[1])
        foreach((maps, F) -> maps[n] = frames[n]' * F, up, lifted)
    end
    return frames, up
end

# ---------------------------------------------------------------------------
# Installation
# ---------------------------------------------------------------------------

"""
Frames of the installed state, `frames[n]` at `n` opened toward `inward[n]`, and
the vectors and bases seen from them. Family 1 is `selection.near`, family `i`
is ancillary `i` (vector `i` of the problem). For family `f`, `links[f][n]` is
its overlap with `frames[n]`, and `defects[f][n]` the Gram operator, on its bond,
of the part outside the installed subtree behind `n`. The latter is summed from
the residuals themselves, not as `1 - link' * link`, so small losses stay exact.
"""
struct _GSEInstallation
    order::Vector{Int}
    inward::Vector{Int}
    families::Vector{_GSEFrames}
    frames::Vector{Any}
    links::Vector{Vector{Any}}
    defects::Vector{Vector{Any}}
end

"Isometric tensor of a family at `n` toward its neighbour `to`, or `nothing`."
function _gse_tensor(problem::_GSEProblem, family::_GSEFrames, n::Int, to::Int)
    t = problem.topology
    to == t.parent[n] && return family.up[n]
    family.down[to] === nothing && return nothing
    return _gse_uncoframe(family.down[to], problem.canonical[1][n], t, to)
end

"Record how every family is seen from the new frame at `n`."
function _gse_record!(place::_GSEInstallation, problem::_GSEProblem, n::Int, frame)
    t, to = problem.topology, place.inward[n]
    place.frames[n] = frame
    behind = [m for m in _gse_neighbours(t, n) if m != to]
    for (family, links, defects) in zip(place.families, place.links, place.defects)
        A = _gse_tensor(problem, family, n, to)
        (A === nothing || any(m -> links[m] === nothing, behind)) && continue
        gram = nothing
        add!(G) = (gram = gram === nothing ? G : gram + G)
        for m in behind
            outside = _gse_open(_gse_attach(A, t, n, m, defects[m]), t, n, to)
            add!(_gse_open(A, t, n, to)' * outside)
            A = _gse_attach(A, t, n, m, links[m])
        end
        F = _gse_open(A, t, n, to)
        residual = _bug_remove_frame(F, frame)
        add!(residual' * residual)
        links[n], defects[n] = frame' * F, gram
    end
    return place
end

"""
The part of ancillary `i` along the columns `range` selected on `edge`, moved
from the selecting end to the last node of `path`. Bonds behind a node are in
installed coordinates; frames already installed along the way project it. With
the path ending at the center, the norm lost is its distance from the manifold of
the installed state. Returns the tensor at the last node, with the leg toward
`skip` left in its own coordinates, and the norm lost.
"""
function _gse_carry(place::_GSEInstallation, problem::_GSEProblem, selection,
                    edge::Int, i::Int, range, path; skip::Int=0)
    t = problem.topology
    far = selection.upward ? t.parent[edge] : edge
    # Beyond the edge the part has the frames of the ancillary, before it those
    # in which the selection was made.
    family(n) = (edge in path_between(t, t.root, n)) == selection.upward ? 1 : i
    here = first(path)
    columns = selection.columns[edge] * _gse_keep_rows(selection.links[edge][i], range)
    A = selection.upward ? columns :
        _gse_uncoframe(columns, problem.canonical[1][here], t, edge)
    # Only nodes behind the last one are installed for certain: those from which
    # the rest of the path points inward all the way.
    behind = length(path)
    while behind > 1 && place.inward[path[behind - 1]] == path[behind]
        behind -= 1
    end
    lost = 0.0
    previous = 0
    for (k, n) in enumerate(path)
        next = k < length(path) ? path[k + 1] : skip
        if k >= behind
            for m in _gse_neighbours(t, n)
                (m == next || m == previous || place.inward[m] != n) && continue
                f = family(m)
                lost += max(real(dot(A, _gse_attach(A, t, n, m, place.defects[f][m]))), 0)
                A = _gse_attach(A, t, n, m, place.links[f][m])
            end
        end
        k == length(path) && break
        F = _gse_open(A, t, n, next)
        if k >= behind
            lost += norm(_bug_remove_frame(F, place.frames[n]))^2
            link = place.frames[n]' * F
        else
            _, link = left_orth(F)
        end
        A = _gse_attach(_gse_tensor(problem, place.families[family(next)], next, n),
                        t, next, n, link)
        previous = n
    end
    return A, sqrt(lost)
end

"""
Edges that meet the edge between `n` and `to`, itself included. A node without a
physical leg that joins just two bonds only relabels one cut of the physical
sites, so the edges behind it count as meeting too. The result thus does not
depend on such nodes being present.
"""
function _gse_competing_edges(psi::TTNS, n::Int, to::Int)
    t = topology(psi)
    relabels(m) = !hasphys(psi, m) && length(_gse_neighbours(t, m)) == 2 &&
        (m != t.root || dim(domain(psi[m])[1]) == 1)
    reached = [n, to]
    for m in reached # grows while it is traversed
        relabels(m) && append!(reached, setdiff(_gse_neighbours(t, m), reached))
    end
    return setdiff(unique(vcat((_gse_edges_at(t, m) for m in reached)...)), t.root)
end

"Edges at node `m`, named by their child; the root also yields itself."
_gse_edges_at(t::TreeTopology, m::Int) = [t.children[m]; m]

_gse_selecting_node(t::TreeTopology, selection, edge::Int) =
    selection.upward ? edge : t.parent[edge]

"""
Choose one frame per edge pointing to `target`, from the far ends inward.

At the selecting end of an edge the directions selected there that survived the
rank fit come first, then those needed by surviving selections on the edges next
to it. At the opposite end both kinds compete by weight: the *partners* of the
edge's own selection, that is, what the ancillaries pair with it, and the
directions in which selections on the edges next to it extend, see
`_gse_competing_edges`. For example, below a
binary junction without a physical leg the parent side of one edge *is* the
other subtree, so a direction selected for the one edge must be installed on the
other. Then follow partners of selected directions that did not survive, partners
of old state columns, and whatever else the full ancillaries offer.
"""
function _gse_install(problem::_GSEProblem, selection, limits, target::Int; atol, rtol)
    t = problem.topology
    nodes = nnodes(t)
    ancillaries = 2:length(problem.canonical)
    resolutions = problem.resolution[2:end]
    order, inward = _gse_inward_order(t, target)
    families = [selection.near;
                [_GSEFrames(problem.canonical[i].tensors, problem.coframes[i])
                 for i in ancillaries]]
    empty_() = [Vector{Any}(nothing, nodes) for _ in families]
    place = _GSEInstallation(order, inward, families, Vector{Any}(nothing, nodes),
                             empty_(), empty_())
    seed = problem.canonical[1]
    tensors = copy(seed.tensors)
    completed = zeros(Int, nodes)
    embedding_errors = zeros(Float64, nodes)
    seed_links = Vector{Any}(nothing, nodes)
    fixed_link = nothing
    replaced = 0.0

    limit(edge, upward) = q -> dim(limits[edge], upward ? q : dual(q))
    old_rank(edge) = q -> dim(selection.old_spaces[edge], q)
    selected(edge) = q -> (old_rank(edge)(q) + 1):typemax(Int)
    surviving(edge) = q -> (old_rank(edge)(q) + 1):limit(edge, selection.upward)(q)
    survives(edge) = any(q -> !isempty(surviving(edge)(q)),
                         sectors(only(domain(selection.columns[edge]))))

    for n in order[1:(end - 1)]
        to = inward[n]
        upward = to == t.parent[n]
        edge = upward ? n : to
        # From the root to `target` the state is centered at `n`, elsewhere at
        # the root.
        centered = upward || n == t.root ? seed[n] :
            _gse_push(seed[n], seed_links[t.parent[n]])
        F = _gse_open(_gse_lift(centered, seed_links, t, n; skip=to), t, n, to)
        basis, unresolved, dropped = upward ? (F, problem.unresolved[n], 0.0) :
            _gse_state_coframe(problem, F, edge, seed_links, fixed_link)

        part(e, range) = Any[
            _gse_open(first(_gse_carry(place, problem, selection, e, i, range,
                path_between(t, _gse_selecting_node(t, selection, e), n); skip=to)),
                t, n, to) for i in ancillaries]
        adjacent = filter(survives, _gse_competing_edges(seed, n, to))
        function whole(i)
            A = problem.canonical[i][n]
            n == t.root || (A = A * problem.weight[i][n])
            for m in _gse_neighbours(t, n)
                m == to || (A = _gse_attach(A, t, n, m, place.links[i][m]))
            end
            return _gse_open(A, t, n, to)
        end
        first_groups = upward == selection.upward ?
            (() -> [part(edge, surviving(edge))],
             () -> [part(e, surviving(e)) for e in adjacent if e != edge]) :
            (() -> [part(e, surviving(e)) for e in adjacent],)
        frame, completed[edge] = _gse_installed(
            _gse_orient(basis, isdual(problem.original[edge]) == upward),
            (first_groups..., () -> [part(edge, selected(edge))],
             () -> [part(edge, _ -> 1:typemax(Int))],
             () -> [Any[whole(i) for i in ancillaries]]),
            resolutions, _gse_declared(problem, edge, upward), limit(edge, upward);
            atol, rtol)

        completed[edge] += unresolved
        replaced = hypot(replaced, dropped)
        seed_links[n] = frame' * F
        embedding_errors[edge] = (upward ? norm(seed) : 1) *
            norm(F - frame * seed_links[n])
        upward || (fixed_link = frame' * basis)
        tensors[n] = upward ? frame : _gse_uncoframe(frame, seed[n], t, to)
        _gse_record!(place, problem, n, frame)
    end
    centered = target == t.root ? seed[target] :
        _gse_push(seed[target], seed_links[t.parent[target]])
    tensors[target] = _gse_lift(centered, seed_links, t, target)
    return (; state=TTNS(t, tensors, target), completed, embedding_errors, replaced,
            place)
end

"Distance of the ancillaries' parts selected on every edge from the installed manifold."
function _gse_selection_errors(problem::_GSEProblem, selection, installed)
    t = problem.topology
    errors = zeros(Float64, nnodes(t))
    for (edge, _) in edges(t)
        old = selection.old_spaces[edge]
        old == only(domain(selection.columns[edge])) && continue
        path = path_between(t, _gse_selecting_node(t, selection, edge),
                            center(installed.state))
        for i in 2:length(problem.canonical)
            _, lost = _gse_carry(installed.place, problem, selection, edge, i,
                                 q -> (dim(old, q) + 1):typemax(Int), path)
            errors[edge] = hypot(errors[edge], lost)
        end
    end
    return errors
end

"""
Project copies of the sources onto the frames of `state`, one edge at a time
toward its center. Successive projections of one source are orthogonal, so the
hypotenuse of the edge losses is its distance from the manifold of `state`.
"""
function _gse_projection_losses(state::TTNS, sources)
    t = topology(state)
    order, inward = _gse_inward_order(t, center(state))
    edge_losses = zeros(Float64, nnodes(t))
    lost = map(sources) do source
        moving = move_center!(copy(source), first(order))
        total = 0.0
        for index in 1:(length(order) - 1)
            segment = path_between(t, order[index], order[index + 1])
            for (from, to) in zip(segment, Iterators.drop(segment, 1))
                if inward[from] != to
                    move_center!(moving, to)
                    continue
                end
                upward = t.parent[from] == to
                child = upward ? from : to
                open_leg(A) = upward ? A : _gse_coframe(A, t, child)
                frame, F = open_leg(state[from]), open_leg(moving[from])
                link = frame' * F
                loss = Float64(norm(_bug_remove_frame(F, frame)))
                moving.tensors[from] = state[from]
                moving.tensors[to] = upward ?
                    absorb_on_leg(moving[to], pivotal_link(link), childslot(t, to, child)) :
                    _gse_push(moving[to], link)
                moving.center = to
                edge_losses[child] = max(edge_losses[child], loss)
                total = hypot(total, loss)
            end
        end
        total
    end
    return edge_losses, lost
end
