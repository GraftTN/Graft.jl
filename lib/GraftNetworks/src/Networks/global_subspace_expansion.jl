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
`trunc.maxdim`. All state columns with weight, however small, and those lying in
frames that the input gauge defines count as `B`; the state is never truncated. The remaining declared rank is filled
from the ancillaries first and does not count toward `max_add`.

The selected ranks are then reduced to the largest profile that fits the row
spaces at both ends of every edge, and frames pointing to `target` are
installed. A frame at the selecting end keeps the selected directions,
re-expressed in the installed neighbouring bonds, weakest dropped first. A frame
at the opposite end first takes the directions that the ancillaries pair with
the selected ones, then those they pair with old state directions. Ranks for which no direction is left are given up and the
fit is repeated. The rank of the input is never reduced: an input whose own
bonds do not fit raises an `ArgumentError`.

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
  ancillaries offered no direction and an arbitrary one was used;
  `selection_error`, the 2-norm over all ancillaries of their part along the
  directions selected here that the installed frame misses, whatever the reason
  (equal ranks do not imply that the selected directions were kept);
  `selected_from` (`:child` or `:parent`), `state_embedding_error`,
  `ancillary_projection_error` and `ancillary_complement_norm`. The last two
  are maxima over the ancillaries of the norm lost at this edge and of the norm
  outside the state basis before selection. Compare them with each other: an
  error that is tiny relative to the whole ancillary can still be its entire
  useful complement.
- `state_embedding_error`: sum over edges, a bound on the 2-norm change.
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

    problem = _gse_problem(psi, ancillaries, original)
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
        sweeps > 0 && limits == proposed && break
        # Each repeat strictly lowers an integer rank bounded below by the seed.
        installed = _gse_install(problem, selection, limits, target; atol, rtol)
        sweeps += 1
        proposed = map(n -> virtualspace(installed.state, n), 1:nnodes(t))
    end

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
            selection_error=installed.selection_errors[child],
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
  their center links, and the copy moved while the final losses are measured.
- `joint_frame_bytes`: exact shared bases of sibling subtrees and the
  coordinates in them. Zero for child-side selection. Their ranks can reach the
  sum of the ranks of all vectors.
- `selection_bytes`: provisional frames, overlaps and projected tensors.
- `installation_bytes`: installed frames, overlaps and projected tensors.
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
    copies += sum(source_sizes) + maximum(source_sizes)
    several = length(vectors)
    for n in 1:nodes
        everything = total((bond[1][n], sources[n]))
        repeated = total(fill(provisional[n], several))
        overlap(V) = bytes(S[V], everything)
        copies += sum(b -> bytes(S[b[n]], b[n]), bond)
        installation += bytes(legs(n, installed), installed[n]) + overlap(installed[n]) +
            bytes(S[installed[n]], total((provisional[n], joint[n]))) +
            2 * sum(b -> bytes(legs(n, b), installed[n]), bond) +
            several * bytes(legs(n, provisional), installed[n])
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
                overlap(provisional[n])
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
        # Up to four candidate groups, residuals, and the factorization itself.
        workspace = max(workspace, 12 * maximum(panels))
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

# ---------------------------------------------------------------------------
# Frames and coordinates
#
# All vectors are kept canonical at the root: `canonical[1]` is the state, the
# others are the ancillaries. No center is moved while frames are chosen.
# Instead, `up[i][n]` expresses the subtree frame `n` of vector `i` in a common
# basis of that subtree, and `down[i][n]` is the tensor of vector `i` at `n`
# when the center is there and the bond above `n` is in a common basis.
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

_gse_append(frame, columns) = dim(only(domain(columns))) == 0 ? frame :
    catdomain(frame, _gse_orient(columns, isdual(only(domain(frame)))))

struct _GSEProblem{S,A<:TTNS}
    topology::TreeTopology
    canonical::Vector{A}
    # `weight[i][n]`: `canonical[i][n] * weight` has the center of `i` at `n`.
    weight::Vector{Vector{Any}}
    original::Vector{S}
    # State tensors on the path from the root to the input center (exclusive).
    # Their coframes are fixed by the input gauge, zero-weight columns included.
    fixed::Dict{Int,Any}
    fixed_edges::Set{Int}
    gauge_errors::Vector{Float64}
end

function _gse_problem(psi::TTNS, ancillaries, original)
    t = topology(psi)
    path = path_between(t, t.root, center(psi))
    fixed = Dict{Int,Any}(n => psi[n] for n in path[1:(end - 1)])
    gauge_errors = zeros(Float64, nnodes(t))
    seed = copy(psi)
    for (child, parent) in zip(Base.reverse(path), Base.reverse(path[1:(end - 1)]))
        # Zero-weight columns have no partner below the edge. Drop them here
        # rather than let a QR invent partners; the declared rank is restored
        # when the frames are installed.
        A = seed.tensors[child]
        Q = _gse_range(A)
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
    weight = map(canonical) do state
        links = Vector{Any}(nothing, nnodes(t))
        for n in Base.reverse(postorder(t))
            centered = n == t.root ? state[n] : state[n] * links[n]
            for child in t.children[n]
                _, link = left_orth(_gse_coframe(centered, t, child))
                links[child] = pivotal_link(transpose(link))
            end
        end
        links
    end
    return _GSEProblem(t, canonical, weight, original, fixed,
                       Set{Int}(path[2:end]), gauge_errors)
end

"""
Orthonormal basis of the state columns `F` by pivoted Gram-Schmidt. A column
counts as dependent only if what remains of it is roundoff relative to *its own*
norm, never relative to the whole state: small Schmidt values are state content.
Weight that cannot be told from roundoff is kept.
"""
function _gse_range(F)
    S, T = spacetype(F), scalartype(F)
    bases = map(collect(blocks(F))) do (q, B)
        rest = Matrix(B)
        all(isfinite, rest) ||
            throw(ArgumentError("global_subspace_expand!: non-finite source"))
        dependent = [4 * eps(real(T)) * norm(column) for column in eachcol(rest)]
        columns = Vector{T}[]
        while length(columns) < size(rest, 1)
            sizes = [norm(v) > tol ? norm(v) : zero(tol)
                     for (v, tol) in zip(eachcol(rest), dependent)]
            all(iszero, sizes) && break
            v = rest[:, argmax(sizes)]
            v /= norm(v)
            for u in columns
                v -= u * (u' * v)
            end
            v /= norm(v)
            push!(columns, v)
            for _ in 1:2
                rest -= v * (v' * rest)
            end
        end
        q => columns
    end
    basis = zeros(T, codomain(F) ← S((q => length(columns) for (q, columns) in bases)...))
    for (q, columns) in bases, (k, v) in enumerate(columns)
        block(basis, q)[:, k] = v
    end
    return basis
end

"""
Column frame of the state on the parent side of the edge above `child`, in the
coordinates of `maps` and `fixed_link` (the bond above the parent).
"""
function _gse_state_coframe(problem::_GSEProblem, weighted, child, maps, fixed_link)
    t = problem.topology
    child in problem.fixed_edges || return _gse_range(weighted)
    parent = t.parent[child]
    A = _gse_lift(problem.fixed[parent], maps, t, parent; skip=child)
    return _gse_coframe(parent == t.root ? A : _gse_push(A, fixed_link), t, child)
end

# ---------------------------------------------------------------------------
# Column selection
# ---------------------------------------------------------------------------

"""
Left singular vectors and values of the candidates outside `basis`, or
`nothing`; and the largest candidate norm outside `basis`.

Roundoff is removed from each candidate relative to its own norm, so that a
large one can neither hide nor contaminate a small one. For the same reason the
joint factorization proceeds by scale: one SVD resolves only the singular values
near its largest, so those are removed and the rest is factorized again.
"""
function _gse_complement(basis, candidates)
    parts = Tuple{Any,Float64}[]
    complement_norm = 0.0
    for F in candidates
        isfinite(norm(F)) ||
            throw(ArgumentError("global_subspace_expand!: non-finite source"))
        residual = _bug_remove_frame(F, basis)
        complement_norm = max(complement_norm, Float64(norm(residual)))
        push!(parts, (residual, 100 * eps(real(scalartype(F))) * Float64(norm(F))))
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
whose leading columns are `basis` and whose others are ordered by weight; each
candidate's part along the new columns; and the complement norm.
"""
function _gse_provisional(basis, candidates, declared, room; trunc, atol, rtol)
    found, complement_norm = _gse_complement(basis, candidates)
    found === nothing && return basis, Any[], complement_norm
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
    dim(only(domain(added))) == 0 && return basis, Any[], complement_norm
    frame = _gse_extend(basis, added)
    return frame, Any[added * (added' * F) for F in candidates], complement_norm
end

"Copy of `F` with every open column outside `range(q)` set to zero."
function _gse_keep_columns(F, range)
    kept = zero(F)
    for (q, B) in blocks(kept)
        index = intersect(axes(B, 2), range(q))
        copyto!(view(B, :, index), view(block(F, q), :, index))
    end
    return kept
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
Installed frame of at most `limit(q)` columns: the state frame, then the
strongest directions of each candidate group in turn. Rank below `declared(q)`
that no group can fill is completed arbitrarily; the count is returned.
"""
function _gse_installed(basis, groups, declared, limit; atol, rtol)
    frame = basis
    for group in groups
        space_ = only(domain(frame))
        missing_(q) = limit(q) - dim(space_, q)
        ambient = fuse(codomain(frame))
        any(q -> min(missing_(q), dim(ambient, q) - dim(space_, q)) > 0,
            sectors(ambient)) || break
        found, _ = _gse_complement(frame, group)
        found === nothing && continue
        U, values = found
        (needed, _), (extra, _) = _gse_split_columns(
            U, values,
            q -> clamp(declared(q) - dim(space_, q), 0, missing_(q)),
            missing_, _gse_tolerance(values, atol, rtol))
        frame = _gse_extend(_gse_extend(frame, needed), extra)
    end
    space_ = only(domain(frame))
    ambient = fuse(codomain(frame))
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
# `frames[n]` spans subtree `n` in common coordinates: the enlarged child frame,
# or for parent selection the exact joint basis used by its siblings.
# `pieces[n]`: the part of each ancillary along the columns selected at `n`, and
# `old_spaces[n]` the space of the state columns that precede them.
# ---------------------------------------------------------------------------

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
    pieces = Vector{Any}(nothing, nodes)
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
        frames[n], pieces[n], complement_norms[n] = _gse_provisional(
            basis, candidates, _gse_declared(problem, n, true),
            min(max_add, trunc.maxdim - dim(problem.original[n])); trunc, atol, rtol)
        spaces[n] = _gse_bond_space(problem, n, frames[n], true)
        foreach((maps, F) -> maps[n] = frames[n]' * F, up, lifted)
    end
    # The ancillaries projected onto all selected frames differ only here.
    projected = [_gse_lift(problem.canonical[i][t.root], up[i], t, t.root)
                 for i in 2:length(up)]
    return (; upward=true, spaces, complement_norms, frames, pieces, old_spaces,
            projected)
end

function _gse_select_parents(problem::_GSEProblem; trunc, max_add, atol, rtol)
    t = problem.topology
    nodes = nnodes(t)
    vectors = eachindex(problem.canonical)
    frames, up = _gse_joint_frames(problem)
    down = [Vector{Any}(nothing, nodes) for _ in vectors]
    coframes = Vector{Any}(nothing, nodes)
    links = Vector{Any}(nothing, nodes)
    pieces = Vector{Any}(nothing, nodes)
    old_spaces = Vector{Any}(nothing, nodes)
    fixed_link = Vector{Any}(nothing, nodes)
    spaces = copy(problem.original)
    complement_norms = zeros(Float64, nodes)
    foreach(i -> down[i][t.root] = problem.canonical[i][t.root], vectors)
    for n in Base.reverse(postorder(t)), child in t.children[n]
        opened = [_gse_coframe(_gse_lift(down[i][n], up[i], t, n; skip=child), t, child)
                  for i in vectors]
        fixed = _gse_state_coframe(problem, opened[1], child, up[1], fixed_link[n])
        basis = _gse_orient(fixed, !isdual(problem.original[child]))
        old_spaces[child] = only(domain(basis))
        frame, pieces[child], complement_norms[child] = _gse_provisional(
            basis, opened[2:end], _gse_declared(problem, child, false),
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
    return (; upward=false, spaces, complement_norms, frames, coframes, pieces, old_spaces,
            links, down)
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
        found, _ = _gse_complement(lifted[1], lifted[2:end])
        frames[n] = found === nothing ? lifted[1] : _gse_extend(lifted[1], found[1])
        foreach((maps, F) -> maps[n] = frames[n]' * F, up, lifted)
    end
    return frames, up
end

# ---------------------------------------------------------------------------
# Installation
# ---------------------------------------------------------------------------

"""
Choose one frame per edge pointing to `target`, below it from the leaves up and
then along the path from the root down. At the selecting end the selected
directions come first. At the opposite end their *partners* do: what the
ancillaries pair with the selected columns, those surviving the rank fit before
the others, and only then what they pair with old state columns. Whatever else
the full ancillaries offer comes last. `selection_errors` is the 2-norm over all
ancillaries of the part along selected columns that the installed frame misses.
"""
function _gse_install(problem::_GSEProblem, selection, limits, target::Int; atol, rtol)
    t = problem.topology
    nodes = nnodes(t)
    vectors = eachindex(problem.canonical)
    path = path_between(t, t.root, target)
    tensors = copy(problem.canonical[1].tensors)
    completed = zeros(Int, nodes)
    embedding_errors = zeros(Float64, nodes)
    up = [Vector{Any}(nothing, nodes) for _ in vectors]
    # Coordinates of the provisional subtree frames in the installed ones.
    provisional = Vector{Any}(nothing, nodes)
    limit(child, upward) = q -> dim(limits[child], upward ? q : dual(q))
    selection_errors = zeros(Float64, nodes)
    missed(parts, frame) = foldl(
        hypot, (Float64(norm(_bug_remove_frame(F, frame))) for F in parts); init=0.0)
    # Selected column ranges of the provisional frame at the edge of `child`.
    old_rank(child, q) = dim(selection.old_spaces[child], q)
    surviving(child) = q -> (old_rank(child, q) + 1):limit(child, selection.upward)(q)
    selected_range(child) = q -> (old_rank(child, q) + 1):typemax(Int)

    for n in postorder(t)
        n in path && continue
        lifted = [_gse_lift(problem.canonical[i][n], up[i], t, n) for i in vectors]
        if selection.upward
            selected = Any[_gse_lift(F, provisional, t, n) for F in selection.pieces[n]]
            groups = (selected,)
        else
            partners(range) = Any[
                _gse_lift(_gse_push(problem.canonical[i][n],
                                    _gse_keep_rows(selection.links[n][i], range)),
                          up[i], t, n) for i in vectors[2:end]]
            selected = partners(selected_range(n))
            groups = (partners(surviving(n)), selected,
                Any[_gse_lift(selection.down[i][n], up[i], t, n) for i in vectors[2:end]])
        end
        remaining = Any[lifted[i] * problem.weight[i][n] for i in vectors[2:end]]
        frame, completed[n] = _gse_installed(
            _gse_orient(lifted[1], isdual(problem.original[n])),
            (groups..., remaining), _gse_declared(problem, n, true), limit(n, true);
            atol, rtol)
        selection_errors[n] = missed(selected, frame)
        foreach(i -> up[i][n] = frame' * lifted[i], vectors)
        embedding_errors[n] = norm(problem.canonical[1]) *
            norm(lifted[1] - frame * up[1][n])
        selection.frames[n] === nothing ||
            (provisional[n] = frame' * _gse_lift(selection.frames[n], provisional, t, n))
        tensors[n] = frame
    end

    down = Any[problem.canonical[i][t.root] for i in vectors]
    projected = selection.upward ? Any[selection.projected...] : Any[]
    fixed_link = above = nothing
    for (n, child) in zip(path, path[2:end])
        open_leg(A, maps) = _gse_coframe(_gse_lift(A, maps, t, n; skip=child), t, child)
        opened = [open_leg(down[i], up[i]) for i in vectors]
        # Provisional parent-side columns, in the installed coordinates.
        function transport(F)
            A = _gse_uncoframe(F, problem.canonical[1][n], t, child)
            return open_leg(n == t.root ? A : _gse_push(A, above), provisional)
        end
        if selection.upward
            whole = Any[open_leg(A, provisional) for A in projected]
            # The open leg is the dual of the provisional bond.
            partners(range) = Any[_gse_keep_columns(F, q -> range(dual(q))) for F in whole]
            selected = partners(selected_range(child))
            groups = (partners(surviving(child)), selected, whole)
        else
            selected = Any[transport(F) for F in selection.pieces[child]]
            groups = (selected,)
        end
        fixed = _gse_state_coframe(problem, opened[1], child, up[1], fixed_link)
        frame, completed[child] = _gse_installed(
            _gse_orient(fixed, !isdual(problem.original[child])),
            (groups..., opened[2:end]), _gse_declared(problem, child, false),
            limit(child, false); atol, rtol)
        selection_errors[child] = missed(selected, frame)
        embedding_errors[child] = norm(opened[1] - frame * (frame' * opened[1]))
        tensors[n] = _gse_uncoframe(frame, problem.canonical[1][n], t, child)
        if selection.upward
            projected = Any[_gse_push(selection.frames[child], frame' * F)
                            for F in whole]
        else
            above = frame' * transport(selection.coframes[child])
        end
        fixed_link = frame' * fixed
        down = Any[_gse_push(problem.canonical[i][child], frame' * opened[i])
                   for i in vectors]
    end
    tensors[target] = _gse_lift(down[1], up[1], t, target)
    return (; state=TTNS(t, tensors, target), completed, embedding_errors,
            selection_errors)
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
