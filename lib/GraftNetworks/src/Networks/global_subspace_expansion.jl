"""
    global_subspace_expand!(psi, ancillaries;
                            target=topology(psi).root,
                            trunc=TruncationScheme(maxdim=100),
                            max_add=8, atol=1e-12, rtol=1e-10,
                            reverse=false) -> (psi, report)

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
`trunc.maxdim`. Only state columns with nonzero weight, or lying in frames that
the input gauge defines, count as `B`. The remaining declared rank is filled
from the ancillaries first and does not count toward `max_add`.

The selected ranks are then reduced to the largest profile that fits the row
spaces at both ends of every edge, and frames pointing to `target` are
installed. A frame at the selecting end keeps the selected directions,
re-expressed in the installed neighbouring bonds, weakest dropped first. A frame
at the opposite end takes its directions from the ancillaries projected onto
the selected ones. Ranks for which no direction is left are given up and the
fit is repeated. The rank of the input is never reduced: an input whose own
bonds do not fit raises an `ArgumentError`.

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
  installation sweeps.
"""
function global_subspace_expand!(
        psi::TTNS,
        ancillaries::AbstractVector{<:TTNS};
        target::Int=topology(psi).root,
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
    t = topology(psi)
    1 <= target <= nnodes(t) ||
        throw(ArgumentError("global_subspace_expand!: target is not a node"))
    _gse_check_sources(psi, ancillaries)
    _gse_check_rank_cap(psi, trunc)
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

_gse_floor(F) = 100 * eps(real(scalartype(F))) * norm(F)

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
        U, S, V, discarded = split_svd_with_error(
            A, TruncationScheme(; atol=Float64(_gse_floor(A))))
        gauge_errors[child] = discarded
        seed.tensors[child] = U
        seed.tensors[parent] = absorb_on_leg(
            seed.tensors[parent], pivotal_link(S * V), childslot(t, parent, child))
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

"State columns with nonzero weight."
function _gse_range(F)
    U, _, _ = split_svd(F, TruncationScheme(; atol=Float64(_gse_floor(F))))
    return U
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
`nothing`; and the largest candidate norm outside `basis`. Roundoff is removed
from each candidate relative to its own norm, so that a large one can neither
hide nor contaminate a small one.
"""
function _gse_complement(basis, candidates)
    parts = Any[]
    complement_norm = 0.0
    for F in candidates
        isfinite(norm(F)) ||
            throw(ArgumentError("global_subspace_expand!: non-finite source"))
        resolution = Float64(_gse_floor(F))
        residual = _bug_remove_frame(F, basis)
        complement_norm = max(complement_norm, Float64(norm(residual)))
        norm(residual) <= resolution && continue
        U, S, _ = split_svd(residual, TruncationScheme(; atol=resolution))
        dim(only(domain(U))) == 0 || push!(parts, _gse_orient(U * S, false))
    end
    isempty(parts) && return nothing, complement_norm
    U, S, _ = split_svd(
        reduce(catdomain, parts),
        TruncationScheme(; rtol=10 * eps(real(scalartype(basis)))))
    return (U, S), complement_norm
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
            sigma = diag(block(values, q))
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
    largest = maximum(maximum(diag(B); init=0.0) for (_, B) in blocks(values); init=0.0)
    return max(atol, rtol * Float64(largest))
end

"""
Provisional enlargement of the state frame `basis`. `declared(q)` is the input
rank in sector `q`: columns filling it are not additions. Returns the frame, the
new directions scaled by their singular values, and the complement norm.
"""
function _gse_provisional(basis, candidates, declared, room; trunc, atol, rtol)
    found, complement_norm = _gse_complement(basis, candidates)
    found === nothing && return basis, nothing, complement_norm
    U, values = found
    old = only(domain(basis))
    (filling, filling_weight), (rest, rest_weight) = _gse_split_columns(
        U, values, q -> max(declared(q) - dim(old, q), 0), _ -> typemax(Int), -1.0)
    scaled = filling * filling_weight
    frame = _gse_extend(basis, filling)
    if room > 0 && dim(only(domain(rest))) > 0
        chosen, chosen_weight, _ = split_svd(
            rest * rest_weight,
            TruncationScheme(; maxdim=room, atol=_gse_tolerance(values, atol, rtol),
                             discarded_weight=trunc.discarded_weight))
        frame = _gse_extend(frame, chosen)
        scaled = _gse_append(scaled, chosen * chosen_weight)
    end
    return frame, scaled, complement_norm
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
# `scaled[n]`: selected directions times singular values, as column frames.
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
    scaled = Vector{Any}(nothing, nodes)
    spaces = copy(problem.original)
    complement_norms = zeros(Float64, nodes)
    for n in postorder(t)
        n == t.root && continue
        lifted = [_gse_lift(state[n], maps, t, n)
                  for (state, maps) in zip(problem.canonical, up)]
        basis = _gse_orient(lifted[1], isdual(problem.original[n]))
        candidates = [lifted[i] * problem.weight[i][n] for i in 2:length(lifted)]
        frames[n], scaled[n], complement_norms[n] = _gse_provisional(
            basis, candidates, _gse_declared(problem, n, true),
            min(max_add, trunc.maxdim - dim(problem.original[n])); trunc, atol, rtol)
        spaces[n] = _gse_bond_space(problem, n, frames[n], true)
        foreach((maps, F) -> maps[n] = frames[n]' * F, up, lifted)
    end
    # The ancillaries projected onto all selected frames differ only here.
    projected = [_gse_lift(problem.canonical[i][t.root], up[i], t, t.root)
                 for i in 2:length(up)]
    return (; upward=true, spaces, complement_norms, frames, scaled, projected)
end

function _gse_select_parents(problem::_GSEProblem; trunc, max_add, atol, rtol)
    t = problem.topology
    nodes = nnodes(t)
    vectors = eachindex(problem.canonical)
    frames, up = _gse_joint_frames(problem)
    down = [Vector{Any}(nothing, nodes) for _ in vectors]
    coframes = Vector{Any}(nothing, nodes)
    scaled = Vector{Any}(nothing, nodes)
    fixed_link = Vector{Any}(nothing, nodes)
    spaces = copy(problem.original)
    complement_norms = zeros(Float64, nodes)
    foreach(i -> down[i][t.root] = problem.canonical[i][t.root], vectors)
    for n in Base.reverse(postorder(t)), child in t.children[n]
        opened = [_gse_coframe(_gse_lift(down[i][n], up[i], t, n; skip=child), t, child)
                  for i in vectors]
        fixed = _gse_state_coframe(problem, opened[1], child, up[1], fixed_link[n])
        basis = _gse_orient(fixed, !isdual(problem.original[child]))
        frame, scaled[child], complement_norms[child] = _gse_provisional(
            basis, opened[2:end], _gse_declared(problem, child, false),
            min(max_add, trunc.maxdim - dim(problem.original[child]));
            trunc, atol, rtol)
        spaces[child] = _gse_bond_space(problem, child, frame, false)
        coframes[child] = frame
        fixed_link[child] = frame' * fixed
        for i in vectors
            down[i][child] = _gse_push(problem.canonical[i][child], frame' * opened[i])
        end
    end
    return (; upward=false, spaces, complement_norms, frames, coframes, scaled, down)
end

"""
Exact joint bases, state first, of the subtrees that appear as siblings, with
the coordinates of every vector in them. A chain needs none.
"""
function _gse_joint_frames(problem::_GSEProblem)
    t = problem.topology
    nodes = nnodes(t)
    needed = falses(nodes)
    for n in Base.reverse(postorder(t))
        n == t.root && continue
        needed[n] = length(t.children[t.parent[n]]) > 1 || needed[t.parent[n]]
    end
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
then along the path from the root down. Selected directions come first, then
whatever else the full ancillaries offer.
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

    for n in postorder(t)
        n in path && continue
        lifted = [_gse_lift(problem.canonical[i][n], up[i], t, n) for i in vectors]
        selected = if selection.upward
            selection.scaled[n] === nothing ? Any[] :
                Any[_gse_lift(selection.scaled[n], provisional, t, n)]
        else
            Any[_gse_lift(selection.down[i][n], up[i], t, n) for i in vectors[2:end]]
        end
        remaining = Any[lifted[i] * problem.weight[i][n] for i in vectors[2:end]]
        frame, completed[n] = _gse_installed(
            _gse_orient(lifted[1], isdual(problem.original[n])),
            (selected, remaining), _gse_declared(problem, n, true), limit(n, true);
            atol, rtol)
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
        selected = if selection.upward
            Any[open_leg(A, provisional) for A in projected]
        else
            selection.scaled[child] === nothing ? Any[] :
                Any[transport(selection.scaled[child])]
        end
        fixed = _gse_state_coframe(problem, opened[1], child, up[1], fixed_link)
        frame, completed[child] = _gse_installed(
            _gse_orient(fixed, !isdual(problem.original[child])),
            (selected, opened[2:end]), _gse_declared(problem, child, false),
            limit(child, false); atol, rtol)
        embedding_errors[child] = norm(opened[1] - frame * (frame' * opened[1]))
        tensors[n] = _gse_uncoframe(frame, problem.canonical[1][n], t, child)
        if selection.upward
            projected = Any[_gse_push(selection.frames[child], frame' * F)
                            for F in selected]
        else
            above = frame' * transport(selection.coframes[child])
        end
        fixed_link = frame' * fixed
        down = Any[_gse_push(problem.canonical[i][child], frame' * opened[i])
                   for i in vectors]
    end
    tensors[target] = _gse_lift(down[1], up[1], t, target)
    return (; state=TTNS(t, tensors, target), completed, embedding_errors)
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
