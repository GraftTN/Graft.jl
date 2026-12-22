"""
    ZipOperator(H::TTNO; memory_cap_bytes::Int)

Prepare a read-only copy of `H` by tree QR with both physical legs on
the row side. For an m-by-n local unfolding, rank-reveal its QR link
by sector after normalizing each nonzero column to unit norm. Discard
singular values of this scaled link `B` below
`max(m,n) * eps(real(T)) * norm(B)` (and exact zeros). Project the
original link, not `B`: an arbitrarily small channel can have a large
coefficient at its parent.

Reuse the result for every action in one fixed-H build. The caller keeps
the original gauge. `storage_bytes` is the retained payload; `peak_bytes`
estimates peak storage during preparation, not process RSS. `dropped_channels`
counts removed bond dimensions across edges, including structural zeros.
`dropped_norm` measures the absolute Frobenius norm of the difference
between the original and prepared operators, up to factorization roundoff.
"""
struct ZipOperator{S<:ElementarySpace,T<:Number}
    operator::TTNO{S,T}
    storage_bytes::Int
    peak_bytes::Int
    dropped_channels::Int
    dropped_norm::Float64

    function ZipOperator(H::TTNO{S,T}; memory_cap_bytes::Int) where {S,T}
        t = topology(H)
        stored = sum(_zip_bytes, H.tensors)
        peak = _zip_admit(t, t.root, :operator_copy, stored, memory_cap_bytes)
        work = TTNO(t, copy.(H.tensors); ishermitian=ishermitian(H))
        dropped_channels = 0
        for n in postorder(t)
            n == t.root && continue
            p = t.parent[n]
            # Unfold, thin QR, restore, and absorb the link into the parent.
            scratch = 6 * _zip_bytes(work[n]) + 3 * _zip_bytes(work[p])
            peak = max(peak, _zip_admit(t, n, :operator_qr,
                                         stored + scratch, memory_cap_bytes))
            original = work[n]
            A = _compression_unfold(original)
            Q, link = left_orth(A; alg=:qr)
            # Equilibrate only for rank selection. Each column belongs to
            # one sector, so no charge or multiplicity channels are mixed.
            scratch = 3 * _zip_bytes(A) + 11 * _zip_bytes(link)
            peak = max(peak, _zip_admit(t, n, :operator_svd,
                                         stored + scratch, memory_cap_bytes))
            scaled = copy(link)
            for (_, block_) in blocks(scaled), column in eachcol(block_)
                scale = norm(column)
                iszero(scale) || (column ./= scale)
            end
            tolerance = _zip_rank_tolerance(A, norm(scaled))
            U, _, _, _ = split_svd_with_error(scaled, _numerical_zero_scheme(Float64(tolerance)))
            if dim(domain(U)) < dim(domain(Q))
                Q = Q * U
                link = adjoint(U) * link
            end
            dropped_channels += dim(domain(A)) - dim(domain(Q))
            work.tensors[n] = _restore_compression_unfold(Q, original)
            # Preserve the raw sandwich when QR turns a dual TTNO edge
            # primal. The bend belongs on the detached link exactly once.
            _absorb_compression_factor!(work, n, pivotal_link(link))
        end
        storage = Int(sum(_zip_bytes, work.tensors))
        dropped_norm, comparison_peak = _zip_operator_difference(H, work, storage, memory_cap_bytes)
        return new{S,T}(work, storage, max(peak, comparison_peak), dropped_channels, dropped_norm)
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

function Base.showerror(io::IO, e::ZipMemoryError)
    print(io, "tree operation at ", e.node, " (", e.stage, ") requires ",
          e.requested_bytes, " bytes, exceeding memory_cap_bytes=", e.memory_cap_bytes)
end

_zip_bytes(A::AbstractTensorMap) = widen(dim(space(A))) * sizeof(scalartype(A))

function _zip_admit(t::TreeTopology, n::Int, stage::Symbol, bytes::Integer, cap::Int)
    bytes <= cap || throw(ZipMemoryError(nodeid(t, n), stage, big(bytes), cap))
    return Int(bytes)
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

# A zip owns these buffers, not the input trees. Keep liveness separate from
# high-water marks: a released child transfer must not tax the next subtree.
Base.@kwdef mutable struct _ZipBudget
    cap::Int
    peak::Int = 0
    panel::Int = 0
    factorization::Int = 0
    transfer_peak::Int = 0
    transfers::Int = 0
    aligned::Int = 0
    output::Int = 0
    grams::Int = 0
end

_zip_live(b::_ZipBudget) = b.aligned + b.output + b.transfers + b.grams

function _zip_reserve!(b::_ZipBudget, t, n, stage, extra)
    live = _zip_admit(t, n, stage, _zip_live(b) + extra, b.cap)
    b.peak = max(b.peak, live)
    return nothing
end

function _zip_sources(sources, b, gram)
    isempty(sources) && throw(ArgumentError("zip_compress requires at least one source"))
    active = findall(term -> !iszero(first(term)), sources)
    actions = count(i -> sources[i][2] !== nothing, active)
    actions <= 1 || throw(ArgumentError(
        "zip_compress supports at most one nonzero operator-bearing term, got $actions"))
    if gram !== nothing
        actions == 0 || throw(ArgumentError("zip_compress: gram requires a state-only sum"))
        size(gram) == (length(sources), length(sources)) ||
            throw(DimensionMismatch("zip_compress: gram must match the original source order"))
    end
    reference = sources[isempty(active) ? 1 : first(active)][3]
    t, T = topology(reference), eltype(reference)
    aligned = IdDict{typeof(reference),typeof(reference)}()
    terms = map(Tuple(active)) do i
        coeff, op, x = sources[i]
        T <: Real && !isreal(coeff) && throw(ArgumentError(
            "zip_compress: complex coefficient at source $i requires a complex state"))
        typeof(x) === typeof(reference) && topology(x) == t && x.hasphys == reference.hasphys ||
            throw(ArgumentError("zip_compress: incompatible source type, topology or layout"))
        _check_exact_combination_spaces(reference, x)
        if op !== nothing
            H = op.operator
            topology(H) == t && H.hasphys == x.hasphys && spacetype(H) == spacetype(x) ||
                throw(ArgumentError("zip_compress: incompatible operator topology or layout"))
            promote_type(T, eltype(H)) == T ||
                throw(ArgumentError("zip_compress: operator would promote the state scalar type"))
            for n in 1:nnodes(t)
                hasphys(x, n) || continue
                physspace(x, n) == space(H[n], physleg(H, n)) ||
                    throw(SpaceMismatch("zip_compress: physical space at $(nodeid(t, n))"))
            end
        end
        state = get!(aligned, x) do
            # QR converts dual state edges to the same primal channels as
            # the action fusion. Its pivotal_link carries the bend exactly once.
            if center(x) == t.root && all(n -> n == t.root || !isdual(virtualspace(x, n)),
                                           1:nnodes(t))
                return x
            end
            stored = sum(_zip_bytes, x.tensors)
            _zip_reserve!(b, t, t.root, :source_copy, stored)
            for (n, p) in edges(t)
                _zip_reserve!(b, t, n, :source_qr,
                              stored + 6 * _zip_bytes(x[n]) + 3 * _zip_bytes(x[p]))
            end
            y = _canonicalize_apply!(copy(x), t.root)
            b.aligned += Int(sum(_zip_bytes, y.tensors))
            return y
        end
        return (convert(T, coeff), op, state)
    end
    active_gram = gram === nothing ? nothing : view(gram, active, active)
    return reference, terms, active_gram
end

function _zip_raw_space((_, op, x)::ZipSource, n::Int)
    V = virtualspace(x, n)
    return op === nothing ? V : fuse(V ⊗ virtualspace(op.operator, n))
end

# Leave both raw parent wires open. In the coupled sector blocks, packing
# these columns into fuse(V ⊗ W) is the identity unitary of _edge_fusion;
# no quadratic-sized matrix of that unitary is needed.
function _zip_local_map(term, n, incoming, plans, budget, panel_bytes)
    _, op, x = term
    t = topology(x)
    K, hp = nchildren(t, n), hasphys(x, n)
    K == 0 && op === nothing && return x[n]
    rows = K + hp
    a = collect(1:K)
    labels = Vector{Int}[a]
    operands = AbstractTensorMap[x[n]]
    for k in 1:K
        push!(labels, op === nothing ? [-k, k] : [-k, k, K + k])
        push!(operands, incoming[k])
    end
    if op === nothing
        hp && push!(a, -rows)
        push!(a, -rows - 1)
    else
        H = op.operator
        W = H[n]
        w = collect((K + 1):(2K))
        if hp
            pin = 2K + 1
            push!(a, pin)
            push!(w, -rows, pin)
            if isdual(space(W, K + 1))
                _zip_reserve!(budget, t, n, :physical_twist, panel_bytes + _zip_bytes(W))
                W = twist(W, K + 1)
            end
        end
        push!(a, -rows - 1)
        push!(w, -rows - 2)
        push!(labels, w)
        push!(operands, W)
    end
    # The deterministic left fold connects child bridges to the state
    # before W, including at a junction with no physical wire.
    nraw = op === nothing ? 1 : 2
    spec = Planning.ContractionSpec(labels, falses(length(labels)), rows + nraw,
                                    (rows, nraw))
    args = Tuple(operands)
    plan, _ = Planning.get_or_plan!(plans, :tree_zip, spec, args, eltype(x); optimize=false)
    _zip_reserve!(budget, t, n, :local_contraction, panel_bytes + ceil(BigInt, plan.live_peak_bytes))
    return Planning.execute(plan, args)
end

function _zip_panel(maps, raw, ::Type{T}) where {T}
    panel = zeros(T, codomain(first(maps)) ← foldl(⊕, raw))
    for (q, B) in blocks(panel)
        offset = 0
        for (M, V) in zip(maps, raw)
            width = dim(V, q)
            width > 0 && copyto!(view(B, :, (offset + 1):(offset + width)), block(M, q))
            offset += width
        end
    end
    return panel
end

# Place the two actual operators in a common isometric subtree basis. Only
# the two unweighted links at a cut survive; subtract at the root, never
# via a difference of squared norms or a sum of gauge-dependent SVD tails.
function _zip_operator_difference(H::TTNO{S,T}, prepared::TTNO{S,T}, storage, cap) where {S,T}
    t = topology(H)
    nnodes(t) == 1 && return 0.0, storage
    links = Dict{Int,NTuple{2,AbstractTensorMap{T,S,1,1}}}()
    live = peak = storage
    for n in postorder(t)
        A, B = H[n], prepared[n]
        # Bound every partial absorption as well as the joint panel, its
        # unfoldings, thin QR and outgoing links before allocating them.
        rows = hasphys(H, n) ? big(dim(space(A, physleg(H, n))))^2 : big(1)
        for c in t.children[n]
            rows *= max(dim(virtualspace(H, c)), dim(codomain(links[c][1])))
        end
        width = big(dim(virtualspace(H, n))) + dim(virtualspace(prepared, n))
        scratch = 8 * rows * width * sizeof(T)
        peak = max(peak, _zip_admit(t, n, :operator_difference, live + scratch, cap))
        for (slot, c) in pairs(t.children[n])
            left, right = pop!(links, c)
            A = absorb_on_leg(A, pivotal_link(left), slot)
            B = absorb_on_leg(B, pivotal_link(right), slot)
            live -= Int(_zip_bytes(left) + _zip_bytes(right))
        end
        n == t.root && return Float64(norm(A - B)), peak
        X, Y = _compression_unfold(A), _compression_unfold(B)
        panel = _zip_panel((X, Y), (fuse(domain(X)), fuse(domain(Y))), T)
        Q, _ = left_orth(panel; alg=:qr)
        # Project separately to retain the original domain arrows. Dual
        # links are bent on absorption, just as in gauge preparation.
        pair = (adjoint(Q) * X, adjoint(Q) * Y)
        links[n] = pair
        live += Int(sum(_zip_bytes, pair))
    end
end

function _zip_root(maps, terms, reference)
    t, T = topology(reference), eltype(reference)
    root = zeros(T, codomain(first(maps)) ← virtualspace(reference, t.root))
    for (q, B) in blocks(root), (M, (coeff, _, _)) in zip(maps, terms)
        axpy!(coeff, block(M, q), B)
    end
    return root
end

_zip_rank_tolerance(A, scale) =
    max(dim(codomain(A)), dim(domain(A))) * eps(real(scalartype(A))) * scale

# A structural dimension bound often settles this without an SVD. For a
# wider panel, distinguish numerical null columns (e.g. duplicate sources)
# from a resolved tail. Only the latter needs the exterior-weighted SVD.
function _zip_direct_span(panel, cap)
    if min(dim(codomain(panel)), dim(domain(panel))) <= cap
        return first(left_orth(panel; alg=:qr))
    end
    U, _, _, tail = split_svd_with_error(panel, TruncationScheme(; maxdim=cap))
    return tail <= _zip_rank_tolerance(panel, norm(panel)) ? U : nothing
end

function _zip_weighted_span(panel, G, cap, n, t)
    T = scalartype(panel)
    scale = norm(G)
    resolution = eps(real(T)) * max(dim(domain(G)), 1) * scale
    # G is consumed at this cut. Replace it blockwise with R, not sqrt(G)
    # times its adjoint: only the left singular space of M*R is needed.
    for (q, B) in blocks(G)
        λ, V = eigen!(Hermitian(Matrix(B)))
        minimum(λ) >= -resolution || throw(ArgumentError(
            "tree zip: indefinite exterior Gram at $(nodeid(t, n)), sector $q"))
        B .= V .* transpose(sqrt.(max.(λ, zero(real(T)))))
    end
    U, _, _, tail = split_svd_with_error(panel * G, TruncationScheme(; maxdim=cap))
    unresolved = abs2(tail) <= resolution * abs2(norm(panel))
    return U, unresolved ? nothing : Float64(tail), unresolved
end

function _zip_candidates(terms, t, order, cap)
    candidates = Int[]
    upper = zeros(Int, nnodes(t))
    x = first(terms)[3]
    for n in order
        n == t.root && continue
        rows = big(hasphys(x, n) ? dim(physspace(x, n)) : 1)
        for c in t.children[n]
            rows *= upper[c]
        end
        columns = sum(s -> big(dim(_zip_raw_space(s, n))), terms)
        min(rows, columns) > cap && push!(candidates, n)
        upper[n] = min(rows, columns, cap)
    end
    return candidates
end

function _zip_metrics!(b, metrics, terms, children, gram, held)
    baseline = _zip_live(b) + held
    data = try
        metrics(terms, children; memory_cap_bytes=b.cap - baseline, gram)
    catch e
        e isa ZipMemoryError || rethrow()
        # The provider sees only the remaining workspace. Express its
        # refusal in the caller's units, including the still-live zip.
        rethrow(ZipMemoryError(e.node, e.stage, baseline + e.requested_bytes, b.cap))
    end
    b.peak = max(b.peak, baseline + data.stats.peak)
    b.grams = data.stats.grams
    return data
end

function _zip_tree(reference::TTNS{S,T}, terms, cap, metrics, gram, b) where {S,T}
    t = topology(reference)
    order = postorder(t)
    candidates = isempty(terms) ? Int[] : _zip_candidates(terms, t, order, cap)
    data = nothing
    plans = Dict{Planning.PlanKey,Planning.ContractionPlan}()
    tensors = similar(reference.tensors)
    transfers = Dict{Int,Vector{AbstractTensorMap{T,S}}}()
    cuts = ZipCutReport[]
    for n in order
        children = t.children[n]
        rows = prod(c -> big(dim(domain(tensors[c]))), children; init=big(1))
        hasphys(reference, n) && (rows *= dim(physspace(reference, n)))
        if isempty(terms)
            # No active sources: use empty intermediate spaces, retaining
            # only the physical layout and root charge of the template.
            factors = (map(_ -> S(), children)...,)
            hasphys(reference, n) && (factors = (factors..., physspace(reference, n)))
            V = n == t.root ? virtualspace(reference, n) : S()
            _zip_reserve!(b, t, n, :zero_output, rows * dim(V) * sizeof(T))
            tensors[n] = zeros(T, ProductSpace{S}(factors) ← V)
            b.output += Int(_zip_bytes(tensors[n]))
            n == t.root || push!(cuts, ZipCutReport(n, 0, 0, 0, 0, false, nothing, false, 0.0))
            continue
        end
        raw = S[_zip_raw_space(s, n) for s in terms]
        columns = sum(V -> big(dim(V)), raw)
        bytes = rows * columns * sizeof(T)
        _zip_reserve!(b, t, n, :panel, 2 * bytes)
        b.panel = max(b.panel, Int(bytes))
        maps = AbstractTensorMap{T,S}[]
        for (i, term) in pairs(terms)
            incoming = [transfers[c][i] for c in children]
            push!(maps, _zip_local_map(term, n, incoming, plans, b, bytes))
        end
        for c in children
            b.transfers -= Int(sum(_zip_bytes, pop!(transfers, c)))
        end
        if n == t.root
            tensors[n] = _zip_root(maps, terms, reference)
            b.output += Int(_zip_bytes(tensors[n]))
            break
        end

        panel = _zip_panel(maps, raw, T)
        # Live maps + panel, compact factors, input copies and SVD workspace.
        scratch = 10 * bytes
        _zip_reserve!(b, t, n, :span, 2 * bytes + scratch)
        b.factorization = max(b.factorization, Int(scratch))
        U = _zip_direct_span(panel, cap)
        clipped = U === nothing
        tail, unresolved = nothing, false
        if clipped
            if data === nothing
                remaining = @view candidates[findfirst(==(n), candidates):end]
                data = _zip_metrics!(b, metrics, terms, remaining, gram, Int(2 * bytes))
            end
            G = pop!(data.grams, n)
            scratch += 6 * _zip_bytes(G)
            _zip_reserve!(b, t, n, :weighted_svd, 2 * bytes + scratch)
            b.factorization = max(b.factorization, Int(scratch))
            U, tail, unresolved = _zip_weighted_span(panel, G, cap, n, t)
            b.grams -= Int(_zip_bytes(G))
        elseif data !== nothing && haskey(data.grams, n)
            b.grams -= Int(_zip_bytes(pop!(data.grams, n)))
        end
        tensors[n] = U
        rank = dim(domain(U))
        b.output += Int(_zip_bytes(U))
        _zip_reserve!(b, t, n, :transfers, 2 * bytes + rank * columns * sizeof(T))
        outgoing = AbstractTensorMap{T,S}[adjoint(U) * M for M in maps]
        transfers[n] = outgoing
        b.transfers += Int(sum(_zip_bytes, outgoing))
        b.transfer_peak = max(b.transfer_peak, b.transfers)
        push!(cuts, ZipCutReport(n, Int(columns), rank, rank, Int(columns) - rank,
                                 clipped, tail, unresolved, 0.0))
    end
    if data === nothing
        data = _zip_metrics!(b, metrics, terms, Int[], gram, 0)
    end
    return TTNS(t, tensors, t.root), cuts, data
end

function _zip_finish!(out, cuts, data, b, trunc)
    t = topology(out)
    zip_norm_sq = Float64(abs2(norm(out)))
    target = data.target_norm_sq
    loss = target === nothing ? nothing : target - zip_norm_sq
    # The independently contracted Gram and the chain of QR/SVD projections
    # both contribute to the uncertainty in this difference of squared norms.
    floor = data.floor + 64 * nnodes(t) * eps(real(eltype(out))) * zip_norm_sq
    loss !== nothing && loss < -floor && throw(ArgumentError(
        "zip_compress: negative squared zip loss beyond roundoff " *
        "(target_norm_sq=$target, zip_norm_sq=$zip_norm_sq, floor=$floor)"))
    # With no active terms both norms are exactly zero. In contrast, a
    # measured zero from interfering terms is subject to cancellation.
    unresolved = loss !== nothing && (data.target_unresolved || !iszero(target)) &&
                 abs(loss) <= floor
    unresolved && (loss = nothing)
    residual = loss === nothing ? nothing : sqrt(loss)
    # Every downward SVD and return QR can only shrink the edge. Bound
    # their workspace on the original staged shapes, prior to the sweep.
    b.aligned = 0
    for (n, p) in edges(t)
        scratch = 10 * (_zip_bytes(out[p]) + _zip_bytes(out[n]))
        _zip_reserve!(b, t, n, :canonical_sweep, scratch)
        b.factorization = max(b.factorization, Int(scratch))
    end
    discarded = zeros(Float64, nnodes(t))
    bound = _truncate_sweep!(out, trunc, nothing, discarded)
    for (i, cut) in pairs(cuts)
        n = cut.child
        cuts[i] = ZipCutReport(n, cut.raw_channels, cut.zip_rank, dim(virtualspace(out, n)),
            cut.discarded_raw_channels, cut.range_clipped, cut.weighted_tail_norm,
            cut.tail_unresolved, discarded[n])
    end
    return bound, zip_norm_sq, loss, residual, unresolved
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
    1 <= trunc.maxdim <= zip_maxdim || throw(ArgumentError(
        "zip_compress requires zip_maxdim >= trunc.maxdim >= 1, got $zip_maxdim and $(trunc.maxdim)"))
    b = _ZipBudget(; cap=memory_cap_bytes)
    reference, terms, active_gram = _zip_sources(sources, b, gram)
    out, cuts, data = _zip_tree(reference, terms, zip_maxdim, metrics, active_gram, b)
    aligned = b.aligned
    terms = nothing
    bound, zip_norm_sq, loss, residual, unresolved = _zip_finish!(out, cuts, data, b, trunc)
    m = data.stats
    memory = ZipMemoryEstimate(b.cap, b.peak, b.panel, m.sibling_peak, m.exterior_peak,
        m.double_peak, b.factorization, b.transfer_peak, aligned, b.output)
    return out, ZipReport(cuts, data.target_norm_sq, data.target_unresolved, zip_norm_sq,
        loss, residual, unresolved, bound, m.up, m.down, data.seconds, memory)
end
