"""An old-first column frame, its two injections, and the residual factorization."""
struct BUGFrameUnion{A<:AbstractTensorMap,C<:AbstractTensorMap,
                     E<:AbstractTensorMap,F<:AbstractTensorMap,R<:Real}
    frame::A
    complement::C
    old_embedding::E
    new_embedding::E
    factor::F
    error::R
end

"""Apply ordered flat-leg maps, skipping `nothing` entries and untouched trailing legs."""
function bug_transform_legs(A::AbstractTensorMap, maps)
    for (slot, C) in enumerate(maps)
        C === nothing || (A = transform_leg(A, C, slot))
    end
    return A
end

"""Move one flat leg to the domain, retaining all other legs in flat order."""
function bug_leg_frame(A::AbstractTensorMap, slot::Int)
    return permute(A, (Backend._others(numind(A), slot), (slot,)))
end

"""Undo the leg permutation using the original tensor's flat-leg layout."""
function bug_restore_leg_frame(A::AbstractTensorMap, prototype::AbstractTensorMap, slot::Int)
    return permute(A, Backend._restore_perm(numind(prototype), numout(prototype), slot))
end

"""
    bug_prolongate_leg(factor, frame, prototype, slot)

Prolong `factor :: N ← Co` with the complementary column frame whose domain is
`dual(Co)`. The resulting core has `N` at child slot `slot`. Native linear
transpose (not adjoint) and the inverse leg permutation implement the planar
composition, including the graded fusion signs.
"""
function bug_prolongate_leg(
        factor::AbstractTensorMap, frame::AbstractTensorMap,
        prototype::AbstractTensorMap, slot::Int)
    return bug_restore_leg_frame(frame * transpose(factor), prototype, slot)
end

function _bug_remove_frame(X::AbstractTensorMap, retained::AbstractTensorMap)
    for _ in 1:2
        X = X - retained * (retained' * X)
    end
    return X
end

function _bug_residual_factors(
        retained::AbstractTensorMap{T,S,N,1},
        candidate::AbstractTensorMap{T,S,N,1}, atol::Real) where {T,S,N}
    codomain(retained) == codomain(candidate) ||
        throw(SpaceMismatch("BUG retained and candidate column spaces differ"))
    atol >= 0 || throw(ArgumentError("BUG residual threshold must be nonnegative"))
    residual = _bug_remove_frame(candidate, retained)
    all(B -> all(isfinite, last(B)), blocks(residual)) ||
        throw(ArgumentError("BUG residual contains non-finite entries"))
    old = only(domain(retained))
    ambient = fuse(codomain(candidate))
    columns = only(domain(candidate))
    # Reveal rank in each sector, subject to available orthogonal row space.
    # The frame is never weighted by the coefficients of the current state.
    U, values, _ = svd_compact(residual)
    multiplicities = (
        (isdual(old) ? dual(q) : q) =>
            min(dim(ambient, q) - dim(old, q), dim(columns, q),
                count(s -> s > atol, diag(B)))
        for (q, B) in blocks(values)
    )
    new = S(multiplicities; dual=isdual(old))
    basis = zeros(T, codomain(retained) ← new)
    for (q, B) in blocks(basis)
        copyto!(B, view(block(U, q), :, 1:size(B, 2)))
    end
    if dim(new) > 0
        # Left singular vectors of very small residuals can still carry old
        # directions. Reorthogonalize the vectors themselves before thin QR.
        basis, _ = qr_compact(_bug_remove_frame(basis, retained))
        if isdual(only(domain(basis))) != isdual(old)
            basis = flip(basis, numind(basis))
        end
    end
    factor = basis' * residual
    return basis, factor, norm(residual - basis * factor)
end

function _bug_frame_union(retained, complement, factor, error)
    old, new = only(domain(retained)), only(domain(complement))
    O, J = _direct_sum_embeddings(scalartype(retained), [old, new])
    frame = iszero(dim(new)) ? retained : catdomain(retained, complement)
    return BUGFrameUnion(frame, complement, O, J, factor, error)
end

"""
    bug_enlarge_frame(retained, candidate; atol)

Retain every column of the isometric TensorMap `retained` exactly. Factor the
twice-projected candidate residual, with at most the candidate width per sector.
The result's `factor` is extracted from that residual, not the endpoint.
`error` is the norm of the residual left after reconstruction.
"""
function bug_enlarge_frame(
        retained::AbstractTensorMap, candidate::AbstractTensorMap; atol::Real)
    complement, factor, error = _bug_residual_factors(retained, candidate, atol)
    return _bug_frame_union(retained, complement, factor, error)
end

"""
    BUGStructuredCore(base, singles, old_embeddings, new_embeddings)

`base` uses only retained child spaces. `singles[i]` uses the new-only space
at child `i` and the retained spaces elsewhere, or is `nothing`. The matching
injections map these subspaces into the corresponding enlarged child spaces.
Trailing physical and outgoing legs are fixed. Multi-new combinations have
no stored block.
"""
struct BUGStructuredCore{A<:AbstractTensorMap,
                         C<:Union{Tuple,AbstractVector},
                         O<:Union{Tuple,AbstractVector},
                         J<:Union{Tuple,AbstractVector}}
    base::A
    singles::C
    old_embeddings::O
    new_embeddings::J
end

struct BUGCoreMemoryError <: Exception
    required_bytes::Int
    limit_bytes::Int
end

function Base.showerror(io::IO, e::BUGCoreMemoryError)
    print(io, "BUG structured core needs ", e.required_bytes,
          " bytes, exceeding the limit of ", e.limit_bytes, " bytes")
end

function _bug_admit_core(elements::Integer, ::Type{T}, max_bytes::Int) where {T}
    bytes = elements * sizeof(T)
    bytes <= max_bytes ||
        throw(BUGCoreMemoryError(Int(min(bytes, typemax(Int))), max_bytes))
    return nothing
end

function _bug_storage_elements(W)
    # Guard the formal product before TensorKit builds its Int-indexed layout.
    upper = prod(V -> big(dim(V)), (codomain(W)..., domain(W)...); init=big(1))
    return upper > typemax(Int) ? upper : widen(dim(W))
end

function _bug_core_codomain(core::BUGStructuredCore)
    spaces = ntuple(numout(core.base)) do slot
        if slot <= length(core.old_embeddings)
            return only(codomain(core.old_embeddings[slot]))
        end
        return space(core.base, slot)
    end
    return ProductSpace{spacetype(core.base)}(spaces)
end

function _bug_assemble_blocks(core::BUGStructuredCore, parts, target)
    T = scalartype(core.base)
    result = zeros(T, target)
    for (i, A) in enumerate(parts)
        A === nothing && continue
        maps = ntuple(length(core.old_embeddings)) do slot
            return slot == i - 1 ? core.new_embeddings[slot] : core.old_embeddings[slot]
        end
        axpy!(one(T), bug_transform_legs(A, maps), result)
    end
    return result
end

"""
    bug_materialize_core(core; max_bytes)

Install an explicitly admitted local root core. Only the stored blocks are
expanded, one at a time, into the final TensorKit coordinate layout.
"""
function bug_materialize_core(core::BUGStructuredCore; max_bytes::Int)
    target = _bug_core_codomain(core) ← domain(core.base)
    # The destination and one embedding pass (input, output, and permutations).
    _bug_admit_core(5 * _bug_storage_elements(target), scalartype(core.base), max_bytes)
    return _bug_assemble_blocks(core, (core.base, core.singles...), target)
end

function _bug_pack_rows!(
        packed::AbstractTensorMap, A::AbstractTensorMap,
        offsets::Dict{Q,Int}) where {Q}
    for (q, B) in blocks(A)
        offset = offsets[q]
        copyto!(view(block(packed, q), offset .+ axes(B, 1), :), B)
    end
    return packed
end

function _bug_unpack_rows(
        packed::AbstractTensorMap, prototype::AbstractTensorMap,
        offsets::Dict{Q,Int}) where {Q}
    result = zeros(scalartype(packed), codomain(prototype) ← domain(packed))
    for (q, B) in blocks(result)
        offset = offsets[q]
        copyto!(B, view(block(packed, q), offset .+ axes(B, 1), :))
    end
    return result
end

function _bug_row_offsets(parts, ::Type{Q}) where {Q}
    totals = Dict{Q,Int}()
    return map(parts) do A
        offsets = Dict{Q,Int}()
        A === nothing && return offsets
        fused = fuse(codomain(A))
        for q in sectors(fused)
            offsets[q] = get(totals, q, 0)
            totals[q] = offsets[q] + dim(fused, q)
        end
        return offsets
    end
end

"""
    bug_enlarge_frame(retained, core::BUGStructuredCore; atol, max_bytes)

The retained frame is in the original all-retained child coordinates.
Factor only the union of the all-retained and single-new supports, which are
orthogonal. The returned frame and complement use the enlarged child
coordinates. Only the final local TensorMaps are expanded to those coordinates,
after a separate memory admission.
"""
function bug_enlarge_frame(
        retained::AbstractTensorMap, core::BUGStructuredCore;
        atol::Real, max_bytes::Int)
    codomain(retained) == codomain(core.base) ||
        throw(SpaceMismatch("BUG retained frame must use the structured core's base coordinates"))
    parts = (core.base, core.singles...)
    ambient = foldl(⊕, (fuse(codomain(A)) for A in parts if A !== nothing))
    T = scalartype(retained)
    old = only(domain(retained))
    candidate = only(domain(core.base))
    packed_retained_space = ambient ← old
    packed_trial_space = ambient ← candidate
    compact = _bug_storage_elements(packed_retained_space) +
        8 * _bug_storage_elements(packed_trial_space)
    _bug_admit_core(compact, T, max_bytes)
    offsets = _bug_row_offsets(parts, sectortype(spacetype(retained)))
    packed_retained = zeros(T, packed_retained_space)
    _bug_pack_rows!(packed_retained, retained, first(offsets))
    packed_trial = zeros(T, packed_trial_space)
    for (A, offset) in zip(parts, offsets)
        A === nothing || _bug_pack_rows!(packed_trial, A, offset)
    end
    complement, factor, error = _bug_residual_factors(packed_retained, packed_trial, atol)
    new = only(domain(complement))
    full = _bug_core_codomain(core)
    target = full ← new
    output = 3 * _bug_storage_elements(full ← old) +
        6 * _bug_storage_elements(target) +
        _bug_storage_elements((old ⊕ new) ← (old ⊕ new))
    _bug_admit_core(compact + output, T, max_bytes)
    local_retained = bug_transform_legs(retained, core.old_embeddings)
    local_complement = if iszero(dim(new))
        zeros(T, target)
    else
        local_parts = map(parts, offsets) do A, offset
            A === nothing ? nothing : _bug_unpack_rows(complement, A, offset)
        end
        _bug_assemble_blocks(core, local_parts, target)
    end
    return _bug_frame_union(local_retained, local_complement, factor, error)
end

"""Truncation decision for one child edge, including sector-wise discarded values."""
struct BUGTruncationEdge{Q,R<:Real}
    child::Int
    before_rank::Int
    retained_rank::Int
    tails::Vector{Pair{Q,Vector{R}}}
    discarded_norm::R
    disposition::Symbol
end

"""Results of the separate hierarchical compression and its total 2-norm bound."""
struct BUGTruncationReport{Q,R<:Real}
    policy::TruncationScheme
    edges::Vector{BUGTruncationEdge{Q,R}}
    discarded_bound::R
end

"""
Fused space of every leg of `W` except codomain leg `k`: the row space available
to a QR that opens leg `k`. Its sector `dual(q)` carries sector `q` of that leg.
"""
function _structural_corange(W, k::Int)
    cod, dom = codomain(W), domain(W)
    S = spacetype(W)
    others = (
        (cod[j] for j in 1:length(cod) if j != k)...,
        (dual(dom[j]) for j in 1:length(dom))...,
    )
    return isempty(others) ? oneunit(S) : fuse(ProductSpace{S}(others))
end

function _bug_edge_needs_squeeze(A::AbstractTensorMap, k::Int)
    other_fused = _structural_corange(A, k)
    leg_dom = dual(codomain(A)[k])
    return any(q -> dim(other_fused, q) < dim(leg_dom, q), sectors(leg_dom))
end

"""
    bug_truncate!(ψ, policy)

Compress a staged, root-centered state with the normal root-to-leaf SVD
sweep, then restore its root center. After truncating all children of a node,
any earlier sibling whose declared rank now exceeds its narrowed complementary
space (for example on physical-less branching nodes) is losslessly squeezed via
exact thin QR so the returned TTNS satisfies BUG co-range sufficiency on every
edge. The caller commits only after success.
"""
function bug_truncate!(ψ::TTNS, policy::TruncationScheme)
    t = topology(ψ)
    center(ψ) == t.root ||
        throw(ArgumentError("BUG hierarchical truncation requires the root center"))
    Q = sectortype(spacetype(ψ))
    R = real(eltype(ψ))
    reports = BUGTruncationEdge{Q,R}[]
    report_index = zeros(Int, nnodes(t))

    function update_report_rank!(m::Int)
        idx = report_index[m]
        idx == 0 && return nothing
        edge = reports[idx]
        after_rank = dim(virtualspace(ψ, m))
        if after_rank != edge.retained_rank
            reports[idx] = BUGTruncationEdge(
                m, edge.before_rank, after_rank, edge.tails,
                edge.discarded_norm,
                edge.disposition == :none ? :structural : edge.disposition)
        end
        return nothing
    end

    function squeeze!(n::Int)
        changed = true
        while changed
            changed = false
            for (slot, m) in enumerate(t.children[n])
                _bug_edge_needs_squeeze(ψ.tensors[n], slot) || continue
                changed = true
                _move_center_edge!(ψ, m, nothing)
                rank_after_down = dim(virtualspace(ψ, m))
                update_report_rank!(m)
                squeeze!(m)
                _move_center_edge!(ψ, n, nothing)
                update_report_rank!(m)
                if dim(virtualspace(ψ, m)) < rank_after_down &&
                        any(s -> _bug_edge_needs_squeeze(ψ.tensors[m], s), 1:nchildren(t, m))
                    _move_center_edge!(ψ, m, nothing)
                    squeeze!(m)
                    _move_center_edge!(ψ, n, nothing)
                    update_report_rank!(m)
                end
            end
        end
        return nothing
    end

    function descend!(n::Int)
        for (slot, m) in enumerate(t.children[n])
            before_rank = dim(virtualspace(ψ, m))
            basis, link, result = svd_factor_leg_report(ψ.tensors[n], slot, policy)
            ψ.tensors[n] = basis
            ψ.tensors[m] = ψ.tensors[m] * pivotal_link(transpose(link))
            ψ.center = m
            index = length(reports) + 1
            report_index[m] = index
            retained_rank = dim(virtualspace(ψ, m))
            disposition = result.disposition == :none && retained_rank < before_rank ?
                :structural : result.disposition
            push!(reports, BUGTruncationEdge(
                m, before_rank, retained_rank, result.tails,
                R(result.discarded_norm), disposition))
            descend!(m)
            _move_center_edge!(ψ, n, nothing)
            update_report_rank!(m)
        end
        squeeze!(n)
        return nothing
    end
    descend!(t.root)
    total = sum(edge -> edge.discarded_norm, reports; init=zero(R))
    return BUGTruncationReport(policy, reports, total)
end
