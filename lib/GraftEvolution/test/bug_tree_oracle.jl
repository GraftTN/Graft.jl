import GraftEvolution
using GraftEvolution: BUGKrylov, ParallelBUG2V2
using GraftFoundation: TensorMap, TreeTopology, nnodes, nodeid, postorder, ⊗, ←, ℂ
using GraftNetworks: TTNS
using GraftSymbolic: OpSum, SiteOp, Term
using GraftTestUtils: dense_hamiltonian, to_dense
using GraftTTNOBuild: ttno_from_opsum
using LinearAlgebra: I, norm, qr, rank, svd
using Random: Xoshiro, randn
using Test

# Predeclared single-step gate. The imaginary step of a Hermitian field makes
# the reduced generator skew-Hermitian, so the norm-drift identity applies.
const _BUG_TREE_DZ = -0.13im
const _BUG_TREE_FRAME_ATOL = 1e-11
const _BUG_TREE_ATOL = 2e-10

function _bug_oracle_axes_matrix(y, dims, axes)
    order = vcat(axes, setdiff(eachindex(dims), axes))
    rearranged = permutedims(reshape(y, Tuple(dims)), order)
    return reshape(rearranged, prod(dims[axes]), :), order
end

function _bug_oracle_project(y, dims, axes, Q)
    M, order = _bug_oracle_axes_matrix(y, dims, axes)
    projected = reshape(Q * (Q' * M), Tuple(dims[order]))
    return vec(permutedims(projected, invperm(order)))
end

function _bug_oracle_product_frame(dims, extra_axis)
    # Every old frame has the product vector with first coordinate on every
    # physical mode. The null old column, when present, varies one mode only.
    Q = zeros(ComplexF64, prod(dims), extra_axis == 0 ? 1 : 2)
    Q[1, 1] = 1
    extra_axis == 0 || (Q[1 + prod(dims[1:extra_axis-1]), 2] = 1)
    return Q
end

function _bug_oracle_extend(Q, candidate)
    residual = candidate - Q * (Q' * candidate)
    residual -= Q * (Q' * residual)
    F = svd(residual)
    N = F.U[:, F.S .> _BUG_TREE_FRAME_ATOL]
    for _ in 1:2
        k = size(N, 2)
        k == 0 && break
        N = Matrix(qr(N - Q * (Q' * N)).Q)[:, 1:k]
    end
    return hcat(Q, N)
end

function _bug_oracle_embedding(dims, factors)
    order = vcat(first.(factors)...)
    # Julia flattens the first physical index fastest.
    maps = reduce(kron, reverse(last.(factors)))
    N = length(dims)
    ordered = reshape(maps, Tuple(dims[order])..., size(maps, 2))
    return reshape(permutedims(ordered, (invperm(order)..., N + 1)), prod(dims), :)
end

# Independent physical-space implementation of the Lean ambient semantics.
# Neither a production reduced map nor a production phase frame enters this
# oracle. Basis and co-range construction use support projectors; assembly
# adds ambient child residuals, without forming local T or Qhat coordinates.
function _bug_oracle_tree(t, dims, y, H, null_edge)
    nodes = 1:nnodes(t)
    subtree = [[n] for n in nodes]
    for n in postorder(t), c in t.children[n]
        append!(subtree[n], subtree[c])
    end
    sort!.(subtree)
    complement = [setdiff(nodes, subtree[n]) for n in nodes]
    oldB = [_bug_oracle_product_frame(dims[subtree[n]],
        n == null_edge ? findfirst(==(n), subtree[n]) : 0) for n in nodes]
    oldCo = [_bug_oracle_product_frame(dims[complement[n]],
        n == null_edge ? findfirst(==(t.root), complement[n]) : 0) for n in nodes]
    field = H * y

    B = similar(oldB)
    for n in postorder(t)
        n == t.root && continue
        projected = field
        for c in t.children[n]
            projected = _bug_oracle_project(projected, dims, subtree[c], B[c])
        end
        G, _ = _bug_oracle_axes_matrix(projected, dims, subtree[n])
        B[n] = _bug_oracle_extend(oldB[n], G * conj(oldCo[n]))
    end

    Co = similar(oldCo)
    full_co = ones(Int, nnodes(t))
    for n in nodes, c in t.children[n]
        projected = n == t.root ? field :
            _bug_oracle_project(field, dims, complement[n], Co[n])
        full_co[c] = dims[n] * (n == t.root ? 1 : size(Co[n], 2))
        for sibling in t.children[n]
            sibling == c && continue
            projected = _bug_oracle_project(projected, dims, subtree[sibling], B[sibling])
            full_co[c] *= size(B[sibling], 2)
        end
        G, _ = _bug_oracle_axes_matrix(projected, dims, complement[c])
        Co[c] = _bug_oracle_extend(oldCo[c], G * conj(oldB[c]))
    end

    assembled = Vector{Vector{ComplexF64}}(undef, nnodes(t))
    singles = similar(assembled)
    p = zeros(Int, nnodes(t))
    for n in postorder(t)
        factors = [([n], Matrix{ComplexF64}(I, dims[n], dims[n]))]
        append!(factors, [(subtree[c], B[c]) for c in t.children[n]])
        n == t.root || push!(factors, (complement[n], Co[n]))
        E = _bug_oracle_embedding(dims, factors)
        endpoint = E * (exp(_BUG_TREE_DZ * (E' * (H * E))) * (E' * y))
        for c in t.children[n]
            endpoint += singles[c]
        end
        assembled[n] = endpoint
        if n != t.root
            singles[n] = endpoint - _bug_oracle_project(endpoint, dims, subtree[n], B[n])
            R, _ = _bug_oracle_axes_matrix(singles[n], dims, subtree[n])
            p[n] = rank(R; atol=_BUG_TREE_FRAME_ATOL)
        end
    end
    widths = [(B=size(B[n], 2), Co=size(Co[n], 2), N=p[n], full_co=full_co[n])
              for n in nodes if n != t.root]
    return assembled[t.root], singles[t.children[t.root]], widths
end

@testset "BUG Variant 2 compressed co-range: independent unsaturated tree oracle" begin
    t = TreeTopology(:root, [:root => :mid, :root => :right, :root => :far,
                            :mid => :near, :mid => :bottom])
    dims = [2, 2, 3, 3, 3, 2]
    ranks = [1, 2, 1, 1, 1, 1]
    physical = Dict(nodeid(t, n) => ℂ^dims[n] for n in 1:nnodes(t))
    tensors = map(1:nnodes(t)) do n
        ds = vcat(ranks[t.children[n]], dims[n], ranks[n])
        values = zeros(ComplexF64, Tuple(ds))
        values[1] = n == t.root ? cis(0.31) : 1
        n == 2 && (values[1, 1, 2, 2] = cis(0.28))
        outputs = reduce(⊗, [ℂ^d for d in ds[1:end-1]])
        TensorMap(values, outputs ← ℂ^ranks[n])
    end
    snapshot = TTNS(t, tensors, t.root)
    y = zeros(ComplexF64, prod(dims))
    y[1] = cis(0.31)
    @test norm(to_dense(snapshot) - y) <= _BUG_TREE_ATOL

    # Complex local transport on all physical modes, plus interactions across
    # the deep cut and between the internal physical mode and a root sibling.
    rng = Xoshiro(31804)
    ops = map(1:nnodes(t)) do n
        d = dims[n]
        A = randn(rng, ComplexF64, d, d)
        P = physical[nodeid(t, n)]
        SiteOp(nodeid(t, n), :A, TensorMap((A + A') / sqrt(d), P ← P))
    end
    terms = OpSum()
    for op in ops
        terms += Term(0.41, op)
    end
    terms = terms + Term(-0.23, ops[3], ops[5]) + Term(0.37, ops[2], ops[4])
    H = ttno_from_opsum(terms, t, physical; hermitian=true)
    expected, root_singles, widths = _bug_oracle_tree(t, dims, y,
        dense_hamiltonian(terms, snapshot), 2)
    @test widths[1].Co < widths[1].full_co && widths[1].N > 0

    # Drive the production phases directly to compare before any outer SVD.
    evolution = GraftEvolution.Evolution
    cap = 32_000_000
    prepared = evolution._bug_prepare(snapshot, H, ParallelBUG2V2();
        frame_atol=_BUG_TREE_FRAME_ATOL, memory_cap_bytes=cap, contraction_optimize=false)
    proposals = evolution._bug_proposals(prepared)
    for n in 1:nnodes(t)
        proposals[n] = evolution._bug_proposal(prepared, H, n, _BUG_TREE_DZ, BUGKrylov())
    end
    candidate, reports, nodes = evolution._bug_reconcile(prepared, proposals;
        frame_atol=_BUG_TREE_FRAME_ATOL, memory_cap_bytes=cap)
    actual = to_dense(candidate)
    @test norm(actual - expected) <= _BUG_TREE_ATOL
    @test [(e.basis_rank, e.co_range_rank, e.new_rank) for e in reports] ==
          [(w.B, w.Co, w.N) for w in widths]
    reference_norms = norm.(root_singles)
    actual_norms = [isnothing(s) ? 0.0 : s for s in nodes[t.root].single_new_block_norms]
    @test norm(actual_norms - reference_norms) <= _BUG_TREE_ATOL
    @test abs(norm(actual)^2 - norm(y)^2 - sum(abs2, reference_norms)) <= _BUG_TREE_ATOL
end
