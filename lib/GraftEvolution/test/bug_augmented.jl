import GraftEvolution
using GraftEvolution: AbstractBUGOrder, AugmentedBUG2, BUG, BasisUpdateGalerkin,
    BUGKrylov, BUGSolverFailure, step!
using GraftFoundation: FermionParity, TensorMap, TreeTopology, TruncationScheme,
    U1Irrep, Vect, blocks, dim, domain, dual, id, nnodes, nodeid, postorder,
    sectors, ⊗, ⊠, ←, ℂ
using GraftNetworks: TTNS, apply, center, check_arrows, move_center!, virtualspace
using GraftSymbolic: OpSum, SiteOp, Term, spin_ops
using GraftTTNOBuild: ttno_from_opsum
using GraftTestUtils: categorical_coordinates, dense_hamiltonian, product_ttns,
    random_ttns, to_dense
using LinearAlgebra: I, dot, norm, qr, rank, svd
using Random: Xoshiro, randn
using Test

const _BUG_AUG_PARALLEL = GraftEvolution.Parallel
const _BUG_AUG_DZ = -0.13im
const _BUG_AUG_FRAME_ATOL = 1e-11
const _BUG_AUG_ATOL = 2e-10

function _bug_aug_axes_matrix(y, dims, axes)
    order = vcat(axes, setdiff(eachindex(dims), axes))
    rearranged = permutedims(reshape(y, Tuple(dims)), order)
    return reshape(rearranged, prod(dims[axes]), :), order
end

function _bug_aug_project(y, dims, axes, Q)
    M, order = _bug_aug_axes_matrix(y, dims, axes)
    projected = reshape(Q * (Q' * M), Tuple(dims[order]))
    return vec(permutedims(projected, invperm(order)))
end

function _bug_aug_product_frame(dims, extra_axis)
    Q = zeros(ComplexF64, prod(dims), extra_axis == 0 ? 1 : 2)
    Q[1, 1] = 1
    extra_axis == 0 || (Q[1 + prod(dims[1:extra_axis-1]), 2] = 1)
    return Q
end

function _bug_aug_extend(Q, candidate)
    residual = candidate - Q * (Q' * candidate)
    residual -= Q * (Q' * residual)
    F = svd(residual)
    N = F.U[:, F.S .> _BUG_AUG_FRAME_ATOL]
    for _ in 1:2
        k = size(N, 2)
        k == 0 && break
        N = Matrix(qr(N - Q * (Q' * N)).Q)[:, 1:k]
    end
    return hcat(Q, N)
end

function _bug_aug_embedding(dims, factors)
    order = vcat(first.(factors)...)
    maps = reduce(kron, reverse(last.(factors)))
    N = length(dims)
    ordered = reshape(maps, Tuple(dims[order])..., size(maps, 2))
    return reshape(permutedims(ordered, (invperm(order)..., N + 1)), prod(dims), :)
end

# Independent ambient physical-space oracle for AugmentedBUG2: Phases 1-2 match
# ParallelBUG2V2, then bottom-up local ODEs evolve in children's augmented W
# frames instead of B frames and omit structured single-new recombination.
function _bug_aug_oracle_tree(t, dims, y, H, null_edge)
    nodes = 1:nnodes(t)
    subtree = [[n] for n in nodes]
    for n in postorder(t), c in t.children[n]
        append!(subtree[n], subtree[c])
    end
    sort!.(subtree)
    complement = [setdiff(nodes, subtree[n]) for n in nodes]
    oldB = [_bug_aug_product_frame(dims[subtree[n]],
        n == null_edge ? findfirst(==(n), subtree[n]) : 0) for n in nodes]
    oldCo = [_bug_aug_product_frame(dims[complement[n]],
        n == null_edge ? findfirst(==(t.root), complement[n]) : 0) for n in nodes]
    field = H * y

    B = similar(oldB)
    for n in postorder(t)
        n == t.root && continue
        projected = field
        for c in t.children[n]
            projected = _bug_aug_project(projected, dims, subtree[c], B[c])
        end
        G, _ = _bug_aug_axes_matrix(projected, dims, subtree[n])
        B[n] = _bug_aug_extend(oldB[n], G * conj(oldCo[n]))
    end

    Co = similar(oldCo)
    full_co = ones(Int, nnodes(t))
    for n in nodes, c in t.children[n]
        projected = n == t.root ? field :
            _bug_aug_project(field, dims, complement[n], Co[n])
        full_co[c] = dims[n] * (n == t.root ? 1 : size(Co[n], 2))
        for sibling in t.children[n]
            sibling == c && continue
            projected = _bug_aug_project(projected, dims, subtree[sibling], B[sibling])
            full_co[c] *= size(B[sibling], 2)
        end
        G, _ = _bug_aug_axes_matrix(projected, dims, complement[c])
        Co[c] = _bug_aug_extend(oldCo[c], G * conj(oldB[c]))
    end

    W = similar(B)
    new_ranks = zeros(Int, nnodes(t))
    root_state = ComplexF64[]
    for n in postorder(t)
        factors = [([n], Matrix{ComplexF64}(I, dims[n], dims[n]))]
        append!(factors, [(subtree[c], W[c]) for c in t.children[n]])
        n == t.root || push!(factors, (complement[n], Co[n]))
        E = _bug_aug_embedding(dims, factors)
        endpoint = E * (exp(_BUG_AUG_DZ * (E' * (H * E))) * (E' * y))
        if n == t.root
            root_state = endpoint
        else
            G, _ = _bug_aug_axes_matrix(endpoint, dims, subtree[n])
            W[n] = _bug_aug_extend(B[n], G * conj(Co[n]))
            new_ranks[n] = size(W[n], 2) - size(B[n], 2)
        end
    end
    widths = [(B=size(B[n], 2), Co=size(Co[n], 2), N=new_ranks[n], full_co=full_co[n])
              for n in nodes if n != t.root]
    return root_state, widths
end

function _bug_aug_matrix_fixture()
    topo = TreeTopology(:root, [:root => :left, :root => :right])
    # Use d = 6 so the enlarged 3-column augmented frame stays strictly
    # unsaturated inside the local physical space (d = 3 saturates to exact).
    d = 6
    U = Matrix{ComplexF64}(I, d, d)[:, [1]]
    V = copy(U)
    V[:, end] .*= cis(0.47)
    P, bond, unit = ℂ^d, ℂ^1, ℂ^1
    S = ones(ComplexF64, 1, 1)
    state = TTNS(topo, [TensorMap(reshape(S, 1, 1, 1), bond ⊗ bond ← unit),
                       TensorMap(U, P ← bond), TensorMap(V, P ← bond)], topo.root)
    A = zeros(ComplexF64, d, d)
    for i in 1:(d - 1)
        A[i + 1, i] = 0.8 + 0.15im * i
    end
    A += A'
    B = 0.7 * conj(A)
    terms = OpSum() + Term(1.0, SiteOp(:left, :A, TensorMap(A, P ← P))) +
        Term(1.0, SiteOp(:right, :B, TensorMap(B, P ← P)))
    H = ttno_from_opsum(terms, topo, Dict(:left => P, :right => P); hermitian=true)
    return (; state, H, dense=dense_hamiltonian(terms, state))
end

@testset "AugmentedBUG2 compressed co-range oracle and norm/energy conservation" begin
    @test AugmentedBUG2 <: AbstractBUGOrder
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
    H_dense = dense_hamiltonian(terms, snapshot)
    expected, widths = _bug_aug_oracle_tree(t, dims, y, H_dense, 2)
    @test widths[1].Co < widths[1].full_co && widths[1].N > 0

    # Compare raw pre-truncation candidate directly against the ambient oracle.
    evolution = GraftEvolution.Evolution
    ev = BUG(; order=AugmentedBUG2(), memory_cap_bytes=32_000_000,
        frame_atol=_BUG_AUG_FRAME_ATOL, contraction_optimize=false)
    estimate = evolution._bug_memory_estimate(ev, snapshot, H)
    candidate, reports, nodes, _, _, _, _ = evolution._bug_augmented_candidate(
        ev, snapshot, H, _BUG_AUG_DZ, estimate)
    actual = to_dense(candidate)
    @test norm(actual - expected) <= _BUG_AUG_ATOL
    @test [(e.basis_rank, e.co_range_rank, e.new_rank) for e in reports] ==
          [(w.B, w.Co, w.N) for w in widths]
    @test all(node -> node.implicit_zero_multi_new_blocks == 0, nodes)

    # Exact pre-truncation norm and energy conservation under skew-Hermitian step.
    E0 = real(dot(y, H_dense * y))
    @test abs(norm(actual) - norm(y)) <= 1e-12
    @test abs(real(dot(actual, H_dense * actual)) - E0) <= 1e-11

    # End-to-end step! without truncation preserves state, norm, energy, and report.
    ψ = copy(snapshot)
    step!(ev, ψ, H, _BUG_AUG_DZ)
    step_dense = to_dense(ψ)
    @test norm(step_dense - expected) <= _BUG_AUG_ATOL
    @test abs(norm(step_dense) - norm(y)) <= 1e-12
    @test abs(real(dot(step_dense, H_dense * step_dense)) - E0) <= 1e-11
    @test ev.last_report.committed
    @test ev.last_report.barriers == (:basis, :co_range, :level_proposals, :truncation)
    @test check_arrows(ψ) && center(ψ) == t.root
end

@testset "AugmentedBUG2 order-2 convergence, zero-step, and rollback" begin
    f = _bug_aug_matrix_fixture()
    initial = to_dense(f.state)
    final_time = 0.12
    final = exp(-im * final_time * f.dense) * initial
    local_errors, global_errors = Float64[], Float64[]
    for count in (1, 2, 4, 8)
        dz = -im * (final_time / count)
        ψ = copy(f.state)
        ev = BUG(; order=AugmentedBUG2(), memory_cap_bytes=20_000_000,
            trunc=TruncationScheme(; maxdim=1), contraction_optimize=false)
        step!(ev, ψ, f.H, dz)
        push!(local_errors, norm(to_dense(ψ) - exp(dz * f.dense) * initial))
        for _ in 2:count
            step!(ev, ψ, f.H, dz)
        end
        push!(global_errors, norm(to_dense(ψ) - final))
    end
    @test all(>(2.75), log2.(local_errors[1:3] ./ local_errors[2:4]))
    @test all(>(1.75), log2.(global_errors[1:3] ./ global_errors[2:4]))

    # Zero-step no-op and transactional rollback on admission/solver failures.
    ψ0 = copy(f.state)
    move_center!(ψ0, 2)
    tensors = copy(ψ0.tensors)
    ev = BUG(; order=AugmentedBUG2(), memory_cap_bytes=20_000_000, contraction_optimize=false)
    @test step!(ev, ψ0, f.H, 0.0) === ψ0
    @test ev.last_report === nothing && center(ψ0) == 2
    @test all(tensors[i] === ψ0.tensors[i] for i in eachindex(tensors))

    rejected = BUG(; order=AugmentedBUG2(), memory_cap_bytes=1)
    @test_throws _BUG_AUG_PARALLEL.BoundedFanoutAdmissionError step!(rejected, ψ0, f.H, -0.05im)
    failed = BUG(; order=AugmentedBUG2(), memory_cap_bytes=20_000_000,
        ode=BUGKrylov(; krylovdim=1, maxiter=1, tol=1e-15, eager=false),
        contraction_optimize=false)
    failure = try
        step!(failed, ψ0, f.H, -0.05im)
        nothing
    catch err
        err
    end
    @test failure isa _BUG_AUG_PARALLEL.BoundedFanoutItemError && failure.cause isa BUGSolverFailure
    @test failed.last_report === rejected.last_report === nothing && center(ψ0) == 2
    @test all(tensors[i] === ψ0.tensors[i] for i in eachindex(tensors))
end

@testset "AugmentedBUG2 graded fZ2xU1, product lock-in, and threaded siblings" begin
    Q = FermionParity ⊠ U1Irrep
    vacuum = FermionParity(0) ⊠ U1Irrep(0)
    occupied = FermionParity(1) ⊠ U1Irrep(1)
    P = Vect[Q](vacuum => 1, occupied => 1)
    plus = Vect[Q](occupied => 1)
    minus = Vect[Q]((FermionParity(1) ⊠ U1Irrep(-1)) => 1)
    create = zeros(ComplexF64, P ← P ⊗ plus)
    annihilate = zeros(ComplexF64, P ← P ⊗ minus)
    for op in (create, annihilate), (_, block) in blocks(op)
        block[1, 1] = 1
    end
    topo = TreeTopology(:hub, [:hub => :left, :hub => :right])
    physical = Dict(:hub => dual(P), :left => P, :right => P)
    ψ0 = product_ttns(ComplexF64, topo, physical,
                      Dict(:hub => vacuum, :left => occupied, :right => vacuum))
    t_hop = 0.7 + 0.2im
    terms = OpSum() + Term(t_hop, SiteOp(:left, :Cd, create), SiteOp(:right, :C, annihilate)) +
        Term(conj(t_hop), SiteOp(:right, :Cd, create), SiteOp(:left, :C, annihilate))
    H = ttno_from_opsum(terms, topo, physical; hermitian=true)
    dense = to_dense(H)
    v0 = categorical_coordinates(ψ0)
    dz = -0.04im

    # Rank-1 definite-parity product state remains cross-cut locked.
    locked = copy(ψ0)
    ev = BUG(; order=AugmentedBUG2(), memory_cap_bytes=20_000_000, contraction_optimize=false)
    step!(ev, locked, H, dz)
    @test norm(categorical_coordinates(locked) - v0) <= _BUG_AUG_ATOL

    # Resolved two-channel state propagates accurately and conserves norm & energy.
    mix = ttno_from_opsum(terms + Term(1.0, SiteOp(:left, :I, id(ComplexF64, P))),
                          topo, physical; hermitian=true)
    resolved = apply(mix, ψ0)
    v_init = categorical_coordinates(resolved)
    reference = exp(dz * dense) * v_init
    step!(ev, resolved, H, dz)
    v_after = categorical_coordinates(resolved)
    @test norm(v_after - reference) <= _BUG_AUG_ATOL
    @test abs(norm(v_after) - norm(v_init)) <= 1e-12
    @test abs(real(dot(v_after, dense * v_after)) - real(dot(v_init, dense * v_init))) <= 1e-11
    @test check_arrows(resolved) && collect(sectors(domain(resolved[topo.root])[1])) == [occupied]

    # Serial vs threaded sibling execution on a branching height-2 tree.
    tree = TreeTopology(:root, [:root => :mid, :root => :right, :root => :bottom,
                                :mid => :leaf])
    spin = spin_ops()
    spin_phys = Dict(n => spin.P for n in (:mid, :right, :bottom, :leaf))
    edges = Dict(:mid => ℂ^4, :right => ℂ^2, :bottom => ℂ^2, :leaf => ℂ^2)
    initial = random_ttns(Xoshiro(2357), ComplexF64, tree, spin_phys, edges)
    root = zero(initial[tree.root])
    first(blocks(root))[2][1, 1] = 1
    initial.tensors[tree.root] = root
    spin_terms = OpSum() + Term(0.33, SiteOp(:mid, :X, spin.X)) +
        Term(-0.54, SiteOp(:right, :Y, spin.Y), SiteOp(:leaf, :Z, spin.Z)) +
        Term(0.41, SiteOp(:bottom, :X, spin.X), SiteOp(:leaf, :X, spin.X))
    H_spin = ttno_from_opsum(spin_terms, tree, spin_phys; hermitian=true)
    dz_spin = -0.031im
    spin_dense = dense_hamiltonian(spin_terms, initial)
    spin_ref = exp(dz_spin * spin_dense) * to_dense(initial)

    before = _BUG_AUG_PARALLEL.parallel_runtime_config()
    try
        _BUG_AUG_PARALLEL.configure_parallel_runtime!(
            blas_threads=1, strided_threads=1, transformer_threads=1)
        serial = BUG(; order=AugmentedBUG2(), memory_cap_bytes=20_000_000,
            contraction_optimize=false)
        threaded = BUG(; order=AugmentedBUG2(), memory_cap_bytes=20_000_000,
            execution=_BUG_AUG_PARALLEL.ThreadedProposals(), contraction_optimize=false)
        ψs, ψt = copy(initial), copy(initial)
        step!(serial, ψs, H_spin, dz_spin)
        step!(threaded, ψt, H_spin, dz_spin)
        @test norm(to_dense(ψs) - spin_ref) <= _BUG_AUG_ATOL
        @test norm(to_dense(ψt) - to_dense(ψs)) <= _BUG_AUG_ATOL
        @test check_arrows(ψt) && center(ψt) == tree.root
        @test threaded.last_report.execution.mode ==
            (Threads.nthreads() == 1 ? :serial : :threaded)
        @test threaded.last_report.execution.batch_count >= 3
        @test all(virtualspace(ψs, n) == virtualspace(ψt, n)
                  for n in 2:length(ψs.tensors))
    finally
        _BUG_AUG_PARALLEL.configure_parallel_runtime!(;
            blas_threads=before.blas_threads, strided_threads=before.strided_threads,
            transformer_threads=before.transformer_threads)
    end
end
