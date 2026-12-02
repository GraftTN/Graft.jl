import GraftEvolution
using GraftEvolution: AugmentedBUG2, BUG, BasisUpdateGalerkin, BUGKrylov, BUGSolverFailure,
    ParallelBUG1, ParallelBUG2V2, step!
using GraftFoundation: FermionParity, TensorMap, TreeTopology, TruncationScheme,
    U1Irrep, Vect, binary_topology, blocks, dim, domain, dual, id, isleaf, nnodes, nodeid,
    sectors, ⊗, ⊠, ←, ℂ
using GraftNetworks: TTNS, apply, center, check_arrows, move_center!, virtualspace
using GraftSymbolic: OpSum, SiteOp, Term, spin_ops
using GraftTTNOBuild: ttno_from_opsum
using GraftTestUtils: categorical_coordinates, dense_hamiltonian, product_ttns,
    random_ttns, to_dense
using LinearAlgebra: I, norm, svd
using Random: Xoshiro
using Test

const _BUG_PARALLEL = GraftEvolution.Parallel
# Vector 2-norm against dense or categorical oracles; three halvings at
# fixed final time measure local and global orders on the separable fixture.
const _BUG_NUMERICAL_ATOL = 2e-10
const _BUG_ORDER_FINAL_TIME = 0.12
const _BUG_ORDER_REFINEMENTS = (1, 2, 4, 8)

_bug_test_evolver(order; kwargs...) = BUG(; order, memory_cap_bytes=20_000_000,
    contraction_optimize=false, kwargs...)

function _bug_test_report_ranks(report, state)
    factor = report.order isa ParallelBUG1 ? 1 : 2
    @test all(report.edges) do edge
        all(edge.sectors) do r
            r.old_rank <= r.basis_rank <= factor * r.old_rank &&
            r.old_rank <= r.co_range_rank <= factor * r.old_rank &&
            0 <= r.new_rank <= r.co_range_rank &&
            r.endpoint_rank == r.basis_rank + r.new_rank
        end
    end
    @test all(e -> e.retained_rank == dim(virtualspace(state, e.child)),
              report.truncation.edges)
end

function _bug_test_matrix_fixture(; null_weight=false)
    topo = TreeTopology(:root, [:root => :left, :root => :right])
    d = null_weight ? 4 : 3
    U = Matrix{ComplexF64}(I, d, d)[:, null_weight ? [1, 4] : [1]]
    V = copy(U)
    V[:, end] .*= cis(0.47)
    r = size(U, 2)
    P, bond, unit = ℂ^d, ℂ^r, ℂ^1
    S = zeros(ComplexF64, r, r)
    S[1, 1] = 1
    state = TTNS(topo, [TensorMap(reshape(S, r, r, 1), bond ⊗ bond ← unit),
                       TensorMap(U, P ← bond), TensorMap(V, P ← bond)], topo.root)

    # The first local direction is the second coordinate; the second
    # derivative also reaches the third coordinate outside the pre-frame.
    A = zeros(ComplexF64, d, d)
    A[2, 1], A[3, 2] = 0.9 + 0.2im, 0.7 - 0.1im
    A += A'
    B = 0.8 * conj(A)
    null_weight && (A[1, 3] = 0.23im)  # genuinely non-Hermitian control
    terms = OpSum() + Term(1.0, SiteOp(:left, :A, TensorMap(A, P ← P))) +
        Term(1.0, SiteOp(:right, :B, TensorMap(B, P ← P)))
    H = ttno_from_opsum(terms, topo, Dict(:left => P, :right => P);
                        hermitian=!null_weight)
    return (; state, H, dense=dense_hamiltonian(terms, state), U, V, S)
end

# Independent dense matrix Variant 2. Each Kronecker factor inserts a local
# coefficient array into the full matrix space; no production BUG primitive is
# used. Complementary reconstruction is a plain transpose, not an adjoint.
function _bug_test_dense_matrix_v2(H, U, V, S, dz)
    Y = U * S * transpose(V)
    m, n = size(Y)
    G = reshape(H * vec(Y), m, n)
    function enlarge(Q, A)
        F = svd(A - Q * (Q' * A))
        return hcat(Q, F.U[:, findall(>(1e-12), F.S)])
    end
    B1 = enlarge(U, G * conj(V))
    B2 = enlarge(V, transpose(G) * conj(U))
    evolve(E) = exp(dz * (E' * H * E)) * (E' * vec(Y))
    E = kron(B2, B1)
    base = reshape(E * evolve(E), m, n)
    K1 = reshape(evolve(kron(B2, Matrix{ComplexF64}(I, m, m))), m, size(B2, 2))
    K2 = transpose(reshape(evolve(kron(Matrix{ComplexF64}(I, n, n), B1)),
                           size(B1, 2), n))
    single1 = (K1 - B1 * (B1' * K1)) * transpose(B2)
    single2 = B1 * transpose(K2 - B2 * (B2' * K2))
    return vec(base + single1 + single2)
end

@testset "BUG matrix Variant 2, deficient old weights" begin
    @test BUG === BasisUpdateGalerkin
    @test occursin("BUG", string(@doc BasisUpdateGalerkin))
    @test occursin("BasisUpdateGalerkin", string(@doc BUG))
    f = _bug_test_matrix_fixture(; null_weight=true)
    ev = _bug_test_evolver(ParallelBUG2V2())
    original = copy(f.state)
    dz = 0.021 - 0.063im
    step!(ev, f.state, f.H, dz)
    ref = _bug_test_dense_matrix_v2(f.dense, f.U, f.V, f.S, dz)
    @test norm(to_dense(f.state) - ref) <= _BUG_NUMERICAL_ATOL
    @test ev.last_report.committed
    @test any(e -> e.endpoint_rank > e.old_rank, ev.last_report.edges)
    _bug_test_report_ranks(ev.last_report, f.state)

    report = ev.last_report
    move_center!(f.state, 2)
    tensors = copy(f.state.tensors)
    @test step!(ev, f.state, f.H, 0.0) === f.state
    @test ev.last_report === report && center(f.state) == 2
    @test all(tensors[i] === f.state.tensors[i] for i in eachindex(tensors))

    move_center!(original, 2)
    tensors = copy(original.tensors)
    rejected = BUG(; order=ParallelBUG2V2(), memory_cap_bytes=1)
    @test_throws _BUG_PARALLEL.BoundedFanoutAdmissionError step!(rejected, original, f.H, dz)
    failed = _bug_test_evolver(ParallelBUG2V2();
        ode=BUGKrylov(; krylovdim=1, maxiter=1, tol=1e-15, eager=false))
    failure = try
        step!(failed, original, f.H, dz)
        nothing
    catch err
        err
    end
    @test failure isa _BUG_PARALLEL.BoundedFanoutItemError && failure.cause isa BUGSolverFailure
    @test failed.last_report === rejected.last_report === nothing && center(original) == 2
    @test all(tensors[i] === original.tensors[i] for i in eachindex(tensors))
end

@testset "BUG observed order on a rank-one separable flow" begin
    f = _bug_test_matrix_fixture()
    initial = to_dense(f.state)
    final = exp(-im * _BUG_ORDER_FINAL_TIME * f.dense) * initial
    # Exact trajectories stay rank one. The first omitted multi-new block is
    # quadratic in BUG1 and quartic in BUG2, so it does not spoil the cubic gate.
    for (policy, local_floor, global_floor) in
            ((ParallelBUG1(), 1.75, 0.75), (ParallelBUG2V2(), 2.75, 1.75))
        local_errors, global_errors = Float64[], Float64[]
        for count in _BUG_ORDER_REFINEMENTS
            dz = -im * (_BUG_ORDER_FINAL_TIME / count)
            ψ = copy(f.state)
            ev = _bug_test_evolver(policy; trunc=TruncationScheme(; maxdim=1))
            step!(ev, ψ, f.H, dz)
            if count == 1
                @test any(e -> e.endpoint_rank > e.old_rank, ev.last_report.edges)
                _bug_test_report_ranks(ev.last_report, ψ)
            end
            push!(local_errors, norm(to_dense(ψ) - exp(dz * f.dense) * initial))
            for _ in 2:count
                step!(ev, ψ, f.H, dz)
            end
            push!(global_errors, norm(to_dense(ψ) - final))
        end
        @test all(>(local_floor), log2.(local_errors[1:3] ./ local_errors[2:4]))
        @test all(>(global_floor), log2.(global_errors[1:3] ./ global_errors[2:4]))
    end
end

@testset "BUG complex height-two degree-three tree and threaded proposals" begin
    topo = TreeTopology(:root, [:root => :mid, :root => :right, :root => :bottom,
                               :mid => :leaf])
    spin = spin_ops()
    physical = Dict(n => spin.P for n in (:mid, :right, :bottom, :leaf))
    edges = Dict(:mid => ℂ^4, :right => ℂ^2, :bottom => ℂ^2, :leaf => ℂ^2)
    initial = random_ttns(Xoshiro(2357), ComplexF64, topo, physical, edges)
    root = zero(initial[topo.root])
    first(blocks(root))[2][1, 1] = 1
    initial.tensors[topo.root] = root
    terms = OpSum() + Term(0.33, SiteOp(:mid, :X, spin.X)) +
        Term(-0.54, SiteOp(:right, :Y, spin.Y), SiteOp(:leaf, :Z, spin.Z)) +
        Term(0.41, SiteOp(:bottom, :X, spin.X), SiteOp(:leaf, :X, spin.X))
    H = ttno_from_opsum(terms, topo, physical; hermitian=true)
    dz = -0.031
    reference = exp(dz * dense_hamiltonian(terms, initial)) * to_dense(initial)
    before = _BUG_PARALLEL.parallel_runtime_config()
    try
        _BUG_PARALLEL.configure_parallel_runtime!(
            blas_threads=1, strided_threads=1, transformer_threads=1)
        for policy in (ParallelBUG1(), ParallelBUG2V2())
            serial = _bug_test_evolver(policy)
            threaded = _bug_test_evolver(policy; execution=_BUG_PARALLEL.ThreadedProposals())
            ψ, ψthreaded = copy(initial), copy(initial)
            step!(serial, ψ, H, dz)
            step!(threaded, ψthreaded, H, dz)
            @test norm(to_dense(ψ) - reference) <= _BUG_NUMERICAL_ATOL
            @test norm(to_dense(ψthreaded) - to_dense(ψ)) <= _BUG_NUMERICAL_ATOL
            @test check_arrows(ψthreaded) && center(ψthreaded) == topo.root
            @test threaded.last_report.execution.mode ==
                (Threads.nthreads() == 1 ? :serial : :threaded)
            @test all(virtualspace(ψ, n) == virtualspace(ψthreaded, n)
                      for n in 2:length(ψ.tensors))
        end
    finally
        _BUG_PARALLEL.configure_parallel_runtime!(;
            blas_threads=before.blas_threads, strided_threads=before.strided_threads,
            transformer_threads=before.transformer_threads)
    end
end

@testset "BUG charged fermion product cut and resolved graded action" begin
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
    t = 0.7 + 0.2im
    terms = OpSum() + Term(t, SiteOp(:left, :Cd, create), SiteOp(:right, :C, annihilate)) +
        Term(conj(t), SiteOp(:right, :Cd, create), SiteOp(:left, :C, annihilate))
    H = ttno_from_opsum(terms, topo, physical; hermitian=true)
    dense = to_dense(H)
    v0 = categorical_coordinates(ψ0)
    dz = -0.04im
    @test norm(exp(dz * dense) * v0 - v0) > 0.01

    # Split evolution has restricted support from a product state. A separate
    # control with both accessible charge channels tests resolved propagation.
    local_identity = id(ComplexF64, P)
    mix = ttno_from_opsum(terms + Term(1.0, SiteOp(:left, :I, local_identity)),
                          topo, physical; hermitian=true)
    initial = apply(mix, ψ0)
    reference = exp(dz * dense) * categorical_coordinates(initial)
    for policy in (ParallelBUG1(), ParallelBUG2V2())
        locked, resolved = copy(ψ0), copy(initial)
        ev = _bug_test_evolver(policy)
        step!(ev, locked, H, dz)
        @test norm(categorical_coordinates(locked) - v0) <= _BUG_NUMERICAL_ATOL
        step!(ev, resolved, H, dz)
        @test norm(categorical_coordinates(resolved) - reference) <= _BUG_NUMERICAL_ATOL
        @test check_arrows(resolved) && collect(sectors(domain(resolved[topo.root])[1])) == [occupied]
        _bug_test_report_ranks(ev.last_report, resolved)
    end
end

@testset "BUG multi-step truncation stability on leaves-only binary TFIM" begin
    # Regression for sibling-rank truncation leaving r(child_1) > r(child_2) on
    # physical-less branching nodes (previously threw ArgumentError in _bug_old_coranges).
    t = binary_topology(3)
    spin = spin_ops()
    sites = [nodeid(t, n) for n in 1:nnodes(t) if isleaf(t, n)]
    phys = Dict(s => spin.P for s in sites)
    terms = OpSum()
    for s in sites
        terms += Term(-1.0, SiteOp(s, :X, spin.X))
    end
    for k in 1:(length(sites) - 1)
        terms += Term(-1.0, SiteOp(sites[k], :Z, spin.Z), SiteOp(sites[k + 1], :Z, spin.Z))
    end
    H = ttno_from_opsum(terms, t, phys; hermitian=true)
    psi0 = product_ttns(ComplexF64, t, Dict(s => ComplexF64[1, 0] for s in sites))

    for (order, dt, nsteps) in ((ParallelBUG1(), 0.1, 10),
                                (ParallelBUG2V2(), 0.05, 10),
                                (AugmentedBUG2(), 0.05, 6))
        psi = copy(psi0)
        ts = TruncationScheme(maxdim=16, discarded_weight=0.1 * dt^3)
        ev = _bug_test_evolver(order; trunc=ts,
                               ode=BUGKrylov(krylovdim=30, tol=1e-12, maxiter=100, eager=true))
        for _ in 1:nsteps
            step!(ev, psi, H, -im * dt)
        end
        @test check_arrows(psi) && center(psi) == t.root
        @test isfinite(norm(psi[t.root]))
        @test maximum(dim(virtualspace(psi, n)) for n in 1:nnodes(t) if t.parent[n] != 0) >= 2
        _bug_test_report_ranks(ev.last_report, psi)
    end
end
