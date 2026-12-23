using Test
using Graft
using GraftTestUtils: to_dense
using LinearAlgebra: norm, rank

isdefined(@__MODULE__, Symbol("@graft_testset")) || include("test_harness.jl")
isdefined(@__MODULE__, :KrylovComparison) ||
    include(joinpath(@__DIR__, "fixtures", "krylov_comparison", "krylov_comparison.jl"))
using .KrylovComparison

# Approved deterministic four-spin comparison. The exact bonds are at most 16,
# so neither the zip nor the retained cap can remove a direction.
const _KC_RUNG = rung_settings(16, 0.05)

function check_krylov_references(layout)
    problem = comparison_problem(layout, 4)
    H, tau = problem.hamiltonian, SETTINGS.interval
    seed = dense_purification(problem.seed, problem)
    dense(psi) = dense_purification(psi, problem)
    distance(psi, target) = norm(dense(psi) - target) / max(1, norm(target))
    projected = dense_krylov(seed, 4, tau, 4)
    exact = dense_propagate(seed, 4, tau)

    strict = DirectKrylovBootstrap(; krylovdim=4)
    psi = step!(strict, copy(problem.seed), H, -tau)
    strict_error = distance(psi, projected)
    @test strict.last_info.retained_dimension == 4
    @test strict_error <= 1e-10

    full = TruncationScheme(; maxdim=16)
    adaptive(k) = AdaptiveGlobalKrylov(; krylovdim=k, zip_maxdim=16, basis_trunc=full,
        output_trunc=full, gram_rtol=SETTINGS.gram_rtol, step_rtol=nothing,
        memory_cap_bytes=SETTINGS.zip_memory_cap_bytes)
    four = adaptive(4)
    adaptive_error = distance(step!(four, copy(problem.seed), H, -tau), projected)
    @test four.last_info.dimension == 4
    @test adaptive_error <= 1e-10
    ten = adaptive(10)
    full_error = distance(step!(ten, copy(problem.seed), H, -tau), exact)
    @test full_error <= 1e-10
    println("[krylov] layout=", layout, " strict_vs_dense=", strict_error,
            " adaptive_vs_dense=", adaptive_error, " adaptive_vs_exponential=", full_error,
            " dimension=", ten.last_info.dimension, " status=", ten.last_info.status)

    for reverse in (false, true)
        gse = opening_evolver(:gse_tdvp1, _KC_RUNG)
        gse.reverse = reverse
        enriched, info = gse_enrich!(gse, copy(problem.seed), H)
        change = norm(dense(enriched) - seed)
        @test change <= 1e-12
        # The seed's rank-one backbone must actually grow.
        @test any(edge -> edge.rank_added > 0, info.expansion.edges)
        println("[krylov] layout=", layout, " gse reverse=", reverse, " seed_change=", change,
                " enriched_bonds=", info.enriched_bond_dimensions)
    end
end

function check_openings(layout)
    problem = comparison_problem(layout, 4)
    reference = thermal_reference(4)
    # The gate must be able to fail: the seed's zero energy misses it by far.
    @test abs(first(reference).energy) > 1000 * SETTINGS.budget
    for schedule in (:strict_gk, :adaptive_gk, :gse_tdvp1, :tdvp2, :gse_tdvp1_order3_extra)
        record, _ = run_schedule(problem, schedule, _KC_RUNG; reference, state_error=true)
        last_state_error = isempty(record.samples) ? nothing :
            last(record.samples).relative_state_error
        println("[krylov] layout=", layout, " schedule=", schedule, " status=", record.status,
                " max_error=", record.max_error, " final_state_error=", last_state_error,
                " bonds=", isempty(record.steps) ? nothing : json(last(record.steps).bonds),
                record.message === nothing ? "" : " message=" * record.message)
        if layout === :tree && schedule === :gse_tdvp1
            println("[krylov] GATE FAILED: tree gse_tdvp1 -> tdvp2 max_error=",
                    record.max_error, " > ", SETTINGS.budget)
            check_recorded_root_failure(record)
        elseif schedule in (:strict_gk, :adaptive_gk, :gse_tdvp1)
            @test record.status === :pass
        end                             # the others are recorded, not gated
    end
end

# The approved order-2 GSE opening FAILS its 1e-4 gate on the tree. These tests
# pin the measured failure and its cause; they do not close the gate. If one
# breaks because the method improved, re-evaluate the gate.
function check_recorded_root_failure(record)
    @test record.status === :over_budget
    @test record.completed_steps == record.requested_steps
    @test record.max_error ≈ 1.4082156e-3 rtol = 1e-2
    # The opening supplies 12 of 16 root directions. TDVP2 cannot add the rest:
    # each root bond faces only the other, not a physical leg.
    @test all(step -> step.bonds[:n1_1] == step.bonds[:n1_2] == 12, record.steps)

    problem = comparison_problem(:tree, 4)
    H = KrylovComparison._dense_hamiltonian(4)
    powers = accumulate((M, _) -> H * M, 1:3; init=dense_purification(problem.seed, problem))
    pushfirst!(powers, dense_purification(problem.seed, problem))
    # Rows: spins 1, 2 and their ancillas. Columns: the other side of the root.
    across_root(M) = reshape(permutedims(reshape(M, 4, 4, 4, 4), (1, 3, 2, 4)), 16, 16)
    directions(k) = rank(reduce(hcat, across_root.(powers[1:k])); rtol=1e-10)
    @test directions(3) == 12           # 1, H, H^2: ancillary order 2
    @test directions(4) == 16           # H^3 completes the space
end

@graft_testset "Krylov comparison: dense reference" begin
    # exp(-tau H) applied to the purification must give the thermal averages.
    problem = comparison_problem(:chain, 4)
    seed = dense_purification(problem.seed, problem)
    H = KrylovComparison._dense_hamiltonian(4)
    reference = thermal_reference(4)
    for sample in (1, 10)
        M = dense_propagate(seed, 4, sample * SETTINGS.interval)
        @test sum(conj(M) .* (H * M)) / norm(M)^2 / 4 ≈ reference[sample].energy atol = 1e-12
        @test log(norm(M)^2) / 4 ≈ reference[sample].log_z atol = 1e-12
    end
    # The dense order of spins must match the operator's.
    psi = apply(problem.hamiltonian, problem.seed)
    @test norm(dense_purification(psi, problem) - H * seed) <= 1e-12
end

@graft_testset "Krylov comparison: grouped leaves" begin
    # Two leaves of two spins must be the four-spin model.
    H, _ = KrylovComparison._grouped_operator(1, 2)
    @test norm(to_dense(H) - KrylovComparison._dense_hamiltonian(4)) <= 1e-12
end

@graft_testset "Krylov comparison: single steps on the chain" check_krylov_references(:chain)
@graft_testset "Krylov comparison: single steps on the tree" check_krylov_references(:tree)
@graft_testset "Krylov comparison: openings on the chain" check_openings(:chain)
@graft_testset "Krylov comparison: openings on the tree" check_openings(:tree)
