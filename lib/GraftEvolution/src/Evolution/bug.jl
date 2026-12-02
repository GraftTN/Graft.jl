"""Order-policy boundary for adaptive basis-update and Galerkin steps."""
abstract type AbstractBUGOrder end

"""Order-policy boundary for fully parallel basis-update and Galerkin steps."""
abstract type AbstractParallelBUGOrder <: AbstractBUGOrder end

"""First-order parallel BUG with rank-r proposal equations."""
struct ParallelBUG1 <: AbstractParallelBUGOrder end

"""
Experimental, old-frame-retaining second-order parallel BUG Variant 2.
This policy is not a claim of an unconditional general-tree order theorem.
"""
struct ParallelBUG2V2 <: AbstractParallelBUGOrder end

"""
Experimental, old-frame-retaining second-order augmented BUG.
Reuses Phases 1 and 2 from [`ParallelBUG2V2`](@ref), then sweeps bottom-up by
tree height so equal-height subtrees evolve concurrently while internal cores
evolve in their children's enlarged (up to 4r) frames. Prior to Phase-5
truncation, real-time steps of a Hermitian operator preserve norm and energy up
to Krylov accuracy. This policy is not a claim of an unconditional general-tree
order theorem.
"""
struct AugmentedBUG2 <: AbstractBUGOrder end

"""Local exponential-action solver for the frozen linear BUG proposal ODEs."""
struct BUGKrylov
    krylovdim::Int
    tol::Float64
    maxiter::Int
    eager::Bool
    function BUGKrylov(; krylovdim::Int=30, tol::Real=1e-12,
                       maxiter::Int=100, eager::Bool=true)
        krylovdim > 0 || throw(ArgumentError("krylovdim must be positive"))
        isfinite(tol) && tol > 0 || throw(ArgumentError("tol must be finite and positive"))
        maxiter > 0 || throw(ArgumentError("maxiter must be positive"))
        return new(krylovdim, Float64(tol), maxiter, eager)
    end
end

struct BUGODEOutcome
    converged::Int
    residual::Float64
    iterations::Int
    operations::Int
end

"""A failed proposal leaves the caller's tensors and orthogonality center intact."""
struct BUGSolverFailure <: Exception
    outcome::BUGODEOutcome
end
Base.showerror(io::IO, e::BUGSolverFailure) =
    print(io, "BUG proposal exponential did not converge: ", e.outcome)

"""Conservative local-workspace admission estimate, not measured peak RSS."""
struct BUGMemoryEstimate
    retained_bytes::Int
    proposal_bytes::Vector{Int}
    reconciliation_bytes::Int
    limit_bytes::Int
end

"""
Step evidence. Missing mathematical defect estimators are `nothing`, never
reported as zero. `committed` refers to caller-state replacement, not acceptance
of a general-tree convergence theorem. Proposal and edge records preserve
topology order independently of the execution schedule.
"""
struct BUGStepReport{O,D,E,N,P,X,T}
    order::O
    dz::D
    committed::Bool
    edges::E
    nodes::N
    proposals::P
    execution::X
    truncation::T
    memory::BUGMemoryEstimate
    barriers::NTuple{4,Symbol}
    retries::Int
    normal_component::Nothing
    epsilon_hat_2r::Nothing
    co_range_compression_defect::Nothing
end

"""
    BasisUpdateGalerkin(; order, memory_cap_bytes, trunc=TruncationScheme(),
                         ode=BUGKrylov(), execution=SerialProposals(),
                         frame_atol=1e-12, contraction_optimize=true)

The Ceruti–Kusch–Lubich basis-update and Galerkin method family on generic
trees. Choose [`ParallelBUG1`](@ref), experimental [`ParallelBUG2V2`](@ref), or
experimental [`AugmentedBUG2`](@ref) explicitly. [`BUG`](@ref) is the identical
literature-facing type binding.

Proposal ODEs read frozen frames; reconciliation and outer truncation operate
on a staged state. A zero step is a strict no-op, including report identity.
Nonzero steps currently require matching operator/state scalar types and
unique-fusion (trivial or Abelian) tensor spaces. Real states are not promoted
for complex time. Memory admission uses conservative local dense bounds; it
does not measure RSS. No hidden noise bootstrap is applied to fermionic product
states. An instance must not be shared by simultaneous `step!` calls.
"""
mutable struct BasisUpdateGalerkin{O<:AbstractBUGOrder,
                                  P<:Parallel.AbstractProposalExecution} <: Evolver
    order::O
    trunc::TruncationScheme
    ode::BUGKrylov
    execution::P
    frame_atol::Float64
    memory_cap_bytes::Int
    contraction_optimize::Bool
    last_report::Union{Nothing,BUGStepReport}
end

function BasisUpdateGalerkin(; order::O,
        memory_cap_bytes::Integer,
        trunc::TruncationScheme=TruncationScheme(),
        ode::BUGKrylov=BUGKrylov(),
        execution::P=Parallel.SerialProposals(),
        frame_atol::Real=1e-12,
        contraction_optimize::Bool=true) where
        {O<:AbstractBUGOrder,P<:Parallel.AbstractProposalExecution}
    isfinite(frame_atol) && frame_atol >= 0 ||
        throw(ArgumentError("frame_atol must be finite and nonnegative"))
    memory_cap_bytes > 0 || throw(ArgumentError("memory_cap_bytes must be positive"))
    return BasisUpdateGalerkin(order, trunc, ode, execution, Float64(frame_atol),
        Int(memory_cap_bytes), contraction_optimize, nothing)
end

"""
    BUG

Stable literature acronym for the basis-update and Galerkin method family.
Exactly `const BUG = BasisUpdateGalerkin`; see [`BasisUpdateGalerkin`](@ref).
"""
const BUG = BasisUpdateGalerkin

function _bug_solve(map, dz, initial, ode::BUGKrylov)
    endpoint, info = Contractions.with_workspace_map(map) do workspace
        evolution_exponentiate_backend(workspace, dz, initial;
            ishermitian=false, krylovdim=ode.krylovdim, tol=ode.tol,
            maxiter=ode.maxiter, eager=ode.eager)
    end
    outcome = BUGODEOutcome(info.converged, Float64(info.normres),
                            info.numiter, info.numops)
    info.converged > 0 || throw(BUGSolverFailure(outcome))
    isfinite(norm(endpoint)) || throw(DomainError(norm(endpoint), "nonfinite BUG proposal"))
    return endpoint, outcome
end

function _bug_preflight(ev, state, operator, dz)
    topology(state) == topology(operator) || throw(ArgumentError("BUG topologies differ"))
    eltype(state) === scalartype(operator.tensors[1]) ||
        throw(ArgumentError("BUG currently requires matching state/operator scalar types"))
    eltype(state) <: Real && !isreal(dz) &&
        throw(ArgumentError("complex BUG steps require an explicitly complex state"))
    sector_cost_supported(space(state.tensors[1])) ||
        throw(ArgumentError("BUG supports only trivial and unique-fusion Abelian spaces"))
    isfinite(dz) || throw(ArgumentError("BUG step must be finite"))
    check_arrows(state)
    return nothing
end

function _bug_memory_estimate(ev, state, operator)
    t = topology(state)
    multiplier = ev.order isa ParallelBUG1 ? 2 : 4
    item_bytes = Int[]
    reconciliation = BigInt(0)
    bytes = sizeof(eltype(state))
    for n in 1:nnodes(t)
        local_size = BigInt(hasphys(state, n) ? dim(physspace(state, n)) : 1)
        for child in t.children[n]
            local_size *= multiplier * dim(virtualspace(state, child))
        end
        local_size *= t.parent[n] == 0 ? dim(domain(state[n])) :
                      multiplier * dim(virtualspace(state, n))
        # Retained/core blocks, SVD factors, and exponential Krylov vectors.
        reconciliation += 16 * bytes * local_size
        push!(item_bytes, Int(min(BigInt(typemax(Int)),
            bytes * local_size * (ev.ode.krylovdim + 8))))
    end
    retained = Base.summarysize(state) + Base.summarysize(operator)
    needed = BigInt(retained) + reconciliation + maximum(item_bytes)
    needed <= ev.memory_cap_bytes || throw(Parallel.BoundedFanoutAdmissionError(
        0, :bug_preparation, Int(min(needed - retained, typemax(Int))),
        retained, ev.memory_cap_bytes))
    return BUGMemoryEstimate(retained, item_bytes, Int(reconciliation), ev.memory_cap_bytes)
end

function _bug_proposal_bytes(map::EffectiveMap, base_bytes::Int)
    plan = map.plan
    # The task-local pool may retain one allocation per contraction step,
    # not just the instantaneous planner live peak.
    workspace = (length(plan.steps) + 1) * plan.peak_elements * plan.scalar_bytes +
                plan.known_temporary_peak_bytes + plan.known_permutation_peak_bytes
    return base_bytes + ceil(Int, workspace)
end

include("bug_algorithm.jl")

function step!(ev::BasisUpdateGalerkin, state::TTNS, operator::TTNO, dz::Number)
    iszero(dz) && return state
    _bug_preflight(ev, state, operator, dz)
    estimate = _bug_memory_estimate(ev, state, operator)
    snapshot = copy(state)
    move_center!(snapshot, topology(snapshot).root)
    if ev.order isa AugmentedBUG2
        candidate, edges, nodes, outcomes, execution, proposal_bytes, retained =
            _bug_augmented_candidate(ev, snapshot, operator, dz, estimate)
        barriers = (:basis, :co_range, :level_proposals, :truncation)
    else
        prepared = _bug_prepare(snapshot, operator, ev.order;
            frame_atol=ev.frame_atol, memory_cap_bytes=ev.memory_cap_bytes,
            contraction_optimize=ev.contraction_optimize)
        proposals = _bug_proposals(prepared)
        proposal_bytes = [_bug_proposal_bytes(prepared.maps[n], estimate.proposal_bytes[n])
                          for n in eachindex(prepared.maps)]
        retained = estimate.retained_bytes + Base.summarysize(prepared) +
                   estimate.reconciliation_bytes
        execution = Parallel.proposal_foreach(1:nnodes(state), ev.execution;
            retained_memory_bytes=retained,
            item_memory_bytes=(i, n) -> proposal_bytes[n],
            item_id=(i, n) -> nodeid(topology(state), n),
            memory_cap_bytes=ev.memory_cap_bytes) do n
            proposals[n] = _bug_proposal(prepared, operator, n, dz, ev.ode)
        end
        candidate, edges, nodes = _bug_reconcile(prepared, proposals;
            frame_atol=ev.frame_atol, memory_cap_bytes=ev.memory_cap_bytes)
        outcomes = [p.outcome for p in proposals]
        barriers = (:basis, :co_range, :proposals, :reconciliation)
    end
    truncation = bug_truncate!(candidate, ev.trunc)
    check_arrows(candidate)
    isfinite(norm(candidate)) || throw(DomainError(norm(candidate), "nonfinite BUG state"))
    report = BUGStepReport(ev.order, dz, true, edges, nodes,
        outcomes, execution, truncation,
        BUGMemoryEstimate(retained, proposal_bytes,
                          estimate.reconciliation_bytes, ev.memory_cap_bytes),
        barriers, 0,
        nothing, nothing, nothing)
    copyto!(state.tensors, candidate.tensors)
    state.center = center(candidate)
    ev.last_report = report
    return state
end
