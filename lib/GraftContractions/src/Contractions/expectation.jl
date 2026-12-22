# Scalar contractions: overlaps and expectation values
# (PyTreeNet: contractions/state_state_contraction.py + state_operator_contraction.py).

"""
    inner(φ, ψ; plan_cache=nothing, optimize=true) -> ⟨φ|ψ⟩

Full overlap of two TTNS on the same topology (bra `φ` is conjugated).
When many unrelated same-shape pairs are contracted, pass an `EnvCache` as
`plan_cache` to reuse only compiled shape plans; value environments are always
fresh. Set `optimize=false` to use the deterministic env-first plan, which is
appropriate for small exact-action diagnostics where planning latency dominates.
"""
function inner(φ::TTNS, ψ::TTNS;
               plan_cache::Union{Nothing,EnvCache}=nothing,
               optimize::Bool=true)
    φ.topo == ψ.topo || throw(ArgumentError("inner: mismatched topologies"))
    c = plan_cache === nothing ? EnvCache(ψ.topo) :
        _fresh_env_cache_with_plans(plan_cache, ψ.topo)
    r = ψ.topo.root
    return _with_env_transaction(c) do
        _build_env_consistent(c, ψ, nothing, φ, r, 0; optimize)
    end
end

"""
Direct ⟨H bra | H ket⟩ using the zip's prepared gauge and budgeted double layer, including
the Euclidean twist on dual physical legs. Unlike exterior construction
only the upward pass is needed, so release child messages after each node.
"""
function action_overlap(bra::TTNS, op::ZipOperator, ket::TTNS; memory_cap_bytes::Int)
    t = topology(ket)
    cache = _FitDoubleCache(t, op.operator, op.operator)
    messages = _ZipMessages(; cap=memory_cap_bytes)
    for n in postorder(t)
        parent = t.parent[n]
        value = _zip_pair_node!(messages, cache, bra, ket, n, parent)
        parent == 0 && return value
        for child in t.children[n]
            messages.sibling -= Int(Networks._zip_bytes(pop!(cache.envs, (child, n))))
        end
        cache.envs[(n, parent)] = value
        messages.sibling += Int(Networks._zip_bytes(value))
    end
end

"""
    expect(ψ, H::TTNO; cache=EnvCache(ψ.topo)) -> ⟨ψ|H|ψ⟩

Raw (unnormalized) sandwich expectation value. Pass a warm `EnvCache` to reuse
sweep environments; the contraction closes at the orthogonality center so a
cache maintained by a sweep kernel is maximally reused.
"""
function expect(ψ::TTNS, H::TTNO; cache::EnvCache=EnvCache(ψ.topo))
    n = ψ.center
    return _with_env_transaction(cache) do
        for w in neighbors(ψ.topo, n)
            env!(cache, ψ, H, w, n)
        end
        build_env(cache, ψ, H, ψ, n, 0)
    end
end

"""
    expect(ψ, op, site::Symbol; cache=EnvCache(ψ.topo)) -> ⟨ψ|op_site|ψ⟩ / ⟨ψ|ψ⟩

Local single-site expectation value (`op :: P ← P`). Works on a gauge-moved
copy; normalized by construction. The value is the Hilbert-space inner product
of the center tensor with its image under `op`. Closing the legs by a plain
contraction instead would add a fermionic supertrace sign when the root charge
is odd. No environment enters, so `cache` is accepted but left untouched.
"""
function expect(ψ::TTNS, op::AbstractTensorMap, site::Symbol;
                cache::EnvCache=EnvCache(ψ.topo))
    n = nodeindex(ψ.topo, site)
    ϕ = ψ.center == n ? ψ : move_center!(copy(ψ), n)
    A = ϕ.tensors[n]
    return dot(A, absorb_on_leg(A, op, physleg(ϕ, n))) / dot(A, A)
end
