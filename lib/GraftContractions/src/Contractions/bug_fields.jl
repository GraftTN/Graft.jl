# Only the directed boundary transfers survive each contraction; plans may be
# reused by shape, but no previous reference's values enter a BUG projection.
function _bug_transfer!(cache::_FitCache, reference::TTNS, state::TTNS,
                        u::Int, v::Int, T::DataType; optimize, memory_cap_bytes)
    incoming = filter(!=(v), neighbors(cache.topo, u))
    for w in incoming
        _bug_transfer!(cache, reference, state, w, u, T; optimize, memory_cap_bytes)
    end
    H = cache.operator
    spec, operands = H === nothing ? _fit_build_env_spec(cache, reference, state, u, v) :
        _fit_operator_build_env_spec(cache, reference, state, H, u, v)
    plan, _ = Planning.get_or_plan!(cache.plans, :bug_transfer, spec, operands, T;
                                    optimize, memory_cap_bytes)
    cache.envs[(u, v)] = Planning.execute(plan, operands)
    for w in incoming
        delete!(cache.envs, (w, u))
    end
    return nothing
end

# The reference center supplies output spaces, not tensor values.
function _bug_projection_spec(reference::TTNS, state::TTNS,
                              H::Union{Nothing,TTNO}, n::Int;
                              optimize, memory_cap_bytes)
    t = reference.topo
    t == state.topo || throw(ArgumentError("BUG projection: state topologies differ"))
    reference.hasphys == state.hasphys ||
        throw(ArgumentError("BUG projection: state physical-leg layouts differ"))
    if H !== nothing
        t == H.topo || throw(ArgumentError("BUG projection: operator topology differs"))
        reference.hasphys == H.hasphys ||
            throw(ArgumentError("BUG projection: operator physical-leg layout differs"))
    end
    cache = _FitCache(t, H)
    T = _fit_scalar_type(cache, reference, state)
    for w in neighbors(t, n)
        _bug_transfer!(cache, reference, state, w, n, T; optimize, memory_cap_bytes)
    end
    spec, operands = _fit_project_spec(cache, reference, state, n)
    if n == t.root
        # The closed transfer uses a (bra, op?, ket) cap. The open map
        # instead needs (ket, op?, output), as in the local effective field.
        # Rebuild the cap in that order, rather than braiding an odd root
        # charge across its dual and inheriting an extra pivotal sign.
        slot = H === nothing ? length(operands) : length(operands) - 1
        order = reverse(eachindex(spec.labels[slot]))
        capspace = reduce(⊗, (space(operands[slot], i) for i in order))
        operands = Base.setindex(operands, _fit_root_cap!(cache, T, capspace), slot)
        spec.labels[slot] = spec.labels[slot][order]
    end
    return cache.plans, spec, operands, T
end

function _bug_projection(reference::TTNS, state::TTNS, H::Union{Nothing,TTNO}, n::Int;
                         memory_cap_bytes)
    plans, spec, operands, T = _bug_projection_spec(reference, state, H, n;
        optimize=true, memory_cap_bytes)
    plan, _ = Planning.get_or_plan!(plans, :bug_projection, spec, operands, T;
                                    memory_cap_bytes)
    result = Planning.execute(plan, operands)
    twists = _euclidean_output_legs(reference, n)
    if H === nothing && hasphys(reference, n)
        # The physical ket leg is directly open, not contracted through an
        # operator. It does not acquire a local physical-loop twist.
        twists = filter(!=(physleg(reference, n)), twists)
    end
    isempty(twists) || twist!(result, twists)
    space(result) == space(reference[n]) ||
        throw(SpaceMismatch("BUG projection: output space differs from reference center"))
    return result
end

"""
    bug_project_state(reference, state, n; memory_cap_bytes=nothing)

Contract `state` against the conjugate noncenter tensors of `reference`.
The open virtual legs belong to `reference`, which may have different edge
spaces from `state`. The reference tensor at `n` defines the result space;
its entries are not read. For fixed isometric components this is the Hilbert
adjoint of inserting a local tensor at `n` in the reference tree.
`memory_cap_bytes` limits each contraction plan's estimated live memory.
"""
function bug_project_state(reference::TTNS, state::TTNS, n::Int;
                           memory_cap_bytes::Union{Nothing,Real}=nothing)
    return _bug_projection(reference, state, nothing, n; memory_cap_bytes)
end

"""
    bug_project_field(reference, state, H, n; memory_cap_bytes=nothing)

Project the unscaled field `H * state` into the reference coordinate at `n`.
Rectangular joint state/operator transfers contract the full field directly,
without constructing a bond-expanded state. Neither input tree is regauged.
`memory_cap_bytes` limits each contraction plan's estimated live memory.
"""
function bug_project_field(reference::TTNS, state::TTNS, H::TTNO, n::Int;
                           memory_cap_bytes::Union{Nothing,Real}=nothing)
    return _bug_projection(reference, state, H, n; memory_cap_bytes)
end

"""
    bug_reduced_field(reference, H, n; optimize=true, memory_cap_bytes=nothing) -> EffectiveMap

Freeze the linear unscaled BUG field for a local ODE at node `n`. The
noncenter tensors of `reference` define the subtree and complementary
components; only the space of its center tensor enters the map. All value
operands are owned by the map, and each call uses independent workspace.
The caller supplies the step scale separately. `memory_cap_bytes` limits
each contraction plan and the prepared static layout, not process peak RSS.
"""
function bug_reduced_field(reference::TTNS, H::TTNO, n::Int; optimize::Bool=true,
                           memory_cap_bytes::Union{Nothing,Real}=nothing)
    plans, projection, operands, T = _bug_projection_spec(reference, reference, H, n;
        optimize, memory_cap_bytes)
    # Slot 1 becomes the ODE input. The last operand is the only borrowed
    # static value (the local TTNO tensor); all transfers and caps are fresh.
    statics = (operands[2:end-1]..., copy(last(operands)))
    spec = ContractionSpec(projection.labels, projection.conjs, projection.nopen,
                           projection.out_partition, 1;
                           preferred_slots=projection.preferred_slots[2:end])
    plan, _ = Planning.get_or_plan!(plans, :bug_reduced_field, spec, operands, T;
                                    optimize, memory_cap_bytes)
    live = isfinite(plan.sector_live_peak_bytes) ?
           max(plan.live_peak_bytes, plan.sector_live_peak_bytes) : plan.live_peak_bytes
    layout_cap = memory_cap_bytes === nothing ? Inf : max(0.0, memory_cap_bytes - live)
    return EffectiveMap(plan, statics, _euclidean_output_legs(reference, n);
                        static_layout_cap_bytes=layout_cap)
end
