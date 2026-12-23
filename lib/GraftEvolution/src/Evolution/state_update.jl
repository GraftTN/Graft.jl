function _replace_state!(dst::TTNS, src::TTNS)
    topology(dst) == topology(src) || throw(ArgumentError("state topologies differ"))
    dst.hasphys == src.hasphys || throw(ArgumentError("state physical layouts differ"))
    spacetype(dst) == spacetype(src) || throw(ArgumentError("state spacetypes differ"))
    for n in 1:nnodes(dst.topo)
        update_tensor!(dst, n, copy(src.tensors[n]); gauge=false)
    end
    dst.center = center(src)
    check_arrows(dst)
    return dst
end
