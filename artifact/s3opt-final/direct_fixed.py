"""Conventional baseline repair for noncanonical boolean reduction promotion."""

def fixed_direct_step(original, algorithm, mode):
    step = original(algorithm, mode)

    def commit(state, index, hosts, bins, penalty, inputs):
        assignment, balance, _, dead = step(state, index, hosts, bins, penalty, inputs)
        # Workload indices form a permutation. A placed host at this tick is
        # equivalent to a hit. Derive the pointer increment from the integer
        # assignment rather than promoting CUDA's fused boolean reduction.
        placed = assignment.gather(1, index[:, None])[:, 0]
        pointer = state[2] + (placed >= 0).to(state[2].dtype)
        return assignment, balance, pointer, dead

    return commit
