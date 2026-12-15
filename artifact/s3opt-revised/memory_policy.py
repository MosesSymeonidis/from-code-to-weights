"""Conservative incremental admission envelopes for the unchanged final worker."""
MIB = 1024**2
GIB = 1024**3


def estimate(algorithm, name, n, m, batch, structured, sparse_width=0, observations=0):
    cells = batch * n * m
    graph = batch * n * n
    cube = graph * m
    rivals = batch * m * m
    # Keep room for Python trace objects and per-lane tensor/list staging.
    host = 256 * MIB + 32 * graph + 96 * cells
    gpu = 0
    if name not in ("python", "c"):
        host += 768 * MIB  # compiler, graph capture, and host staging allowance
        gpu = 128 * MIB + 32 * graph + 96 * cells
        if name.startswith(("frozen", "pruned")):
            host += 48 * graph + 48 * cells
            gpu += 64 * graph + 160 * cells
        if algorithm == "C":
            if name.startswith("frozen"):
                # Cost, paired directions, float validity, values, and copies.
                host += 40 * cube
                gpu += 32 * cube
            elif name.startswith("dense-gather"):
                # One int32 dense resident buffer, freshly packed copy and transient staging.
                host += 16 * cube
                gpu += 12 * cube
            elif name.startswith("compact"):
                host += 64 * cells
                gpu += 64 * cells
            elif name.startswith("s3-opt"):
                gpu += 64 * rivals + 96 * cells
                host += 16 * rivals
                if not structured:
                    staging = 40 * batch * n * sparse_width
                    host += 3 * staging
                    gpu += 2 * staging
    if algorithm == "C" and not structured:
        # Sparse Python maps and directional records of the actual lane fixtures.
        host += 160 * observations
        if name == "c":
            host += 16 * cube
    return host, gpu


def budgets(host_available, gpu_free):
    return min(host_available // 4, max(0, host_available - 2 * GIB)), min(
        int(gpu_free * 0.60), max(0, gpu_free - GIB)
    )


def classify(error):
    message = str(error).lower()
    if "outofmemoryerror" in type(error).__name__.lower() or "out of memory" in message:
        return "observed_oom"
    if any(s in message for s in ("mismatch", "noncanonical")):
        return "correctness_failure"
    if any(s in type(error).__name__.lower() for s in ("compile", "backendcompiler")):
        return "compilation_failure"
    return "execution_error"
