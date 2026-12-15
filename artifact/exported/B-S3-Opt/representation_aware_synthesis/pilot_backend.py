"""Eager tensor execution of the sealed pilot graphs on bounded integer inputs."""
import torch


def affine(spec, *values):
    return sum(weight * value for weight, value in zip(spec["weights"], values, strict=True)) + spec["bias"]


def gate(spec, *values):
    return sum(w * affine(row, *values).clamp_min(0)
               for w, row in zip(spec["output_weights"], spec["relu"], strict=True)) + spec["output_bias"]


def row(spec, k=0):
    return dict(weights=spec["weights"][k], bias=spec["bias"][k])


def threshold(bank, name, value):
    spec = bank["ThresholdStep"]
    head = spec[name]
    return sum(w * (slope * value + bias).clamp_min(0)
               for w, (slope,), bias in zip(head["readout_weights"][0], spec["hidden_weights"],
                                            head["hidden_bias"], strict=True)) + head["readout_bias"][0]


def pack(item, algorithm, factors):
    order = item["order"]
    graph = torch.tensor(item["graph"], dtype=torch.bool)
    graph.fill_diagonal_(False)
    demand = torch.tensor(item["demand"], dtype=torch.int32)
    balance = torch.tensor(item["capacities"], dtype=torch.int32)
    n, m = len(order), len(balance)
    edges = ()
    if algorithm == "A":
        rank = torch.empty(n, dtype=torch.int64)
        rank[order] = torch.arange(n)
        indices = (graph & (rank[:, None] < rank)).nonzero()
        offsets = torch.cat((torch.zeros(1, dtype=torch.int64), indices[:, 0].bincount(minlength=n).cumsum(0)))
        edges = tuple(offsets.tolist())
        graph = indices[:, 1].contiguous()
    args = [graph, demand, balance]
    if algorithm == "C":
        args += [torch.tensor(item["eligible"], dtype=torch.int32)]
        if factors is None:
            lanes = [[] for _ in order]
            for i, j, h, value in item["costs"]:
                lanes[i].append((j, h, value, 0))
                lanes[j].append((i, h, 0, value))
            edges = tuple(torch.tensor(lane, dtype=torch.int64).reshape(-1, 4) for lane in lanes)
            args += list(edges)
            edges = ()
        else:
            args += [torch.as_tensor(f, dtype=torch.int32) for f in factors]
    return tuple(args), (order, edges, item["penalty"], n, m)


def forward(data, algorithm, bank, patch, trace=False):
    args, (order, offsets, penalty, n, m) = data
    graph, demand, initial = args[:3]
    device = graph.device
    balance = initial.clone()
    assignment = torch.full((n,), -1, device=device, dtype=torch.int64)
    hosts = torch.arange(m, device=device)
    blocked = torch.zeros((n, m), device=device, dtype=torch.bool if algorithm == "B" else torch.int32)
    dead = torch.zeros((), device=device, dtype=torch.bool)
    pointer = torch.zeros((), device=device, dtype=torch.int64)
    log = []
    if algorithm == "C":
        eligible = args[3]
        structured = len(args) == 6 and args[4].dtype == torch.int32
        if structured:
            tx, rx = args[4:]
        bins = torch.arange(8, device=device)
        tx_hist = torch.zeros((m, 8), device=device, dtype=torch.int32)
        rx_hist = torch.zeros_like(tx_hist)
        tie = hosts[None, :] < hosts[:, None]
    for i in order:
        if algorithm == "A":
            legal = affine(bank["availability"], blocked[i]).clamp_min(0)
        elif algorithm == "B":
            slack = affine(bank["slack"], balance, demand[i])
            fit = gate(bank["nonnegative_step"], slack)
            legal = gate(bank["three_way_legality"], gate(bank["unblocked"], blocked[i].int()),
                         fit[:, 0], fit[:, 1])
        else:
            residents = assignment[:, None] == hosts
            clear = threshold(bank, "zero_on_nonnegative_counts", (residents & graph[i, :, None]).sum(0))
            fit = [threshold(bank, "nonnegative", affine(row(bank["CapacitySlack"], j),
                   balance[:, 0], balance[:, 1], *demand[i])) for j in range(2)]
            occupancy = residents.sum(0)
            empty = threshold(bank, "zero_on_nonnegative_counts", occupancy)
            if structured:
                outgoing = (rx_hist * ((tx[i, :, None] + bins) % 8)).sum(1)
                incoming = (tx_hist * ((rx[i, :, None] + bins) % 8)).sum(1)
                observed = 1
            else:
                peer, host, outbound, inbound = args[4+i].T
                active = (assignment[peer] == host).long()
                zeros = torch.zeros_like(hosts)
                outgoing = zeros.index_add(0, host, active * outbound)
                incoming = zeros.index_add(0, host, active * inbound)
                known = zeros.index_add(0, host, active)
                observed = threshold(bank, "zero_on_nonnegative_counts", 2 * occupancy - known)
            legal = affine(row(bank["BooleanMeet"]["host_legality"]), eligible[i], *fit, clear, observed).clamp_min(0)
            score = affine(row(bank["ScoreReadout"]), outgoing, incoming, empty * penalty)
            diff = patch * affine(row(bank["RivalDifference"]), score[:, None], score[None, :])
            rivals = threshold(bank, "strictly_positive", diff + tie.int())
            count = affine(row(bank["BooleanMeet"]["legal_rival_mask"]), legal, rivals).clamp_min(0).sum(1)
            choice = affine(row(bank["WinnerReadout"]), legal,
                            threshold(bank, "zero_on_nonnegative_counts", count)).clamp_min(0)
        if algorithm != "C":
            # Native scan fuses the sealed Boolean-OR prefix network on bit-valued lanes.
            prefix = (legal.cumsum(0) - legal).clamp_max(1)
            choice = (affine(bank["first_host"], legal, prefix).clamp_min(0) if algorithm == "A"
                      else gate(bank["first_host"], legal, prefix))
        hit = choice.bool() & ~dead
        committed = hit.any()
        dead = dead | ~choice.bool().any()
        assignment[i] = (hit * (hosts + 1)).sum() - 1
        pointer = affine(bank["cursor_increment"], pointer, committed.int()) if algorithm == "B" else pointer + committed
        if algorithm == "A":
            targets = graph[offsets[i]:offsets[i+1]]
            blocked[targets] = affine(bank["CounterAddAffine"], blocked[targets], hit.int())
        elif algorithm == "B":
            blocked = torch.where(hit, gate(bank["boolean_or"], blocked.int(), graph[i, :, None].int()).bool(), blocked)
            balance = affine(bank["subtract"], balance, hit[:, None] * demand[i])
        else:
            balance = balance - hit[:, None] * demand[i]
            if structured:
                tx_hist += hit[:, None] & (tx[i, :, None] == bins)
                rx_hist += hit[:, None] & (rx[i, :, None] == bins)
        if trace:
            log.append(decode((assignment, balance, pointer, dead)))
    if trace:
        return log + [decode((assignment, balance, pointer, dead))]
    return assignment, balance, pointer, dead


def decode(state):
    placement, balance, pointer, dead = (value.tolist() for value in state)
    return (tuple(placement), pointer, "dead_end" if dead else "done" if pointer == len(placement)
            else "running", tuple(map(tuple, balance)))
