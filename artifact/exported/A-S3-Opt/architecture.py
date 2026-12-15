"""Static-shape, batched lowering of the frozen pilot transitions."""
import torch

from pilot_backend import affine, gate, pack as pack_one, row, threshold


def pack(items, algorithm, structured):
    n = len(items[0]["order"])
    clocks = torch.tensor([item["order"] for item in items]).T.contiguous()
    packed = [pack_one(item, algorithm, item.get("factors")) for item in items]
    orders = clocks.T
    stack = lambda k: torch.stack([args[k] for args, _ in packed])
    by_tick = lambda k: torch.stack([args[k][idx] for (args, _), idx in zip(packed, orders)]).transpose(0, 1).contiguous()
    balance = stack(2)
    if algorithm == "A":
        lanes = [[args[0][offsets[i]:offsets[i+1]] for i in order]
                 for args, (order, offsets, *_rest) in packed]
        width = max(1, max(len(lane) for clocks_ in lanes for lane in clocks_))
        edges = torch.full((n, len(items), width), n, dtype=torch.int64)
        for b, scenario in enumerate(lanes):
            for t, lane in enumerate(scenario):
                edges[t, b, :len(lane)] = lane
        return balance, clocks, edges
    args = (balance, clocks, by_tick(0), by_tick(1))
    if algorithm == "B":
        return args
    penalty = torch.tensor([item["penalty"] for item in items])[:, None]
    args += (penalty, by_tick(3))
    if structured:
        return (*args, by_tick(4), by_tick(5))
    width = max(1, max(len(lane) for tensors, _ in packed for lane in tensors[4:]))
    lanes = torch.zeros((n, len(items), width, 5), dtype=torch.int64)
    for b, (tensors, (order, *_)) in enumerate(packed):
        for t, i in enumerate(order):
            lane = tensors[4+i]
            lanes[t, b, :len(lane), :4] = lane
            lanes[t, b, :len(lane), 4] = 1
    return (*args, lanes)


def transition(algorithm, structured, bank, patch, integer_commit=False):
    def step(state, i, hosts, bins, penalty, inputs):
        assignment, balance, pointer, dead, *aux = state
        index = i[:, None]
        if algorithm == "A":
            (edges,) = inputs
            (blocked,) = aux
            current = blocked.gather(1, index[:, :, None].expand(-1, -1, hosts.numel())).squeeze(1)
            legal = affine(bank["availability"], current).clamp_min(0)
        else:
            graph, demand, *cost_data = inputs
            if algorithm == "B":
                (blocked,) = aux
                current = blocked.gather(1, index[:, :, None].expand(-1, -1, hosts.numel())).squeeze(1)
                fit = gate(bank["nonnegative_step"], affine(bank["slack"], balance, demand[:, None]))
                legal = gate(bank["three_way_legality"], gate(bank["unblocked"], current.int()), fit[..., 0], fit[..., 1])
            else:
                eligible, *cost_data = cost_data
                members = assignment[:, :, None] == hosts
                clear = threshold(bank, "zero_on_nonnegative_counts", (members & graph[:, :, None]).sum(1))
                fit = [threshold(bank, "nonnegative", affine(row(bank["CapacitySlack"], j),
                       balance[..., 0], balance[..., 1], demand[:, :1], demand[:, 1:])) for j in range(2)]
                occupancy = members.sum(1)
                empty = threshold(bank, "zero_on_nonnegative_counts", occupancy)
                if structured:
                    tx, rx = cost_data
                    tx_hist, rx_hist = aux
                    outgoing = (rx_hist * ((tx[:, :, None] + bins) % 8)).sum(-1)
                    incoming = (tx_hist * ((rx[:, :, None] + bins) % 8)).sum(-1)
                    observed = 1
                else:
                    peer, host, outbound, inbound, valid = cost_data[0].unbind(-1)
                    active = (assignment.gather(1, peer) == host).long() * valid
                    zeros = torch.zeros_like(occupancy)
                    outgoing = zeros.scatter_add(1, host, active * outbound)
                    incoming = zeros.scatter_add(1, host, active * inbound)
                    known = zeros.scatter_add(1, host, active)
                    observed = threshold(bank, "zero_on_nonnegative_counts", 2 * occupancy - known)
                legal = affine(row(bank["BooleanMeet"]["host_legality"]), eligible, *fit, clear, observed).clamp_min(0)
                score = affine(row(bank["ScoreReadout"]), outgoing, incoming, empty * penalty)
                tie = hosts[None, :] < hosts[:, None]
                diff = patch * affine(row(bank["RivalDifference"]), score[:, :, None], score[:, None, :])
                rivals = threshold(bank, "strictly_positive", diff + tie.int())
                count = affine(row(bank["BooleanMeet"]["legal_rival_mask"]), legal[:, None], rivals).clamp_min(0).sum(-1)
                choice = affine(row(bank["WinnerReadout"]), legal,
                                threshold(bank, "zero_on_nonnegative_counts", count)).clamp_min(0)
        if algorithm != "C":
            prefix = (legal.cumsum(-1) - legal).clamp_max(1)
            choice = (affine(bank["first_host"], legal, prefix).clamp_min(0) if algorithm == "A"
                      else gate(bank["first_host"], legal, prefix))
        hit = choice.bool() & ~dead[:, None]
        committed = hit.sum(-1, dtype=torch.int64).clamp_max(1) if integer_commit else hit.any(-1)
        dead = dead | ~choice.bool().any(-1)
        assignment = assignment.scatter(1, index, (hit * (hosts + 1)).sum(-1, keepdim=True) - 1)
        pointer = affine(bank["cursor_increment"], pointer, committed.int()) if algorithm == "B" else pointer + committed
        if algorithm == "A":
            targets = edges[:, :, None].expand(-1, -1, hosts.numel())
            # Each real target occurs once. Padding routes a zero update to a dummy row.
            prior = blocked.gather(1, targets)
            update = affine(bank["CounterAddAffine"], prior, hit[:, None].int()) - prior
            aux = [blocked.scatter_add(1, targets, update * (edges != assignment.size(1))[:, :, None])]
        elif algorithm == "B":
            aux = [torch.where(hit[:, None], gate(bank["boolean_or"], blocked.int(), graph[:, :, None].int()).bool(), blocked)]
            balance = affine(bank["subtract"], balance, hit[:, :, None] * demand[:, None])
        else:
            balance = balance - hit[:, :, None] * demand[:, None]
            if structured:
                aux = [hist + (hit[:, :, None] & (f[:, :, None] == bins))
                       for hist, f in zip(aux, (tx, rx))]
        return assignment, balance, pointer, dead, *aux
    return step



def compile_transition(step, conservative_cpu=False):
    """Limit CPU fusion for arbitrary C when the default lowering fails qualification."""
    options = {"max_fusion_size": 1} if conservative_cpu else {}
    return torch.compile(step, backend="inductor", fullgraph=True, dynamic=False, options=options)

def run(data, algorithm, structured, step, trace=False, direct=False, direct_constants=0):
    balance, clocks, *inputs = data
    n, b = clocks.shape
    m = balance.size(1)
    device = balance.device
    hosts = torch.arange(m, device=device)
    bins = torch.arange(8, device=device)
    assignment = torch.full((b, n), -1, device=device, dtype=torch.int64)
    pointer = torch.zeros(b, device=device, dtype=torch.int64)
    dead = torch.zeros(b, device=device, dtype=torch.bool)
    if direct:
        aux = ()
    elif algorithm == "A":
        aux = (torch.zeros((b, n+1, m), device=device, dtype=torch.int32),)
    elif algorithm == "B":
        aux = (torch.zeros((b, n, m), device=device, dtype=torch.bool),)
    elif structured:
        aux = tuple(torch.zeros((b, m, 8), device=device, dtype=torch.int32) for _ in range(2))
    else:
        aux = ()
    penalty = inputs.pop(2) if algorithm == "C" else None
    constants = tuple(inputs[-direct_constants:]) if direct_constants else ()
    if direct_constants:
        del inputs[-direct_constants:]
    state = assignment, balance, pointer, dead, *aux
    log = []
    for i, *tick_inputs in zip(clocks.unbind(0), *(t.unbind(0) for t in inputs)):
        state = step(state, i, hosts, bins, penalty, (*tick_inputs, *constants))
        if trace:
            log.append(state[:4])
    return log + [log[-1]] if trace else state[:4]
