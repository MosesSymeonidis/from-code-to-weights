# Recurrent circuit specifications

Use $R(x)=\max(0,x)$, $J(x)=R(x)-R(x-1)$, and $G_K(x,b)=R(x+Kb-K)$. On integer domains $J(x)=1[x\ge1]$; for $0\le x\le K$ and bit $b$, $G_K(x,b)=bx$. Indices below are zero-based except for PA token IDs and order ranks. Let $N,M,T$ denote workloads, hosts and executed ticks.

## S1/S2/S3 family

The encoder copies graph $g\in\{0,1\}^{N\times N}$, demand $d\in\mathbb R^{N\times2}$, eligibility $e\in\{0,1\}^{N\times M}$, cost and knownness $C,K\in\mathbb R^{M\times N\times N\times2}$, and activation price $\lambda$. Both direction banks are allocated for every policy. In 4A, demands are zeroed; in A/B the knownness bank starts with ones. The encoder installs $P_{hk}=1[k<h]$ and initializes $A\in\mathbb R^{N\times M}$ and scalar $z$ to zero, $B\in\mathbb R^{M\times2}$ to capacity. The driver supplies workload $i$ in the given permutation, with $u_j=1[j=i]$ from an identity row. It owns scheduling the ticks, including a test extra tick. Oracle execution and diagnostics stay outside inference.

For each formula below, $w_g$ is the vector of the named group, numbered from 0. Broadcasts apply the same weights to all positions and ticks.

| Group | Exact operation in pair-v2 |
|---|---|
| conflict | $F_h=\sum_j R(w_0 A_{jh}+w_1g_{ij}+w_2)$ |
| deficit | $D_{hr}=R(w_0d_{ir}+w_1B_{hr}+w_2)$ |
| missing | $U_h=\sum_{j,t}R(w_0A_{jh}+w_1K_{hijt}+w_2)$ |
| gate_cost | $V_{ht}=\sum_jR(w_0C_{hijt}+w_1(1-A_{jh}))$ |
| idle | $I_h=R(w_0\sum_j A_{jh}+w_1)$ |
| gate_idle | $S_h=\sum_t V_{ht}+R(w_0\lambda +w_1(1-I_h))$ |
| legal | $L_h=R(w_0+w_1F_h+w_2\sum_r D_{hr}+w_3U_h+w_4(1-e_{ih}))$ |
| rank | $E_h=S_h+w_0(1-L_h)$, $Q_h=\sum_kR(w_1E_h+w_2E_k+w_3P_{hk})$ |
| complete | $c=R(w_0(\sum_{jh} A_{jh}-N)+w_1)$ |
| pick | $Y_h=R(w_0 L_h+w_1 Q_h+w_2(z+c))$ |
| write | $W_{jh}=R(w_0Y_h+w_1u_j+w_2)$ |
| subtract | $\Delta _{hr}=R(w_0d_{ir}+w_1Y_h+w_2)$ |
| retain | $A'_{jh}=w_0 A_{jh}+W_{jh}$, $B'_{hr}=w_1B_{hr}+w_2\Delta _{hr}$ |
| halt and absorb | $z'=R(w_{halt,0}z+w_{halt,1}+w_{halt,2}\sum_hY_h+w_{absorb,0}c)$ |

`pair` omits completion and absorption $c=0$; `prefix` and `prefix-v2` instead use $Q=PL$, a dense static matvec. Prefix is suited to first fit. It still evaluates generic cost feature branches in the original implementation. In `masked-rank-v2`, replace the entire rank line by $m_{hk}=w_1S_h+w_2S_k+w_3P_{hk}$, $v_{hk}=R(m_{hk})-R(m_{hk}-w_0)$, $Q_h=\sum_k R(v_{hk}+L_k-1)$. With rank [1,1,−1,1], the integer comparison saturates to a bit and only legal rivals contribute. The 18-slot pruned prefix keeps conflict, two legality slots, fixed prefix, completion, pick, write, assignment retention and halt/absorb, passes balances through and precomputes the identity. Its 4A encoder checks zero demand and universal eligibility. References are `outputs/phase10/circuit.py:29–140`, `outputs/phase10b/replication/weighted_assisted_architecture.py:109–135` and `outputs/phase10b/optimize.py:21–57`.

With the selected banks, the winner is one-hot or zero. If none fits, $z'$ becomes one and later picks are zero. When all rows have been assigned, the completion hinge suppresses new writes and cancels dead-end assertion. The decoder checks binary at-most-one assignment rows, finite nonnegative integer balances and binary dead bit. It decodes each row with $A_{j:}(1,\ldots,M)^\top-1$, reports the row-count sum as pointer, and uses dead bit then completion count for status. It does not choose a host. The Phase 10 runner and scorer traverse the external order even after a dead end. The scorer adds the extra tick at the last address and compares raw state stability.

For the archived NumPy code all full variants use $O(NM+M^2+N^2)$ per tick, including the per-tick $N\times N$ identity allocation. Prefix uses dense matvec and pair/masked form dense $M^2$ rival intermediates. Additional working space is bounded by $O(NM+M^2+N^2)$; prefix's rival vector itself is $O(M)$. Encoded persistence is $O(MN^2+M^2+NM+N^2)$, mutable recurrence $O(NM+M)$. Pruned prefix has $O(NM+M^2)$ per tick and $O(N^2+M^2+NM)$ persistent space. Address reuse or direct construction can remove the per-tick $N^2$ term. Full work multiplies per-tick complexity by $T\le N$ for scheduled execution, plus preparation/decoding and any extra verification tick. Retaining every decoded transition adds $O(T(N+M))$.

### Bounded equivalence of the selected operations

For the active banks and canonical integer state, the conflict and missing terms count vetoes, deficits are nonnegative, and the legal hinge is one exactly when all active tests pass. The selected cost/debit gates use bounds 7 and 16. A legal pair-ranked host sees no competing illegal rival if the barrier exceeds the maximum legal score; with 32 workloads, a nonempty host has at most $2(7)(31)=434$ accumulated cost and a vacant host at most 16 activation. Below the barrier, only a lower energy or tied earlier host gives a positive integer rival margin. Pick therefore selects exactly one minimal legal host, or zero if none qualify. The write preserves canonical one-hot state, and the terminal guards preserve completed/dead-end states. This is a conditional exact-arithmetic induction for the designated banks and envelope. It does not apply to zero banks, the unconstrained masked saturation width, the original pilot terminal behavior, or the archived 59 barrier over the entire 32-workload domain.

## Programmed Attention (PA)

PA has typed arrays $N\times10$, $N^2\times10$, $M\times10$, $1\times10$ for workloads, directed pair tokens, hosts and controller. Workload channels hold ID, ID squared, order rank, assigned host and its square; 4B/C add two demands and squared rank. Pair tokens hold victim rank, peer ID, and conflict bit. Host channels start with ID and its square, extend with two recurrent balances and 4C activation price plus five diagnostics. Control holds rank $p$, length $N$, and status $s\in\{0,1,2\}$. 4C adds cost/known $M\times N^2\times4$ and eligibility $M\times N\times3$ banks. The assignment sentinel is zero. Type-specific channels and padding are fixed.

- **Projected hard attention.** For affine maps (q,k,v), output $v(x_{\arg\max_j q(y)\cdot k(x_j)})$, first maximum on ties. Constant projections broadcast the controller rank to edges. Peer query ((2j,-1)) against workload key ((j',j'^2)) uniquely retrieves peer assignment $a,a^2$, as the logit is (j^2-(j'-j)^2). The edge produces $f=R(g-|r-p|)$, with absolute value represented by two ReLUs.
- **Blockers and 4A choice.** Host (h) scores edges by (2ha-a^2+f/2). The retrieved pair (a^*,f^*) yields $b_h=R(f^*-|h-a^*|)$. Controller chooses with maximum (-h-33 b_h), returning host, host square and rejected bit; all-rejected selection is canceled by control.
- **4B capacity.** Demand-read logits (2pr'-r'^2) retrieve current two resources. Rejection is $J(b_h+\sum_r J(d_r-B_{hr}))$. Debit is $G_{16}(d_r,R(\mathrm{advance}-|h-h^*|))$, subtracted residually.
- **4C aggregation and choice.** Membership $m=R(1-|r-p|-|a-h|)$. A direction contributes $R(C+7m+7K-14)$; absence contributes $R(m-K)$. With $Q=K_{\text{projection}}=1$ the unnormalized head computes per-host sums of the two costs, two missing bits and membership count. Add $G_{16}(\lambda ,R(1-\sum m))$. Read eligibility by the same squared-rank retrieval as demand. Rejection is $J(b_h^{\rm capacity}+U_{h,0}+U_{h,1}+1-e_{ih})$. Maximize $-h-33 S_h-33(\mathrm{SCORE\_LIMIT}+1)\,b_h^{\rm weighted}$, with source constant SCORE_LIMIT $=450$. The bound 434 for the actual incremental score uses vacant versus occupied exclusivity.
- **Control and write.** From choice rejection $b$, advance $v=R(1-s-b)$, completion $c=R(p-N-32s-32b+1)$, and dead increment trigger $R(b-s)$. Residually update pointer by (v) and status by (2R(b-s)+c). A commit head broadcasts (p,v,h^*,(h^*)^2); write bit $R(v-|r-p|)$ gates target and old host channels using $G_{32^2}$. Add their difference to each workload row. The encoder/decoder and bounded driver allocate, start, apply and read the recurrent block; pointer, host selection, resource updates and stopping flags are internal. Coefficients are shared across all token positions and repeated passes.

Unpadded PA has $O(N^3+MN^2)$ work and upper-bound core transient space per tick, from dense peer scores and host-edge comparisons. Persistent storage is $O(N^2+M)$ in A/B, with $O(MN^2)$ weighted inputs in C. Padded PA controls replace the real extents with padding extents in these dominant terms while preserving true completion length. Whole-run arithmetic multiplies by executed ticks. See `src/bp_wsp/wsp/{encoding,model,capacity,interference,circuits}.py`, `outputs/phase7/complexity_analysis.md:3–30` and `outputs/final/architecture_comparison.md:42–68`.

## Programmed MLP (PM)

Let $P=32$. Conflict, eligibility and assignment are $P\times P$; demand and recurrent balance are $P\times2$; terminal rank is (P); pointer is (P+1) one-hot with sentinel; status has three one-hot entries; diagnostics are $P\times5$. Activation is scalar and the 4C bank is $P\times P\times P\times4$ with two costs and two knownness channels. A/B use an empty cost bank. The encoder orders workload axes and marks padded hosts ineligible. The decoder verifies canonical registers, remaps by order, and returns balances and status. Driver stops at terminal state or tick bound.

1. Current bit $c_i=G_1(p_i,s_{run})$. Read each graph and eligibility column via (\sum_iG_1(x_{ij},c_i)); demand via (\sum_iG_{16}(d_{ir},c_i)). Blocker $b_h=J(\sum_j G_1(A_{jh},g_j^{current}))$.
2. For B/C add $J(d_r^{current}-B_{hr})$ over resources to rejection. For C form $m_{ijh}=R(c_i+A_{jh}-1)$. Directional sum is (\sum_{ij}G_7(C_{ijht},R$m_{ijh}+K_{ijht}-1$)) and missing is (\sum_{ijt}R$m_{ijh}-K_{ijht}$). Score adds $G_{16}(\lambda ,R(1-\sum_jA_{jh}))$. In A/B scores are zero.
3. Legality $L_h=1-J(b_h+\text{shortages}+\text{missing}+1-e_h^{current})$. Rival (k) contributes $G_1(J(S_h-S_k+1[k<h]),L_k)$. Winner $Y_h=G_1(R(1-\sum_k\mathrm{rival}_{hk}),L_h)$.
4. Advance $v=\sum_hY_h$, done $q=G_1(\sum_i G_1(\mathrm{last}_i,c_i),v)$. Update $A_{ih}+G_1(c_i,Y_h)$, $B_{hr}-G_{16}(d_r^{current},Y_h)$ in B/C, $p'=p+G_1(\mathrm{shift}(p),v)-G_1(p,v)$, $s'=(v-q,s_{done}+q,s_{dead}+s_{run}-v)$. The five weighted diagnostics are scratch. Observable state absorbs at termination. Gates, comparator and reducer maps are broadcast across the axes and reused at every tick.

No attention is applied. Static fan-out, reshapes, reductions, and residual copies connect branches. PM is a structured affine/ReLU DAG with nine depths under the Phase 7 longest-path convention, not a materialized dense sequential MLP. Per-tick work and core storage are $O(P^2)$ A/B and $O(P^3)$ C, independent of real $N,M\le P$; work over (T) ticks multiplies by (T). See `src/bp_wsp/wsp/mlp.py:27–175`, `src/bp_wsp/mlp_evaluation.py:19–77` and `outputs/phase7/{mlp_weight_construction,complexity_analysis}.md`.

## What mathematical construction fixes

PA and PM both instantiate a scheduling-specific graph and its coefficients through the same analytical construction. In PA the squared-distance address identifies the required token, the blocker bonus is less than the unit mismatch penalty, and the host priority constants follow from the host and cost bounds. PM avoids packed absolute priorities by saturating integer differences and then masking illegal rivals. In both cases the state equations connect the chosen host to gated writes and observable terminal absorption. The corresponding derivations are recorded in the Phase 4 arithmetic notes and Phase 7 weight construction, with a bounded PA induction in Phase 6. Verification compares independently generated transitions, including weighted diagnostics and terminal state. See [construction history](architecture_provenance.md) for the design and debugging chronology.

## Layout and scaling variants of PA

Phase 8 pads both axes to 32 while preserving the true completion length. Weighted PA uses its original graph, weights and existing eligibility bank for padded-host exclusion. A/B add a static padded-host bit in host column 4 and an extra binary OR \$J(b_h+\mathrm{pad}_h)\$ before choice. The two extra affine banks store nine slots, giving 323 and 442 overall. All 32-axis layouts still execute dense attention. Phase 9 Type B widens the external token axes and leaves the original graph/weights unchanged. Type C binds the same constructors to 128 instead of 32. It changes 11 bank entries in 4A/B and 13 in 4C, with the same coefficient counts. PA formulas above then use 129 for the priority stride, \$128^2\$ for squared-ID gating, 128 in control and \$14(128-1)+16\$ for the source score limit. The structure and \$N,M\$ work formulas stay the same. See `src/bp_wsp/layout_evaluation.py:22–65` and `outputs/phase9/extension_requirements.md:3–11`.

## Later execution derivatives

Phase 11 exports the archived forward operations and numerical banks to PyTorch. Batched execution shares the bank and replicates lane data. Phase 12/12A alter execution and input handling. Phase 13 comparison retains distinct configured graphs/banks and performs no further synthesis. The optimized weight/range variants must be cited by checkpoint, with backend changes distinguished from architecture and numerical changes. See `outputs/phase11/methods.md:3–30`, `outputs/phase12a/codex_model_audit.md:188–190` and `outputs/phase13/synthesis_methodology.md:14`.
