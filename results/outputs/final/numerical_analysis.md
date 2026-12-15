# Numerical precision

For eligible hosts the weighted attention choice uses the packed priority
−h−33s, where h is the one-based host index and s its integer candidate
score. An additional rejection penalty is applied for ineligible hosts.
The exact priorities for host 1 at score 64 and host 32 at score 63 are
−2113 and −2111. Maximization correctly selects host 32. IEEE binary16
has spacing two between adjacent representable values near magnitude
2112. Both odd integers lie on midpoints. Round-to-nearest, ties-to-even
maps each to −2112. First-index argmax then selects host 1.

The failure is introduced when finite precision represents the packed
key projection. Argmax observes the tie and follows its existing rule.
The archive reproduces the quantization directly with a cast. This is a
choice-primitive counterexample, since the original weighted attention
implementation rejects full float16 execution.

The MLP forms the difference sₕ−sₖ plus a binary tie offset and uses
ReLU(x)−ReLU(x−1) to test whether a legal rival outranks the candidate.
Eligibility is applied separately. In the near-tie example the comparison
operands and differences remain small exactly representable integers.
There is no multiplication by 33 or addition of the host ID to a large
score before comparing. This preserves distinction between a true tie and
a one-unit score advantage. The targeted recurrent regression uses 32
host slots, and the 72 exploratory MLP float16 runs matched all 976
decisions.

The diagnosis concerns this packed priority and the tested score
representation. An attention block can adopt a different priority
construction. Neither the scalar counterexample nor the exploratory
runs establish a general half-precision property of either architecture.
Float32 and float64 remain the supported modes within the declared bounds.
[Archived probe](../phase8/float16_probe.json) · [Phase 7 precision data](../phase7/precision_results.csv) · [Figure](figures/float16_collision.pdf)
