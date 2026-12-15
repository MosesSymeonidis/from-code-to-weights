# Derived network exports: verification

All 19 registered circuit configurations were exported, with a second
C-S3-Opt graph for arbitrary interference. Every one-tick graph was traced
from the actual archived PyTorch tensor implementation using `make_fx`, then
serialized with `torch.export`. The graph input contract, output feedback,
ATen operators and exact lifted tensor constants are recorded in each
network directory.

Each serialized graph was loaded again and its recurrent transition was
compared with the original source transition at each fixture tick. The full
decoded trajectory was compared against the archived expected trajectory.
The standalone `model.py` drivers were also independently replayed using
only the serialized program and tensor fixtures.

| Check | Result |
|---|---:|
| Registered configurations | 19 |
| Serialized transition graphs | 20 |
| Decoded fixture states (includes terminal observations) | 164 exact |
| Raw recurrent tensor comparisons | 773 exact |
| Standalone graph replay | 20/20 passed |

These checks are offline CPU fixture qualification, not new performance
measurements, independent random scenarios, or new construction trials.
The arbitrary C fixture is derived by materializing directional costs from
the structured fixture; both paths match the same oracle. The graphs are
specialized to the fixture shapes, including fixed padding in PM and
the observation width in arbitrary C. They do not prove dynamic-shape
equivalence or equivalence on untested inputs. The original source and
coefficient bank remain authoritative for general execution.

The graph archive was generated using PyTorch 2.10.0+cpu. The original
historical experiment environments have not changed. The graph-only model
loader should use a matching PyTorch release; for another release or shape,
regenerate using the original code. Named archived weight arrays and lifted
graph constants are separately available. Coefficient names may map to
identical values, and optimized scalar coefficients can occur as literals
in graph arguments. Editing a standalone NPZ file does not alter the
serialized graph. No original architecture source or bank was changed.
