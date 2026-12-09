# UniTS K=10 numerical fixtures

These are 200 original candidate geometries (repeats 0–9 for each of 20 references) from the
UniTS-StereoFlow run `endpoint_ode_comparison_20261018/runs/h800_ts_geometry/ode_raw16`.
The original benchmark had 440 references and ten repeat indices per reference.
Each directory is named by the run's comparison index. The manifest retains the original
dataset index, reaction identifier, and zero-based repeat. The XYZ atom order and coordinate
lines are copied from the exports at their original precision in ångströms. Only the comment
lines have been replaced. Each stored structure was checked against the benchmark input array.

The original seven groups below include all eight candidates whose scores changed in the 120-second retry.
To cover molecule size, the other 433 references were sorted by (atom count, comparison index).
We added 13 evenly spaced entries, from rank 1 to rank 433 in steps of 36. Their comparison indices
in selection order are 1716, 4313, 1608, 2137, 1576, 4340, 2662, 477, 1329, 1804, 2633, 1448,
and 3284. The full fixture set spans 10–231 atoms.

| Comparison index | Timeout-sensitive repeats | Selected control examples |
| --- | --- | --- |
| 831 | 6 | 0 (search pruned, Hungarian fallback) |
| 1693 | 5 | |
| 1855 | 7 | |
| 2106 | | 0 (exhaustive same-element permutations) |
| 2242 | 0, 8 | |
| 3516 | 4 | |
| 3735 | 0, 7 | |

## Reference values

All scores are per-atom molecular RMSD in ångströms, with same-element permutations and
whole-molecule reflection enabled. The reference evaluator was UniTS-style `calc_rmsd`
with pymatgen-core 2026.8.30 and the 0.5 Å molecular prefix threshold.

- `oracle_10s_A` records the historical score from `reaction_k10/all_methods_candidates.csv`.
- `oracle_120s_A` records the extended reference score from `reaction_k10/retry120.csv` for
  all eight candidates that changed between the two runs. The other 192 candidates use their original 10-second reference scores.
- `forced_timeout_A` was computed independently for the eight timeout cases with pymatgen's
  `HungarianOrderMatcher(reference).fit(candidate)`, taking the smaller score from the input
  coordinates and a second fit with the candidate's z coordinates negated.

References 2106 and 1716 have 72 and 2,880 same-element permutations respectively, allowing exhaustive matching.
The regression scores the grouped candidates with an unlimited search budget. It also sets a
zero budget on each timeout case to exercise the actual fallback on both parities. Both checks
use an absolute tolerance of 1e-8 Å. Historical wall times are not assertions. For example,
comparison 3735 repeat 7 has a fallback score of 0.4352334556010967 Å and a completed-search
score of 0.43506331476268123 Å; comparison 2242 repeat 0 differs by more than 1 Å.

Run from the standalone repository with `python -m pytest -q tests/test_units_k10_fixtures.py`.
