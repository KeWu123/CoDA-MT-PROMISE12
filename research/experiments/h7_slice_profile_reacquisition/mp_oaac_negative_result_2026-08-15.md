# MP-OAAC negative result

MP-OAAC tested whether preserving each augmented unlabeled sample's mean and
variance would reduce shared-BatchNorm interference. The validation-selected
checkpoint was evaluated on the fixed ten-case test set.

| Metric | Result |
|---|---:|
| Dice | 0.838997 |
| Jaccard | 0.724688 |
| HD95 | 4.218845 |
| ASD | 1.821014 |

The result is below the accepted SliceEqOcc development value near `0.844566`.
The reported low cases include Case45 Dice `0.7873` and Case49 Dice `0.7636`,
so the proposed moment-leakage explanation did not repair the persistent tail.
The executable MP-OAAC path was removed. Do not retry moment restoration,
gamma-range tuning, added contrast, brightness, noise, blur or longer
appearance chains under this hypothesis.
