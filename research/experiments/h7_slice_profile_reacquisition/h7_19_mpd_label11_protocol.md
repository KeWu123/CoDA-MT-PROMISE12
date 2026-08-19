# H7.19 MPD Label-11 Budget Extension

This experiment applies the frozen H7.19 MPD method to the first 11 labeled
PROMISE12 training cases (306 slices). It is a labeled-budget extension, not a
new method or a hyperparameter search.

- Split: locked 35/5/10 patient split.
- Labeled design boundary: first 11 train cases / first 306 train slices.
- Forbidden design inputs: labels after slice 306, validation/test data,
  predictions, losses, confidence, and Dice.
- Shared start: an explicit Pre10000 `net+opt` checkpoint trained on the same
  first 11 cases. A label-7 checkpoint is forbidden.
- Self-training: 30000 iterations, batch 24, labeled batch 12, seed 1337.
- Method: SliceEqOcc + OAAC Strong 1.25 with only the profile sampler replaced
  by the label-11 train-only MPD distribution.
- Selection: validation-best checkpoint under the existing rule; test once
  after selection.

The label-7 and label-11 MPD distributions are derived independently because
their permitted exact-label information differs. Results must therefore be
reported as two annotation budgets, not as repeated runs of one configuration.
