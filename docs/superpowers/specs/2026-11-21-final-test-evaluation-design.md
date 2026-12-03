# Final Test Evaluation Design

## Intent

Allow final held-out test evaluation in `modelling.ipynb` separately from the
default validation evaluation.

## Design and approaches

- **Separate opt-in test cell (chosen):** Keep validation as the default and add
  an explicitly gated cell for one final test evaluation after checkpoint
  selection. It reads the original `dataset_split.csv`.
- **Replace validation with test:** Simple, but removes the notebook's normal
  validation workflow.
- **Evaluate both automatically:** Convenient, but makes repeated test-set
  inspection easy whenever the notebook is run.

The test cell is disabled by default to preserve the held-out test set for a
deliberate final run. Augmentation remains limited to training rows; validation
and test images and labels are not augmented.

## Scope

The test section is part of the combined notebook. Do not change training data,
split generation, or prediction metrics.
