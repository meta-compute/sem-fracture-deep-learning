# Combined Modelling Notebook Design

## Intent

Provide one canonical notebook for training, validation, and final test
evaluation, as requested, instead of separate train and prediction notebooks.

## Design and approaches

- **One `modelling.ipynb` with separate sections (chosen):** Combine the current
  training and prediction cells, reuse the same model/checkpoint configuration,
  and preserve the current training notebook's settings and recorded output.
- **Keep two notebooks and cross-link them:** Less notebook editing, but keeps
  the split workflow and duplicate configuration the user asked to combine.
- **Add a wrapper notebook that executes both notebooks:** Adds indirection and
  makes kernel state and outputs less clear.

The combined notebook has Train, Validate, and Test sections. Validation runs
against the original `dataset_split.csv`. Final test evaluation remains
opt-in and uses that same original manifest. Mixed augmentation remains
training-only. The old canonical notebook files are removed after their content
is merged; notebook checkpoint files are preserved.

## Scope

Update the README to reference `modelling.ipynb`, preserve the existing model
configuration and recorded run output, and do not execute training or test
inference as part of this change.
