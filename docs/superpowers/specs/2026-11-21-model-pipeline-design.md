# Shared SEM Model Pipeline Design

## Intent

Reduce duplicated training and prediction code across the eight model notebooks,
make Mixed-class augmentation part of the supported training workflow, and
document the external Python dependencies.

## Goals and non-goals

- Add a `requirements.txt` for third-party imports used by the notebooks and
  shared code.
- Move reusable dataset, augmentation, model setup, training/evaluation, and
  prediction helpers into importable Python modules.
- Add `modelling.ipynb` as the canonical Train, Validate, and Test workflow.
- Make Mixed-only augmentation available in all eight existing training
  notebooks.
- Keep each model's existing architecture, fine-tuning layers, checkpoint
  inputs, class ordering, and result directories.
- Keep the existing experiment loops and stored outputs as historical research
  artifacts rather than rewriting their model-specific workflows.
- Do not overwrite source images, the original split, existing checkpoints, or
  previously recorded experiment outputs.
- Do not rerun or claim new model performance results as part of this refactor.

## Approaches

1. **Shared Python package with one canonical notebook (chosen):** Put common
   operations in testable Python modules and use `modelling.ipynb` for model
   configuration, training, validation, and opt-in final testing. Existing
   experiment notebooks retain their model-specific loops and historical
   outputs while using the shared augmentation setup.
2. **Separate canonical train and prediction notebooks:** Keeps each notebook
   shorter but splits configuration and evaluation across two files.
3. **Notebook-only consolidation:** Put all shared logic in `modelling.ipynb`.
   This keeps fewer files but makes shared behavior hard to test and encourages
   the same code to be copied back into model notebooks.

## Design

The shared package will provide common split loading and datasets, training-only
Mixed augmentation, class-weight calculation, model creation and fine-tuning
configuration, and training/evaluation/prediction functions. The notebooks will
hold model selection and experiment parameters and call those helpers.

The existing offline augmenter will remain non-destructive: it reads
`dataset_split.csv`, augments only Mixed training images, and writes generated
files to `Mixed/augmented/`. It writes `dataset_split_augmented.csv` with the
same four columns (`filename`, `label`, `group`, `split`), containing all
original rows plus generated Mixed training rows. The manifest supplements,
not replaces, the original split. Validation and test records remain
unchanged.

The canonical training workflow in `modelling.ipynb` will use seed 42 and the
current augmenter defaults: right-angle rotation, flips, small
brightness/contrast changes, and a Mixed training target equal to the largest
training class. It will call the generator only when the augmented manifest is
absent, then load that manifest; an existing incomplete or conflicting
augmentation output must fail explicitly, not be silently overwritten. The
model-specific notebooks use this same manifest and helper before dataset
construction. Their training loops and configured result paths remain
unchanged; a notebook note marks their stored outputs as pre-augmentation
results.

The dependency list will cover imports from the notebooks and shared modules,
including PyTorch, torchvision, timm, NumPy, Pillow, scikit-learn, matplotlib,
pandas where used, and a Jupyter kernel package. Standard-library imports are
not listed. Versions will remain unpinned so pip can resolve platform-matched
PyTorch/torchvision builds for Windows, Linux, and Apple Silicon.

## Constraints and remaining implementation calls

- The notebooks use both ResNet-18 and timm DeiT/TinyViT; fine-tuning behavior
  differs by architecture and must remain model-specific configuration.
- Fine-tuning notebooks depend on existing baseline checkpoints. The refactor
  must preserve those paths/expectations.
- The current environment lacks `timm` and `scikit-learn`, so notebook
  end-to-end training cannot be validated here without installing dependencies
  and downloading model weights. Validate shared logic with focused tests and
  validate notebook JSON/code syntax without running training.
- Existing model notebooks and their recorded outputs are treated as research
  artifacts: preserve historical notebook files and stored result files.
  Clear execution output only in code cells whose behavior changes, so stale
  results are not presented as output of the refactored code.
