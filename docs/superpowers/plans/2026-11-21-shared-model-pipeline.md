# Shared SEM Model Pipeline Implementation Plan

> Superseded for the canonical notebook layout by `docs/superpowers/specs/2026-11-21-modelling-notebook-design.md`; this plan documents the earlier separate-notebook implementation.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add importable shared training/prediction code and canonical model notebooks while preserving model-specific behavior and existing experiment artifacts.

**Architecture:** Add a small `sem_fracture` Python package for common split/data, model configuration, training/evaluation, and prediction. Keep the existing root augmenter as the non-destructive source for an augmented split. `train_model.ipynb` and `predict_model.ipynb` provide configuration and call the package; existing experiment notebooks retain their model-specific loops and outputs while using the shared augmentation setup.

**Tech Stack:** Python, PyTorch, torchvision, timm, Pillow, NumPy, scikit-learn, matplotlib, pandas, Jupyter.

**Spec:** `docs/superpowers/specs/2026-11-21-model-pipeline-design.md`

## Global Constraints

- The augmented manifest is `dataset_split_augmented.csv` with columns `filename`, `label`, `group`, and `split`; it supplements the original split with generated Mixed training rows.
- Augment only Mixed rows marked `train`; use seed 42, right-angle rotations, flips, small brightness/contrast changes, and target the largest training class by default.
- Keep original images, `dataset_split.csv`, model architecture, class ordering, fine-tuning layers, checkpoint paths, result directories, and stored result files unchanged.
- Do not pin package versions; allow platform-specific compatible PyTorch/torchvision builds.
- Do not run full training or claim new metrics; the active environment lacks timm and scikit-learn.
- Clear only notebook execution outputs made stale by changed code.

## Review Focus

- Re-running augmentation must reuse a complete manifest or fail explicitly, never overwrite or duplicate generated samples. Pin this in the augmentation integration task.
- Augmented manifest paths must resolve under the `Mixed` class folder. Pin this in the dataset task.
- Validation/test records must remain exactly as in the original manifest. Pin this in the data task.
- Head-only and fine-tuned model modes must preserve their distinct optimizer groups and trainable layers. Pin this in the model/training task.
- Prediction must load checkpoints on CPU before moving the model to the selected device. Pin this in the inference task.

---

### Task 1: Declare notebook dependencies

**Files:**
- Create: `requirements.txt`

**Interfaces:**
- Produces dependencies for imports used by active notebooks and shared modules: `numpy`, `pandas`, `matplotlib`, `Pillow`, `scikit-learn`, `torch`, `torchvision`, `timm`, and `ipykernel`.

- [ ] **Step 1: Add the minimal import-derived requirements**

List each third-party distribution once, without standard-library modules or version pins. Add a brief comment that users should install the PyTorch/torchvision pair appropriate for their platform if the default resolver is unsuitable.

- [ ] **Step 2: Verify dependency names against notebook AST imports**

Run: a Python script that parses all root `*.ipynb` code cells and compares third-party top-level imports with `requirements.txt`.
Expected: every non-standard-library import maps to one listed distribution; no unused requirements.

### Task 2: Centralize split loading, datasets, and augmentation setup

**Files:**
- Create: `sem_fracture/__init__.py`
- Create: `sem_fracture/data.py`
- Modify: `augmentation.py`
- Create: `tests/test_data.py`
- Modify: `tests/test_augmentation.py`

**Interfaces:**
- `load_split(data_dir: Path, split_file: Path) -> list[dict[str, str]]`
- `SEMDataset(records, data_dir: Path, transform=None) -> Dataset`
- `build_transforms() -> tuple[Callable, Callable]` returns training and evaluation transforms; generated Mixed examples use the same path convention as originals.
- `prepare_training_split(data_dir, augment_mixed=True, target_count=None, seed=42) -> Path` reuses a complete generated manifest, creates it when absent, and rejects incomplete/mismatched outputs.

- [ ] **Step 1: Test manifest loading and path resolution**

Test original and augmented row paths and assert label, group, and split fields survive unchanged.

- [ ] **Step 2: Run the focused data tests and verify failure**

Run: `python -m unittest discover -s tests -p test_data.py -v`
Expected: FAIL because the shared data API is not implemented.

- [ ] **Step 3: Implement the shared data API**

Keep existing notebook behavior: RGB conversion, 224×224 resize, ImageNet normalization, flips for training, and deterministic evaluation preprocessing.

- [ ] **Step 4: Test augmentation integration safety**

Assert validation/test rows are unchanged, augmentation is reused only when complete and matching its expected count, and a partial/conflicting output raises without overwriting files.

- [ ] **Step 5: Run focused data and augmentation tests**

Run: `python -m unittest discover -s tests -p "test_*.py" -v`
Expected: PASS.

### Task 3: Centralize model construction and training

**Files:**
- Create: `sem_fracture/models.py`
- Create: `sem_fracture/training.py`
- Create: `tests/test_training.py`

**Interfaces:**
- `create_model(model_key: str, pretrained: bool = True, num_classes: int = 3) -> torch.nn.Module`
- `configure_trainable_parameters(model, model_key: str, mode: str, backbone_lr=None, head_lr=1e-4) -> list[dict]`
- `set_training_mode(model, model_key: str) -> None` keeps the model in eval mode and reactivates TinyViT final-stage attention only.
- `train_model(model, train_loader, val_loader, optimizer, criterion, device, model_key, epochs, checkpoint_path, patience=None, grad_clip_norm=None) -> dict`
- Model keys: `resnet18`, `deit_tiny`, `tinyvit_11m`, and `tinyvit_21m`; modes: `head_only` and `finetune`.
- The caller moves the model to the target device before constructing the optimizer; the training helper never overwrites an existing checkpoint.

- [ ] **Step 1: Test trainable layer selection for each model/mode**

Use lightweight stand-ins for model layer trees; assert head-only trains only the classifier, and fine-tuning matches the existing final-layer selections.

- [ ] **Step 2: Run focused training configuration tests and verify failure**

Run: `python -m unittest discover -s tests -p test_training.py -v`
Expected: FAIL because shared model configuration is not implemented.

- [ ] **Step 3: Implement model creation/configuration**

Keep timm imports lazy so config tests can run without downloading pretrained weights. Preserve ResNet-18 head and `layer4.1`, DeiT final two blocks, and TinyViT final stage plus classifier. Keep TinyViT attention training mode and gradient clipping behavior.

- [ ] **Step 4: Test the shared training loop**

Use a tiny local PyTorch model and synthetic tensors to verify a training step, validation macro-F1 checkpoint selection, and early stopping.

- [ ] **Step 5: Run the full training helper tests**

Run: `python -m unittest discover -s tests -p "test_*.py" -v`
Expected: PASS without model downloads.

### Task 4: Centralize checkpoint prediction and evaluation

**Files:**
- Create: `sem_fracture/prediction.py`
- Create: `tests/test_prediction.py`

**Interfaces:**
- `load_checkpoint(model, checkpoint_path: Path, device) -> dict`
- `predict(model, loader, device) -> tuple[list[int], list[int]]`
- `evaluate_predictions(y_true, y_pred) -> dict`
- `load_checkpoint` restores the model in place, moves it to the device, and returns checkpoint metadata.

- [ ] **Step 1: Test CPU checkpoint loading and predictions on a tiny model**

Assert prediction order and class IDs remain aligned with input records.

- [ ] **Step 2: Run focused prediction tests and verify failure**

Run: `python -m unittest discover -s tests -p test_prediction.py -v`
Expected: FAIL because the shared prediction API is not implemented.

- [ ] **Step 3: Implement prediction/evaluation helpers**

Use the existing class order `Brittle`, `Ductile`, `Mixed`; load checkpoint tensors on CPU before moving models to the requested device.

- [ ] **Step 4: Run prediction tests**

Run: `python -m unittest discover -s tests -p "test_*.py" -v`
Expected: PASS.

### Task 5: Add canonical training and prediction notebooks

**Files:**
- Create: `train_model.ipynb`
- Create: `predict_model.ipynb`

**Interfaces:**
- Training notebook selects a model key and mode, prepares the augmented training manifest, and calls `sem_fracture.pipeline.run_experiment` with a separate output path under `results/shared_pipeline/`.
- Prediction notebook selects a model/checkpoint and calls `sem_fracture.prediction` without training.

- [ ] **Step 1: Add a configuration cell for each canonical notebook**

Expose model key, mode/checkpoint, data root, and device selection; keep code thin and import shared package functions.

- [ ] **Step 2: Validate notebook JSON, cell IDs, and Python code syntax**

Run: a Python validation script using `json`, `ast`, and `nbformat` if installed.
Expected: both notebooks parse, and all code cells compile.

### Task 6: Keep existing experiment notebooks consistent and document the workflow

**Files:**
- Modify: `train_resnet18.ipynb`
- Modify: `train_resnet18_finetune.ipynb`
- Modify: `deit_tiny.ipynb`
- Modify: `deit_tiny_finetune.ipynb`
- Modify: `tinyvit_11m.ipynb`
- Modify: `tinyvit_11m_finetune.ipynb`
- Modify: `tinyvit_21m.ipynb`
- Modify: `tinyvit_21m_finetune.ipynb`
- Modify: `README.md`

- [ ] **Step 1: Prepare augmentation before dataset construction**

Preserve model-specific training loops, checkpoint paths, and distinct experiments. Route each notebook through `prepare_training_split` before loading datasets.

- [ ] **Step 2: Mark historical outputs**

Preserve saved outputs and result files; add a notebook note that existing results predate augmentation and should be refreshed before interpretation.

- [ ] **Step 3: Document setup, canonical notebook use, and legacy notebook role**

Include `pip install -r requirements.txt`, platform-specific PyTorch notes, model/mode choices, and the augmentation manifest path.

- [ ] **Step 4: Run all available verification**

Run: `python -m unittest discover -s tests -v`
Run: notebook JSON/code-cell syntax validation.
Run: `git diff --check`
Expected: all tests and structural checks pass. Do not execute training because the environment lacks `timm`/`scikit-learn` and model weights.
