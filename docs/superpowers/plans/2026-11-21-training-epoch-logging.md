# Training Epoch Progress Implementation Plan

> **For agentic workers:** Use this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Make shared training visibly report activity and metrics for every epoch.

**Architecture:** Add flushed start and completion messages in `sem_fracture.training.train_model`. Test captured output using the existing small CPU training fixture style.

**Tech Stack:** Python, PyTorch, `unittest`.

**Spec:** `docs/superpowers/specs/2026-11-21-training-epoch-logging-design.md`

## Global Constraints

- Do not change optimization, checkpoint selection, or early-stopping behavior.
- Do not add a dependency or batch-level progress output.
- Flush epoch messages so notebook and terminal output appears immediately.

## Review Focus

- A completed epoch reports train/validation loss, validation accuracy, macro-F1, elapsed seconds, and best-checkpoint status; pin this in the output test.
- An epoch announces itself before processing batches; pin this in the output test.

---

### Task 1: Add visible epoch progress

**Files:**
- Modify: `sem_fracture/training.py`
- Test: `tests/test_training.py`

**Interfaces:**
- Consumes: Existing `train_model(...)` API.
- Produces: The same return value and checkpoint behavior, plus flushed stdout messages at epoch start and completion.

- [x] **Step 1: Write a failing output test**

Add `test_training_reports_epoch_start_and_metrics` using a tiny `nn.Linear` model, synthetic tensors, and a one-epoch run. Capture `print` calls and assert the start message, all completion metrics, duration, best-checkpoint status, and `flush=True`.

- [x] **Step 2: Run the focused test and verify it fails**

Run: `python -m unittest discover -s tests -p test_training.py -v`
Expected: FAIL because the training loop does not yet emit epoch messages.

- [x] **Step 3: Add epoch-boundary output**

In `sem_fracture.training.train_model`, print a flushed start message before each epoch and a flushed completion message after validation/checkpoint selection. Include epoch index/total, train loss, validation loss, accuracy, macro-F1, elapsed seconds, and a best-checkpoint marker.

- [x] **Step 4: Run focused and full tests**

Run: `python -m unittest tests.test_training -v`
Run: `python -m unittest discover -s tests -v`
Expected: all tests pass, and training return/checkpoint behavior remains unchanged.
