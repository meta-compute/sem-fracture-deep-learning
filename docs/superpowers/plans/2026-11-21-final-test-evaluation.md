# Final Test Evaluation Implementation Plan

> **For agentic workers:** Use this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Add a deliberate final test evaluation alongside the existing validation prediction.

**Architecture:** Keep validation as the default. Add a separate test cell gated by a false-by-default notebook flag; it reads `dataset_split.csv`, never the augmented training manifest.

**Tech Stack:** Python, Jupyter, `unittest`.

**Spec:** `docs/superpowers/specs/2026-11-21-final-test-evaluation-design.md`

## Global Constraints

- Mixed augmentation applies only to training rows; validation and test remain unchanged.
- Test evaluation is opt-in and uses the original `dataset_split.csv`.
- Do not change training or prediction metric implementations.

## Review Focus

- The test cell is skipped by default and calls prediction with `split="test"` only when enabled; cover both conditions.
- Test evaluation uses the original manifest rather than augmented rows; assert `split_file="dataset_split.csv"`.

---

### Task 1: Add opt-in final test evaluation

**Files:**
- Modify: `modelling.ipynb`
- Create: `tests/test_prediction_notebook.py`

**Interfaces:**
- Consumes: Existing `run_prediction(data_dir, model_key, checkpoint_path, split, split_file, device, batch_size)` API.
- Produces: A false-by-default `RUN_FINAL_TEST_EVALUATION` flag and a separate test cell that reports final held-out metrics.

- [x] **Step 1: Write a failing notebook-cell test**

Add a test that executes the final-test cell with a stub `run_prediction`: verify it skips when the flag is false and calls once with `split="test"` and `split_file="dataset_split.csv"` when true.

- [x] **Step 2: Run the focused test and verify it fails**

Run: `python -m unittest discover -s tests -p test_prediction_notebook.py -v`
Expected: FAIL because the notebook has no final-test cell.

- [x] **Step 3: Add the opt-in test cell**

Keep validation in its own section. Add the flag to the combined notebook configuration and a separate final-test cell that uses the original split file.

- [x] **Step 4: Run focused and full tests**

Run: `python -m unittest discover -s tests -p test_prediction_notebook.py -v`
Run: `python -m unittest discover -s tests -v`
Expected: all tests pass, and notebook JSON/code cells parse.
