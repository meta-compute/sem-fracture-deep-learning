# Combined Modelling Notebook Implementation Plan

> **For agentic workers:** Use this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Replace separate canonical train/predict notebooks with `modelling.ipynb` organized into Train, Validate, and Test sections.

**Architecture:** Carry the existing training notebook cells and outputs into the new notebook, append validation and opt-in final-test sections, and point documentation to the new entry point.

**Tech Stack:** Python, Jupyter, `unittest`.

**Spec:** `docs/superpowers/specs/2026-11-21-modelling-notebook-design.md`

## Global Constraints

- Preserve the current model configuration and recorded interrupted-run output.
- Validation uses `dataset_split.csv`; test evaluation remains opt-in and uses the same original split.
- Mixed augmentation remains limited to training.
- Preserve auto-checkpoint files; remove only the superseded root notebook files requested by the rename.

## Review Focus

- Validation remains the normal section and reads the validation split from the original manifest; pin this in the notebook-cell test.
- Test is opt-in and reads only the original test split; pin both behaviors in the notebook-cell test.
- User training output and settings survive the merge; inspect the resulting notebook JSON after conversion.

---

### Task 1: Combine the modelling workflow

**Files:**
- Create: `modelling.ipynb`
- Delete: `train_model.ipynb`
- Delete: `predict_model.ipynb`
- Modify: `tests/test_prediction_notebook.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: `run_experiment(...)` and `run_prediction(...)` from `sem_fracture.pipeline`.
- Produces: One notebook with Train, Validate, and Test sections; test evaluation is gated by `RUN_FINAL_TEST_EVALUATION = False`.

- [x] **Step 1: Update the notebook regression test**

Assert the three sections are ordered Train, Validate, Test; validation calls `run_prediction` with the original split and `split="validation"`; the final test cell skips by default and calls with `split="test"` and the original split when enabled.

- [x] **Step 2: Run the focused test and verify it fails**

Run: `python -m unittest discover -s tests -p test_prediction_notebook.py -v`
Expected: FAIL because `modelling.ipynb` does not yet exist.

- [x] **Step 3: Merge the notebook cells**

Copy the current training cells and outputs, add separate validation/test sections, import `run_prediction`, and preserve the false-by-default final-test flag. Remove the superseded root notebooks after confirming their content is in `modelling.ipynb`.

- [x] **Step 4: Update documentation and verify**

Update README links and repository structure. Run the focused notebook test, `python -m unittest discover -s tests -v`, notebook JSON/code parsing, and `git diff --check`.
