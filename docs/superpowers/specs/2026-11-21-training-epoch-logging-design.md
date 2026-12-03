# Training Epoch Progress Design

## Intent

Show visible progress while `run_experiment` is training, especially during long
epochs where the notebook otherwise appears idle.

## Design

Add flushed console output to the shared training loop: announce each epoch
before its batches start, then report training loss, validation loss, validation
accuracy, validation macro-F1, elapsed time, and whether that epoch produced the
best checkpoint. This keeps output visible in notebooks and direct Python
callers without introducing logger configuration or another dependency.

## Approaches

- **Flushed `print` at epoch boundaries (chosen):** visible immediately in
  notebooks, minimal change, and enough detail to distinguish active training
  from a stalled run.
- **Python logging:** configurable, but requires logger/handler configuration
  that this small project does not currently have.
- **Per-batch progress bars:** provide finer-grained progress but add noisy
  output and a dependency/terminal-format concern beyond the requested
  per-epoch visibility.

## Scope

Do not add batch-level logging, change training behavior, or introduce a
logging dependency. Verify the emitted progress in the existing training unit
tests.
