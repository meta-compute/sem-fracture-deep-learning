# Graph Report - sem-fracture-deep-learning  (2026-11-23)

## Corpus Check
- Corpus is ~12,702 words - fits in a single context window. You may not need a graph.

## Summary
- 101 nodes · 255 edges · 10 communities (7 shown, 3 thin omitted)
- Extraction: 99% EXTRACTED · 1% INFERRED · 0% AMBIGUOUS · INFERRED: 3 edges (avg confidence: 0.77)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Data Augmentation Pipeline
- Model Architectures & Fine-Tuning
- Modelling & Prediction Notebook Tests
- Experiment Pipeline & Splits Checkpoint
- Model Training & Evaluation Metrics
- Prediction & Inference Pipeline
- SEM Dataset Loader & Weighting
- Main Experiment Runner Pipeline
- Dataset Classes & Specifications

## God Nodes (most connected - your core abstractions)
1. `SEMDataset` - 14 edges
2. `augment_mixed_training_set()` - 13 edges
3. `load_split()` - 11 edges
4. `train_model()` - 11 edges
5. `run_experiment()` - 10 edges
6. `configure_trainable_parameters()` - 10 edges
7. `run_experiment()` - 10 edges
8. `run_prediction()` - 9 edges
9. `prepare_training_split()` - 9 edges
10. `run_prediction()` - 9 edges

## Surprising Connections (you probably didn't know these)
- `prepare_training_split()` --calls--> `augment_mixed_training_set()`  [EXTRACTED]
  sem_fracture/data.py → augmentation.py
- `SharedDataTests` --uses--> `SEMDataset`  [INFERRED]
  tests/test_data.py → sem_fracture/data.py
- `Shared Model Pipeline Spec` --operates_on--> `SEM Fracture Dataset`  [INFERRED]
  docs/superpowers/specs/2026-11-21-model-pipeline-design.md → README.md
- `_split_datasets()` --calls--> `SEMDataset`  [EXTRACTED]
  sem_fracture/.ipynb_checkpoints/pipeline-checkpoint.py → sem_fracture/data.py
- `run_experiment()` --calls--> `compute_class_weights()`  [EXTRACTED]
  sem_fracture/.ipynb_checkpoints/pipeline-checkpoint.py → sem_fracture/data.py

## Import Cycles
- None detected.

## Communities (10 total, 3 thin omitted)

### Community 0 - "Data Augmentation Pipeline"
Cohesion: 0.22
Nodes (4): augment_image(), augment_mixed_training_set(), main(), MixedTrainingAugmentationTests

### Community 1 - "Model Architectures & Fine-Tuning"
Cohesion: 0.18
Nodes (8): _classifier(), configure_trainable_parameters(), _fine_tune_modules(), set_training_mode(), FakeDeiT, FakeResNet, FakeTinyViT, ModelConfigurationTests

### Community 3 - "Experiment Pipeline & Splits Checkpoint"
Cohesion: 0.47
Nodes (8): build_transforms(), load_split(), prepare_training_split(), _resolve_path(), run_experiment(), run_prediction(), _split_datasets(), create_model()

### Community 4 - "Model Training & Evaluation Metrics"
Cohesion: 0.29
Nodes (5): classification_metrics(), _evaluate(), train_model(), SharedTrainingTests, flush()

### Community 5 - "Prediction & Inference Pipeline"
Cohesion: 0.36
Nodes (3): evaluate_predictions(), predict(), SharedPredictionTests

### Community 7 - "Main Experiment Runner Pipeline"
Cohesion: 0.57
Nodes (6): compute_class_weights(), _resolve_path(), run_experiment(), run_prediction(), _split_datasets(), load_checkpoint()

### Community 8 - "Dataset Classes & Specifications"
Cohesion: 0.40
Nodes (5): Brittle Fracture Mode, Shared Model Pipeline Spec, Ductile Fracture Mode, Mixed Fracture Mode, SEM Fracture Dataset

## Knowledge Gaps
- **4 isolated node(s):** `Ductile Fracture Mode`, `Brittle Fracture Mode`, `Mixed Fracture Mode`, `Shared Model Pipeline Spec`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 21 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **3 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `SEMDataset` connect `SEM Dataset Loader & Weighting` to `Data Augmentation Pipeline`, `Experiment Pipeline & Splits Checkpoint`, `Main Experiment Runner Pipeline`?**
  _High betweenness centrality (0.102) - this node is a cross-community bridge._
- **What connects `Ductile Fracture Mode`, `Brittle Fracture Mode`, `Mixed Fracture Mode` to the rest of the system?**
  _4 weakly-connected nodes found - possible missing edges._
- **Why does `augment_mixed_training_set()` connect `Data Augmentation Pipeline` to `Experiment Pipeline & Splits Checkpoint`?**
  _High betweenness centrality (0.096) - this node is a cross-community bridge._
- **Why does `train_model()` connect `Model Training & Evaluation Metrics` to `Model Architectures & Fine-Tuning`, `Modelling & Prediction Notebook Tests`, `Experiment Pipeline & Splits Checkpoint`, `Main Experiment Runner Pipeline`?**
  _High betweenness centrality (0.084) - this node is a cross-community bridge._