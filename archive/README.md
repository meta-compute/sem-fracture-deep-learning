# Experiment history

The original repository kept image folders, split CSVs, training notebooks and reports at the root. The publication view places inputs under data, notebooks under notebooks, historical reports here, and the separate DINOv2 pipeline under experiments. Run directories retain their original names so saved predictions, plots and checkpoints remain together.

The early commits established the data and transfer-learning notebooks. Vishnu Nandakumar developed the shared pipeline, augmented runs, loss variants and later DINOv2 work. Roshan Pasupathi contributed the ResNet-50 comparison, LFS checkpoints, dual-attention experiment and regional analyses. Original commit attribution, including other author strings, is retained. The November wiki records the augmented comparisons and MIL follow-up. The later regional branch adds threshold calibration, residual controls, quantile pooling, exemplar retrieval and contrastive records.

[Historical reports](reports) reflect earlier analyses. Use the [manuscript map](../docs/traceability.md) for final comparisons. The 123-row dino_subset.csv is the former dataset.csv and is excluded from the publication analyses. Superseded train_model and predict_model notebooks, executed outputs and branch-specific prototypes remain in the linked snapshots. GNN and DeiT-Small artifacts were not located.

## Original snapshots

- [publication-cleanup at eb30b4db](https://github.com/meta-compute/sem-fracture-deep-learning/tree/eb30b4db70ad66f469dfd33726ab338b2e10b57c)
- [main at eb30b4db](https://github.com/meta-compute/sem-fracture-deep-learning/tree/eb30b4db70ad66f469dfd33726ab338b2e10b57c)
- [experiment/mil-threshold-global-local-r1 at ecd6e6ea](https://github.com/meta-compute/sem-fracture-deep-learning/tree/ecd6e6eafd4af615b557637e818b0ae97077c314)
- [experiment/tinyvit21m-dual-attention-mil at 40b9a78c](https://github.com/meta-compute/sem-fracture-deep-learning/tree/40b9a78c7b779c4052ab21f234ff0bba4edc014c)
- [resnet50-results at 421a98d9](https://github.com/meta-compute/sem-fracture-deep-learning/tree/421a98d9a0cd8b2688b680b3dae263de1a68ab9d)
- [vishnu-dev at 3bb2d17c](https://github.com/meta-compute/sem-fracture-deep-learning/tree/3bb2d17ca41d50151e01c587f5922d90aeec6581)
- [vishnu-dev-final at fff138d9](https://github.com/meta-compute/sem-fracture-deep-learning/tree/fff138d923ac036562adf2a5e972a80d67a7870e)
- [vishnu-dino at c0418ef8](https://github.com/meta-compute/sem-fracture-deep-learning/tree/c0418ef89e40760a1a6d42b443e8076c03561336)
