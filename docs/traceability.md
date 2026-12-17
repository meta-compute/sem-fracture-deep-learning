# Manuscript concordance

The manuscript defines the configurations. The [score ledger](../supplementary/recomputed.csv) identifies the source file, split and prediction column for each calculation. All result paths there are relative to [results](../results). Figures here are evidence for the corresponding panels. Exact manuscript artwork is unavailable as a complete set.

## Main tables

| Item | Implementation or source | Evidence and scope |
| --- | --- | --- |
| 1 · composition, microstructure and UTS | Campari et al., manuscript refs. 4 and 15 | Source literature, no matched per-image measurements. See [source study](https://doi.org/10.1016/j.commatsci.2025.114366) and [X65 study](https://doi.org/10.1016/j.engfailanal.2024.108530). |
| 2 · partition | [Split guide](../data/README.md), [verifier](../tools/verify.py) | [Original 1,961 rows](../data/dataset_split.csv), audited for counts and group isolation |
| 3 · trainable subsets | Five notebook pairs below | Architecture and optimizer cells, historical output in [original tree](https://github.com/meta-compute/sem-fracture-deep-learning/tree/eb30b4db70ad66f469dfd33726ab338b2e10b57c). Parameter counts were not remeasured. |
| 4 · adaptation | Five pairs below, [history extraction](../tools/figures.py) | [Validation series](../supplementary/validation.csv), head at epoch 0. Summary-based except where row predictions exist. |
| 5 · nine comparisons | Run index below | [Recomputed metrics](../supplementary/recomputed.csv), validation and test for each. All nine match at displayed precision. |
| 6 · steel subgroups | [Verifier](../tools/verify.py), function main | Join TinyViT and augmented predictions by filename. All five denominators, error counts and Mixed counts checked. |

### Tables 3 and 4

| Encoder | Head only | Selective tuning | Record |
| --- | --- | --- | --- |
| ResNet-18 | [Head](../notebooks/train_resnet18.ipynb) | [Tune](../notebooks/train_resnet18_finetune.ipynb) | [Summary](../results/resnet18_finetune/experiment_summary.json) |
| ResNet-50 | [Head](../notebooks/train_resnet50.ipynb) | [Tune](../notebooks/train_resnet50_finetune.ipynb) | [Head](../results/resnet50/validation_metrics.json), [tuned](../results/resnet50_finetune/validation_metrics.json) |
| DeiT-Tiny | [Head](../notebooks/deit_tiny.ipynb) | [Tune](../notebooks/deit_tiny_finetune.ipynb) | [Summary](../results/deit_tiny_finetune/experiment_summary.json) |
| TinyViT-11M | [Head](../notebooks/tinyvit_11m.ipynb) | [Tune](../notebooks/tinyvit_11m_finetune.ipynb) | [Summary](../results/tinyvit_11m_finetune/experiment_summary.json) |
| TinyViT-21M | [Head](../notebooks/tinyvit_21m.ipynb) | [Tune](../notebooks/tinyvit_21m_finetune.ipynb) | [Retained run and first attempt](../results/tinyvit_21m_finetune/experiment_summary.json) |

### Table 5 and additional experiments

| Analysis | Implementation | Saved evidence |
| --- | --- | --- |
| ResNet-50 | Tune above | [Predictions and history](../results/resnet50_finetune) |
| TinyViT-21M | Tune above | [Test audit](../results/tinyvit_21m_finetune/test_prediction_audit.csv), validation from original column of quantile audit |
| Mixed augmentation | [Transforms](../augmentation.py), [training](../notebooks/modelling.ipynb) | [Augmented 21M](../results/shared_pipeline/augm/tinyvit_21m_finetune) |
| Effective number | [Loss](../sem_fracture/losses.py), [pipeline](../sem_fracture/pipeline.py) | [loss_mod](../results/shared_pipeline/loss_mod/tinyvit_21m) |
| DINOv2 | [Notebook](../notebooks/dino.ipynb), [code](../experiments/dino/sem_fracture) | [no-aug](../results/shared_pipeline/dinov2_vitb14/no-aug) |
| Dual-attention MIL | [Notebook](../notebooks/tinyvit_21m_dual_attention_mil.ipynb) | [Audits and evidence](../results/tinyvit_21m_dual_attention_mil) |
| Threshold MIL | [Calibration](../notebooks/tinyvit_21m_mil_threshold_calibration.ipynb) | [Modified prediction at 0.50 and 0.38](../results/tinyvit_21m_dual_attention_mil/threshold_experiment_050_038) |
| Residual correction | [Notebook](../notebooks/tinyvit_21m_global_local_residual_mil.ipynb) | [Weighted R1B, epoch 19](../results/tinyvit_21m_global_local_residual_mil/r1b_class_weighted), [R1 and R1C controls](../results/tinyvit_21m_global_local_residual_mil) |
| Quantile | [Notebook](../notebooks/tinyvit_21m_quantile_pooling.ipynb) | [Audits and fitted head](../results/tinyvit_21m_quantile_pooling) |
| §3.3 MIL variants | [Shared workflow](../notebooks/shared_pipeline.ipynb) | [aug and class_balanced](../results/shared_pipeline/tinyvit_21m_dual_attention) |
| §3.5 exemplar | [Retrieval](../notebooks/tinyvit_21m_group_exemplar.ipynb) | [Support folds, fitted head and predictions](../results/tinyvit_21m_group_exemplar) |
| §3.6 contrastive | [Selected backbone and source history](checkpoints.md) | [Protocol v2 comparison and histories](../results/tinyvit_21m_group_contrastive/protocol_v2). Epoch zero retained throughout. |

## Figures and supplement

| Item | Source and correspondence |
| --- | --- |
| Fig. 1 | [Examples](../README.md) from 100Cr6 in argon. Exact panel filenames unconfirmed. |
| Fig. 2 | Encoder construction and freezing in Table 3 pairs above. Schematic unavailable. |
| Fig. 3 | [Validation panel](../figures/validation.svg) and [paired validation and test scores](../supplementary/recomputed.csv) for panel b |
| Fig. 4 | [Reconstructed test matrices](../figures/mixed.svg) from the two TinyViT audits |
| Fig. 5 | [Score ledger](../supplementary/recomputed.csv), subtract original from augmented for each F1 column |
| Fig. 6 | Same ledger, Mixed precision and recall columns on test |
| Fig. 7 | Table 6 calculation in [verifier](../tools/verify.py), errors divided by each steel's test count |
| Fig. 8 | [Paired changes](../supplementary/table_s3.csv), grouped by actual label and change |
| Fig. 9 | [Crop grid](../results/tinyvit_21m_dual_attention_mil/plots/patch_grid_example.png) and MIL notebook above. Exact architecture drawing unavailable. |
| Fig. 10 | [Reconstructed matrices](../figures/quantile.svg) from original and quantile predictions |
| Fig. 11 | R1B and quantile notebooks above. The diagram is conceptual. |
| Table S1 | [Four augmented encoders](../results/shared_pipeline/augm), training and evaluation records |
| Table S2 | [DINOv2](../results/shared_pipeline/dinov2_vitb14), root for base, no-aug for without augmentation, aug-no for augmentation variant, mapped by scores |
| Table S3 | [Manuscript rows](../supplementary/table_s3.csv) checked against both predictions by filename |
| Fig. S1 | [44 epoch records](../supplementary/validation.csv) from Table 4 sources, including five starting values |
