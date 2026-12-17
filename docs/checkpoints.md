# Checkpoint and feature inventory

The audit covers eight branch tips and the 56 distinct commits preceding the publication cleanup. GitHub listed no releases. The publication branch retains the ten original LFS pointer files. The eight regular Git files on vishnu-dev have the same paths and sizes as the corresponding LFS targets. Size alone cannot prove byte identity. Compare a downloaded file's SHA-256 with the pointer before using it. No weight files were loaded or regenerated.

| Baseline checkpoint | Expected bytes | Earlier Git copy |
| --- | ---: | --- |
| [deit_tiny_best.pth](../results/deit_tiny/checkpoints/deit_tiny_best.pth) | 22146721 | [vishnu-dev](https://github.com/meta-compute/sem-fracture-deep-learning/blob/3bb2d17ca41d50151e01c587f5922d90aeec6581/results/deit_tiny/checkpoints/deit_tiny_best.pth) |
| [deit_tiny_finetuned_best.pth](../results/deit_tiny_finetune/checkpoints/deit_tiny_finetuned_best.pth) | 22148429 | [vishnu-dev](https://github.com/meta-compute/sem-fracture-deep-learning/blob/3bb2d17ca41d50151e01c587f5922d90aeec6581/results/deit_tiny_finetune/checkpoints/deit_tiny_finetuned_best.pth) |
| [resnet18_best.pth](../results/resnet18_best.pth) | 44790667 | [vishnu-dev](https://github.com/meta-compute/sem-fracture-deep-learning/blob/3bb2d17ca41d50151e01c587f5922d90aeec6581/results/resnet18_best.pth) |
| [resnet18_finetuned_best.pth](../results/resnet18_finetune/checkpoints/resnet18_finetuned_best.pth) | 44789515 | [vishnu-dev](https://github.com/meta-compute/sem-fracture-deep-learning/blob/3bb2d17ca41d50151e01c587f5922d90aeec6581/results/resnet18_finetune/checkpoints/resnet18_finetuned_best.pth) |
| [resnet50_best.pth](../results/resnet50/checkpoints/resnet50_best.pth) | 94367459 | LFS only |
| [resnet50_finetuned_best.pth](../results/resnet50_finetune/checkpoints/resnet50_finetuned_best.pth) | 94370463 | LFS only |
| [tinyvit_11m_best.pth](../results/tinyvit_11m/checkpoints/tinyvit_11m_best.pth) | 42344077 | [vishnu-dev](https://github.com/meta-compute/sem-fracture-deep-learning/blob/3bb2d17ca41d50151e01c587f5922d90aeec6581/results/tinyvit_11m/checkpoints/tinyvit_11m_best.pth) |
| [tinyvit_11m_finetuned_best.pth](../results/tinyvit_11m_finetune/checkpoints/tinyvit_11m_finetuned_best.pth) | 42347097 | [vishnu-dev](https://github.com/meta-compute/sem-fracture-deep-learning/blob/3bb2d17ca41d50151e01c587f5922d90aeec6581/results/tinyvit_11m_finetune/checkpoints/tinyvit_11m_finetuned_best.pth) |
| [tinyvit_21m_best.pth](../results/tinyvit_21m/checkpoints/tinyvit_21m_best.pth) | 82661837 | [vishnu-dev](https://github.com/meta-compute/sem-fracture-deep-learning/blob/3bb2d17ca41d50151e01c587f5922d90aeec6581/results/tinyvit_21m/checkpoints/tinyvit_21m_best.pth) |
| [tinyvit_21m_finetuned_best.pth](../results/tinyvit_21m_finetune/checkpoints/tinyvit_21m_finetuned_best.pth) | 82664857 | [vishnu-dev](https://github.com/meta-compute/sem-fracture-deep-learning/blob/3bb2d17ca41d50151e01c587f5922d90aeec6581/results/tinyvit_21m_finetune/checkpoints/tinyvit_21m_finetuned_best.pth) |

Use `git lfs pull` on a full checkout. If an LFS download fails for one of the eight files, use the corresponding earlier Git copy above. GitHub's **Download raw file** retrieves the binary. To check the reference hash, run `git show HEAD:results/tinyvit_21m_finetune/checkpoints/tinyvit_21m_finetuned_best.pth` and compare the oid with `shasum -a 256` on the downloaded file. Substitute the relevant path for other models.

## Other fitted models

- [Quantile parameters](../results/tinyvit_21m_quantile_pooling/checkpoints/quantile_head.json) and [exemplar head](../results/tinyvit_21m_group_exemplar/checkpoints/exemplar_head.npz) are in this branch.
- The contrastive comparison retained the original [fine-tuned TinyViT-21M](../results/tinyvit_21m_finetune/checkpoints/tinyvit_21m_finetuned_best.pth) at epoch zero for all three variants. No separate trained weights are needed to identify that selected model. See the [saved comparison](../results/tinyvit_21m_group_contrastive/protocol_v2/experiment_comparison.csv).
- No tracked copies were found for the MIL head `tinyvit21m_dual_attention_mil_best.pth`, the weighted residual head `r1b_best_overall.pth`, the MIL `*_features.pt` caches or the separate shared-pipeline weights for augmentation, class balancing and DINOv2. The earlier baseline copies cannot substitute for these runs.
- The [experiment branch ignore rules](https://github.com/meta-compute/sem-fracture-deep-learning/blob/ecd6e6eafd4af615b557637e818b0ae97077c314/.gitignore) exclude new .pt and .pth files by default. A local save could therefore leave no tracked file. The historical notebooks contain local save paths, which do not establish that files were uploaded.

## Contrastive training source

The [first tracked notebook](https://github.com/meta-compute/sem-fracture-deep-learning/blob/9315c0fede8580b86ebf811a3c1ffdce7e2d82d6/tinyvit_21m_group_contrastive.ipynb) and the [branch-tip notebook](https://github.com/meta-compute/sem-fracture-deep-learning/blob/ecd6e6eafd4af615b557637e818b0ae97077c314/tinyvit_21m_group_contrastive.ipynb) share Git blob `891b288e7109c1f5bfacd260531076e041f44aae` (243 bytes, zero cells). The [protocol v2 directory](../results/tinyvit_21m_group_contrastive/protocol_v2) contains the following saved results.

| Experiment | Selected epoch | Selected macro-F1 | Selected Mixed F1 | Best trained epoch | Trained macro-F1 | Trained Mixed F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [A — Control](../results/tinyvit_21m_group_contrastive/protocol_v2/A_control/training_history.json) | 0 | 0.9810 | 0.9500 | 1 | 0.9721 | 0.9268 |
| [B — Standard Contrastive](../results/tinyvit_21m_group_contrastive/protocol_v2/B_standard_contrastive/training_history.json) | 0 | 0.9810 | 0.9500 | 5 | 0.9732 | 0.9302 |
| [C — Group-Matched](../results/tinyvit_21m_group_contrastive/protocol_v2/C_group_matched/training_history.json) | 0 | 0.9810 | 0.9500 | 1 | 0.9810 | 0.9500 |
