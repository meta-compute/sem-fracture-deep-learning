# Reading and running the experiments

For the published comparisons, start with the [manuscript map](../docs/traceability.md). The archived metrics and predictions can be read without Jupyter, Git LFS or accelerator hardware.

## Notebook environment

Install as described in the [README](../README.md). Saved output records Python 3.14.7 in many notebook kernels, PyTorch 2.15.0, torchvision 0.29.2 and timm 1.0.31. Other kernels include Python 3.13.16 and 3.14.6. These observations do not specify a single tested environment. The requirements are unpinned. Obtain pretrained weights only from trusted sources. DINOv2 uses torch.hub with facebookresearch/dinov2, which executes external code. Review and pin that revision before archival use.

Start each notebook in a fresh kernel. The first cell copies the data and results once to runs/default and changes into that directory. Allow space for a complete copy. Set SEM_RUN to a new identifier before launching Jupyter for another independent run. Use the same workspace for dependent notebooks. Checkpoints require hydrated LFS files before staging. If retraining from scratch, move the target checkpoint aside only in the working copy. Some cells refuse overwrites or reuse existing caches.

MPS appears in saved output. Several original notebooks prefer MPS and fall back to CPU. The shared_pipeline and dino notebooks check CUDA, then MPS, then CPU. These are device-selection paths. Hardware parity and complete training on each backend remain untested.

## Whole-image experiments

Use the head notebook before the matching fine-tuning notebook in the map, or start from its stored head checkpoint. ResNet weights use torchvision DEFAULT. The timm identifiers are deit_tiny_patch16_224.fb_in1k, tiny_vit_11m_224.in1k and tiny_vit_21m_224.in1k. Use RGB, 224 pixels, ImageNet mean (0.485, 0.456, 0.406), SD (0.229, 0.224, 0.225) and training flips with probability 0.5 per axis.

The manuscript specifies AdamW, batch 16, weight decay 0.0001, inverse-frequency weights (0.7934, 0.6573, 4.5817), ten head epochs at 0.001, then head and encoder rates 0.0001 and 0.00001. Hold batch normalization statistics fixed. Retain the best validation macro-F1 including the initial head. Patience is four epochs. ResNet-18 uses a 0.001 improvement threshold, others 0.000001. ResNet-50 and TinyViT-21M start counting after improvement. Clip gradients at 1 for ResNet-50 and both TinyViTs in phase two.

| Encoder | Unfrozen portion plus classifier | Phase two limit | Seed notes |
| --- | --- | ---: | --- |
| ResNet-18 | Last residual block | 10 | Tuning 42, no explicit head training seed found |
| ResNet-50 | Last bottleneck | 30 | 42 |
| DeiT-Tiny | Last two blocks | 10 | 42 |
| TinyViT-11M | Fourth stage | 10 | 42 |
| TinyViT-21M | Fourth stage | 30 | Setup 42, retained fine-tune 43 |

In modelling.ipynb choose MODEL_KEY and finetune mode. The augmented run passes augment_mixed=True with recalculated weights (1.1381, 0.9428, 0.9428). For effective-number loss use tinyvit_21m, augment_mixed=False, loss_type="class_balanced" and cb_beta=0.999 in run_experiment. The shared pipeline defaults to cosine annealing. Its seed argument controls augmentation and does not guarantee deterministic initialization. Use separate workspaces for each strategy. Enable final evaluation only after checkpoint selection.

DINOv2 has an isolated module tree to preserve the earlier pipeline. Use dino.ipynb with a fresh kernel. Its no-augmentation starting configuration uses 518 pixels and batch 8. If the head checkpoint is absent the notebook falls back to pretrained weights. The separate ordinal ImageFolder CLI has a different class order and is exploratory. Exact S2 launch settings remain unresolved.

## Regional and representation experiments

1. Start from fine-tuned TinyViT-21M. The dual-attention notebook builds ten 576-dimensional embeddings per image from nine 224-pixel crops (448 canvas, stride 112) and one global view. Cache four training flip variants and unreflected evaluation features. The head uses seed 43, batch 16, weighted binary evidence loss, AdamW at 0.0001, decay 0.0001, clipping 1, limit 30 and patience four.
2. Calibration uses evidence thresholds 0.50 and 0.38. Existing prediction files suffice for checking scores. Full reconstruction needs the MIL head and caches.
3. The residual notebook uses seed 43, batch 32, AdamW at 0.0003, decay 0.0001, clipping 1, scale 0.50 and penalty 0.01. Compare initial unweighted R1 with 40-epoch weighted R1B and matched unweighted R1C. Epoch zero is the original model.
4. Quantile pooling reads unreflected train, validation and test caches and the residual reference predictions. It standardizes ranks 2, 5 and 8 of two margins on training data. BFGS fits seven parameters with half the squared norm including the intercept. The exemplar notebook then adds a top-three group similarity margin, excluding each training query's own group.
5. Contrastive protocol v2 records seed 43, temperature 0.2, contrastive weight 0.1, 10–20 epochs and patience eight. The control omits the contrastive term. Only histories and a comparison survive in the branch.
