# Evidence and open issues

## Verified from saved records

The 1,961 original rows and 609 extra views resolve to tracked image paths. The original and augmented manifests retain their Git blob IDs. StratifiedGroupKFold in scikit-learn 1.8.0 reproduced both evaluation partitions exactly. The 206 filename groups are disjoint.

The [ledger](../supplementary/recomputed.csv) contains 36 evaluations including repeated baseline columns. Each was aligned by unique filename and checked against ground truth. Table 5 and Tables S1 and S2 agree to four decimal places. All 13 S3 rows and five Table 6 subgroups agree. Table 4 uses summaries and histories where validation predictions are missing. No model was rerun.

## Discrepancies and limitations

- The original README contrasted three-class validation accuracy with a binary study. That comparison has been removed. The original 99.29% is validation accuracy.
- The [wiki](https://github.com/meta-compute/sem-fracture-deep-learning/wiki) calls the augmented model a baseline. It counts 20 errors for augmented MIL where the predictions give 17, and gives 0.8619 for class-balanced MIL where the rows yield 0.8618. The manuscript agrees with the rows. The wiki remains unchanged.
- The shared pipeline takes its dual-attention loss branch before checking loss_type. Its class-weighted binary evidence loss and the wiki's descriptions do not establish distinct historical objectives. Confirm the precise code revisions before attributing differences to loss alone. Likewise the loss_mod weights agree with effective-number weighting despite a commit mentioning focal loss.
- The DINOv2 folder names are ambiguous. The S2 mapping follows the metric triples. The original notebook switched branches, referenced dataset_split_augment.csv and enabled evaluation in a later cell. The working copy uses the fixed evaluation manifest and leaves the gate off.
- The contrastive notebook at ecd6e6ea has zero cells. Recover the original implementation from the authors. The other experimental branches did not supply GNN or DeiT-Small runs. These are outside the manuscript.
- Ten baseline checkpoint pointers are tracked via Git LFS. Eight earlier Git copies are linked in the [checkpoint inventory](checkpoints.md). LFS downloads and inference were not verified. Shared-pipeline trained weights, MIL and residual neural heads and feature caches are missing. The quantile JSON and exemplar NPZ are present. Exact final figure artwork and a full environment lock are unavailable.
- Notebook outputs remain in the original commits. Working copies clear outputs and machine-specific metadata. Saved JSON paths were made relative without changing numbers. A text scan for common token patterns and local paths found no obvious embedded credentials in the prepared sources. Git history, images and binary payloads have not been certified free of personal information.
- Notebook code compiled. Four augmentation tests and one notebook evaluation-gate test passed. Full root discovery reported three failures and four import errors in the environment without torch. The data tests catch ImportError and report missing functions. Training, DINOv2 tests and accelerator execution remain unverified.
