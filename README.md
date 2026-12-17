# Transfer learning and minority-class strategies for three-class SEM fracture morphology classification

**Roshan Pasupathi, Vishnu Nandakumar, M. Sadhasivam, R. Jayaganthan**

A single fracture surface can contain both cleavage-like facets and ductile dimples. How well can an image classifier recognize that coexistence when only 102 training images carry the Mixed label? We compared five pretrained encoders, then examined how additional Mixed training views, loss weighting and regional predictions changed the errors on the same images.

| Brittle | Ductile | Mixed |
| --- | --- | --- |
| ![Brittle 100Cr6 in argon](data/Brittle/100Cr6_AR_05_11.png) | ![Ductile 100Cr6 in argon](data/Ductile/100Cr6_AR_03_11.png) | ![Mixed 100Cr6 in argon](data/Mixed/100Cr6_AR_19_13.png) |

Representative 100Cr6 micrographs acquired after testing in argon. Images from Alessandro Campari, [SEM Image dataset](https://zenodo.org/records/15510590), CC BY 4.0. These examples illustrate the image labels. No region-level annotations were available.

## Data and partition

The steels comprise 100Cr6, AISI 304, AISI 316L, vintage X65 and modern X65 (mX65). The source study used slow-strain-rate tensile tests in hydrogen and reference environments. The models receive images alone. Steel and environment are retained for analysis.

| Partition | Brittle | Ductile | Mixed | Images | Groups |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 589 | 711 | 102 | 1,402 | 147 |
| Validation | 117 | 142 | 21 | 280 | 28 |
| Test | 116 | 143 | 20 | 279 | 31 |
| Total | 822 | 996 | 143 | 1,961 | 206 |

The [fixed split](data/dataset_split.csv) keeps each filename prefix in a single partition. For example, the group for `100Cr6_AR_05_11.png` is `100Cr6_AR_05`. Physical specimen identities were unavailable for independent verification. See [data preparation](data/README.md) for the fold assignment and augmented manifest.

## Experimental design

The baseline encoders receive three-channel, bilinearly resized 224 × 224 images with ImageNet normalization. Training uses independent horizontal and vertical flips. The first phase fits a linear classifier to frozen features. The second updates the classifier and the last residual block, last two DeiT blocks or final TinyViT stage. Checkpoint selection uses validation macro-F1.

![Validation macro-F1 for all five encoders, before and after selective tuning](figures/validation.svg)

Targeted augmentation adds 609 views of Mixed training images and recalculates class weights. Effective-number weighting changes the loss on the original images. The regional experiments use nine overlapping crops and a global view. They compare two evidence branches, a residual adjustment to all logits and a quantile adjustment to the Mixed logit. DINOv2 uses a separate 518 × 518 input pipeline.

## Results

Macro-F1 gives each class equal weight. The validation and test columns below refer to 280 and 279 images respectively. The last two columns use test predictions.

| Configuration | Validation macro-F1 | Test macro-F1 | Mixed F1 | Mixed correct |
| --- | ---: | ---: | ---: | ---: |
| ResNet-50 | 0.9701 | 0.9007 | 0.7442 | 16/20 |
| TinyViT-21M | 0.9810 | 0.8921 | 0.7179 | 14/20 |
| TinyViT-21M with Mixed augmentation | 0.9630 | **0.9256** | **0.8293** | 17/20 |
| TinyViT-21M with class-balanced loss | 0.9603 | 0.9028 | 0.7429 | 13/20 |
| DINOv2 ViT-B/14 without augmentation | 0.9706 | 0.8812 | 0.6857 | 12/20 |
| Dual-attention MIL | 0.9645 | 0.8811 | 0.6957 | 16/20 |
| MIL with adjusted threshold | 0.9740 | 0.8891 | 0.7200 | 18/20 |
| Global–local residual correction | 0.9907 | 0.8656 | 0.6500 | 13/20 |
| Regional quantile correction | 0.9810 | 0.8996 | 0.7368 | 14/20 |

![Test confusion matrices before and after Mixed augmentation](figures/mixed.svg)

Rows show true labels and columns show predictions. Percentages use each row total. Augmentation corrected seven predictions and introduced six errors, including three Brittle images newly assigned to Ductile. Overall accuracy moved from 268/279 to 269/279. [Table S3](supplementary/table_s3.csv) identifies the individual images.

![Test confusion matrices before and after regional quantile correction](figures/quantile.svg)

Quantile correction reduced false Mixed predictions while recovering the same 14 Mixed images by count. Threshold-adjusted MIL recovered 18, with precision of 0.6000. Class-balanced loss yielded the most correct predictions overall (270/279).

These comparisons describe one test partition used across multiple experiments. Mixed support ranges from zero in mX65 to nine in 304. The effects of resampling and reweighting are coupled. Resizing standardizes array dimensions while physical fields of view can vary. These data cannot establish transfer to other laboratories, grades or magnifications. Campari et al. evaluated a separate binary task with different inclusion criteria.

## Reproduction

To audit the saved predictions, use Python 3.10 or newer. No model downloads or training are required.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --branch publication-cleanup https://github.com/meta-compute/sem-fracture-deep-learning.git
cd sem-fracture-deep-learning
python tools/verify.py --images > audit.csv
diff -u supplementary/recomputed.csv audit.csv
python tools/figures.py
```

For model work, install Git LFS and a compatible PyTorch and torchvision pair for the target hardware. Run from the checkout root.

```bash
git lfs install --local
git lfs pull
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab
```

Read the [run guide](experiments/README.md) before executing notebooks. It covers prerequisites, device selection, separate working copies, seeds and the differences between training pipelines.

## Code and data availability

| Location | Contents |
| --- | --- |
| [Manuscript map](docs/traceability.md) | Every table, figure and supplementary item |
| [Notebooks](notebooks) and [shared code](sem_fracture) | Baselines, minority-class training and regional experiments |
| [DINOv2](experiments/dino) | Separate implementation and tests |
| [Results](results) | Run-specific predictions, metrics, figures and available checkpoints |
| [Recomputed scores](supplementary/recomputed.csv) and [validation histories](supplementary/validation.csv) | Independent calculations and epoch data |
| [Checkpoint inventory](docs/checkpoints.md) | LFS paths, eight earlier Git copies and contrastive histories |
| [Audit](docs/audit.md) and [archive](archive) | Discrepancies, missing artifacts, provenance and earlier reports |
| [Release notes](docs/release.md) | Proposed v1.0.0 and archiving checklist |

## Citation and acknowledgements

Cite the manuscript using the title and four authors above. For software, use [CITATION.cff](CITATION.cff) and record the exact commit. The software citation credits the two implementation contributors. No separate software licence has been added.

We thank Alessandro Campari for making the SEM micrographs available. Cite the data and their experimental context separately.

1. A. Campari (2025). [SEM Image dataset](https://zenodo.org/records/15510590). Zenodo. DOI 10.5281/zenodo.15510590.
2. A. Campari, F. Konert, N. Razavi, O. Sobol and A. Alvaro (2026). [Hydrogen-assisted cracking: A deep learning approach for fractographic analysis](https://doi.org/10.1016/j.commatsci.2025.114366). Computational Materials Science 262, 114366.
