# TinyViT-21M group-aware exemplar experiment

## Hypothesis and method

Can agreement with labelled images from other groups improve the quantile head’s Mixed decisions? The control uses six crop quantiles. The candidate adds one cosine-similarity margin derived from frozen whole-image embeddings. For each class, take the best match per training group, then average the three strongest groups. Subtract the higher pure-class score from the Mixed score. Fit both heads with the same unweighted, L2-regularized objective, changing only the Mixed logit. Training queries exclude their entire group. Evaluation uses all training groups as support.

## Five-fold grouped training diagnostic

| model | correct | macro_f1 | mixed_f1 |
| --- | --- | --- | --- |
| Quantile pooling | 1371 | 0.941 | 0.84577 |
| Group exemplar | 1372 | 0.94371 | 0.85294 |

The backbone previously saw these images. Both the head and its retrieval bank exclude each held fold.

The saved quantile control was reproduced by filename on both evaluation splits.

## Validation

| model | correct | images | accuracy | macro_f1 | mixed_precision | mixed_recall | mixed_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Quantile pooling | 278 | 280 | 0.99286 | 0.981 | 1.0 | 0.90476 | 0.95 |
| Group exemplar | 278 | 280 | 0.99286 | 0.981 | 1.0 | 0.90476 | 0.95 |

| model | label | precision | recall | f1 | support |
| --- | --- | --- | --- | --- | --- |
| Quantile pooling | Brittle | 1.0 | 1.0 | 1.0 | 117 |
| Quantile pooling | Ductile | 0.98611 | 1.0 | 0.99301 | 142 |
| Quantile pooling | Mixed | 1.0 | 0.90476 | 0.95 | 21 |
| Group exemplar | Brittle | 1.0 | 1.0 | 1.0 | 117 |
| Group exemplar | Ductile | 0.98611 | 1.0 | 0.99301 | 142 |
| Group exemplar | Mixed | 1.0 | 0.90476 | 0.95 | 21 |

Across 28 groups, the head corrected 0 original errors and introduced 0 new errors. Macro-F1 changed by +0.00000 and Mixed F1 by +0.00000.

The exemplar head recovered 19/21 Mixed images, compared with 19/21 for the quantile control.

## Test

| model | correct | images | accuracy | macro_f1 | mixed_precision | mixed_recall | mixed_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Quantile pooling | 269 | 279 | 0.96416 | 0.89959 | 0.77778 | 0.7 | 0.73684 |
| Group exemplar | 268 | 279 | 0.96057 | 0.89209 | 0.73684 | 0.7 | 0.71795 |

| model | label | precision | recall | f1 | support |
| --- | --- | --- | --- | --- | --- |
| Quantile pooling | Brittle | 0.96667 | 1.0 | 0.98305 | 116 |
| Quantile pooling | Ductile | 0.98582 | 0.97203 | 0.97887 | 143 |
| Quantile pooling | Mixed | 0.77778 | 0.7 | 0.73684 | 20 |
| Group exemplar | Brittle | 0.96667 | 1.0 | 0.98305 | 116 |
| Group exemplar | Ductile | 0.98571 | 0.96503 | 0.97527 | 143 |
| Group exemplar | Mixed | 0.73684 | 0.7 | 0.71795 | 20 |

Across 31 groups, the head corrected 0 original errors and introduced 1 new errors. Macro-F1 changed by -0.00750 and Mixed F1 by -0.01889.

| filename | actual | control | exemplar | outcome |
| --- | --- | --- | --- | --- |
| 304_H2_05_27.png | Ductile | Ductile | Mixed | new error |

The exemplar head recovered 14/20 Mixed images, compared with 14/20 for the quantile control.

## Interpretation

The standardized retrieval coefficient was -1.339. Holding the six crop features fixed, stronger relative Mixed resemblance lowered the Mixed logit. This conditional association runs opposite to the proposed mechanism.

Mixed precision and recall distinguish the effect of reducing false alarms from that of recovering additional Mixed images. The paired comparisons describe this project split. Few Mixed images and prior use of the test set limit conclusions about generalization to new specimens.

## Research basis

Labelled feature retrieval is adapted from [Tip-Adapter](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/154_ECCV_2022_paper.php) and [Matching Networks](https://proceedings.neurips.cc/paper/2016/hash/90e1357833654983612fb05e3ec9148c-Abstract.html).

## Figures

![validation confusion matrices](<../../results/tinyvit_21m_group_exemplar/plots/validation_confusion_matrices.png>)

![test confusion matrices](<../../results/tinyvit_21m_group_exemplar/plots/test_confusion_matrices.png>)

![classwise f1](<../../results/tinyvit_21m_group_exemplar/plots/classwise_f1.png>)
