# TinyViT-21M regional quantile pooling

## Objective and method

We tested whether the distribution of scores across nine regional crops improved Mixed fracture classification. A frozen TinyViT-21M supplied the regional and whole-image logits. Two regional score margins were summarized by their second-lowest, median and second-highest values. A linear head added one correction to the global Mixed logit.

The seven coefficients were fitted on 1,402 unflipped training images using unweighted log loss with an L2 penalty. Standardization used training data only. Both evaluation splits used the same fitted coefficients and three-class argmax.

## Validation

| model | correct | images | accuracy | macro_f1 | mixed_precision | mixed_recall | mixed_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original TinyViT | 278 | 280 | 0.99286 | 0.981 | 1.0 | 0.90476 | 0.95 |
| Quantile pooling | 278 | 280 | 0.99286 | 0.981 | 1.0 | 0.90476 | 0.95 |

| model | label | precision | recall | f1 | support |
| --- | --- | --- | --- | --- | --- |
| Original TinyViT | Brittle | 1.0 | 1.0 | 1.0 | 117 |
| Original TinyViT | Ductile | 0.98611 | 1.0 | 0.99301 | 142 |
| Original TinyViT | Mixed | 1.0 | 0.90476 | 0.95 | 21 |
| Quantile pooling | Brittle | 1.0 | 1.0 | 1.0 | 117 |
| Quantile pooling | Ductile | 0.98611 | 1.0 | 0.99301 | 142 |
| Quantile pooling | Mixed | 1.0 | 0.90476 | 0.95 | 21 |

Across 28 groups, the head corrected 0 original errors and introduced 0 new errors. Macro-F1 changed by +0.00000 and Mixed F1 by +0.00000.

The quantile head recovered 19/21 Mixed images, compared with 19/21 for the original model.

## Test

| model | correct | images | accuracy | macro_f1 | mixed_precision | mixed_recall | mixed_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original TinyViT | 268 | 279 | 0.96057 | 0.8921 | 0.73684 | 0.7 | 0.71795 |
| Quantile pooling | 269 | 279 | 0.96416 | 0.89959 | 0.77778 | 0.7 | 0.73684 |

| model | label | precision | recall | f1 | support |
| --- | --- | --- | --- | --- | --- |
| Original TinyViT | Brittle | 0.97458 | 0.99138 | 0.98291 | 116 |
| Original TinyViT | Ductile | 0.97887 | 0.97203 | 0.97544 | 143 |
| Original TinyViT | Mixed | 0.73684 | 0.7 | 0.71795 | 20 |
| Quantile pooling | Brittle | 0.96667 | 1.0 | 0.98305 | 116 |
| Quantile pooling | Ductile | 0.98582 | 0.97203 | 0.97887 | 143 |
| Quantile pooling | Mixed | 0.77778 | 0.7 | 0.73684 | 20 |

Across 31 groups, the head corrected 2 original errors and introduced 1 new errors. Macro-F1 changed by +0.00749 and Mixed F1 by +0.01889.

| filename | actual | original | quantile | outcome |
| --- | --- | --- | --- | --- |
| X65_AIR_10_27.png | Brittle | Mixed | Brittle | corrected |
| 100Cr6_AR_62_5.png | Mixed | Mixed | Brittle | new error |
| 316L_H2_13_10.png | Mixed | Ductile | Mixed | corrected |

The quantile head recovered 14/20 Mixed images, compared with 14/20 for the original model.

## Interpretation

Mixed precision and recall distinguish the effect of reducing false alarms from that of recovering additional Mixed images. The paired comparisons describe this project split. Few Mixed images and prior use of the test set limit conclusions about generalization to new specimens.

## Figures

![validation confusion matrices](<../../results/tinyvit_21m_quantile_pooling/plots/validation_confusion_matrices.png>)

![test confusion matrices](<../../results/tinyvit_21m_quantile_pooling/plots/test_confusion_matrices.png>)

![classwise f1](<../../results/tinyvit_21m_quantile_pooling/plots/classwise_f1.png>)
