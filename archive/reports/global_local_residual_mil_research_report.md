# Global–Local Residual Multiple-Instance Learning for SEM Fracture Classification

## Experimental Evaluation of Class-Weighted and Unweighted Residual Learning

**Research project:** Deep learning for SEM fracture morphology classification  
**Experiment series:** R1, R1B, R1C  
**Report date:** 2026-11-30  
**Model:** Global–Local Residual MIL using frozen TinyViT-21M embeddings  
**Classification task:** Brittle / Ductile / Mixed  
**Status:** Completed — exploratory experimental analysis  

---

## Abstract

This study evaluated a global–local residual multiple-instance learning (MIL) architecture for three-class classification of scanning electron microscopy (SEM) fracture images. The principal objective was to determine whether regional morphology representations could improve the predictions of a previously fine-tuned TinyViT-21M classifier, particularly for the minority Mixed-fracture class.

The proposed architecture retained the original TinyViT classifier as a frozen global prediction branch and incorporated a trainable attention-based regional correction network. The residual network operated on nine regional embeddings and predicted additive corrections to the original three-class logits.

Three experiments were conducted: R1, using unweighted cross-entropy with early stopping; R1B, using inverse-frequency class-weighted cross-entropy over 40 epochs; and R1C, a matched 40-epoch unweighted control.

On the 280-image validation set, R1B achieved its highest macro-F1 at epoch 19, improving from 0.9810 for the original TinyViT to 0.9907. Mixed-class F1 increased from 0.9500 to 0.9756. The improvement resulted from correcting one previously misclassified Mixed image without introducing additional validation errors.

The matched unweighted R1C experiment did not exceed the original validation macro-F1, providing evidence that class-weighted optimization contributed to the observed improvement under the evaluated configuration.

However, the validation improvement did not generalize to the 279-image test set. R1B test macro-F1 decreased from 0.8921 to 0.8656, while Mixed F1 decreased from 0.7179 to 0.6500. Two original errors were corrected, but five new errors were introduced.

These findings indicate that class-weighted residual learning can recover difficult minority-class examples on validation data, but the present attention-based correction model does not provide a reliable improvement in out-of-sample performance. Further investigation into correction stability, group-specific generalization, and confidence-conditioned fusion is warranted.

**Keywords:** SEM fractography; TinyViT; multiple-instance learning; residual learning; class imbalance; attention; model generalization.

---

# 1. Introduction

## 1.1 Background

The classification of fracture morphology from SEM images commonly involves distinguishing brittle, ductile, and mixed fracture patterns.

Mixed fracture images can contain heterogeneous morphological characteristics across different regions of the same image. Consequently, a whole-image classifier may underrepresent localized characteristics that are relevant to the final classification.

The previously trained TinyViT-21M classifier achieved strong overall classification performance but showed reduced sensitivity to the Mixed class on the test set.

Earlier dual-attention MIL experiments demonstrated that regional representations could recover some Mixed images missed by the whole-image classifier. However, standalone MIL also introduced additional false positives.

These results motivated a model that combines global and local information instead of replacing one representation with another.

## 1.2 Research objective

The objective was to investigate whether a regional attention-based residual model could learn corrections to the original TinyViT logits and improve Mixed-class recognition without degrading predictions that the original classifier already classified correctly.

## 1.3 Research hypothesis

**Hypothesis:** Local regional embeddings contain information complementary to the original whole-image prediction, and a constrained residual correction model can exploit this information to improve classification of heterogeneous fracture morphologies.

A secondary hypothesis concerned the training objective:

**Class-weighted optimization may be necessary to learn useful corrections for the minority Mixed class.**

The experiments were designed to evaluate both hypotheses.

---

# 2. Dataset and Experimental Setup

## 2.1 Dataset

The dataset consisted of 1,961 SEM images distributed across three classes.

| Class | Training | Validation | Test |
|---|---:|---:|---:|
| Brittle | 589 | 117 | 116 |
| Ductile | 711 | 142 | 143 |
| Mixed | 102 | 21 | 20 |
| **Total** | **1,402** | **280** | **279** |

Mixed images represented only approximately 7.3% of the training set.

The established dataset split was retained for all experiments. Training and validation groups were verified to be disjoint using the existing filename-derived group identifiers.

## 2.2 Baseline classifier

The reference classifier was the previously fine-tuned TinyViT-21M model.

Its best original checkpoint was selected at epoch 3, with validation macro-F1 of approximately 0.9810.

The original classifier weights were frozen throughout the residual experiments.

The original classifier produced three output logits corresponding to Brittle, Ductile, and Mixed.

## 2.3 Regional embeddings

Each SEM image was represented by ten cached feature vectors:

- Nine regional embeddings.
- One global whole-image embedding.

Each embedding had 576 dimensions.

The cached feature tensor therefore had shape:

`(N, 10, 576)`

The final embedding, index 9, represented the global image.

This identification was verified by reproducing all 280 original TinyViT validation predictions using the saved classifier head.

Four feature variants were available for training:

1. Original image.
2. Horizontal flip.
3. Vertical flip.
4. Horizontal and vertical flips.

One variant was selected per training image for each epoch.

Validation and test evaluation used the unaugmented feature cache.

---

# 3. Global–Local Residual MIL Architecture

## 3.1 Architecture overview

The architecture consisted of two branches.

**Global branch:** The original frozen TinyViT classifier, producing three-class logits.

**Local branch:** A trainable attention-based regional feature aggregation module followed by a three-class residual correction head.

The regional branch processed nine 576-dimensional embeddings.

An attention mechanism assigned a weight to each region, followed by attention-weighted pooling.

The resulting 576-dimensional representation was passed through a correction network consisting of:

- Linear layer: 576 to 128.
- GELU activation.
- Dropout: 0.20.
- Linear layer: 128 to 3.

The complete residual module contained **148,228 trainable parameters**.

## 3.2 Residual prediction

The final classifier logits were computed as:

`z_final = z_global + alpha * delta_local`

where:

- `z_global` denotes the original TinyViT three-class logits.
- `delta_local` denotes the trainable regional correction.
- `alpha = 0.50` is the residual scaling coefficient.

The final correction layer was initialized with zero weights and biases.

Consequently:

`z_final = z_global`

at initialization.

This ensured that the initial residual model reproduced the original TinyViT predictions exactly.

## 3.3 Model verification

Before training, the following checks were completed:

| Verification | Result |
|---|---|
| Original validation predictions reproduced | 280/280 |
| Initial residual correction | Exactly zero |
| Initial validation accuracy | 278/280 |
| Initial validation macro-F1 | 0.9810 |
| Trainable residual parameters | 148,228 |
| Regional attention normalization | Verified |
| Gradient propagation to correction layer | Verified |
| Original backbone trainability | Frozen |

No image encoder weights were modified during these experiments.

---

# 4. Training Methodology

## 4.1 Common configuration

| Parameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 0.0003 |
| Weight decay | 0.0001 |
| Gradient clipping | 1.0 |
| Batch size | 32 |
| Residual scaling | 0.50 |
| Dropout | 0.20 |
| Residual L2 coefficient | 0.01 |
| Seed | 43 |
| Checkpoint selection | Validation macro-F1 |

The objective combined classification loss with a regularization term on the scaled residual correction:

`L = CE(z_final, y) + lambda * mean((alpha * delta_local)^2)`

where `lambda = 0.01`.

For class-weighted training, the cross-entropy term used inverse-frequency class weights.

## 4.2 Class weighting

Weights were calculated as:

`w_c = N / (K * n_c)`

where `N` is the number of training images, `K = 3` is the number of classes, and `n_c` is the training count for class `c`.

| Class | Training count | Weight |
|---|---:|---:|
| Brittle | 589 | 0.793435 |
| Ductile | 711 | 0.657290 |
| Mixed | 102 | 4.581699 |

The Mixed class therefore received approximately 7.0 times the relative weight of the Ductile class.

These weights were consistent with the inverse-frequency weighting approach used in previous TinyViT and ResNet experiments.

## 4.3 Experimental variants

### R1 — Initial residual model

R1 used unweighted three-class cross-entropy.

Training was configured for a maximum of 30 epochs, with a minimum of 10 epochs and patience of 8 epochs.

Training stopped at epoch 17.

No trained checkpoint exceeded the original TinyViT validation macro-F1.

The selected checkpoint remained epoch 0.

### R1B — Class-weighted residual model

R1B restored inverse-frequency class weighting.

Training was extended to 40 epochs without early stopping to inspect the complete learning trajectory.

The architecture, optimizer, learning rate, residual scaling, dropout, and correction regularization remained unchanged.

The best validation checkpoint was selected at epoch 19.

### R1C — Matched unweighted control

R1C used the same 40-epoch protocol as R1B but removed class weighting.

All other specified training parameters were held constant.

R1C was designed to distinguish the effect of class weighting from the effect of extending the training schedule.

---

# 5. Validation Results

## 5.1 Comparison across experiments

| Model | Classification loss | Selected epoch | Validation macro-F1 | Validation Mixed F1 | Correct |
| --- | --- | --- | --- | --- | --- |
| Original TinyViT | Weighted CE | 3 (backbone checkpoint) | 0.9810 | 0.9500 | 278/280 |
| R1 | Unweighted CE | 0 (17 epochs run) | 0.9810 | 0.9500 | 278/280 |
| R1B | Weighted CE | 19 | 0.9907 | 0.9756 | 279/280 |
| R1C | Unweighted CE | 1 | 0.9810 | 0.9500 | 278/280 |

R1 and R1C did not improve upon the original TinyViT validation macro-F1.

R1B produced a measurable improvement at epoch 19.

## 5.2 R1B validation performance

| Metric | Original TinyViT | R1B | Difference |
| --- | --- | --- | --- |
| Accuracy | 0.9929 | 0.9964 | +0.0036 |
| Macro-F1 | 0.9810 | 0.9907 | +0.0097 |
| Mixed precision | 1.0000 | 1.0000 | +0.0000 |
| Mixed recall | 0.9048 | 0.9524 | +0.0476 |
| Mixed F1 | 0.9500 | 0.9756 | +0.0256 |
| Correct / total | 278/280 | 279/280 | +1 |

R1B improved validation accuracy from 278/280 to 279/280.

Mixed recall increased from 0.9048 to 0.9524.

Mixed precision remained at 1.0000.

The improvement resulted from one additional correct Mixed prediction without introducing errors among the images previously classified correctly.

## 5.3 Baseline validation confusion matrix

| Actual / Predicted | Brittle | Ductile | Mixed |
| --- | --- | --- | --- |
| Brittle | 117 | 0 | 0 |
| Ductile | 0 | 142 | 0 |
| Mixed | 0 | 2 | 19 |

## 5.4 R1B validation confusion matrix

| Actual / Predicted | Brittle | Ductile | Mixed |
| --- | --- | --- | --- |
| Brittle | 117 | 0 | 0 |
| Ductile | 0 | 142 | 0 |
| Mixed | 0 | 1 | 20 |

![02_r1b_confusion_matrix](../../results/tinyvit_21m_global_local_residual_mil/r1b_class_weighted/plots/02_r1b_confusion_matrix.png)

## 5.5 Per-class validation F1

| Class | Original F1 | R1B F1 | Change | Support |
| --- | --- | --- | --- | --- |
| Brittle | 1.0000 | 1.0000 | +0.0000 | 117 |
| Ductile | 0.9930 | 0.9965 | +0.0035 | 142 |
| Mixed | 0.9500 | 0.9756 | +0.0256 | 21 |

![04_classwise_f1_comparison](../../results/tinyvit_21m_global_local_residual_mil/r1b_class_weighted/plots/04_classwise_f1_comparison.png)

## 5.6 Changed validation classifications

| Image | Actual | Original | R1B | Outcome |
| --- | --- | --- | --- | --- |
| `316L_AR_04_15.png` | Mixed | Ductile | Mixed | Corrected |

The corrected image was `316L_AR_04_15.png`, previously classified as Ductile by the original TinyViT and correctly classified as Mixed by R1B.

The second original Mixed error, `mX65_H2_26_29.png`, remained misclassified as Ductile.

## 5.7 Training stability

The best validation performance occurred at epoch 19.

Although the weighted objective enabled recovery of a previously missed Mixed image, the improvement was not stable throughout training.

Several subsequent epochs introduced additional validation errors despite lower training loss.

This behavior suggests that the model was sensitive to optimization trajectory and checkpoint selection.

It also indicates that reducing the training objective did not consistently improve classification performance on the validation split.

![05_r1b_vs_r1c_macro_f1](../../results/tinyvit_21m_global_local_residual_mil/r1b_class_weighted/plots/05_r1b_vs_r1c_macro_f1.png)

![06_r1b_error_tradeoff](../../results/tinyvit_21m_global_local_residual_mil/r1b_class_weighted/plots/06_r1b_error_tradeoff.png)

---

# 6. Effect of Class Weighting: R1B vs R1C

The matched 40-epoch control provides evidence about the effect of class weighting.

R1B and R1C shared the same:

- Regional correction architecture.
- Training dataset and feature variants.
- Initialization seed.
- Learning rate and optimizer.
- Regularization.
- Residual scaling.
- Number of training epochs.

The principal experimental difference was the use of class-weighted versus unweighted cross-entropy.

R1B achieved validation macro-F1 of 0.9907.

R1C's best trained epoch was 1, with validation macro-F1 of 0.9810.

The unweighted control did not correct either of the original two Mixed validation errors at its selected checkpoint.

This supports the interpretation that class weighting influenced the residual network's ability to correct minority-class predictions.

However, this comparison was conducted with a single initialization seed. It does not independently establish that weighting would consistently produce an improvement across repeated runs or new datasets.

Furthermore, the improvement was identified through validation-based checkpoint selection.

---

# 7. Test Results

## 7.1 Evaluation protocol

Following the validation experiments, the R1B checkpoint selected at epoch 19 was evaluated on the 279-image test split.

The following were fixed before this evaluation:

- Model architecture.
- Model parameters.
- Training objective.
- Selected checkpoint.
- Original TinyViT classifier.
- Decision rule.

No retraining or post-test threshold adjustment was performed.

## 7.2 Test performance comparison

| Metric | Original TinyViT | R1B | Difference |
| --- | --- | --- | --- |
| Accuracy | 0.9606 | 0.9498 | -0.0108 |
| Macro-F1 | 0.8921 | 0.8656 | -0.0265 |
| Mixed precision | 0.7368 | 0.6500 | -0.0868 |
| Mixed recall | 0.7000 | 0.6500 | -0.0500 |
| Mixed F1 | 0.7179 | 0.6500 | -0.0679 |
| Correct / total | 268/279 | 265/279 | -3 |

The original TinyViT correctly classified 268/279 test images.

R1B correctly classified 265/279 test images.

Test macro-F1 decreased by -0.0265.

Mixed F1 decreased by -0.0679.

Thus, the validation improvement did not translate into better test performance.

## 7.3 Original TinyViT test confusion matrix

| Actual / Predicted | Brittle | Ductile | Mixed |
| --- | --- | --- | --- |
| Brittle | 115 | 0 | 1 |
| Ductile | 0 | 139 | 4 |
| Mixed | 3 | 3 | 14 |

## 7.4 R1B test confusion matrix

| Actual / Predicted | Brittle | Ductile | Mixed |
| --- | --- | --- | --- |
| Brittle | 116 | 0 | 0 |
| Ductile | 0 | 136 | 7 |
| Mixed | 5 | 2 | 13 |

![02_r1b_test_cm](../../results/tinyvit_21m_global_local_residual_mil/r1b_class_weighted/test_evaluation/plots/02_r1b_test_cm.png)

## 7.5 Per-class test performance

| Class | Original F1 | R1B F1 | Change | Support |
| --- | --- | --- | --- | --- |
| Brittle | 0.9829 | 0.9789 | -0.0040 | 116 |
| Ductile | 0.9754 | 0.9680 | -0.0075 | 143 |
| Mixed | 0.7179 | 0.6500 | -0.0679 | 20 |

## 7.6 Image-level test changes

R1B changed 7 test predictions.

Of these, 2 were corrections of original errors, while 5 were newly introduced errors.

| Image | Actual | Original | R1B | Outcome |
| --- | --- | --- | --- | --- |
| `X65_AIR_10_27.png` | Brittle | Mixed | Brittle | Corrected |
| `304_H2_05_27.png` | Ductile | Ductile | Mixed | New error |
| `304_H2_05_30.png` | Ductile | Ductile | Mixed | New error |
| `mX65_AR_02_9.png` | Ductile | Ductile | Mixed | New error |
| `100Cr6_AR_33_28.png` | Mixed | Mixed | Brittle | New error |
| `100Cr6_AR_62_5.png` | Mixed | Mixed | Brittle | New error |
| `316L_H2_13_10.png` | Mixed | Ductile | Mixed | Corrected |

Two original mistakes were corrected:

- `X65_AIR_10_27.png`: Brittle image corrected from Mixed to Brittle.
- `316L_H2_13_10.png`: Mixed image corrected from Ductile to Mixed.

However, five new errors were introduced:

- Three Ductile images were newly classified as Mixed.
- Two originally correct Mixed images were newly classified as Brittle.

Two Ductile-to-Mixed errors occurred within the `304_H2_05` filename-derived group.

This pattern motivates further investigation of possible group-specific variation and regional evidence instability.

It does not establish a definitive material-specific failure mechanism.

## 7.7 Mixed-class recognition

The original TinyViT correctly identified 14 of 20 Mixed test images.

R1B correctly identified 13 of 20 Mixed test images.

Although R1B recovered one previously missed Mixed image, it also lost two previously correct Mixed predictions.

Consequently, Mixed recall declined from 0.7000 to 0.6500.

The reduction in Mixed precision further decreased Mixed F1.

This finding is particularly important because improving minority-class classification was a primary objective of the residual architecture.

---

# 8. Discussion

## 8.1 Evidence supporting class-weighted optimization

The R1B validation improvement, together with the R1C matched control, suggests that the classification objective materially affects residual learning.

The class-weighted model recovered a Mixed example that the unweighted control failed to correct.

Therefore, removing class weighting from R1 was not beneficial for the stated validation objective.

Nevertheless, class weighting increased emphasis on Mixed-class errors without guaranteeing reliable corrections to global predictions.

## 8.2 Failure to generalize

The most important result is the discrepancy between validation and test performance.

On validation, R1B corrected one error without introducing another.

On test, R1B corrected two errors but introduced five.

This suggests that the model learned residual adjustments that were beneficial for selected validation examples but not consistently appropriate for unseen images.

Potential explanations include limited training diversity, minority-class scarcity, variation among filename-derived groups, and insufficient conditioning of local corrections on global predictions.

These explanations remain hypotheses rather than established causal findings.

## 8.3 Limitations of the residual architecture

The current residual correction network receives regional embeddings but does not directly receive the original global logits as inputs to its correction function.

The final logits depend on both branches, but the correction is not explicitly conditioned on the original classifier's confidence or class distribution.

As a result, the regional network may apply substantial corrections even when the original global prediction is reliable.

The model also uses a single attention-weighted pooled representation, which may not optimally preserve heterogeneous fracture characteristics distributed across multiple regions.

These architectural limitations warrant further investigation.

## 8.4 Interpretation of class weighting

Class weighting increased the relative training influence of Mixed examples.

However, emphasizing the minority class does not automatically improve generalization.

The weighted model demonstrated a favorable validation checkpoint while also producing incorrect predictions on test images that the original classifier had classified correctly.

Thus, class weighting should be treated as an optimization choice whose benefits depend on model architecture and evaluation conditions, not as a universal improvement.

## 8.5 Implications for subsequent experiments

The results suggest three priorities for future investigation:

1. **Repeatability:** Evaluate the weighted residual architecture across multiple random initialization seeds to quantify checkpoint variability.

2. **Confidence-conditioned fusion:** Allow the correction mechanism to use the original global logits or prediction confidence directly when calculating regional corrections.

3. **Group-aware generalization:** Analyze errors and prediction changes across material/environment groups to identify systematic sources of instability.

A more complex architecture should be evaluated against the original TinyViT and simple fusion baselines before its additional complexity is justified.

---

# 9. Limitations

## 9.1 Small minority-class validation sample

The validation set contained only 21 Mixed images.

Correcting a single additional image increased Mixed recall by approximately 4.76 percentage points.

Therefore, the observed improvement is sensitive to individual cases.

## 9.2 Single training seed

The matched R1B and R1C comparison used seed 43.

Multiple independently seeded runs would be required to quantify variability in performance and checkpoint selection.

## 9.3 Validation checkpoint selection

R1B's best performance occurred at epoch 19 during a 40-epoch run.

Selecting the best checkpoint using validation macro-F1 can favor a transient improvement on a small validation set.

The selected performance should not be interpreted as an unbiased estimate of future generalization.

## 9.4 Prior test-set inspection

The test set had been inspected in earlier SEM classification experiments.

Although R1B's checkpoint was fixed before its test evaluation, the test set was not pristine with respect to the broader research process.

The reported test comparison should therefore be regarded as exploratory rather than fully independent confirmation.

## 9.5 Frozen representations

The TinyViT encoder and cached regional representations remained frozen.

The experiments did not determine whether end-to-end fine-tuning or alternative region extraction methods would provide stronger representations.

## 9.6 Lack of independent external validation

No independent external SEM dataset was evaluated.

Generalization beyond the current dataset and its associated materials, image acquisition conditions, and fracture labels remains unestablished.

---

# 10. Conclusions

This study investigated whether a global–local residual MIL architecture could improve three-class SEM fracture classification using frozen TinyViT-21M embeddings.

The following conclusions are supported by the experimental results:

1. **The residual architecture was implemented and verified.** Its zero-initialized output exactly reproduced the original TinyViT predictions.

2. **Unweighted residual training did not improve validation classification.** R1 and the matched R1C control failed to exceed the original validation macro-F1.

3. **Class weighting enabled a validation improvement.** R1B achieved macro-F1 of 0.9907 and Mixed F1 of 0.9756 at epoch 19, correcting one additional Mixed image.

4. **The improvement was not consistently maintained throughout training.** Later epochs frequently introduced additional validation errors.

5. **The validation gain did not generalize to the test set.** R1B test macro-F1 fell to 0.8656, compared with 0.8921 for the original TinyViT.

6. **The residual correction model introduced more test errors than it corrected.** Two original errors were corrected, while five new errors appeared.

7. **The original TinyViT remains the stronger standalone model under the reported test metrics.**

**Overall conclusion:** Class-weighted global–local residual learning demonstrated the ability to recover difficult Mixed validation examples, but the present implementation did not achieve a generalizable improvement over the original TinyViT. The findings motivate further study of the reliability and conditioning of regional corrections rather than additional optimization of the same residual model based solely on validation performance.

The negative test result is an important component of the experimental evidence and should be retained in future manuscript development.

---

# 11. Reproducibility and Artifacts

## 11.1 Original backbone

`results/tinyvit_21m_finetune/checkpoints/tinyvit_21m_finetuned_best.pth`

## 11.2 Regional feature caches

`results/tinyvit_21m_dual_attention_mil/cache/`

The training set used four cached variants. Validation and test used unaugmented features.

## 11.3 R1 experiment

`results/tinyvit_21m_global_local_residual_mil/`

Includes the original residual-model checkpoints, training history, validation prediction trace, and diagnostic analysis.

## 11.4 R1B experiment

`results/tinyvit_21m_global_local_residual_mil/r1b_class_weighted/`

Key artifacts:

- `checkpoints/r1b_best_trained.pth`
- `checkpoints/r1b_best_overall.pth`
- `checkpoints/r1b_last.pth`
- `training_history.csv`
- `mixed_error_margins.csv`
- `validation_prediction_trace.csv`
- `baseline_vs_best.csv`
- `r1b_confusion_matrix.csv`
- `r1b_classwise_metrics.csv`

## 11.5 R1C experiment

`results/tinyvit_21m_global_local_residual_mil/r1c_unweighted_control/`

Includes the matched unweighted training history, best checkpoint, prediction changes, and epoch-by-epoch R1B comparison.

## 11.6 Test evaluation

`results/tinyvit_21m_global_local_residual_mil/r1b_class_weighted/test_evaluation/`

Key artifacts:

- `test_metrics_comparison.csv`
- `test_prediction_audit.csv`
- `changed_test_predictions.csv`
- `corrected_test_errors.csv`
- `new_test_errors.csv`
- `remaining_test_errors.csv`
- `original_test_confusion_matrix.csv`
- `r1b_test_confusion_matrix.csv`

## 11.7 Computational environment

- Python 3.14
- PyTorch 2.15.0
- timm 1.0.31
- Apple Silicon MPS acceleration
- Frozen TinyViT-21M embeddings
- AdamW optimizer
- Single-seed matched comparison

---

# 12. Experimental Status and Next Steps

**Completed:**

- Global–Local Residual MIL implementation.
- Zero-initialization and baseline reproduction.
- Unweighted training experiment R1.
- Class-weighted experiment R1B.
- Matched unweighted control R1C.
- Validation analysis.
- R1B test evaluation.
- Confusion matrices and image-level error analysis.

**Not yet established:**

- Repeatability of the R1B validation gain across random seeds.
- Generalization improvement over the original TinyViT.
- Benefit of confidence-conditioned regional fusion.
- Performance on an independent external dataset.

**Recommended next investigation:** Evaluate whether conditioning the regional correction on the global classifier's predictions improves correction reliability, with comparison against simpler fusion baselines and group-aware validation.

**Scientific status:** Completed exploratory experiment with a positive validation finding and a negative generalization result.

