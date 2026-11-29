# Decision-Threshold Sensitivity Analysis of a Dual-Attention Multiple-Instance Learning Model for SEM Fracture Classification

**Experiment type:** Post-training decision-rule analysis  
**Date:** 2026-11-29  
**Status:** Completed — exploratory analysis  
**Model:** Dual-Attention MIL on frozen TinyViT-21M embeddings  
**Classes:** Brittle, Ductile, Mixed  
**Validation images:** 280  
**Test images:** 279  
**Model checkpoint:** Epoch 8, original MIL experiment  

---

## Abstract

This study investigated whether modifying the decision thresholds of a previously trained dual-attention multiple-instance learning (MIL) classifier could improve recognition of Mixed fracture morphology in scanning electron microscopy (SEM) images without retraining the model.

The original MIL architecture independently estimated brittle and ductile evidence and combined these outputs through a fixed mathematical decision rule. Under the original formulation, Mixed classification required both evidence scores to exceed an implicit threshold of 0.50.

An alternative rule retained the brittle-evidence threshold at 0.50 while reducing the ductile-evidence threshold to 0.38. This threshold was selected through exploratory validation analysis. Model parameters, cached image embeddings, and evidence predictions were unchanged.

On the 280-image validation set, macro-F1 increased from 0.9645 to 0.9740, and Mixed F1 increased from 0.9091 to 0.9333. Mixed recall improved from 0.9524 to 1.0000 by correcting one previously misclassified Mixed image.

On the 279-image test set, Mixed recall increased from 0.8000 to 0.9000, while Mixed F1 increased from 0.6957 to 0.7200. Overall accuracy remained 0.9498, because two corrected Mixed classifications were offset by two newly introduced Brittle-to-Mixed errors.

These findings demonstrate that decision-rule adjustment can improve minority-class sensitivity without changing learned representations. However, the precision-recall trade-off and overlapping evidence distributions indicate that threshold modification alone is insufficient to resolve the MIL model's classification limitations.

The experiment is exploratory rather than confirmatory because the threshold was selected using previously inspected validation data, and the test set had also been examined in earlier experiments.

---

## 1. Introduction

### 1.1 Background

SEM-based fracture classification requires distinguishing brittle, ductile, and mixed fracture morphologies.

A previously developed TinyViT-21M classifier achieved strong three-class classification performance using whole-image representations. However, its sensitivity to the minority Mixed class was lower on the held-out test split.

A subsequent dual-attention MIL model processed nine overlapping regional views and one global view using a frozen TinyViT-21M encoder.

Two independent attention branches generated brittle- and ductile-evidence estimates. The regional formulation increased Mixed sensitivity, but also produced additional false Mixed classifications, particularly among Ductile images.

The original MIL model therefore exhibited a trade-off between Mixed recall and precision.

### 1.2 Motivation

The original MIL implementation employed a fixed relationship between brittle and ductile evidence when assigning the final three-class label.

Consequently, errors could arise from either:

1. Inadequate discrimination in the learned feature representations or evidence heads.
2. An unsuitable rule for translating otherwise informative evidence into discrete class predictions.

This experiment investigated the second possibility without changing the model.

### 1.3 Research question

**Can an asymmetric decision threshold improve Mixed fracture classification using the existing dual-attention MIL evidence outputs, without retraining the model?**

### 1.4 Hypothesis

Reducing the ductile-evidence threshold could recover Mixed images incorrectly classified as Brittle because of moderate ductile evidence.

The expected benefit was improved Mixed recall. The principal risk was an increase in Brittle-to-Mixed false positives.

---

## 2. Materials and Methods

### 2.1 Dataset

The original dataset contained 1,961 SEM images distributed as follows:

| Class | Training | Validation | Test |
|---|---:|---:|---:|
| Brittle | 589 | 117 | 116 |
| Ductile | 711 | 142 | 143 |
| Mixed | 102 | 21 | 20 |
| **Total** | **1,402** | **280** | **279** |

The established dataset split was retained.

No images were added, removed, relabeled, or reassigned.

The existing split used disjoint filename-derived groups. These identifiers have not been independently established as physical specimen identifiers.

### 2.2 Original model

The evaluated model was the previously selected Dual-Attention MIL checkpoint from epoch 8.

Its feature encoder was the fine-tuned TinyViT-21M model, frozen during MIL-head training.

Each image was represented by ten 576-dimensional embeddings: nine regional views and one whole-image view.

The MIL head contained two independent attention branches, each producing an evidence score through sigmoid activation:

- **b:** Brittle evidence, between 0 and 1.
- **d:** Ductile evidence, between 0 and 1.

The evidence scores are independent outputs, not calibrated probabilities of mutually exclusive classes.

The MIL checkpoint contained 149,124 trainable head parameters in the original training experiment. None were updated during the present threshold analysis.

### 2.3 Original classification formulation

The original unnormalized class scores were:

```text
S_B = b × (1 - d)

S_D = (1 - b) × d

S_M = b × d
```

where B, D, and M denote Brittle, Ductile, and Mixed.

The predicted class was the one with the highest score.

For comparisons involving Mixed:

```text
Mixed > Ductile  when b > 0.50

Mixed > Brittle  when d > 0.50
```

Thus, the original rule imposed symmetric implicit evidence thresholds of 0.50.

When both evidence values fell below these thresholds, the model still selected Brittle or Ductile according to their relative calculated class scores.

### 2.4 Modified threshold formulation

We introduced two adjustable decision thresholds:

```text
tau_b = brittle-evidence threshold
tau_d = ductile-evidence threshold
```

The modified scores were:

```text
S_B = b × (1 - d) × tau_d / (1 - tau_d)

S_D = (1 - b) × d × tau_b / (1 - tau_b)

S_M = b × d
```

The class with the highest modified score was selected.

This parameterization preserves the intended pairwise decision boundaries:

```text
Mixed > Ductile  when b > tau_b

Mixed > Brittle  when d > tau_d
```

The evaluated threshold configurations were:

| Parameter | Original | Modified |
|---|---:|---:|
| Brittle threshold, tau_b | 0.50 | 0.50 |
| Ductile threshold, tau_d | 0.50 | 0.38 |

With the modified thresholds:

```text
S_B = 0.612903 × b × (1 - d)

S_D = (1 - b) × d

S_M = b × d
```

The modification changes only post-processing. The evidence outputs remain identical.

### 2.5 Threshold selection

The alternative ductile threshold of 0.38 emerged from exploratory analysis of the saved validation evidence scores, including a search over independent brittle and ductile threshold values.

The selection objective was validation macro-F1, with Mixed-class metrics examined as secondary outcomes.

The selected configuration was subsequently evaluated on the test split without further threshold adjustment.

Because this analysis followed previous inspection of model errors, it should be regarded as exploratory threshold tuning rather than a prospectively designed calibration study.

### 2.6 Reproduction and integrity verification

The original MIL architecture was reconstructed using the saved checkpoint.

Inference was repeated using existing validation and test feature caches.

Reconstructed validation evidence scores matched saved values within approximately 1.2 × 10^-7.

All 280 original validation predictions and all 279 original test predictions were reproduced.

Original test prediction confidence values also matched the saved audit within approximately 1.2 × 10^-7.

These checks establish numerical consistency with the previously evaluated MIL implementation.

### 2.7 Evaluation measures

The following metrics were evaluated:

- Overall classification accuracy.
- Three-class macro-F1.
- Mixed-class precision.
- Mixed-class recall.
- Mixed-class F1.
- Confusion matrices.
- Per-image changes in predicted labels.

The primary objective was to characterize changes in minority-class recognition and associated false-positive costs.

---

## 3. Results

### 3.1 Validation performance

| Metric | Original MIL | Modified MIL | Change |
| --- | --- | --- | --- |
| Correct / total | 276/280 | 277/280 | +1 |
| Accuracy | 0.9857 | 0.9893 | +0.0036 |
| Macro-F1 | 0.9645 | 0.9740 | +0.0095 |
| Mixed precision | 0.8696 | 0.8750 | +0.0054 |
| Mixed recall | 0.9524 | 1.0000 | +0.0476 |
| Mixed F1 | 0.9091 | 0.9333 | +0.0242 |

The modified decision rule corrected 1 additional validation image(s).

Mixed recall improved from 0.9524 to 1.0000.

Validation Mixed F1 increased by 0.0242, while macro-F1 increased by 0.0095.

#### Original MIL — validation confusion matrix

| Actual / Predicted | Brittle | Ductile | Mixed |
| --- | --- | --- | --- |
| Actual Brittle | 116 | 0 | 1 |
| Actual Ductile | 0 | 140 | 2 |
| Actual Mixed | 1 | 0 | 20 |

#### Modified MIL — validation confusion matrix

| Actual / Predicted | Brittle | Ductile | Mixed |
| --- | --- | --- | --- |
| Actual Brittle | 116 | 0 | 1 |
| Actual Ductile | 0 | 140 | 2 |
| Actual Mixed | 0 | 0 | 21 |

### 3.2 Changed validation predictions

The threshold modification changed 1 validation prediction(s).

| Image | Ground truth | b | d | Original | Modified | Outcome |
| --- | --- | --- | --- | --- | --- | --- |
| `mX65_H2_26_22.png` | Mixed | 0.9847 | 0.3883 | Brittle | Mixed | Error corrected |

The corrected Mixed image had strong brittle evidence but ductile evidence below the original 0.50 boundary.

Reducing the ductile threshold allowed the existing evidence values to support a Mixed classification.

### 3.3 Remaining validation errors

| Image | Actual | Predicted | b | d |
| --- | --- | --- | --- | --- |
| `100Cr6_AR_06_10.png` | Brittle | Mixed | 0.9588 | 0.6044 |
| `316L_AR_04_7.png` | Ductile | Mixed | 0.5744 | 0.9957 |
| `mX65_AR_03_28.png` | Ductile | Mixed | 0.5541 | 0.9714 |

The remaining errors show that increasing sensitivity to Mixed morphology did not eliminate false Mixed predictions.

### 3.4 Test performance

| Metric | Original MIL | Modified MIL | Change |
| --- | --- | --- | --- |
| Correct / total | 265/279 | 265/279 | +0 |
| Accuracy | 0.9498 | 0.9498 | +0.0000 |
| Macro-F1 | 0.8811 | 0.8891 | +0.0080 |
| Mixed precision | 0.6154 | 0.6000 | -0.0154 |
| Mixed recall | 0.8000 | 0.9000 | +0.1000 |
| Mixed F1 | 0.6957 | 0.7200 | +0.0243 |

The modified rule increased Mixed recall by 10.00 percentage points.

Mixed F1 increased by 0.0243.

Overall accuracy did not improve because the number of corrected predictions equaled the number of newly introduced errors.

#### Original MIL — test confusion matrix

| Actual / Predicted | Brittle | Ductile | Mixed |
| --- | --- | --- | --- |
| Actual Brittle | 116 | 0 | 0 |
| Actual Ductile | 0 | 133 | 10 |
| Actual Mixed | 3 | 1 | 16 |

#### Modified MIL — test confusion matrix

| Actual / Predicted | Brittle | Ductile | Mixed |
| --- | --- | --- | --- |
| Actual Brittle | 114 | 0 | 2 |
| Actual Ductile | 0 | 133 | 10 |
| Actual Mixed | 1 | 1 | 18 |

### 3.5 Changed test predictions

A total of 4 test predictions changed.

| Image | Ground truth | b | d | Original | Modified | Outcome |
| --- | --- | --- | --- | --- | --- | --- |
| `100Cr6_AR_33_20.png` | Brittle | 0.9875 | 0.4477 | Brittle | Mixed | New error |
| `304_H2_05_5.png` | Brittle | 0.9956 | 0.4307 | Brittle | Mixed | New error |
| `100Cr6_AR_33_1.png` | Mixed | 0.9862 | 0.3829 | Brittle | Mixed | Error corrected |
| `100Cr6_AR_33_28.png` | Mixed | 0.9883 | 0.4627 | Brittle | Mixed | Error corrected |

Two previously misclassified Mixed images were recovered.

However, two originally correct Brittle images were newly classified as Mixed.

The improvement in Mixed recall therefore came at the cost of lower Mixed precision.

### 3.6 Comparison against the original whole-image classifier

The preceding reference TinyViT-21M experiment reported the following test metrics:

| Metric | Original TinyViT-21M |
|---|---:|
| Accuracy | 0.9606 |
| Macro-F1 | 0.8921 |
| Mixed precision | 0.7368 |
| Mixed recall | 0.7000 |
| Mixed F1 | 0.7179 |

The threshold-modified MIL achieved higher Mixed recall and slightly higher Mixed F1 than this reference model, but lower overall accuracy and macro-F1.

Accordingly, the modified MIL cannot be regarded as a superior standalone classifier under the full set of evaluation measures.

---

## 4. Discussion

### 4.1 Evidence of threshold sensitivity

The findings demonstrate that the original MIL model's classifications depend materially on the rule used to combine brittle and ductile evidence.

The model was able to recover additional Mixed images without changing learned representations.

This supports the interpretation that part of the original performance limitation arises from decision-rule design rather than from feature extraction alone.

However, the results do not establish that evidence scores represent independently calibrated probabilities of physical fracture mechanisms.

### 4.2 Precision-recall trade-off

The major consequence of reducing the ductile threshold was increased sensitivity to Mixed morphology in images with strong brittle evidence and moderate ductile evidence.

The same adjustment also increased false Mixed classifications among images labeled Brittle.

Consequently, the improvement in Mixed recall did not produce an improvement in overall test accuracy.

This trade-off must be considered when evaluating whether the modified classifier is operationally preferable.

### 4.3 Overlapping evidence distributions

An informative group of test cases was observed among images with the filename-derived prefix `100Cr6_AR_33`.

| Image | Ground truth | Brittle evidence | Ductile evidence |
|---|---|---:|---:|
| `100Cr6_AR_33_1.png` | Mixed | 0.9862 | 0.3829 |
| `100Cr6_AR_33_20.png` | Brittle | 0.9875 | 0.4477 |
| `100Cr6_AR_33_28.png` | Mixed | 0.9884 | 0.4627 |

The brittle evidence values are almost identical.

The ductile evidence of the Brittle-labeled image falls between those of two Mixed-labeled images.

A monotonic threshold on ductile evidence alone cannot correctly separate all three cases.

This is direct evidence of overlapping class-conditional evidence outputs in the evaluated examples.

It suggests that more flexible decision boundaries, additional regional information, or improved representations may be necessary.

It does not establish that the labels or predicted morphological mechanisms are physically incorrect.

### 4.4 Implications for MIL architecture

The present analysis isolates post-processing from model training.

Its findings indicate that changing the decision rule can improve minority-class sensitivity, but cannot fully resolve the overlap between evidence distributions.

A possible subsequent experiment is a global-local residual classifier that preserves the original TinyViT three-class logits and learns regularized corrections using regional embeddings.

Such an approach would avoid forcing the final prediction through two manually thresholded evidence outputs.

This is a proposed hypothesis for future evaluation, not a demonstrated improvement.

---

## 5. Limitations

### 5.1 Limited Mixed sample size

The validation and test splits contained only 21 and 20 Mixed images, respectively.

A change of one image therefore materially affects estimated Mixed recall and F1.

The reported differences should not be interpreted as precise estimates of expected performance on new specimens.

### 5.2 Prior exposure to the test set

The test split was evaluated and inspected during earlier experiments.

Although the 0.50/0.38 thresholds were fixed before this specific comparison, the test set was not a pristine, previously unseen benchmark.

The present results should therefore be interpreted as exploratory, not as independent confirmatory evidence.

### 5.3 Threshold selection on validation

The modified threshold was selected using validation labels and error patterns.

The validation improvements are subject to threshold-selection optimism.

Further evaluation on independent groups would be needed to determine whether the same decision rule generalizes.

### 5.4 Uncalibrated evidence scores

The model's brittle and ductile outputs were trained using weighted binary objectives.

Their magnitudes should not be interpreted as calibrated probabilities of physical fracture mechanisms.

The modified scores are classification scores, not newly calibrated probabilities.

### 5.5 Restricted decision formulation

The model assigns every image to one of three categories.

Its evidence-based formulation does not include an explicit neither-mechanism or uncertainty class.

Low evidence for both mechanisms does not result in abstention.

### 5.6 Group definition

Group identifiers were derived from filenames.

The relationship between those identifiers and independently prepared physical specimens has not been fully verified.

---

## 6. Conclusions

This study assessed an asymmetric decision-threshold modification to a previously trained Dual-Attention MIL classifier for three-class SEM fracture classification.

The principal findings were:

1. **No retraining was required.** The experiment used the existing MIL checkpoint and cached feature representations.

2. **Validation classification improved.** Reducing the ductile threshold from 0.50 to 0.38 corrected one Mixed image and increased validation macro-F1 and Mixed F1.

3. **Test Mixed recall increased from 80% to 90%.** The modified rule correctly identified 18 of 20 Mixed test images, compared with 16 under the original rule.

4. **Overall test accuracy was unchanged.** Two recovered Mixed predictions were offset by two newly introduced Brittle-to-Mixed errors.

5. **The evidence scores overlap across classes.** Some Brittle and Mixed test images could not be distinguished through a single monotonic ductile-evidence threshold.

6. **The original TinyViT remains the stronger overall standalone classifier.** The modified MIL has higher Mixed recall but lower overall accuracy and macro-F1.

**Overall conclusion:** Asymmetric evidence thresholds improve minority-class sensitivity but do not resolve the underlying separation problem in the Dual-Attention MIL outputs. Further architectural investigation is warranted, particularly approaches that combine regional evidence with the original classifier's global three-class predictions.

These results constitute an exploratory post-training analysis rather than an independently confirmed performance improvement.

---

## 7. Reproducibility and Artifacts

### Existing model

```text
results/tinyvit_21m_dual_attention_mil/
  checkpoints/
    tinyvit21m_dual_attention_mil_best.pth
```

### Feature caches

```text
results/tinyvit_21m_dual_attention_mil/cache/
  validation_none_features.pt
  test_none_features.pt
```

### Original evidence and prediction records

```text
results/tinyvit_21m_dual_attention_mil/
  validation_evidence_scores.csv
  validation_prediction_audit.csv
  test_prediction_audit.csv
```

### Present experiment outputs

```text
results/tinyvit_21m_dual_attention_mil/
  threshold_experiment_050_038/
    validation_predictions.csv
    validation_metrics.csv
    test_predictions.csv
    test_metrics.csv
```

### Computational procedure

1. Load the original epoch-8 MIL checkpoint.
2. Load existing cached 10 × 576 validation and test features.
3. Reconstruct brittle and ductile evidence outputs.
4. Verify reproduction of saved original predictions.
5. Compute original and modified class scores.
6. Assign the class with the highest score.
7. Evaluate accuracy, macro-F1, Mixed metrics, and confusion matrices.
8. Record all changed predictions without modifying model weights.

**Parameter changes:** None.  
**Additional model training:** None.  
**Additional feature extraction:** None.  
**Decision thresholds evaluated:** Original 0.50/0.50; modified 0.50/0.38.  

---

## 8. Research Status

**Experiment:** Complete.

**Finding:** Higher Mixed recall with unchanged overall test accuracy and a precision trade-off.

**Interpretation:** Threshold sensitivity demonstrated; generalization improvement not independently established.

**Next hypothesis:** Global-local residual MIL using the reference TinyViT classifier with regional corrections.

