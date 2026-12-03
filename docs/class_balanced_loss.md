# Class-Balanced Cross-Entropy Loss (Effective Number of Samples)

## Why Effective Number of Samples?
Standard inverse-frequency weighting ($1 / n_c$) assumes each additional sample contributes equal new information. In practice, SEM fracture patches from the same specimen or similar morphologies exhibit diminishing returns as $n_c$ grows. The Effective Number of Samples formulation (Cui et al., 2019) models this overlap:

$$E_n = \frac{1 - \beta^n}{1 - \beta}$$

## Role of $\beta$
- $\beta \in [0, 1)$ controls how strongly diminishing returns are modeled.
- $\beta = 0$: No re-weighting ($E_n = 1$, all classes receive equal weight $1.0$).
- $\beta \to 1$: Approaches inverse-frequency weighting ($E_n \to n$).
- Default: `beta=0.999`.

## Weight Calculation and Normalization
1. Raw weight per class: $w_c = \frac{1 - \beta}{1 - \beta^{n_c}}$ (computed stably using `math.log1p` and `math.expm1`).
2. Normalization: $\hat{w}_c = \frac{w_c}{\frac{1}{C}\sum_{j=1}^{C} w_j}$ so that $\text{mean}(\hat{w}) = 1.0$, keeping the overall loss scale comparable to standard Cross-Entropy.

## Usage Example
```python
from sem_fracture.losses import ClassBalancedCrossEntropyLoss

# Training split counts only: [Brittle, Ductile, Mixed]
train_counts = [589, 711, 102]
criterion = ClassBalancedCrossEntropyLoss(class_counts=train_counts, beta=0.999)

loss = criterion(logits, targets)
```

### Worked Example (SEM Dataset)
For `class_counts = [589, 711, 102]` and `beta = 0.999`:
- Normalized weights: `[0.4638, 0.4059, 2.1303]` (approx. `[0.464, 0.406, 2.130]`).
