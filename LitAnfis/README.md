# LitANFIS – Literal-aware Adaptive Neuro-Fuzzy Inference System

PyTorch implementation of **LitANFIS** ([Parchamijalal & Salimi-Badr, Neurocomputing 2025](https://doi.org/10.1016/j.neucom.2025.130658)) — a neuro-fuzzy system that learns fuzzy rules using both **positive and negative literals**, enabling Conjunctive Normal Form (CNF) rule representation with fewer rules and higher interpretability than classical ANFIS.

---

## Key idea

Classical ANFIS can only say *"x₁ is A and x₂ is B"*. LitANFIS can also say *"x₁ is NOT A"*, which lets it form rules like:

> IF petal length **strongly prefers** ~ 3.7 ± 0.5 cm  AND  sepal width **strongly avoids** ~ 4.1 ± 0.3 cm  
> THEN class = versicolor (100%)

This is done through a learnable **Fuzzy Positive-Negative Neuron** with slope parameter *a* ∈ [−1, 1]:

| *a* | Effect |
|-----|--------|
| +1  | identity — use the positive predicate |
|  0  | relaxation — feature is ignored |
| −1  | negation — use the negative predicate |

---

## Repository layout

```
LitAnfis/
├── model/
│   ├── litanfis.py         # LitANFIS + MamdaniLitAnfis (nn.Module) + sklearn wrapper
│   ├── anfis.py            # Classic ANFIS baseline
│   └── unfis.py            # UNFIS baseline (feature-relaxed rules)
├── framework.py            # High-level explainability pipeline (CSV → rules → LLM prompt)
├── sample.py               # Iris demo — run this first
├── train/
│   ├── classification_test.py
│   └── early_stop.py
├── tests/
│   ├── uci_test.py         # UCI dataset helpers
│   └── class_test.py       # Digits / Segmentation helpers
├── notebooks/
│   └── test_class.ipynb
└── requirements.txt
```

---

## Installation

**Prerequisites:** Python ≥ 3.10, pip.

```bash
git clone https://github.com/MmMahdiiii/LitAnfis.git
cd LitAnfis
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

---

## Quick start — explainability framework

`LitAnfisFramework` is a one-call pipeline: give it a CSV (or DataFrame) and a target column, and it trains a MamdaniLitANFIS, prints human-readable rules in original feature units, and generates a prompt you can paste directly into any LLM for a plain-language explanation.

```python
from framework import LitAnfisFramework

fw = LitAnfisFramework(rules=3, epochs=400, lr=0.005)
fw.fit("my_data.csv", target="label")   # PyCaret handles imputation & encoding
fw.print_rules()

prompt = fw.build_prompt(
    dataset_description="Patients admitted to ICU...",
    feature_descriptions={"heart_rate": "Beats per minute at admission."},
    class_descriptions={"survived": "Patient was discharged alive."},
)
print(prompt)   # paste into GPT-4, Claude, Gemini, …
```

### PyCaret preprocessing

`fit()` forwards any extra keyword argument to PyCaret's `ClassificationExperiment.setup()`, giving you full preprocessing control without writing a single pipeline line:

```python
# drop irrelevant columns
fw.fit(df, "label", ignore_features=["id", "timestamp"])

# iterative imputation for missing values
fw.fit(df, "label", imputation_type="iterative")

# explicit categorical encoding
fw.fit(df, "label", categorical_features=["gender", "ward"])
```

### Iris example

```bash
python sample.py
```

**Learned rules:**

```
================================================================
Rule 1
  THEN  'setosa' (0%)  |  'versicolor' (100%)  |  'virginica' (0%)
  IF:
    [mildly prefers]        sepal length (cm)  ~  6.26 ± 0.52
    [mildly avoids]         sepal width (cm)   ~  3.85 ± 0.18
    [strongly prefers]      petal length (cm)  ~  3.72 ± 0.54
    [strongly prefers]      petal width (cm)   ~  1.28 ± 0.26
================================================================
Rule 2
  THEN  'setosa' (100%)  |  'versicolor' (0%)  |  'virginica' (0%)
  IF:
    [strongly avoids]       sepal length (cm)  ~  6.74 ± 1.54
    [strongly prefers]      sepal width (cm)   ~  4.06 ± 0.31
    [strongly avoids]       petal length (cm)  ~  5.21 ± 2.41
    [strongly avoids]       petal width (cm)   ~  1.87 ± 1.06
================================================================
Rule 3
  THEN  'setosa' (0%)  |  'versicolor' (0%)  |  'virginica' (100%)
  IF:
    [strongly prefers]      sepal length (cm)  ~  7.05 ± 0.97
    [strongly avoids]       sepal width (cm)   ~  3.19 ± 0.64
    [strongly prefers]      petal length (cm)  ~  5.85 ± 0.81
    [strongly prefers]      petal width (cm)   ~  2.24 ± 0.28
================================================================
[ok] all Gaussian widths in healthy range
```

**Classification report (held-out 30%):**

```
              precision  recall  f1-score  support
      setosa       1.00    1.00      1.00       15
  versicolor       0.79    1.00      0.88       15
   virginica       1.00    0.73      0.85       15
    accuracy                         0.91       45
```

The rules are botanically meaningful: versicolor is found by intermediate petal size; setosa by strongly avoiding all large petal/sepal values while confirming wide sepals; virginica by large petals and sepal length.

### LLM explanation prompt

`build_prompt()` fills a structured template with the rules plus your domain descriptions and returns a string ready to paste into any LLM:

```python
prompt = fw.build_prompt(
    dataset_description="The Iris dataset contains 150 samples...",
    feature_descriptions={
        "petal length (cm)": "Length of the inner petal in centimetres.",
        ...
    },
    class_descriptions={
        "setosa": "Compact flowers with very small petals.",
        ...
    },
)
```

The LLM receives the qualifier legend, the filled rules, and domain context, then produces a plain-language narrative of how the model classifies — no machine-learning knowledge required on the reader's side.

---

## `LitAnfisFramework` parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `rules` | `2` | Number of fuzzy rules |
| `beta` | `0.8` | Final weight of classification loss |
| `beta_start` | `0.3` | Initial β; ramps linearly to `beta` over the first ⅓ of training |
| `drop_out_p` | `0.1` | Dropout on normalised firing strengths |
| `epochs` | `200` | Training epochs |
| `lr` | `0.001` | Adam learning rate |
| `batch_size` | `32` | Mini-batch size |
| `mean_penalty_lambda` | `1.0` | Penalty strength for centers outside ±`mean_penalty_threshold` |
| `mean_penalty_threshold` | `3.0` | Max allowed center magnitude in normalised space |
| `std_penalty_lambda` | `1.0` | Penalty strength for widths outside [`std_min`, `std_max`] |
| `std_min` | `0.1` | Minimum Gaussian width (prevents point/spike collapse) |
| `std_max` | `3.0` | Maximum Gaussian width (prevents flat, uninformative sets) |

---

## Literal qualifier legend

Each antecedent is annotated with one of five qualifiers based on the learned slope *a* ∈ (−1, 1):

| Qualifier | *a* range | Meaning |
|-----------|-----------|---------|
| `strongly prefers ~ X ± σ` | 0.6 – 1.0 | Being near X is essential for this rule to fire |
| `mildly prefers ~ X ± σ` | 0.2 – 0.6 | Being near X slightly helps this rule fire |
| `ignores` | −0.2 – 0.2 | This feature plays no role in this rule |
| `mildly avoids ~ X ± σ` | −0.6 – −0.2 | Being away from X slightly helps this rule fire |
| `strongly avoids ~ X ± σ` | −1.0 – −0.6 | Being far from X is essential for this rule to fire |

The THEN confidence is computed as softmax over `W[:, i] + b` — the Mamdani layer's weights for rule *i* plus the shared bias — giving the true class distribution when that rule fires alone.

---

## Low-level model usage

For custom training loops, PyCaret integration, or sklearn pipelines:

```python
import torch
from model.litanfis import LitAnfis, MamdaniLitAnfis, SklearnLitAnfisWrapper

# TSK variant (paper default)
model = LitAnfis(in_features=4, rules=3, out_features=3, binary=False)
out, reconstructed_X, entropy = model(X)   # X: (N, 4) float tensor

# Mamdani variant (used by the framework)
model = MamdaniLitAnfis(in_features=4, rules=3, out_features=3, binary=False)
out, reconstructed_X, entropy = model(X)

# Scikit-learn wrapper
sk = SklearnLitAnfisWrapper(model)
sk.predict(X_numpy)
sk.predict_proba(X_numpy)
```

**Training loss** (paper Eq. 13 + regularisation):

```
L = β · CrossEntropy(ŷ, y)
  + (1−β)/2 · MSE(x̂, x)
  + λ_mean · Σ relu(|mean| − threshold)²
  + λ_std  · Σ ( relu(std_min − |std|)² + relu(|std| − std_max)² )
```

---

## Baselines included

| Model | File | Notes |
|-------|------|-------|
| ANFIS | `model/anfis.py` | Standard Takagi–Sugeno–Kang, positive literals only |
| UNFIS | `model/unfis.py` | Feature relaxation via selector neuron (Salimi-Badr, 2024) |
| LitANFIS (TSK) | `model/litanfis.py` → `LitAnfis` | Positive + negative literals, TSK consequent |
| LitANFIS (Mamdani) | `model/litanfis.py` → `MamdaniLitAnfis` | Same, linear Mamdani consequent |

---

## Citation

```bibtex
@article{parchamijalal2025litanfis,
  title   = {LitANFIS: Literal-aware Adaptive Neuro-Fuzzy Inference System
             to learn Conjunctive Normal Form},
  author  = {Parchamijalal, Mohammad Mahdi and Salimi-Badr, Armin},
  journal = {Neurocomputing},
  volume  = {648},
  pages   = {130658},
  year    = {2025},
  doi     = {10.1016/j.neucom.2025.130658}
}
```
