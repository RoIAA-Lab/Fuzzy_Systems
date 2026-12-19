"""
LitANFIS Explainability Framework — Iris demo
----------------------------------------------
Trains a 3-rule MamdaniLitANFIS on the Iris dataset, prints human-readable
fuzzy rules, evaluates accuracy, and generates an LLM-ready explanation prompt.

Run:
    python sample.py
"""

import torch
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import pandas as pd

from framework import LitAnfisFramework

torch.manual_seed(42)

# ── Data ──────────────────────────────────────────────────────────────────────

raw = datasets.load_iris(as_frame=True)
df  = raw.data.copy()
df["species"] = raw.target_names[raw.target.values]

# ── Train ─────────────────────────────────────────────────────────────────────
# PyCaret handles imputation and encoding automatically.
# Pass any PyCaret setup() kwarg directly, e.g.:
#   fw.fit(df, "species", ignore_features=["sepal length (cm)"])
#   fw.fit(df, "species", imputation_type="iterative")

fw = LitAnfisFramework(
    rules                  = 3,      # one rule per class for maximum interpretability
    epochs                 = 400,
    lr                     = 0.005,
    beta                   = 1.0,    # final classification-loss weight
    beta_start             = 0.3,    # ramps from 0.3 → 0.9 over first third of training
    drop_out_p             = 0.1,
    mean_penalty_lambda    = 1.0,
    mean_penalty_threshold = 3.0,    # penalise centers outside ±3σ of normalised data
    std_penalty_lambda     = 2.0,
    std_min                = 0.1,    # prevent spike/point collapse
    std_max                = 3.0,    # prevent flat, uninformative sets
    batch_size             = 32,
)

fw.fit(df, target="species", train_size=0.7, random_state=42)

# ── Rules ─────────────────────────────────────────────────────────────────────

print("\n" + "─" * 64)
print("Learned fuzzy rules")
print("─" * 64)
fw.print_rules()

# ── Evaluation ────────────────────────────────────────────────────────────────

X = df.drop("species", axis=1)
y = df["species"]
_, X_test, _, y_test = train_test_split(
    X, y, train_size=0.7, random_state=42, stratify=y
)
y_pred = fw.predict(X_test)

print("\n" + "─" * 64)
print("Classification report (held-out 30 %)")
print("─" * 64)
print(classification_report(y_test, y_pred))

# ── LLM prompt ────────────────────────────────────────────────────────────────
# Fill in dataset_description, feature_descriptions, and class_descriptions
# with your domain knowledge, then paste the output into any LLM.

print("─" * 64)
print("LLM explanation prompt  (copy → paste into your LLM)")
print("─" * 64)

prompt = fw.build_prompt(
    dataset_description=(
        "The Iris dataset contains 150 samples of iris flowers from three species: "
        "setosa, versicolor, and virginica. Each sample has four physical measurements "
        "taken from the flower. The goal is to identify the species from these measurements."
    ),
    feature_descriptions={
        "sepal length (cm)": "Length of the sepal (the outer, leaf-like part of the flower) in centimetres.",
        "sepal width (cm)":  "Width of the sepal in centimetres.",
        "petal length (cm)": "Length of the petal (the inner, colourful part of the flower) in centimetres.",
        "petal width (cm)":  "Width of the petal in centimetres.",
    },
    class_descriptions={
        "setosa":     "Iris setosa — compact flowers with wide sepals and very small petals. "
                      "Easiest to distinguish; petals are roughly 3× shorter than the other species.",
        "versicolor": "Iris versicolor — medium-sized flowers with intermediate petal dimensions. "
                      "The most common North American wild iris.",
        "virginica":  "Iris virginica — the largest of the three species, with long and wide petals "
                      "and relatively narrow sepals.",
    },
)

print(prompt)
