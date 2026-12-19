"""
LitANFIS Explainability Framework
----------------------------------
Usage:
    fw = LitAnfisFramework(rules=3, epochs=400)
    fw.fit("data.csv", target="label")
    fw.print_rules()
    print(fw.build_prompt(
        dataset_description="...",
        feature_descriptions={"col": "what it measures"},
        class_descriptions={"cls": "what it means"},
    ))
"""

import contextlib
import io
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler, LabelEncoder
from torch.utils.data import DataLoader, TensorDataset

from model.litanfis import MamdaniLitAnfis


# ── Literal categorisation ────────────────────────────────────────────────────
# a ∈ (-1, 1): effective slope  a = 2·sigmoid(s) − 1  [paper Eq. 2]
# a = +1 → identity (positive literal), a = 0 → relax, a = -1 → negation
_LITERAL_BINS = [
    (-1.01, -0.6,  "strongly avoids"),
    (-0.6,  -0.2,  "mildly avoids"),
    (-0.2,   0.2,  "ignores"),
    ( 0.2,   0.6,  "mildly prefers"),
    ( 0.6,   1.01, "strongly prefers"),
]


def _a_to_label(a: float) -> str:
    for lo, hi, label in _LITERAL_BINS:
        if lo <= a < hi:
            return label
    return "strongly prefers"


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


# ── LLM prompt template ───────────────────────────────────────────────────────

_PROMPT_TEMPLATE = """\
You are an expert in explainable machine learning.

A **LitANFIS** (Literal-aware Adaptive Neuro-Fuzzy Inference System) model has been \
trained to classify data. LitANFIS learns IF-THEN fuzzy rules where each condition \
describes how a feature relates to a learned fuzzy region — a bell-shaped zone centred \
at a value with a given spread. What makes it unique is that it can use *negative* \
predicates: a rule can fire because a feature is *away from* a certain value, not just \
close to it.

Each antecedent condition uses one of these qualifiers:
  • "strongly prefers ~ X ± σ"  — being near X is essential for this rule to fire
  • "mildly prefers ~ X ± σ"    — being near X slightly helps this rule fire
  • "ignores"                    — this feature plays no role in this rule
  • "mildly avoids ~ X ± σ"     — being away from X slightly helps this rule fire
  • "strongly avoids ~ X ± σ"   — being far from X is essential for this rule to fire

The THEN line shows the class probability distribution each rule has learned \
(how strongly the rule is associated with each class).

---

## Dataset

{dataset_description}

## Features

{feature_descriptions}

## Classes / Labels

{class_descriptions}

## Learned Fuzzy Rules

{rules}

---

## Instructions

Based on the fuzzy rules above, write a clear, natural-language explanation of how \
this model makes its classification decisions. Your explanation should:

1. Describe in plain language the key pattern each rule has captured.
2. Identify which features matter most and what values are typical for each class.
3. Highlight any use of negation — where the model identifies a class by what it is *not*.
4. Comment on whether the rules align with domain intuition or reveal any surprising patterns.
5. End with a one-paragraph summary of the model's overall decision strategy.

Write for a domain expert who understands the subject but is unfamiliar with machine \
learning. Do not restate the rules literally — interpret and explain them.
"""


# ── Framework ─────────────────────────────────────────────────────────────────

class LitAnfisFramework:
    """
    End-to-end pipeline:
        CSV / DataFrame  →  PyCaret preprocessing  →  train MamdaniLitANFIS
        →  human-readable fuzzy rules  →  LLM-ready explanation prompt.

    PyCaret handles imputation, categorical encoding, and optional column dropping.
    A separate StandardScaler is applied on top so Gaussian centers and widths can
    be inverse-transformed back to the original feature units for rule display.

    Parameters
    ----------
    rules : int
        Number of fuzzy rules.
    beta : float
        Final weight of classification loss.  Ramps up linearly from beta_start
        over the first third of training (reconstruction-heavy early, then shifts
        to classification — following the spirit of Algorithm 1 in the paper).
    beta_start : float
        Initial beta at epoch 0.  Set equal to beta to disable the schedule.
    drop_out_p : float
        Dropout probability on normalised firing strengths.
    epochs : int
        Training epochs.
    lr : float
        Adam learning rate.
    batch_size : int
        Mini-batch size.
    mean_penalty_lambda : float
        Penalty strength for Gaussian centers |m| > mean_penalty_threshold.
    mean_penalty_threshold : float
        Allowed center magnitude in normalised space (default 3.0 = ±3σ of data).
    std_penalty_lambda : float
        Penalty strength for widths outside [std_min, std_max].
    std_min : float
        Minimum width in normalised space — prevents point/spike collapse.
    std_max : float
        Maximum width in normalised space — prevents flat, uninformative sets.
    device : str or None
        Torch device string; auto-detected when None.
    """

    def __init__(
        self,
        rules: int = 2,
        beta: float = 0.8,
        beta_start: float = 0.3,
        drop_out_p: float = 0.1,
        epochs: int = 200,
        lr: float = 0.001,
        batch_size: int = 32,
        mean_penalty_lambda: float = 1.0,
        mean_penalty_threshold: float = 3.0,
        std_penalty_lambda: float = 1.0,
        std_min: float = 0.1,
        std_max: float = 3.0,
        device: str = None,
    ):
        self.rules = rules
        self.beta = beta
        self.beta_start = beta_start
        self.drop_out_p = drop_out_p
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.mean_penalty_lambda = mean_penalty_lambda
        self.mean_penalty_threshold = mean_penalty_threshold
        self.std_penalty_lambda = std_penalty_lambda
        self.std_min = std_min
        self.std_max = std_max
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model: MamdaniLitAnfis = None
        self.scaler: StandardScaler = None
        self.feature_names: list = None
        self.class_names: list = None
        self.is_binary: bool = None
        self._pycaret_clf = None

    # ── Public API ────────────────────────────────────────────────────────────

    def fit(
        self,
        data,
        target: str,
        train_size: float = 0.8,
        random_state: int = 42,
        **pycaret_kwargs,
    ) -> "LitAnfisFramework":
        """
        Fit on a CSV path or DataFrame.

        Extra keyword arguments are forwarded directly to PyCaret's
        ClassificationExperiment.setup(), giving access to imputation,
        column ignoring, encoding control, and more.

        Examples
        --------
        fw.fit(df, "label")
        fw.fit(df, "label",
               ignore_features=["id", "timestamp"],
               imputation_type="iterative",
               categorical_features=["gender"])
        """
        from pycaret.classification import ClassificationExperiment

        df = pd.read_csv(data) if isinstance(data, str) else data.copy()

        # Resolve class names using LabelEncoder so the ordering matches
        # PyCaret's internal encoding (both sort alphabetically / numerically).
        le = LabelEncoder()
        le.fit(df[target])
        self.class_names = [str(c) for c in le.classes_]
        n_classes = len(self.class_names)
        self.is_binary = n_classes == 2

        # PyCaret setup — normalization is disabled so we can apply our own
        # StandardScaler and retain the scaler object for inverse transform.
        setup_kw = dict(
            normalize=False,
            train_size=train_size,
            session_id=random_state,
            verbose=False,
            html=False,
        )
        setup_kw.update(pycaret_kwargs)

        clf = ClassificationExperiment()
        logging.getLogger("pycaret").setLevel(logging.WARNING)
        with contextlib.redirect_stdout(io.StringIO()):
            clf.setup(data=df, target=target, **setup_kw)

        self._pycaret_clf = clf
        self.feature_names = list(clf.X_train_transformed.columns)

        X_tr = clf.X_train_transformed.values.astype(np.float32)
        y_tr = clf.y_train_transformed.values.astype(np.int64)
        X_te = clf.X_test_transformed.values.astype(np.float32)
        y_te = clf.y_test_transformed.values.astype(np.int64)

        # StandardScaler for inverse transform of Gaussian parameters → original units
        self.scaler = StandardScaler()
        X_tr_n = self.scaler.fit_transform(X_tr).astype(np.float32)
        X_te_n = self.scaler.transform(X_te).astype(np.float32)

        self.model = MamdaniLitAnfis(
            in_features=len(self.feature_names),
            rules=self.rules,
            out_features=n_classes,
            binary=self.is_binary,
            drop_out_p=self.drop_out_p,
        ).to(self.device)

        self._train(X_tr_n, y_tr, X_te_n, y_te)
        return self

    def predict(self, X) -> np.ndarray:
        """Predict class labels (original encoding) for new samples."""
        if self.model is None:
            raise RuntimeError("Call fit() first.")
        Xt = self._to_tensor(X)
        self.model.eval()
        with torch.no_grad():
            out, _, _ = self.model(Xt)
        if self.is_binary:
            preds = (torch.sigmoid(out.squeeze(1)) > 0.5).long().cpu().numpy()
        else:
            preds = out.argmax(dim=1).cpu().numpy()
        # Reconstruct inverse transform using stored class names
        le = LabelEncoder()
        le.classes_ = np.array(self.class_names)
        return le.inverse_transform(preds)

    def get_rules(self) -> str:
        """Return extracted fuzzy rules as a human-readable string."""
        if self.model is None:
            raise RuntimeError("Call fit() first.")
        self.model.eval()
        return self._format_rules()

    def print_rules(self):
        print(self.get_rules())

    def build_prompt(
        self,
        dataset_description: str = "",
        feature_descriptions: dict = None,
        class_descriptions: dict = None,
    ) -> str:
        """
        Build an LLM-ready prompt combining the learned rules with user-provided
        domain knowledge.  Paste the returned string into any LLM (GPT-4, Claude,
        Gemini, …) to receive a plain-language explanation of the model's logic.

        Parameters
        ----------
        dataset_description : str
            A brief description of the dataset and the classification task.
        feature_descriptions : dict, optional
            {feature_name: plain-language description}.
            Falls back to listing feature names if omitted.
        class_descriptions : dict, optional
            {class_label: plain-language description}.
            Falls back to listing class names if omitted.

        Returns
        -------
        str
            A fully filled prompt string.
        """
        if self.model is None:
            raise RuntimeError("Call fit() first.")
        self.model.eval()

        if feature_descriptions:
            feat_text = "\n".join(
                f"  - {feat}: {desc}" for feat, desc in feature_descriptions.items()
            )
        else:
            feat_text = "\n".join(f"  - {f}" for f in self.feature_names)

        if class_descriptions:
            cls_text = "\n".join(
                f"  - {cls}: {desc}" for cls, desc in class_descriptions.items()
            )
        else:
            cls_text = "\n".join(f"  - {c}" for c in self.class_names)

        return _PROMPT_TEMPLATE.format(
            dataset_description=dataset_description or "(not provided)",
            feature_descriptions=feat_text,
            class_descriptions=cls_text,
            rules=self._format_rules(),
        )

    # ── Training ──────────────────────────────────────────────────────────────

    def _beta_at(self, epoch: int) -> float:
        """Linear warmup: beta_start → beta over the first third of training."""
        warmup = max(1, self.epochs // 3)
        t = min(epoch, warmup) / warmup
        return self.beta_start + t * (self.beta - self.beta_start)

    def _train(self, X_tr, y_tr, X_te, y_te):
        ds = TensorDataset(
            torch.tensor(X_tr, dtype=torch.float32, device=self.device),
            torch.tensor(y_tr, dtype=torch.long,    device=self.device),
        )
        loader  = DataLoader(ds, batch_size=self.batch_size, shuffle=True)
        clf_fn  = nn.BCEWithLogitsLoss() if self.is_binary else nn.CrossEntropyLoss()
        mse_fn  = nn.MSELoss()
        opt     = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        log_every = max(1, self.epochs // 4)

        for epoch in range(self.epochs):
            self.model.train()
            beta = self._beta_at(epoch)
            epoch_loss = 0.0

            for bX, by in loader:
                opt.zero_grad()
                out, recon, _ = self.model(bX)

                if self.is_binary:
                    clf_loss = clf_fn(out.squeeze(1), by.float())
                else:
                    clf_loss = clf_fn(out, by)

                loss = (
                    beta * clf_loss
                    + (1.0 - beta) / 2.0 * mse_fn(recon, bX)
                    + self._mean_penalty()
                    + self._std_penalty()
                )
                loss.backward()
                opt.step()
                epoch_loss += loss.item() * bX.size(0)

            if (epoch + 1) % log_every == 0:
                acc = self._accuracy(X_te, y_te)
                print(f"Epoch {epoch+1:4d}/{self.epochs}  β={beta:.2f}  "
                      f"loss={epoch_loss / len(ds):.4f}  test_acc={acc:.3f}")

    def _mean_penalty(self) -> torch.Tensor:
        """Quadratic penalty on Gaussian centers outside ±mean_penalty_threshold."""
        excess = torch.relu(self.model.mean.abs() - self.mean_penalty_threshold)
        return self.mean_penalty_lambda * (excess ** 2).sum()

    def _std_penalty(self) -> torch.Tensor:
        """Quadratic penalty on widths below std_min or above std_max."""
        s = self.model.std.abs()
        too_small = torch.relu(self.std_min - s)
        too_large = torch.relu(s - self.std_max)
        return self.std_penalty_lambda * ((too_small ** 2).sum() + (too_large ** 2).sum())

    def _accuracy(self, X, y) -> float:
        Xt = torch.tensor(X, dtype=torch.float32, device=self.device)
        self.model.eval()
        with torch.no_grad():
            out, _, _ = self.model(Xt)
        preds = (
            (torch.sigmoid(out.squeeze(1)) > 0.5).long()
            if self.is_binary
            else out.argmax(dim=1)
        ).cpu().numpy()
        return float((preds == y).mean())

    # ── Rule extraction ───────────────────────────────────────────────────────

    def _format_rules(self) -> str:
        mean_n = self.model.mean.detach().cpu().numpy()     # (n_feat, R)
        std_n  = self.model.std.detach().cpu().numpy()      # (n_feat, R)
        raw_s  = self.model.literal.detach().cpu().numpy()  # (n_feat, R)

        # Effective slope a ∈ (-1, 1):  a = 2·σ(s) − 1
        a_vals = 2.0 / (1.0 + np.exp(-raw_s)) - 1.0

        # Inverse z-score → original feature units
        scale  = self.scaler.scale_[:, None]
        mu     = self.scaler.mean_[:, None]
        mean_o = mean_n * scale + mu      # center shifts and scales
        std_o  = np.abs(std_n) * scale    # width only scales

        # Rule confidence: when rule i fires alone (φ_i=1, all others=0),
        # the mamdani output is  W[:, i] + b  (weight column i plus the bias).
        # Softmax / sigmoid over this gives the true per-rule class distribution.
        W = self.model.mamdani_linear.weight.detach().cpu().numpy()  # (out_feat, R)
        b = self.model.mamdani_linear.bias.detach().cpu().numpy()    # (out_feat,)

        sep = "=" * 64
        lines = [sep]

        for i in range(self.rules):
            scores_i = W[:, i] + b          # effective logits when only rule i fires
            if self.is_binary:
                p1 = float(1.0 / (1.0 + np.exp(-scores_i[0])))
                conf_str = (f"'{self.class_names[1]}' ({p1:.0%})  |  "
                            f"'{self.class_names[0]}' ({1 - p1:.0%})")
            else:
                probs = _softmax(scores_i)
                conf_str = "  |  ".join(
                    f"'{self.class_names[c]}' ({probs[c]:.0%})"
                    for c in range(len(self.class_names))
                )

            lines.append(f"Rule {i + 1}")
            lines.append(f"  THEN  {conf_str}")
            lines.append("  IF:")

            for j, feat in enumerate(self.feature_names):
                a     = float(a_vals[j, i])
                label = _a_to_label(a)
                tag   = f"[{label}]"

                if label == "ignores":
                    lines.append(f"    {tag:<22s}  {feat}")
                else:
                    m = float(mean_o[j, i])
                    s = float(std_o[j, i])
                    lines.append(f"    {tag:<22s}  {feat}  ~  {m:.4g} ± {s:.4g}")

            lines.append(sep)

        lines.append(_std_report(np.abs(std_n), self.std_min, self.std_max))
        return "\n".join(lines)

    # ── Utilities ─────────────────────────────────────────────────────────────

    def _to_tensor(self, X) -> torch.Tensor:
        """Convert input (DataFrame or ndarray) through PyCaret pipeline + StandardScaler."""
        if isinstance(X, pd.DataFrame):
            try:
                X_prep = self._pycaret_clf.pipeline.transform(X)
                X = X_prep.values.astype(np.float32) if hasattr(X_prep, "values") \
                    else np.array(X_prep, dtype=np.float32)
            except Exception:
                # Fallback: assume columns match post-PyCaret feature names
                X = X[self.feature_names].values.astype(np.float32)
        X_norm = self.scaler.transform(X).astype(np.float32)
        return torch.tensor(X_norm, dtype=torch.float32, device=self.device)


def _std_report(std_abs: np.ndarray, std_min: float, std_max: float) -> str:
    n_small = int((std_abs < std_min).sum())
    n_large = int((std_abs > std_max).sum())
    total   = std_abs.size
    msgs = []
    if n_small:
        msgs.append(f"[!] {n_small}/{total} widths below {std_min} (near-point sets)")
    if n_large:
        msgs.append(f"[!] {n_large}/{total} widths above {std_max} (flat/uninformative sets)")
    return "\n".join(msgs) if msgs else "[ok] all Gaussian widths in healthy range"
