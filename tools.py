"""Deterministic analytics tools. All numbers come from here, never from the LLM."""
import re
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             r2_score, mean_absolute_error)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ID_PATTERN = re.compile(r"(^id$|sl_?no|serial|roll|reg_?no)", re.I)


def find_target(df):
    """Guess the placement-status column."""
    for c in df.columns:
        if re.search(r"status|placed|placement", c, re.I):
            return c
    return None


def find_salary(df):
    for c in df.columns:
        if "salary" in c.lower() or "ctc" in c.lower() or "package" in c.lower():
            return c
    return None


def binary_target(df, col):
    s = df[col]
    if pd.api.types.is_numeric_dtype(s):
        return (s > 0).astype(int)
    pos = {"placed", "yes", "y", "true", "1"}
    return s.astype(str).str.lower().str.strip().isin(pos).astype(int)


def _usable_features(df, exclude):
    return [c for c in df.columns
            if c not in exclude and not ID_PATTERN.search(c)]


# ----------------------------------------------------------------- statistics
def association(df, feature, target_col):
    """Test the association between one feature and placement status."""
    y = binary_target(df, target_col)
    x = df[feature]
    mask = x.notna()
    x, y = x[mask], y[mask]
    if pd.api.types.is_numeric_dtype(x) and x.nunique() > 10:
        a, b = x[y == 1], x[y == 0]
        _, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        d = (a.mean() - b.mean()) / pooled if pooled else 0.0
        return dict(feature=feature, test="Mann-Whitney U", p_value=float(p),
                    effect_name="Cohen's d", effect_size=float(d),
                    mean_placed=float(a.mean()), mean_not_placed=float(b.mean()))
    ct = pd.crosstab(x, y)
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return dict(feature=feature, test="n/a", p_value=np.nan,
                    effect_name="", effect_size=np.nan)
    chi2, p, _, _ = stats.chi2_contingency(ct)
    v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
    rates = y.groupby(x).mean().round(3).to_dict()
    return dict(feature=feature, test="Chi-square", p_value=float(p),
                effect_name="Cramer's V", effect_size=float(v),
                placement_rate_by_group=rates)


def screen_all(df, target_col):
    """Run the association test for every usable feature, ranked by p-value."""
    sal = find_salary(df)
    feats = _usable_features(df, {target_col, sal})
    rows = [association(df, f, target_col) for f in feats]
    out = pd.DataFrame(rows)
    keep = ["feature", "test", "p_value", "effect_name", "effect_size"]
    return out[keep].sort_values("p_value").reset_index(drop=True)


def format_association(r):
    sig = "statistically significant" if r["p_value"] < 0.05 else "NOT statistically significant"
    txt = (f"Feature: {r['feature']}\nTest: {r['test']}\n"
           f"p-value: {r['p_value']:.4g} ({sig} at 0.05)\n"
           f"{r['effect_name']}: {r['effect_size']:.3f}\n")
    if "mean_placed" in r:
        txt += (f"Mean among placed: {r['mean_placed']:.2f}\n"
                f"Mean among not placed: {r['mean_not_placed']:.2f}\n")
    if "placement_rate_by_group" in r:
        txt += f"Placement rate by group: {r['placement_rate_by_group']}\n"
    return txt


# --------------------------------------------------------------- ML prediction
def _pipeline(X, model):
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def train_model(df, target_col, task="placement", exclude=()):
    """task='placement' -> classifier; task='salary' -> regressor on placed rows.
    Salary columns are excluded from placement features (target leakage)."""
    sal = find_salary(df)
    if task == "salary":
        if not sal:
            raise ValueError("No salary column found.")
        data = df[df[sal].notna()].copy()
        y = data[sal].astype(float)
        feats = _usable_features(data, {target_col, sal, *exclude})
        model = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1)
        strat = None
    else:
        data = df.copy()
        y = binary_target(data, target_col)
        feats = _usable_features(data, {target_col, sal, *exclude})
        model = RandomForestClassifier(n_estimators=300, random_state=0,
                                       n_jobs=-1, class_weight="balanced")
        strat = y
    X = data[feats]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0,
                                          stratify=strat)
    pipe = _pipeline(X, model).fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    if task == "salary":
        metrics = {"R2": r2_score(yte, pred), "MAE": mean_absolute_error(yte, pred)}
        scoring = "r2"
    else:
        proba = pipe.predict_proba(Xte)[:, 1]
        metrics = {"Accuracy": accuracy_score(yte, pred), "F1": f1_score(yte, pred),
                   "ROC-AUC": roc_auc_score(yte, proba)}
        scoring = "roc_auc"
    imp = permutation_importance(pipe, Xte, yte, n_repeats=10, random_state=0,
                                 scoring=scoring)
    importance = (pd.DataFrame({"feature": feats, "importance": imp.importances_mean})
                  .sort_values("importance", ascending=False).reset_index(drop=True))
    return dict(pipeline=pipe, features=feats, metrics=metrics, importance=importance,
                task=task, n_train=len(Xtr), n_test=len(Xte))


def format_model(res):
    m = "\n".join(f"{k}: {v:.3f}" for k, v in res["metrics"].items())
    return (f"Task: {res['task']} prediction (Random Forest, 80/20 hold-out split)\n"
            f"Train rows: {res['n_train']}, test rows: {res['n_test']}\n"
            f"Hold-out metrics:\n{m}\n\n"
            f"Permutation importance (higher = model relies on it more):\n"
            f"{res['importance'].round(4).to_string(index=False)}")


# ------------------------------------------------- per-student explanation
def baseline_row(df, features):
    """The 'typical student': median for numbers, most common value for categories."""
    row = {}
    for f in features:
        s = df[f].dropna()
        row[f] = float(s.median()) if pd.api.types.is_numeric_dtype(s) else s.mode()[0]
    return row


def explain_prediction(res, df, values):
    """Model-agnostic local explanation. For each feature, swap the student's value for the
    typical value and measure how the predicted probability changes.
    effect > 0: this value RAISES the probability compared with a typical student.
    Effects are approximate (features interact) and need not add up exactly."""
    pipe, feats = res["pipeline"], res["features"]
    base = baseline_row(df, feats)
    x = pd.DataFrame([values])[feats]
    p_full = float(pipe.predict_proba(x)[0, 1])
    rows = []
    for f in feats:
        alt = x.copy()
        alt[f] = base[f]
        rows.append((f, values[f], base[f], p_full - float(pipe.predict_proba(alt)[0, 1])))
    out = pd.DataFrame(rows, columns=["feature", "your_value", "typical_value", "effect"])
    out = out.reindex(out["effect"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return p_full, out


def explanation_text(out, k=3):
    up = out[out.effect > 0.005].head(k)
    down = out[out.effect < -0.005].head(k)
    fmt = lambda r: f"{r.feature} = {r.your_value:g} ({r.effect * 100:+.0f} pts)" \
        if isinstance(r.your_value, (int, float)) else f"{r.feature} = {r.your_value} ({r.effect * 100:+.0f} pts)"
    lines = []
    if len(up): lines.append("Raising the estimate: " + "; ".join(fmt(r) for r in up.itertuples()))
    if len(down): lines.append("Lowering the estimate: " + "; ".join(fmt(r) for r in down.itertuples()))
    return "\n\n".join(lines) or "No single input moves the estimate much compared with a typical student."