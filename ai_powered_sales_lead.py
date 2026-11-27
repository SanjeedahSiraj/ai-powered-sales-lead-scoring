
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, classification_report

HERE = Path(__file__).resolve().parent
DEFAULT_CSV = HERE / "Lead Scoring.csv"
LEGACY_CSV = HERE / "Lead_Scoring.csv"
CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    DEFAULT_CSV if DEFAULT_CSV.exists() else LEGACY_CSV
)

TARGET = "Converted"
SOURCE = "Lead Source"

# Columns known only AFTER the sales team works a lead -> they leak the outcome.
# Dropped on purpose (explain this in your README / interviews).
LEAKY = ["Tags", "Lead Quality", "Lead Profile", "Last Activity",
         "Last Notable Activity",
         "Asymmetrique Activity Index", "Asymmetrique Profile Index",
         "Asymmetrique Activity Score", "Asymmetrique Profile Score"]
IDS = ["Prospect ID", "Lead Number"]

NUMERIC = ["TotalVisits", "Total Time Spent on Website", "Page Views Per Visit"]
CATEGORICAL = ["Lead Origin", "Lead Source", "Do Not Email", "Do Not Call",
               "Specialization", "How did you hear about X Education",
               "What is your current occupation",
               "What matters most to you in choosing a course",
               "City", "Country", "A free copy of Mastering The Interview"]


def load_and_clean(path):
    df = pd.read_csv(path)
    df = df.replace("Select", np.nan)             # "Select" = left blank
    df[SOURCE] = df[SOURCE].str.strip().str.title()
    df[SOURCE] = df[SOURCE].replace({"Google": "Google", "Bing": "Bing"})
    # lump very rare sources together so the table is meaningful
    counts = df[SOURCE].value_counts()
    rare = counts[counts < 100].index
    df[SOURCE] = df[SOURCE].where(~df[SOURCE].isin(rare), "Other (rare)")
    df[SOURCE] = df[SOURCE].fillna("Unknown")
    # cap extreme outliers in numeric columns
    for c in ["TotalVisits", "Page Views Per Visit"]:
        df[c] = df[c].clip(upper=df[c].quantile(0.99))
    return df


def source_performance(df):
    g = df.groupby(SOURCE).agg(leads=(TARGET, "size"),
                               customers=(TARGET, "sum"),
                               conversion_rate=(TARGET, "mean"))
    g["share_of_all_customers"] = g["customers"] / g["customers"].sum()
    return g.sort_values("conversion_rate", ascending=False).round(3)


def build_model():
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant",
                                                fill_value="Missing")),
                          ("oh", OneHotEncoder(handle_unknown="ignore",
                                               min_frequency=30))]), CATEGORICAL),
    ])
    return Pipeline([("pre", pre),
                     ("clf", GradientBoostingClassifier(random_state=42))])


def main():
    df = load_and_clean(CSV)
    print(f"Loaded {len(df):,} leads | overall conversion {df[TARGET].mean():.1%}\n")

    # ---- 1. Which sources are best? ----
    src = source_performance(df)
    print("=== SOURCE PERFORMANCE ===")
    print(src, "\n")
    src.to_csv(HERE / "source_performance.csv")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    s = src.sort_values("conversion_rate")
    ax.barh(s.index, s["conversion_rate"] * 100, color="#3b7dd8")
    ax.axvline(df[TARGET].mean() * 100, color="gray", ls="--", label="Overall")
    for i, (r, n) in enumerate(zip(s["conversion_rate"], s["leads"])):
        ax.text(r * 100 + 0.5, i, f"{r:.0%} (n={n})", va="center", fontsize=8)
    ax.set_xlabel("Conversion rate (%)")
    ax.set_title("Conversion rate by lead source")
    ax.legend()
    plt.tight_layout()
    plt.savefig(HERE / "chart_source_conversion.png", dpi=150)
    plt.close()

    # ---- 2. Lead scoring model ----
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25,
                                              stratify=y, random_state=42)
    model = build_model().fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]
    print("=== MODEL QUALITY (held-out test set) ===")
    print(f"ROC-AUC: {roc_auc_score(y_te, proba):.3f}")
    print(classification_report(y_te, model.predict(X_te), digits=3))

    test = pd.DataFrame({"score": proba, "y": y_te.values}).sort_values(
        "score", ascending=False).reset_index(drop=True)
    base = test.y.mean()
    top20 = test.head(int(len(test) * 0.2)).y.mean()
    print(f"Top 20% by score converts at {top20:.1%} vs {base:.1%} overall "
          f"({top20 / base:.2f}x lift)\n")

    # cumulative gains chart
    gains = test.y.cumsum() / test.y.sum()
    pct = np.arange(1, len(test) + 1) / len(test)
    plt.figure(figsize=(6, 4.5))
    plt.plot(pct * 100, gains * 100, label="Model ranking")
    plt.plot([0, 100], [0, 100], "--", color="gray", label="Random order")
    plt.xlabel("% of leads contacted (highest score first)")
    plt.ylabel("% of all customers captured")
    plt.title("How much work the scoring saves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(HERE / "chart_lift.png", dpi=150)
    plt.close()

    names = model.named_steps["pre"].get_feature_names_out()
    imp = pd.Series(model.named_steps["clf"].feature_importances_, index=names)
    print("=== TOP DRIVERS OF CONVERSION ===")
    print(imp.sort_values(ascending=False).head(10).round(3), "\n")

    # ---- 3. Priority list ----
    out = df.copy()
    out["score"] = model.predict_proba(X)[:, 1]
    out["priority"] = pd.qcut(out["score"], 3, labels=["Low", "Medium", "High"])
    out = out.sort_values("score", ascending=False)
    out[IDS + [SOURCE, "Lead Origin", "What is your current occupation",
               "Total Time Spent on Website", "score", "priority"]].to_csv(
        HERE / "prioritized_leads.csv", index=False)
    print("Saved: source_performance.csv, prioritized_leads.csv, "
          "chart_source_conversion.png, chart_lift.png")
    print("(In real use, score only leads that are still open.)")



main()
