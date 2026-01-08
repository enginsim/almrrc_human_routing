from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


PROCESSED = Path("data/processed")
FIGURES = Path("reports/figures")
FIGURES.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(PROCESSED / "features_v1.parquet")

sns.set(style="whitegrid")

FEATURES = [
    "zone_revisits",
    "zone_switches",
    "zone_persistence_ratio",
    "packages_per_stop",
]

for feat in FEATURES:
    plt.figure(figsize=(7, 4))
    ax = sns.boxplot(
        data=df,
        x="route_score",
        y=feat,
        order=["High", "Medium", "Low"],
    )

    ax.set_xlabel("Route Score")
    ax.set_ylabel(feat.replace("_", " ").title())

    plt.title(f"{feat.replace('_', ' ').title()} by Route Score")
    plt.tight_layout()
    plt.savefig(FIGURES / f"{feat}_by_route_score.png", dpi=150)
    plt.close()

