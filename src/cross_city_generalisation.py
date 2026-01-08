from pathlib import Path
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.ensemble import RandomForestClassifier


PROCESSED = Path("data/processed")
DATA = PROCESSED / "model_data_v1.parquet"

FEATURES = [
    "n_stops",
    "n_packages",
    "packages_per_stop",
    "avg_service_time",
    "total_service_time",
    "unique_zones",
    "zone_switches",
    "zone_revisits",
    "zone_persistence_ratio",
]

def train_test_split_by_city(df, train_city, test_city):
    train = df[df["metro"] == train_city].copy()
    test  = df[df["metro"] == test_city].copy()
    return train, test


def run_multiclass(df, train_city, test_city):
    train, test = train_test_split_by_city(df, train_city, test_city)

    X_train, y_train = train[FEATURES], train["route_score"]
    X_test, y_test   = test[FEATURES],  test["route_score"]

    clf = RandomForestClassifier(
        n_estimators=400,
        random_state=42,
        class_weight="balanced",
        min_samples_leaf=2,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)

    print(f"\n*****************************")
    print(f"MULTICLASS: Train={train_city} -> Test={test_city}")
    print(f"Train size={len(train):,} | Test size={len(test):,}")
    print(classification_report(y_test, pred, digits=3))

    labels = ["High", "Medium", "Low"]
    cm = confusion_matrix(y_test, pred, labels=labels)
    print("Confusion matrix")
    print(pd.DataFrame(cm, index=labels, columns=labels))


def run_binary(df, train_city, test_city):
    dfx = df.copy()
    dfx["y_binary"] = (dfx["route_score"] == "High").astype(int)

    train, test = train_test_split_by_city(dfx, train_city, test_city)

    X_train, y_train = train[FEATURES], train["y_binary"]
    X_test, y_test   = test[FEATURES],  test["y_binary"]

    clf = RandomForestClassifier(
        n_estimators=400,
        random_state=42,
        class_weight="balanced",
        min_samples_leaf=2,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    proba = clf.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, proba)

    print(f"\n*****************************")
    print(f"BINARY (High vs Not-High): Train={train_city} -> Test={test_city}")
    print(f"Train size={len(train):,} | Test size={len(test):,} | AUC={auc:.3f}")
    print(classification_report(y_test, pred, digits=3))

    cm = confusion_matrix(y_test, pred, labels=[1, 0])
    print("Confusion matrix")
    print(pd.DataFrame(cm, index=["True High", "True NotHigh"], columns=["Pred High", "Pred NotHigh"]))


def main():
    df = pd.read_parquet(DATA)
    for train_city, test_city in [("Los Angeles", "Seattle"), ("Seattle", "Los Angeles")]:
        run_multiclass(df, train_city, test_city)
        run_binary(df, train_city, test_city)


if __name__ == "__main__":
    main()
