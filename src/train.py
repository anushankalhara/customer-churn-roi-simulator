from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from features import FEATURE_COLS, clean_and_engineer

DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
MODEL_OUT = Path("models/churn_model.joblib")


def main() -> None:
    df = pd.read_csv(DATA_URL)
    df_proc = clean_and_engineer(df)

    X = df_proc[FEATURE_COLS]
    y = df_proc["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    num_cols = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X_train.select_dtypes(include=["object", "string"]).columns.tolist()

    preprocessor = ColumnTransformer([
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            num_cols,
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            cat_cols,
        ),
    ])

    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    model = Pipeline([
        ("prep", preprocessor),
        (
            "clf",
            XGBClassifier(
                n_estimators=250,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=pos_weight,
                eval_metric="logloss",
                random_state=42,
            ),
        ),
    ])

    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]

    print(f"Test ROC-AUC: {roc_auc_score(y_test, probs):.4f}")
    print(f"Test PR-AUC : {average_precision_score(y_test, probs):.4f}")

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_OUT)
    print(f"Saved trained pipeline to {MODEL_OUT}")


if __name__ == "__main__":
    main()
