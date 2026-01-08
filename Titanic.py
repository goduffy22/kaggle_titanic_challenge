from sklearn.model_selection import cross_val_score
import pandas as pd
from pathlib import Path

data_dir = Path(r'C:\Users\User\Documents\Kaggle\Titanic') 
train = pd.read_csv(data_dir.joinpath('train.csv'))
test = pd.read_csv(data_dir.joinpath('test.csv'))
train.describe(include="all")

# Features: Pclass, Name, Sex, Age, SibSp, Parch, Ticket, Fare, Cabin, Embarked

# Gender baseline on train (for quick benchmark)
pred_baseline = (train["Sex"] == "female").astype(int)
baseline_acc = (pred_baseline == train["Survived"]).mean()
print(f"Gender rule baseline accuracy: {baseline_acc:.3f}")

# Apply to test for a quick submission
submission = pd.DataFrame({
    "PassengerId": test["PassengerId"],
    "Survived": (test["Sex"] == "female").astype(int)
})
submission.to_csv(data_dir.joinpath("submission_gender_rule.csv"), index=False)

# %% Logistic Regression
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

X = train.drop(columns=["Survived"])
y = train["Survived"]

num_features = ["Age", "Fare", "SibSp", "Parch", "Pclass"]
cat_features = ["Sex", "Embarked"]

preprocess = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy="median"), num_features),
        ("cat", Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value='X')),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_features),
    ]
)

model = Pipeline(steps=[
    ("preprocess", preprocess),
    ("clf", LogisticRegression(max_iter=1000)) # Classifier
])

cv_scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
print("LogisticRegression CV accuracy:", cv_scores.mean(), cv_scores)

# LogistSubmission
model.fit(X, y)
test_pred = model.predict(test)
pd.DataFrame({
    "PassengerId": test["PassengerId"],
    "Survived": test_pred
}).to_csv(data_dir.joinpath("submission_logreg_basic.csv"), index=False)


model.fit(X, y)
test_pred = model.predict(test)
pd.DataFrame({
    "PassengerId": test["PassengerId"],
    "Survived": test_pred
}).to_csv(data_dir.joinpath("submission_logreg_basic.csv"), index=False)

# %% Feature exploration
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Set style
sns.set(style="whitegrid", palette="muted", font_scale=1.1)

# Identify column types
num_cols = test.select_dtypes(include=['int64', 'float64']).columns
cat_cols = test.select_dtypes(include=['object', 'category']).columns

print("Numerical columns:", list(num_cols))
print("Categorical columns:", list(cat_cols))

for col in num_cols:
    plt.figure(figsize=(10, 4))
    
    plt.subplot(1, 2, 1)
    sns.histplot(test[col].dropna(), kde=True, bins=30)
    plt.title(f"Distribution of {col}")
    
    plt.subplot(1, 2, 2)
    sns.boxplot(x=test[col])
    plt.title(f"Boxplot of {col}")
    
    plt.tight_layout()
    plt.show()


# %% Feature Engineering
import re
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

def add_features(df):
    df = df.copy()
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["IsChild"] = (df["Age"] < 14).astype(int)
    df["IsFemale"] = (df["Sex"]=="female").astype(int)
    # Extract Title from Name
    df["Title"] = df["Name"].str.extract(r",\s*([^\.]+)\.")
    # Map rare titles
    title_map = {
        "Mr": "Mr", "Mrs": "Mrs", "Miss": "Miss", "Master": "Master",
        "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"
    }
    df["Title"] = df["Title"].map(lambda t: title_map.get(t, "Rare"))
    # CabinKnown flag
    df["CabinKnown"] = df["Cabin"].notna().astype(int)
    
    cabin_map = {letter: idx for idx, letter in enumerate(df["Cabin"].fillna("Unknown").str[0].sort_values().unique())}
    df["DeckLevel"] = df["Cabin"].fillna("Unknown").str[0].map(cabin_map)
    return df

train_fe = add_features(train)
test_fe  = add_features(test)

num_features = ["Age", "Fare", "SibSp", "Parch", "FamilySize"]
cat_features = ["Sex", "Embarked", "Title", "Pclass"]
bin_features = ["IsChild", "IsAlone", "CabinKnown", "IsFemale"]  # treat as numeric/binary
selected_features = ["Pclass", "IsAlone", "IsFemale", "Age", "DeckLevel", "Fare", "SibSp", "Parch"]

# preprocess_fe = ColumnTransformer(
#     transformers=[
#         ("num", SimpleImputer(strategy="median"), num_features),
#         ("cat", Pipeline(steps=[
#             ("imputer", SimpleImputer(strategy="most_frequent")),
#             ("onehot", OneHotEncoder(handle_unknown="ignore"))
#         ]), cat_features),
#     ],
#     remainder = "drop"
# )

rf = Pipeline(steps=[
    #("preprocess", preprocess_fe),
    ("clf", RandomForestClassifier(
        n_estimators=400,
        max_depth=6,
        random_state=42,
        n_jobs=-1
    ))
])

cv_scores = cross_val_score(rf, train_fe[selected_features], train_fe["Survived"],
                            cv=5, scoring="accuracy")
print("RandomForest + FE CV accuracy:", cv_scores.mean(), cv_scores)

rf.fit(train_fe[selected_features], train_fe["Survived"])
test_pred = rf.predict(test_fe[selected_features])
pd.DataFrame({
    "PassengerId": test_fe["PassengerId"],
    "Survived": test_pred
}).to_csv(data_dir.joinpath("submission_rf_fe.csv"), index=False)

# %% Evaluation: Stratified CV and Baseline Comparison

from sklearn.model_selection import StratifiedKFold, cross_val_score

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
logreg_cv = cross_val_score(model, X, y, cv=skf, scoring="accuracy")
rf_cv = cross_val_score(rf, train_fe.drop(columns=["Survived"]), y, cv=skf, scoring="accuracy")

print(f"Gender rule: {baseline_acc:.3f}")
print(f"LogReg: {logreg_cv.mean():.3f} ± {logreg_cv.std():.3f}")
print(f"RF+FE: {rf_cv.mean():.3f} ± {rf_cv.std():.3f}")


# %% Hyperparameter tuning

from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint
from sklearn.model_selection import StratifiedKFold, cross_val_score

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

param_dist = {
    "clf__n_estimators": randint(200, 800),
    "clf__max_depth": randint(3, 12),
    "clf__min_samples_split": randint(2, 20),
    "clf__min_samples_leaf": randint(1, 10),
    "clf__max_features": ["sqrt", "log2", None]
}

search = RandomizedSearchCV(
    rf, param_distributions=param_dist, n_iter=40, cv=skf,
    scoring="accuracy", random_state=42, n_jobs=-1
)

search.fit(train_fe[selected_features], train_fe["Survived"])
print("Best CV score:", search.best_score_)
print("Best params:", search.best_params_)

best_model = search.best_estimator_
best_model.fit(train_fe.drop(columns=["Survived"]), train_fe["Survived"])
test_pred = best_model.predict(test_fe)
pd.DataFrame({
    "PassengerId": test_fe["PassengerId"],
    "Survived": test_pred
}).to_csv("submission_rf_tuned.csv", index=False)

# %% LogisticRegression with Engineered features

from sklearn.linear_model import LogisticRegression

logreg_fe = Pipeline(steps=[
    ("preprocess", preprocess_fe),
    ("clf", LogisticRegression(max_iter=2000, C=1.0, penalty="l2"))
])

logreg_cv = cross_val_score(logreg_fe, train_fe.drop(columns=["Survived"]), y, cv=skf)
print("LogReg + FE CV:", logreg_cv.mean())

logreg_fe.fit(train_fe.drop(columns=["Survived"]), y)
test_pred = logreg_fe.predict(test_fe)
pd.DataFrame({"PassengerId": test_fe["PassengerId"], "Survived": test_pred}).to_csv(
    "submission_logreg_fe.csv", index=False
)

# %% Visual Diagnostics

# Permutation importance on the trained RandomForest
from sklearn.inspection import permutation_importance
import numpy as np
import matplotlib.pyplot as plt

best_model.fit(train_fe.drop(columns=["Survived"]), y)
r = permutation_importance(
    best_model,
    train_fe.drop(columns=["Survived"]),
    y,
    n_repeats=10,
    random_state=42,
    n_jobs=-1 # -1 = Use all available
)

# Get feature names after preprocessing
ohe = best_model.named_steps["preprocess"].named_transformers_["cat"].named_steps["onehot"]
cat_out = ohe.get_feature_names_out(cat_features)
feature_names = num_features + bin_features + list(cat_out)

sorted_idx = np.argsort(r.importances_mean)[::-1][:15]
plt.figure(figsize=(8, 6))
plt.barh(np.array(feature_names)[sorted_idx][::-1], r.importances_mean[sorted_idx][::-1])
plt.title("Permutation importance (top 15)")
plt.tight_layout()
plt.show()

# %% 




















# ============================================================
# Titanic: End-to-end models + tuning + feature importance
# ============================================================

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

RANDOM_STATE = 42

X_train = train_fe.drop(columns=["Survived"])
X_test  = test_fe.copy()  # to predict later

# ----------------------------
# 4) Helper: get full feature names post-preprocess
# ----------------------------
def get_feature_names(preprocess: ColumnTransformer,
                      num_cols, bin_cols, cat_cols):
    # Numeric + binary names come through unchanged
    names = list(num_cols) + list(bin_cols)
    # Cat names from the OHE
    ct = preprocess.named_transformers_
    ohe = ct["cat"].named_steps["onehot"]
    cat_out = ohe.get_feature_names_out(cat_cols)
    names.extend(list(cat_out))
    return names

# ----------------------------
# 5) CV setup
# ----------------------------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# ----------------------------
# 6) Build models (pipelines)
# ----------------------------
logreg_model = Pipeline(steps=[
    ("preprocess", preprocess_fe),
    ("clf", LogisticRegression(max_iter=2000, C=1.0, penalty="l2", random_state=RANDOM_STATE))
])

rf_model = Pipeline(steps=[
    ("preprocess", preprocess_fe),
    ("clf", RandomForestClassifier(
        n_estimators=400,
        max_depth=6,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ))
])

models = {
    "LogisticRegression": logreg_model,
    "RandomForest": rf_model
}

if HAS_XGB:
    xgb_model = Pipeline(steps=[
        ("preprocess", preprocess_fe),
        ("clf", XGBClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=-1
        ))
    ])
    models["XGBoost"] = xgb_model

if HAS_LGB:
    lgb_model = Pipeline(steps=[
        ("preprocess", preprocess_fe),
        ("clf", LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=-1,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=0.0,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])
    models["LightGBM"] = lgb_model

# ----------------------------
# 7) CV comparison
# ----------------------------
cv_results = []
for name, pipe in models.items():
    scores = cross_val_score(pipe, X_train, y, cv=skf, scoring="accuracy", n_jobs=-1)
    cv_results.append({"model": name, "mean_acc": scores.mean(), "std": scores.std(), "folds": scores})

cv_df = pd.DataFrame(cv_results).sort_values("mean_acc", ascending=False)
print("=== CV Results (Accuracy) ===")
print(cv_df[["model", "mean_acc", "std"]])

# ----------------------------
# 8) Hyperparameter tuning (RF + XGB/LGB if present)
#    Reduce n_iter if runtime is a concern.
# ----------------------------

# RandomForest tuning
rf_param_dist = {
    "clf__n_estimators": [300, 500, 800],
    "clf__max_depth": [4, 6, 8, None],
    "clf__min_samples_split": [2, 5, 10],
    "clf__min_samples_leaf": [1, 2, 4],
    "clf__max_features": ["sqrt", "log2", None]
}

rf_search = RandomizedSearchCV(
    rf_model, rf_param_dist, n_iter=20, cv=skf,
    scoring="accuracy", random_state=RANDOM_STATE, n_jobs=-1, verbose=1
)

rf_search.fit(X_train, y)
print("\n[RF] Best CV score:", rf_search.best_score_)
print("[RF] Best params:", rf_search.best_params_)
rf_best = rf_search.best_estimator_

# XGBoost tuning (if available)
if HAS_XGB:
    from scipy.stats import randint, uniform
    xgb_param_dist = {
        "clf__n_estimators": randint(300, 800),
        "clf__learning_rate": uniform(0.02, 0.15),  # 0.02-0.17
        "clf__max_depth": randint(3, 8),
        "clf__subsample": uniform(0.6, 0.4),       # 0.6-1.0
        "clf__colsample_bytree": uniform(0.6, 0.4),
        "clf__reg_lambda": uniform(0.0, 2.0),
    }
    xgb_search = RandomizedSearchCV(
        xgb_model, xgb_param_dist, n_iter=30, cv=skf,
        scoring="accuracy", random_state=RANDOM_STATE, n_jobs=-1, verbose=1
    )
    xgb_search.fit(X_train, y)
    print("\n[XGB] Best CV score:", xgb_search.best_score_)
    print("[XGB] Best params:", xgb_search.best_params_)
    xgb_best = xgb_search.best_estimator_
else:
    xgb_best = None

# LightGBM tuning (if available)
if HAS_LGB:
    lgb_param_dist = {
        "clf__n_estimators": [300, 500, 800],
        "clf__learning_rate": [0.02, 0.05, 0.1],
        "clf__num_leaves": [31, 63, 127],
        "clf__subsample": [0.7, 0.8, 1.0],
        "clf__colsample_bytree": [0.7, 0.8, 1.0],
        "clf__reg_lambda": [0.0, 0.5, 1.0],
    }
    lgb_search = RandomizedSearchCV(
        lgb_model, lgb_param_dist, n_iter=20, cv=skf,
        scoring="accuracy", random_state=RANDOM_STATE, n_jobs=-1, verbose=1
    )
    lgb_search.fit(X_train, y)
    print("\n[LGB] Best CV score:", lgb_search.best_score_)
    print("[LGB] Best params:", lgb_search.best_params_)
    lgb_best = lgb_search.best_estimator_
else:
    lgb_best = None

# ----------------------------
# 9) Fit best candidates on full training data
# ----------------------------
logreg_model.fit(X_train, y)
rf_best.fit(X_train, y)
if xgb_best is not None: xgb_best.fit(X_train, y)
if lgb_best is not None: lgb_best.fit(X_train, y)

# Optional: create submissions (uncomment to save)
# pd.DataFrame({"PassengerId": test_fe["PassengerId"], "Survived": logreg_model.predict(X_test)}).to_csv("submission_logreg.csv", index=False)
# pd.DataFrame({"PassengerId": test_fe["PassengerId"], "Survived": rf_best.predict(X_test)}).to_csv("submission_rf_tuned.csv", index=False)
# if xgb_best is not None:
#     pd.DataFrame({"PassengerId": test_fe["PassengerId"], "Survived": xgb_best.predict(X_test)}).to_csv("submission_xgb_tuned.csv", index=False)
# if lgb_best is not None:
#     pd.DataFrame({"PassengerId": test_fe["PassengerId"], "Survived": lgb_best.predict(X_test)}).to_csv("submission_lgb_tuned.csv", index=False)

# ----------------------------
# 10) Feature importance visualizations
#     A) Native importance (RF/XGB/LGB) mapped to feature names
#     B) Permutation importance (works for any model)
# ----------------------------
def plot_top_importances(names, importances, top_k=15, title="Feature importance (top K)"):
    order = np.argsort(importances)[::-1][:top_k]
    plt.figure(figsize=(8, 6))
    plt.barh(np.array(names)[order][::-1], np.array(importances)[order][::-1])
    plt.title(title)
    plt.tight_layout()
    plt.show()

# Build transformed feature names once using an already-fitted pipeline
# (logreg_model has its preprocess fitted now)
feature_names = get_feature_names(
    logreg_model.named_steps["preprocess"],
    num_features, bin_features, cat_features
)

# A) Native importance for RF / XGB / LGB
rf_importances = rf_best.named_steps["clf"].feature_importances_
plot_top_importances(feature_names, rf_importances, title="RandomForest native importance (top 15)")

if xgb_best is not None:
    xgb_importances = xgb_best.named_steps["clf"].feature_importances_
    plot_top_importances(feature_names, xgb_importances, title="XGBoost native importance (top 15)")

if lgb_best is not None:
    lgb_importances = lgb_best.named_steps["clf"].feature_importances_
    plot_top_importances(feature_names, lgb_importances, title="LightGBM native importance (top 15)")

# LogisticRegression coefficients (absolute magnitude)
coef = np.abs(logreg_model.named_steps["clf"].coef_[0])
plot_top_importances(feature_names, coef, title="LogisticRegression coefficient magnitude (top 15)")

# B) Permutation importance (model-agnostic) on a subset for speed
def plot_permutation_importance(pipe, X, y, names, n_repeats=8, top_k=15, title="Permutation importance (top K)"):
    r = permutation_importance(pipe, X, y, n_repeats=n_repeats, random_state=RANDOM_STATE, n_jobs=-1)
    plot_top_importances(names, r.importances_mean, top_k=top_k, title=title)

plot_permutation_importance(rf_best, X_train, y, feature_names, n_repeats=8, title="RF permutation importance (top 15)")

# ----------------------------
# 11) CV stability across seeds (to interpret CV vs LB differences)
# ----------------------------
def cv_stability(pipe, X, y, seeds=(42, 1337, 7, 99, 2024)):
    rows = []
    for seed in seeds:
        skf_local = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        scores = cross_val_score(pipe, X, y, cv=skf_local, scoring="accuracy", n_jobs=-1)
        rows.append({"seed": seed, "mean_acc": scores.mean(), "std": scores.std(), "scores": scores})
    df = pd.DataFrame(rows)
    print("\n=== CV Stability across seeds ===")
    print(df[["seed", "mean_acc", "std"]])
    print(f"Overall mean: {df['mean_acc'].mean():.4f} ± {df['std'].mean():.4f}")
    return df

_ = cv_stability(rf_best, X_train, y)

# Notes:
# - If CV varies a lot across seeds, your LB (Leaderboard) score might fluctuate too.
# - If CV >> LB: watch out for leakage or features that don't generalize. Try simpler features or stronger regularization.
# - If CV << LB: your folds might be 'hard' relative to the test distribution; consider repeated CV and sanity-check feature engineering.









