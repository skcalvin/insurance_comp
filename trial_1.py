# ============================================================
# Two-Stage Random Forest Model
# Log Transform + One-Hot Encoding + RF Classifier + RF Regressor
# ============================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    roc_auc_score, accuracy_score
)

# -------------------------------
# 1. Load and prepare data
# -------------------------------
df = pd.read_csv("trainingset.csv")
df["HasClaim"] = (df["ClaimAmount"] > 0).astype(int)

# Identify numeric and categorical columns
n_unique = df.nunique()
cat_cols = [c for c in df.columns if n_unique[c] < 20 and c not in ["ClaimAmount", "HasClaim"]]
num_cols = [c for c in df.columns if c not in cat_cols + ["ClaimAmount", "HasClaim"]]

# -------------------------------
# 2. Log-transform skewed numeric columns
# -------------------------------
skewness = df[num_cols].skew().sort_values(ascending=False)
skewed_cols = skewness[skewness > 1].index.tolist()
for col in skewed_cols:
    df[f"{col}_log"] = np.log1p(df[col])
num_cols = num_cols + [f"{col}_log" for col in skewed_cols]

# -------------------------------
# 3. One-hot encode categorical columns
# -------------------------------
encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
encoded = encoder.fit_transform(df[cat_cols])
encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(cat_cols), index=df.index)

# Merge numeric + encoded categorical columns
X_full = pd.concat([df[num_cols], encoded_df], axis=1)
y_class_full = df["HasClaim"]
y_reg_full = df["ClaimAmount"]

# -------------------------------
# 4. Train/validation split
# -------------------------------
X_train, X_val, y_class_train, y_class_val = train_test_split(
    X_full, y_class_full, test_size=0.2, stratify=y_class_full, random_state=42
)
y_val_true = y_reg_full.loc[y_class_val.index]

# -------------------------------
# 5. Stage 1 — Random Forest Classifier
# -------------------------------
rf_clf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=10,
    min_samples_leaf=5,
    n_jobs=-1,
    random_state=42,
)
rf_clf.fit(X_train, y_class_train)
claim_prob_val = rf_clf.predict_proba(X_val)[:, 1]

print("\nStage 1 — RandomForest Classifier:")
print(f"  Accuracy: {accuracy_score(y_class_val, (claim_prob_val > 0.5)):.4f}")
print(f"  ROC AUC : {roc_auc_score(y_class_val, claim_prob_val):.4f}")

# -------------------------------
# 6. Stage 2 — Random Forest Regressor (non-zero claims)
# -------------------------------
df_pos = df[df["ClaimAmount"] > 0].copy()
X_pos = pd.concat([df_pos[num_cols], encoded_df.loc[df_pos.index]], axis=1)
y_pos = df_pos["ClaimAmount"]

X_reg_train, X_reg_val, y_reg_train, y_reg_val = train_test_split(
    X_pos, y_pos, test_size=0.2, random_state=42
)

rf_reg = RandomForestRegressor(
    n_estimators=400,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    n_jobs=-1,
    random_state=42,
)
rf_reg.fit(X_reg_train, y_reg_train)

# Predictions for both splits
y_reg_train_pred = rf_reg.predict(X_reg_train)
y_reg_val_pred = rf_reg.predict(X_reg_val)

print("\nStage 2 — RandomForest Regressor (non-zero claims):")
print("  Training performance:")
print(f"    MAE  : {mean_absolute_error(y_reg_train, y_reg_train_pred):.4f}")
print(f"    RMSE : {np.sqrt(mean_squared_error(y_reg_train, y_reg_train_pred)):.4f}")
print(f"    R²   : {r2_score(y_reg_train, y_reg_train_pred):.4f}")
print("  Validation performance:")
print(f"    MAE  : {mean_absolute_error(y_reg_val, y_reg_val_pred):.4f}")
print(f"    RMSE : {np.sqrt(mean_squared_error(y_reg_val, y_reg_val_pred)):.4f}")
print(f"    R²   : {r2_score(y_reg_val, y_reg_val_pred):.4f}")

# -------------------------------
# 7. Combine predictions + optimize threshold
# -------------------------------
def eval_thresh(t):
    mask = (claim_prob_val > t).astype(int)
    sev_pred = rf_reg.predict(X_val)
    pred = mask * sev_pred
    mae = mean_absolute_error(y_val_true, pred)
    rmse = np.sqrt(mean_squared_error(y_val_true, pred))
    return mae, rmse

thresholds = np.linspace(0.05, 0.95, 19)
scores = [(t, *eval_thresh(t)) for t in thresholds]
best_t, best_mae, best_rmse = min(scores, key=lambda x: x[1])

final_mask = (claim_prob_val > best_t).astype(int)
final_preds = final_mask * rf_reg.predict(X_val)

print(f"\nOptimal probability threshold = {best_t:.2f}")
print(f"MAE : {best_mae:.2f}   RMSE : {best_rmse:.2f}")
print(f"R²  : {r2_score(y_val_true, final_preds):.4f}")

# -------------------------------
# 8. Test-set prediction block (with rowIndex)
# -------------------------------
test_df = pd.read_csv("testset.csv")

# Log-transform same columns
for col in skewed_cols:
    if col in test_df.columns:
        test_df[f"{col}_log"] = np.log1p(test_df[col])

# Encode categoricals with trained encoder
encoded_test = encoder.transform(test_df[cat_cols])
encoded_test_df = pd.DataFrame(
    encoded_test,
    columns=encoder.get_feature_names_out(cat_cols),
    index=test_df.index
)

# Combine numeric + encoded categorical columns
X_test = pd.concat([test_df[num_cols], encoded_test_df], axis=1)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

# Predict
prob_test = rf_clf.predict_proba(X_test)[:, 1]
sev_test = rf_reg.predict(X_test)
mask_test = (prob_test > best_t).astype(int)
preds = mask_test * sev_test

# Export submission with rowIndex
submission = pd.DataFrame({
    "rowIndex": test_df.index,
    "ClaimAmount": preds
})
submission.to_csv("trial_1_submission.csv", index=False)
print("\n✅ trial_1_submission.csv saved successfully with rowIndex.")
print(f"Average predicted claim amount: {submission['ClaimAmount'].mean():.4f}")
print(f"Total predicted claims: {(submission['ClaimAmount'] > 0).sum()}/{len(submission)}")
