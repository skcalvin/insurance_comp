# ============================================================
# Auto Insurance Claim Prediction - Feature Engineering Script
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder

# -------------------------------
# 1. Load dataset
# -------------------------------
df = pd.read_csv("trainingset.csv")

# Identify categorical-like and numeric columns
n_unique = df.nunique()
cat_cols = [c for c in df.columns if n_unique[c] < 20 and c != "ClaimAmount"]
num_cols = [c for c in df.columns if c not in cat_cols + ["ClaimAmount"]]

# -------------------------------
# 2. Drop highly correlated features
# -------------------------------
corr_matrix = df[num_cols].corr().abs()
upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
drop_features = [col for col in upper_tri.columns if any(upper_tri[col] > 0.9)]

if drop_features:
    print("Dropping highly correlated features:", drop_features)
    num_cols = [c for c in num_cols if c not in drop_features]
    df = df.drop(columns=drop_features)

# -------------------------------
# 3. Log-transform skewed numeric columns
# -------------------------------
skewness = df[num_cols].skew().sort_values(ascending=False)
skewed_cols = skewness[skewness > 1].index.tolist()

for col in skewed_cols:
    df[f"{col}_log"] = np.log1p(df[col])

# -------------------------------
# 4. Interaction features
# -------------------------------
top_num = num_cols[:5]  # limit to top 5 for simplicity
for i in range(len(top_num)):
    for j in range(i+1, len(top_num)):
        col_i, col_j = top_num[i], top_num[j]
        df[f"{col_i}_x_{col_j}"] = df[col_i] * df[col_j]

# -------------------------------
# 5. Row-level aggregate statistics
# -------------------------------
df["row_mean"] = df[num_cols].mean(axis=1)
df["row_std"] = df[num_cols].std(axis=1)

# -------------------------------
# 6. One-Hot Encode Categorical Columns
# -------------------------------
if cat_cols:
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoded = encoder.fit_transform(df[cat_cols])
    encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(cat_cols))
    df = pd.concat([df.drop(columns=cat_cols), encoded_df], axis=1)
    print(f"Encoded {len(cat_cols)} categorical columns into {encoded_df.shape[1]} features.")
else:
    print("No categorical columns found.")

# -------------------------------
# 7. Save processed dataset
# -------------------------------
df.to_csv("trainingset_processed.csv", index=False)
print(f"\n✅ Processed dataset saved as 'trainingset_processed.csv'")
print(f"Final shape: {df.shape}")
