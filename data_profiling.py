import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


df = pd.read_csv('trainingset.csv')
print(df.shape)
print(df.head())

summary = df.describe(include='all').T
print(summary)

n_unique = df.nunique()
cat_like = [c for c in df.columns if n_unique[c] < 20]
num_like = [c for c in df.columns if n_unique[c] >= 20]
print(f'Categorical-like columns: {cat_like}')
print(f'Numerical-like columns: {num_like}')

corr = df[num_like].corr()
df.hist(bins=30, figsize=(15, 12))

X_scaled = StandardScaler().fit_transform(df)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Visualizations
plt.figure(figsize=(14, 10))
sns.heatmap(corr, cmap='coolwarm', center=0)
plt.title("Correlation Heatmap of Numerical-like Features")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1])
plt.title("PCA Projection (2D)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.tight_layout()
plt.show()

