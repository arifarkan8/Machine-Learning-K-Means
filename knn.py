import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D # Untuk visualisasi 3D
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# ==========================================
# 1. LOAD & PREPARE DATA
# ==========================================
print("--- 1. Memuat Data ---")
try:
    df = pd.read_csv('dataset.csv')
except FileNotFoundError:
    print("File dataset.csv tidak ditemukan.")
    exit()
    
df_movies = df[df['type'] == 'Movie'].copy()
df_movies = df_movies.dropna(subset=['duration', 'release_year', 'listed_in'])
df_movies['duration_min'] = df_movies['duration'].str.replace(' min', '', regex=False).astype(float)

genre_dummies = df_movies['listed_in'].str.get_dummies(sep=', ')
features_df = pd.concat([df_movies[['release_year', 'duration_min']], genre_dummies], axis=1)
sample_size = min(2000, len(features_df))
df_sample = features_df.sample(n=sample_size, random_state=42)

X = df_sample
print(f"Data shape yang digunakan: {X.shape}")
print("Fitur yang digunakan: Tahun, Durasi, dan Genre (Comedy, Drama, dll.)")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================================
# 2. ANALISIS VARIANSI PCA
# ==========================================
print("\n--- 2. Menganalisis Komponen PCA ---")
pca_full = PCA()
pca_full.fit(X_scaled)

cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)

# Plot Explained Variance
plt.figure(figsize=(10, 6))
plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker='o', linestyle='--')
plt.title('Cumulative Explained Variance by PCA Components')
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance')
plt.grid(True)
plt.axhline(y=0.90, color='r', linestyle='-', label='90% Threshold')
plt.legend()
plt.show()

n_components_vis = 3
pca = PCA(n_components=n_components_vis)
X_pca_3d = pca.fit_transform(X_scaled)

# ==========================================
# 3. MENENTUKAN K TERBAIK (ELBOW METHOD)
# ==========================================
print("\n--- 3. Mencari K Terbaik (Elbow Method) ---")
inertia = []
k_range = range(1, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_pca_3d)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(10, 6))
plt.plot(k_range, inertia, marker='o')
plt.title('Elbow Method untuk Menentukan Jumlah Cluster Optimal')
plt.xlabel('Jumlah Cluster (k)')
plt.ylabel('Inertia')
plt.xticks(k_range)
plt.grid(True)
plt.show()

# ==========================================
# 4. CLUSTERING DENGAN K-MEANS
# ==========================================
k_optimal = 4 
print(f"\n--- 4. Melakukan Clustering (k={k_optimal}) ---")

kmeans = KMeans(n_clusters=k_optimal, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_pca_3d)

df_sample['cluster'] = clusters

# Hitung Silhouette Score
sil_score = silhouette_score(X_pca_3d, clusters)
print(f"Silhouette Score: {sil_score:.3f}")

# ==========================================
# 5. VISUALISASI HASIL
# ==========================================
print("\n--- 5. Visualisasi Hasil ---")

fig = plt.figure(figsize=(16, 7))

ax1 = fig.add_subplot(1, 2, 1)
scatter = ax1.scatter(X_pca_3d[:, 0], X_pca_3d[:, 1], 
                    c=clusters, cmap='viridis', alpha=0.6)
ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} var)')
ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} var)')
ax1.set_title('Peta Film Netflix (2D PCA)')
plt.colorbar(scatter, ax=ax1, label='Cluster')

ax2 = fig.add_subplot(1, 2, 2, projection='3d')
scatter3d = ax2.scatter(X_pca_3d[:, 0], X_pca_3d[:, 1], X_pca_3d[:, 2], 
                    c=clusters, cmap='viridis', alpha=0.6)
ax2.set_xlabel('PC1')
ax2.set_ylabel('PC2')
ax2.set_zlabel('PC3')
ax2.set_title('Peta Film Netflix (3D PCA)')

plt.tight_layout()
plt.show()

print("\nSelesai. Grafik menunjukkan pengelompokan film berdasarkan Tahun, Durasi, dan Genre.")