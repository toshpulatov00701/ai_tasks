import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_blobs
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

# 1. 1000x50 o'lchamdagi dataset generatsiya qilish
# Biz 5 ta markazga ega (5 ta klaster) dataset yaratamiz
X, y = make_blobs(n_samples=100, n_features=20, centers=5, 
                  cluster_std=2.5, random_state=42)

# Ma'lumotlarni standartlashtirish (t-SNE uchun muhim)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 2. t-SNE orqali 2D ga o'tkazish
# perplexity - qo'shni nuqtalar sonini belgilaydi (t-SNE ning eng muhim parametri)

for i in range(10, 50, 5):
    tsne = TSNE(n_components=2, perplexity=i, random_state=42)
    X_embedded = tsne.fit_transform(X_scaled)
    # 3. Vizualizatsiya
    plt.figure(figsize=(10, 7))
    sns.scatterplot(x=X_embedded[:, 0],
                    y=X_embedded[:, 1], 
                    hue=y,
                    palette='viridis',
                    legend='full',
                    alpha=0.7)

    plt.title("1000x50 Datasetning t-SNE orqali 2D proeksiyasi")
    plt.xlabel("t-SNE component 1")
    plt.ylabel("t-SNE component 2")
    plt.savefig(str(i) + "_tsne_result.png", dpi=300, bbox_inches='tight')
# plt.show()