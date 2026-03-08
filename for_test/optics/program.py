import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import OPTICS
from sklearn.preprocessing import StandardScaler

# ---------------------------------
# 1. Fayldan ma'lumot o‘qish
# ---------------------------------
X = np.loadtxt("dogwolf.txt")
X = X[:, :-1]
print("Data shape:", X.shape)

# ---------------------------------
# 2. Normalizatsiya (juda muhim!)
# ---------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------------
# 3. OPTICS modeli
# ---------------------------------
optics = OPTICS(
    min_samples=4,
    xi=0.05,
    min_cluster_size=0.2
)

optics.fit(X_scaled)

labels = optics.labels_
reachability = optics.reachability_
ordering = optics.ordering_

# ---------------------------------
# 4. 1-GRAFIK: Reachability Plot
# ---------------------------------
plt.figure(figsize=(12, 5))
plt.plot(reachability[ordering])
plt.title("Reachability Plot (Wine dataset)")
plt.xlabel("Nuqtalar tartibi")
plt.ylabel("Reachability distance")
plt.show()

# ---------------------------------
# 5. 2-GRAFIK: 2D proeksiya orqali klasterlash
# (faqat 1 va 2 ustunlarni vizualizatsiya qilamiz)
# ---------------------------------
plt.figure(figsize=(6, 6))
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=labels)
plt.title("OPTICS Clustering (Wine dataset)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()

print("Topilgan klasterlar:", set(labels))