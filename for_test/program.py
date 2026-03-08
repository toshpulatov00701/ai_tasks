import pandas as pd
import numpy as np
import hdbscan
from sklearn.preprocessing import StandardScaler

# 1. Ma'lumotlarni yuklash
# Faylingiz formatiga qarab separatorni (sep) o'zgartirishingiz mumkin (masalan, sep=';' yoki sep=',')
df = pd.read_csv('wine_1.txt', sep='\t', header=None) 
X = df.to_numpy()

# HDBSCAN masofaga juda sezgir, shuning uchun standartizatsiya shart
# Ma'lumotlarni tayyorlash
X_scaled = StandardScaler().fit_transform(X)

# 3. HDBSCAN modelini yaratish
# min_cluster_size: Klaster hosil bo'lishi uchun kerak bo'lgan minimal nuqtalar soni

with open("hdbscan_results.txt", "w", encoding="utf-8") as f:
    for min_cluster_size in range(5, 51, 5):
        for min_samples in range(3, 16, 1):
            f.write(f'min_cluster_size: \t{min_cluster_size} \n')
            f.write(f'min_samples: \t\t{min_samples} \n')

            print(f'min_cluster_size: {min_cluster_size}')
            print(f'min_samples: {min_samples}')
            clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples)
            cluster_labels = clusterer.fit_predict(X_scaled)
            u_all = np.unique_all(cluster_labels) 
            
            f.write("claster nomlari: \t"+str(u_all.values)+ '\n')
            f.write("claster obj soni: \t"+str(u_all.counts) + '\n')

            print(u_all.values)
            print(u_all.counts)
            print()
            f.write("-" * 32 + "\n")