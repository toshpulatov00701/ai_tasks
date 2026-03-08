import numpy as np
import pandas as pd
df = pd.read_csv('datasets/Geo.csv', header=None)
data = df.to_numpy()

labels_40 = np.loadtxt('results/natija.txt', dtype=int)

k1 = np.where(labels_40[:, 0] == 3)[0]
k2 = np.where(labels_40[:, 0] == 4)[0]

label_1 = np.ones(len(k1)).reshape(-1, 1)
k1_data = data[k1, :]
k1_data = np.hstack((k1_data, label_1))

label_2 = (np.ones(len(k2)) * 2).reshape(-1, 1)
k2_data = data[k2, :]
k2_data = np.hstack((k2_data, label_2))

ch_vektor = data[-1, :]
ch_vektor = np.append(ch_vektor, 0)

full_data = np.vstack((k1_data, k2_data, ch_vektor))

df = pd.DataFrame(full_data)
df.to_csv('claster_data_3_4.csv', index=False, header=None)