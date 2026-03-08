import numpy as np
import pandas as pd
import os
import time
from cbl import ClusteringByLoop

start_time = time.time()

df = pd.read_csv('datasets/TCGA_LUAD_stb_50.csv', header=None)
data = df.to_numpy()

data = data[:, :-1]

metric_type = 'euclidean'
normal_type = 'normalization'

k = 40        
anom_percent = 50

print('Dataset: ...')
print('Metrika: ', metric_type)
print('Normalizatsiya: ', normal_type)
print('k=', k)
print('anomlar(%): ', anom_percent)

objClaster = ClusteringByLoop(data, k, anom_percent, metric_type, normal_type, 100)
knp_by_steps = objClaster.colculate_KNP_Quality()

# Natijalarni chiqarish
labels = objClaster.res_labels

# res = np.hstack((labels, target.reshape(-1, 1)))      # 0 ustun: klaster nomi, 1 ustun: bosqich nomi, 2 ustun: sinf nomi
np.savetxt("results/natija.txt", labels, fmt="%d", delimiter=" ")

for step in np.unique(labels[:,1]):
    print()
    print(f'{step} - BOSQICH:')
    u_clasters = np.unique(labels[:,0])
    u_clasters = u_clasters[u_clasters != -1]
    for claster in u_clasters:
        soni = np.sum((labels[:, 0] == claster) & (labels[:, 1] == step))
        if soni > 0:
            print(f'{claster} - klaster:')
            objs_indexes = np.where((labels[:, 0] == claster) & (labels[:, 1] == step))[0]
            np.savetxt(f'results/{step}_{claster}_step_claster.txt', objs_indexes.astype(int), fmt='%d')
            print('Obyektlar:', objs_indexes)
            print('Obyektlar soni:', soni)
    print('KNP uzunligi:', knp_by_steps[step - 1])
    print('Zichligi:', 1 / knp_by_steps[step - 1])

anomals = np.where(labels[:, 0] == -1)[0]
print()
print('Anomallar: ', anomals)
print('Anomallar soni: ', len(anomals))

###################

# unikal_sinflar = np.unique(res[:, 2])
# print('\n\n\n************************\n')
# print(f'{unikal_sinflar[0]} sinf soni: {np.sum(res[:, 2] == unikal_sinflar[0])}')
# sinf_1 = res[res[:, 2] == unikal_sinflar[0], 0]
# sinf_1_u_all = np.unique_all(sinf_1)
# sinf_1_values = sinf_1_u_all.values
# sinf_1_counts = sinf_1_u_all.counts
# print(f'Guruh nomi:\t{sinf_1_values}')
# print(f'Klas soni: \t{sinf_1_counts}')

# print(f'\n{unikal_sinflar[1]} sinf soni: {np.sum(res[:, 2] == unikal_sinflar[1])}')
# sinf_2 = res[res[:, 2] == unikal_sinflar[1], 0]
# sinf_2_u_all = np.unique_all(sinf_2)
# sinf_2_values = sinf_2_u_all.values
# sinf_2_counts = sinf_2_u_all.counts
# print(f'Guruh nomi:\t{sinf_2_values}')
# print(f'Klas soni: \t{sinf_2_counts}')

#################################################

'''
ISHLASH VAQTI
''' 
end_time = time.time()
duration = end_time - start_time
hours = int(duration // 3600)
minutes = int((duration % 3600) // 60)
seconds = int(duration % 60)
print(f"Ishlash vaqti: {hours:02}:{minutes:02}:{seconds:02}")


###################### SHARTLAR ############################

# uzatiluvchi dataset:

# oxirgi ustun target (agar bo'lsa)
# oxirgi satr harakteristik vektor, 0 - nominal, 1 - miqdoriy
# aralash uchun ham ishlaydi(miqdoriy va nominal)

############################################################