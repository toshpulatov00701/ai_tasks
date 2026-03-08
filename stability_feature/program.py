import numpy as np
import pandas as pd
import time
from stability_feature import StabilityFeature

start_time = time.time()

df = pd.read_csv('../datasets/it_bori/objects.csv', header=None)
df = df.to_numpy()

X = df[1:, :-1]

y = df[1:, -1].astype(int)

characteristic_vektor = df[0, :-1].astype(int)

objSF = StabilityFeature()
objSF.fit(X, y, characteristic_vektor)
objSF.colculate_stability(save_interval_results = True)        #save_interval_results -- interval_results.txt faylga natijani saqlash sharti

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

# oxirgi ustun target
# 1-satr harakteristik vektor, 0 - nominal, 1 - miqdoriy
# aralash uchun ham ishlaydi(miqdoriy va nominal)

# Natija:

# alomatlar turg'unligining tartibi (stb_features.txt)

############################################################