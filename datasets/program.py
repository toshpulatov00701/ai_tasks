import pandas as pd

# dataset yuklash
df = pd.read_csv("objects.csv", header=None)

print("Original shape:", df.shape)

# 1. takrorlanuvchi satrlarni olib tashlash
df = df.drop_duplicates()

# 2. qiymati o'zgarmaydigan ustunlarni olib tashlash
df = df.loc[:, df.nunique() > 1]

print("Cleaned shape:", df.shape)

# natijani saqlash
df.to_csv("objects_white_wine.csv", index=False, header=None)