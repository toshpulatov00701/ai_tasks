import numpy as np
import pandas as pd
import time
from feature_discretizer import FeatureDiscretizer

class StabilityFeature:
    def fit(self, X, y, features):
        self.X = X
        self.y = y.astype(int)
        self.features = features
        self.n_samples, self.n_features = X.shape

    def colculate_stability(self):
        X = self.X
        y = self.y
        features = self.features
        n_features = self.n_features
        n_samples = self.n_samples
        stb_features = np.zeros((n_features, 2))
        
        for f in range(n_features):
            print(f'{f} - alomat hisoblanmoqda...')
            if features[f] == 1:
                objFD = FeatureDiscretizer()
                objFD.fit(X[:, f], y)
                feature = objFD.convert_categorical()
            elif features[f] == 0:
                feature = X[:, f]
            else:
                raise ValueError('Only two classes.')
            
            rel_feature = self.relation_function(feature)
            
            sum_1 = np.sum(rel_feature[rel_feature >= 0.5])
            sum_2 = np.sum(1 - rel_feature[rel_feature < 0.5])

            res_sum = (sum_1 + sum_2) / n_samples

            stb_features[f, 0] = f
            stb_features[f, 1] = res_sum
        
        stb_features = stb_features[np.argsort(stb_features[:, 1])[::-1]]
        
        np.savetxt('results/stb_features.txt', stb_features, fmt='%g')
        # return  stb_features
    
    def relation_function(self, feature):
        y = self.y
        n_samples = self.n_samples
        
        targets = np.unique(y)
        K_1 = np.sum(y == targets[0])
        K_2 = n_samples - K_1

        unq_feature = np.unique(feature)
        new_feature = np.zeros_like(feature, dtype=float)
        
        for u_f in unq_feature:
            d_1_u = np.sum((feature == u_f) * (y == targets[0]))
            d_2_u = np.sum((feature == u_f) * (y == targets[1]))
            
            f_i_u = (d_1_u / K_1) / (d_1_u / K_1 + d_2_u / K_2)
            new_feature[feature == u_f] = f_i_u

        return new_feature


start_time = time.time()

df = np.loadtxt('results/stb_features.txt', dtype=float)
df2 = np.loadtxt('datasets/XimTexnew.txt', dtype=float)

print(df.shape)
get_stb = df[:20, 0].astype(int)
get_stb = np.append(get_stb, len(df))

print(get_stb)

fff = df2[:, get_stb]

np.savetxt('results/ffrr.txt', fff, fmt='%g')

# df = pd.read_csv('datasets/dogwolfdata.csv', sep=',', header=None)
# df = df.to_numpy()
# df = np.loadtxt('datasets/XimTexnew.txt', dtype=float)

# (589, 60617)

# X = df[:-1, :-1]
# print(X.shape)

# y = df[:-1, -1].astype(int)
# features = df[-1, :-1].astype(int)

# objSF = StabilityFeature()
# objSF.fit(X, y, features)
# objSF.colculate_stability()

'''
ISHLASH VAQTI
''' 
end_time = time.time()
duration = end_time - start_time
hours = int(duration // 3600)
minutes = int((duration % 3600) // 60)
seconds = int(duration % 60)
print(f"Ishlash vaqti: {hours:02}:{minutes:02}:{seconds:02}")