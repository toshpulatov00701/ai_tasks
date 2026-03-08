import numpy as np
import pandas as pd
import time
from feature_discretizer import FeatureDiscretizer 

class StabilityFeature:
    def fit(self, X, y, characteristic_vektor):
        self.X = X
        self.y = y.astype(int)
        self.characteristic_vektor = characteristic_vektor
        self.n_samples, self.n_features = X.shape
        
        # O'zgarmaslarni bir marta hisoblab olamiz
        self.targets = np.unique(self.y)
        self.K_1 = np.sum(self.y == self.targets[0])
        self.K_2 = self.n_samples - self.K_1

    def colculate_stability(self, save_interval_results):
        X = self.X
        y = self.y
        n_features = self.n_features
        n_samples = self.n_samples
        stb_features = np.zeros((n_features, 2))
        
        if save_interval_results:
            with open('results/interval_results.txt', 'w') as f:
                f.write('')

        for f in range(n_features):
            print(f'{f}/{n_features} alomat hisoblanmoqda...')
            
            if self.characteristic_vektor[f] == 1:
                objFD = FeatureDiscretizer()
                objFD.fit(X[:, f], y)
                feature_vec = objFD.convert_categorical(f, save_interval_results)
            else:
                feature_vec = X[:, f]
            
            # 2. Relation function o'rniga tezkor hisoblash
            rel_feature = self.relation_function(feature_vec)
        
            # 3. Stability summasini optimallashtirish
            mask = rel_feature >= 0.5
            res_sum = (np.sum(rel_feature[mask]) + np.sum(1.0 - rel_feature[~mask])) / n_samples

            stb_features[f, 0] = f
            stb_features[f, 1] = res_sum
        # Saralash
        stb_features = stb_features[np.argsort(stb_features[:, 1])[::-1]]
        np.savetxt('results/stb_features.txt', stb_features, fmt='%g')
    
    def relation_function(self, feature):
        # Unikal qiymatlarni raqamlarga o'tkazamiz (0, 1, 2...)
        unq, inv = np.unique(feature, return_inverse=True)
        
        # Har bir unikal qiymat uchun y ning yig'indisini topamiz
        # y == targets[0] bo'lgan joylar uchun bincount
        mask_y1 = (self.y == self.targets[0]).astype(int)
        d_1_all = np.bincount(inv, weights=mask_y1)
        
        # Jami har bir unikal qiymat necha marta qatnashganini topamiz
        counts = np.bincount(inv)
        d_2_all = counts - d_1_all
        
        # f_i_u ni barcha unikal qiymatlar uchun vektorli hisoblash
        p1 = d_1_all / self.K_1
        p2 = d_2_all / self.K_2
        
        # Maxraj 0 bo'lib qolmasligi uchun kichik epsilon qo'shamiz
        f_i_unq = p1 / (p1 + p2 + 1e-15)
        
        # Har bir obyektga o'zining unikal qiymatiga mos f_i_u ni biriktirish
        return f_i_unq[inv]