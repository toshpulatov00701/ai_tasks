import numpy as np
import pandas as pd

class FeatureDiscretizer:
    def fit(self, feature, y):
        self.feature = feature
        self.y = y
        self.n_samples = feature.shape[0]
        
    def convert_categorical(self, f_id, save_interval_results):
        y = self.y
        feature = self.feature.copy() # Asl ma'lumotni o'zgartirmaslik uchun
            
        sorted_idx = np.argsort(feature)
        proc_feature = feature[sorted_idx]
        proc_y = y[sorted_idx]
        
        res_u_v_fx = self.get_res_u_v_fx_optimized(proc_feature, proc_y)         # !!! [u, v) olingan
        
        intervals_feature = []
        # Bu qism ham sekin bo'lsa, faqat eng yaxshi intervallarni tanlash mantiqini ko'rib chiqish kerak
        while len(res_u_v_fx) != 0:
            idx_max = np.argmax(res_u_v_fx[:, 2])
            max_row = res_u_v_fx[idx_max]
            intervals_feature.append(max_row)
            
            u_max, v_max = max_row[0], max_row[1]
            # Interval to'qnashuvlarini tekshirishni optimallashtirish
            # Max_row bilan ustma-ust tushadigan barcha intervallarni bittada o'chirish
            overlap_condition = ~((res_u_v_fx[:, 1] <= u_max) | (res_u_v_fx[:, 0] >= v_max))
            res_u_v_fx = res_u_v_fx[~overlap_condition]
        
        #####
        if save_interval_results:
            res_str = f'\n {f_id} - ustun --------------------------------\n\n'
            for interval_f in intervals_feature:
                res_str += '[' + str(proc_feature[int(interval_f[0])]) + '\t\t' + str(proc_feature[int(interval_f[1]) - 1]) + ']\t ==> ' + str(interval_f[2]) + '\n'
        #####

        # Natijani yozish
        new_feature = np.zeros_like(feature, dtype=int)
        for i, interval in enumerate(intervals_feature):
            min_val = proc_feature[int(interval[0])]
            max_val = proc_feature[int(interval[1]) - 1]
            condition = (feature >= min_val) & (feature <= max_val)
            new_feature[condition] = i + 1

        #####
        if save_interval_results:
            res_str += 'Intervallar soni:' + str(len(np.unique(new_feature)))
            res_str += '\n'
            with open('results/interval_results.txt', 'a') as f:
                f.write(res_str)
        #####

        return new_feature
    
    def get_res_u_v_fx_optimized(self, proc_feature, proc_y):
        n_samples = self.n_samples
        targets = np.unique(proc_y)
        
        # Kumulyativ yig'indi (Prefix Sum) orqali O(1) da sum olish
        y_is_target1 = (proc_y == targets[0]).astype(int)
        prefix_sum_y1 = np.zeros(n_samples + 1)
        prefix_sum_y1[1:] = np.cumsum(y_is_target1)
        
        K_1 = prefix_sum_y1[-1]
        K_2 = n_samples - K_1
        
        _, u_idx = np.unique(proc_feature, return_index=True)
        u_idx = np.append(u_idx, n_samples)
        u_count = len(u_idx)
        
        # Barcha (u, v) kombinatsiyalarni yaratish          !!! [u, v) olingan
        u_indices, v_indices = np.triu_indices(u_count, k=1)
        u_vals = u_idx[u_indices]
        v_vals = u_idx[v_indices]
        
        # d1 va d2 ni looplarsiz hisoblash
        d1 = prefix_sum_y1[v_vals] - prefix_sum_y1[u_vals]
        total_elements = v_vals - u_vals
        d2 = total_elements - d1
        
        f_x = np.abs(d1 / K_1 - d2 / K_2)
        
        # Natijani yig'ish
        res = np.column_stack([u_vals, v_vals, f_x])
        return res