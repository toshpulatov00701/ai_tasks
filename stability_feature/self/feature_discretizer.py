import numpy as np
import pandas as pd


class FeatureDiscretizer:
    def fit(self, feature, y):
        self.feature = feature                   # qaralyotgan alomat
        self.y = y                               # sinf
        self.n_samples = feature.shape[0]        # obyektlar soni
        
    def convert_categorical(self):
        
        y = self.y
        feature = self.feature       
            
        sorted_idx = np.argsort(feature)
        proc_feature = feature[sorted_idx]        # ayni qaralyotgan alomat. O'sish bo'yicha tartibi
        proc_y = y[sorted_idx]                    # alomatga mos sinfning joylashuvi
        
        res_u_v_fx = self.get_res_u_v_fx(proc_feature, proc_y)
        
        intervals_feature = []
        while len(res_u_v_fx) != 0:
            max_row = res_u_v_fx[np.argmax(res_u_v_fx[:, 2])]          # birinchi uchragan max row
            intervals_feature.append(list(max_row))
            
            begin_id_condition = res_u_v_fx[:, 0] != max_row[0]
            end_id_condition   = res_u_v_fx[:, 1] != max_row[1]
            bridge_id_condition_1 = ~((res_u_v_fx[:, 0] < max_row[0]) * (res_u_v_fx[:, 1] > max_row[1]))
            bridge_id_condition_2 = ~((res_u_v_fx[:, 0] > max_row[0]) * (res_u_v_fx[:, 1] < max_row[1]))
            bridge_id_condition_3 = ~((res_u_v_fx[:, 0] < max_row[0]) * ((max_row[0] < res_u_v_fx[:, 1]) * (res_u_v_fx[:, 1] < max_row[1])))
            bridge_id_condition_4 = ~(((max_row[0] < res_u_v_fx[:, 0]) * (res_u_v_fx[:, 0] < max_row[1])) * (res_u_v_fx[:, 1] > max_row[1]))
            
            all_condition = begin_id_condition * end_id_condition * bridge_id_condition_1 * bridge_id_condition_2 * bridge_id_condition_3 * bridge_id_condition_4
            res_u_v_fx = res_u_v_fx[all_condition]
        

        for i in range(len(intervals_feature)):
            min_interval = proc_feature[int(intervals_feature[i][0])]
            max_interval = proc_feature[int(intervals_feature[i][1]) - 1]
            
            condition = (min_interval <= feature) * (feature <= max_interval)       # interval [a, b]. Yani a dan b gacha(b ham kiradi)
            feature[condition] = i + 1
    
        return feature.astype(int)
    
    def get_res_u_v_fx(self, proc_feature, proc_y):
        n_samples = self.n_samples
        targets = np.unique(proc_y)
        
        K_1 = np.sum(proc_y == targets[0])
        K_2 = n_samples - K_1
        
        _, u_idx = np.unique(proc_feature, return_index=True)
        u_idx = np.append(u_idx, n_samples)
        u_idx_count = u_idx.shape[0]
        
        interval_count =  int((u_idx_count - 1) * u_idx_count / 2)   # n(unikal qiymatlar soni) gacha bo'lgan natural sonlar yig'indisi(arifmetik progressiya)ga teng bo'ladi
        res_u_v_fx = np.zeros((interval_count, 3))
        
        counter_id = 0
        for i in range(u_idx_count):
            for j in range(i + 1, u_idx_count):
                
                u = u_idx[i]
                v = u_idx[j]
                
                d_1 = np.sum(proc_y[u:v] == targets[0])
                d_2 = np.sum(proc_y[u:v] == targets[1])
                f_x = np.abs(d_1 / K_1 - d_2 / K_2)
                
                res_u_v_fx[counter_id, 0] = u
                res_u_v_fx[counter_id, 1] = v
                res_u_v_fx[counter_id, 2] = f_x
                counter_id += 1
        
        return res_u_v_fx


# start_time = time.time()
# df = pd.read_csv('datasets/dogwolfdata.csv', sep=',', header=None)
# df = pd.read_csv('datasets/testdata.tsv', sep='\t', header=None)
# data = df.to_numpy()
# X = data[:-1, :-1]
# y = data[:-1, -1]
# features = data[-1, :-1]

# objFD = FeatureDiscretizer()
# objFD.fit(feature=X[:, 0], y=y)
# print(objFD.convert_categorical())



# end_time = time.time()
# duration = end_time - start_time
# hours = int(duration // 3600)
# minutes = int((duration % 3600) // 60)
# seconds = int(duration % 60)
# print(f"Ishlash vaqti: {hours:02}:{minutes:02}:{seconds:02}")