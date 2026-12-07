import numpy as np
#生成gt mask
data = np.load('../list/gt_long_1200.npy')
# 记录所有值为1的下标
indices_of_ones = [index for index, value in enumerate(data) if value == 1]

np.save('xd_long_1200_anomaly_mask.npy', indices_of_ones)