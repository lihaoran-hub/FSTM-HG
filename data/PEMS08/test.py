import numpy as np

# 换成你的文件路径
data = np.load('/home/lvzhiqiang/dgl-private/python/dgl/tests/examples/pytorch/lyg_test/Bi-STAT/data/PEMS03/PEMS03.npz')

# 打印每个数组的名字和形状
for name, arr in data.items():
    print(f'{name}: {arr.shape}')