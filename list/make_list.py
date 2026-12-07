import os
import glob


def scan_npy_files(root_folder):
    npy_files = []
    # 遍历文件夹及其子文件夹
    for root, dirs, files in os.walk(root_folder):
        for file in files:
            if file.endswith('.txt'):
                # 收集完整文件路径
                npy_files.append(os.path.join(root, file))
    npy_files.sort()
    return npy_files


root_path = '/media/lmy/processing/zhou/VAD/datasets/CCTV-Split/i3d_features/test'    ## the path of features  /media/lmy/processing/zhou/VAD/datasets/XD-Violence/i3d-features/RGBTest
# files = scan_npy_files(root_path)
files = sorted(glob.glob(os.path.join(root_path, "*.npy")))
# print(len(files))
violents = []
normal = []
with open('CCTV_RGB_Test.list', 'w+') as f:  ## the name of feature list
    for file in files:
        if 'label_A' in file:
            normal.append(file)
        else:
            newline = file+'\n'
            f.write(newline)
    for file in normal:
        newline = file+'\n'
        f.write(newline)
