import os
import re
import scipy.io as sio
import os
import numpy as np
import scipy.io as sio
from osgeo import gdal

"加权概率划分"
# 输入和输出文件路径
input_prob_file = r'F:\output\final_prob_map.tif'  # 概率图文件
output_dir = r'F:\output\prob'  # 输出目录

# 创建输出目录（如果不存在）
train_prob_dir = os.path.join(output_dir, 'train_probs')
os.makedirs(train_prob_dir, exist_ok=True)

# 打开概率图文件
prob_dataset = gdal.Open(input_prob_file)
if prob_dataset is None:
    print("无法打开概率图文件")
    exit()

# 读取图像尺寸
cols = prob_dataset.RasterXSize
rows = prob_dataset.RasterYSize
bands = prob_dataset.RasterCount

assert bands == 7, f"期望 7 个波段，但实际是 {bands} 个波段"

# 读取概率图数据
prob_data = np.zeros((rows, cols, bands), dtype=np.float32)
for band_idx in range(bands):
    band = prob_dataset.GetRasterBand(band_idx + 1)
    data = band.ReadAsArray(0, 0, cols, rows)
    prob_data[:, :, band_idx] = data

# 切割参数
cut_width = 99
cut_height = 99

# 训练数据步长
step_x_train = 33
step_y_train = 33

# 批次大小
batch_size = 512  # 每 10 万份保存一次

# ========== 处理有效训练数据对应的概率图 ==========
count_train = 1
print("开始处理训练数据对应的概率图（步长为 99）...")

total_train_patches = ((rows - cut_height) // step_y_train + 1) * ((cols - cut_width) // step_x_train + 1)

# 批量缓存变量
train_prob_batch = []
batch_index_train = 0

# ... existing code ...
for y in range(0, rows - cut_height + 1, step_y_train):
    for x in range(0, cols - cut_width + 1, step_x_train):
        # 提取概率图切片
        prob_slice = prob_data[y:y + cut_height, x:x + cut_width, :]

        # 提取中心 33x33 的部分
        center_start = 33
        center_end = 66
        prob_center_slice = prob_slice[center_start:center_end, center_start:center_end, :]

        # 文件名带坐标 - 训练概率图
        prob_filename = f'train_prob_{count_train}_x_{x}_y_{y}.mat'
        prob_filepath = os.path.join(train_prob_dir, prob_filename)
        train_prob_batch.append((prob_filepath, {'prob_map': prob_center_slice}))  # 保存中心部分

        count_train += 1

        # 达到批次数量则保存并清空
        if len(train_prob_batch) >= batch_size:
            for fp, data_dict in train_prob_batch:
                sio.savemat(fp, data_dict, format='5', do_compression=True)
            print(f"已保存第 {batch_index_train} 批次训练概率图数据")
            train_prob_batch.clear()
            batch_index_train += 1

# 保存剩余数据
if train_prob_batch:
    for fp, data_dict in train_prob_batch:
        sio.savemat(fp, data_dict, format='5', do_compression=True)
    print(f"已保存最后一批训练概率图数据（第 {batch_index_train} 批）")

print(f"训练概率图切割完成，共保存 {count_train - 1} 个文件至 {train_prob_dir}")

"调整量和适宜性合并"
# 定义文件夹路径
application_folder = r'F:\Data\application_processed'
train_prob_folder = r'F:\output\prob\train_probs'
output_folder = r'F:\output\prob\train_prob_updated'  # 新建文件夹用于保存更新后的数据

# 创建输出文件夹（如果不存在）
os.makedirs(output_folder, exist_ok=True)

# 获取application和train_prob文件夹中的.mat文件列表
application_files = [f for f in os.listdir(application_folder) if f.endswith('.mat')]
train_prob_files = [f for f in os.listdir(train_prob_folder) if f.endswith('.mat')]

# 正则表达式用于解析application文件名中的x和y坐标
application_pattern = re.compile(r'application_(\d+)_x_(\d+)_y_(\d+)\.mat')

# 正则表达式用于解析train_prob文件名中的x和y坐标
train_prob_pattern = re.compile(r'train_prob_(\d+)_x_(\d+)_y_(\d+)\.mat')

# 建立train_prob文件的索引字典，提高查找效率
train_prob_index = {}
for train_file in train_prob_files:
    train_match = train_prob_pattern.match(train_file)
    if not train_match:
        continue

    # 提取train_prob文件中的编号、x和y坐标
    train_number, train_x, train_y = train_match.groups()
    # 使用(x, y)坐标作为键
    train_prob_index[(train_x, train_y)] = train_file

# 建立映射关系
mapped_files = []

# 遍历application文件，通过字典快速查找匹配的train_prob文件
for app_file in application_files:
    app_match = application_pattern.match(app_file)
    if not app_match:
        print(f"无法解析application文件名: {app_file}")
        continue

    # 提取application文件中的编号、x和y坐标
    _, app_x, app_y = app_match.groups()

    # 使用字典快速查找匹配的train_prob文件
    if (app_x, app_y) in train_prob_index:
        matched_train_file = train_prob_index[(app_x, app_y)]
        mapped_files.append((app_file, matched_train_file))
    else:
        print(f"未找到对应的train_prob文件匹配 {app_file}")

print(f"共找到 {len(mapped_files)} 对匹配文件")

# 处理每个映射的文件对
for app_file, train_file in mapped_files:
    # 读取application文件
    app_path = os.path.join(application_folder, app_file)
    app_data = sio.loadmat(app_path)

    # 提取final_adjusted_changes键的数据
    final_adjusted_changes = app_data.get('final_adjusted_changes')

    if final_adjusted_changes is None:
        print(f"{app_file} 缺少键 'final_adjusted_changes'")
        continue

    # 提取middle键的数据
    middle = app_data.get('middle')

    if middle is None:
        print(f"{app_file} 缺少键 'middle'")
        continue

    # 读取train_prob文件
    train_path = os.path.join(train_prob_folder, train_file)
    train_data = sio.loadmat(train_path)

    # 提取prob_map键的数据
    prob_map = train_data.get('prob_map')

    if prob_map is None:
        print(f"{train_file} 缺少键 'prob_map'")
        continue

    # 构造输出路径
    output_path = os.path.join(output_folder, f"combined_{os.path.splitext(train_file)[0]}.mat")

    # 创建包含final_adjusted_changes和prob_map的新字典
    combined_data = {
        'final_adjusted_changes': final_adjusted_changes,
        'prob_map': prob_map,
        'middle_map': middle
    }

    # 保存新数据到新文件
    sio.savemat(output_path, combined_data)
    # 为了提高性能，可以考虑减少打印频率
    if len(mapped_files) % 10000 == 0:
        print(f"已处理 {mapped_files.index((app_file, train_file)) + 1} 对文件")

print("数据处理完成，原始数据未改动，更新数据已保存到新文件夹。")
# ... existing code ...
