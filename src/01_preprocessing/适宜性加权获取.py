import re

from matplotlib import pyplot as plt
from osgeo import gdal
import numpy as np
import os
import scipy.io as sio
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm  # 引入进度条库

# 输入和输出文件路径
input_file = r'I:\Scale_down\DataSource_MYRD_2010_30meter_20240618_16.tif'
output_dir = r'F:\output'

# 创建输出目录（如果不存在）
train_dir = os.path.join(output_dir, 'train')
application_dir = os.path.join(output_dir, 'application')
train_prob_dir = os.path.join(output_dir, 'train_prob')       # 新增：用于训练数据对应概率图
application_prob_dir = os.path.join(output_dir, 'application_prob')

# 检查是否已经存在必要文件夹
if os.path.exists(train_dir) and os.path.exists(application_dir) and os.path.exists(application_prob_dir):
    print("所有文件夹已存在，跳过当前处理步骤。")
else:
    # 创建目录（包括 train_prob）
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(application_dir, exist_ok=True)
    os.makedirs(train_prob_dir, exist_ok=True)                # 创建 train_prob 目录
    os.makedirs(application_prob_dir, exist_ok=True)

    # 打开输入的 TIFF 文件
    dataset = gdal.Open(input_file)
    if dataset is None:
        print("无法打开输入文件")
    else:
        cols = dataset.RasterXSize
        rows = dataset.RasterYSize
        bands = dataset.RasterCount

        # ========== 打开概率图文件 ==========
        prob_dataset = gdal.Open(r'I:\Scale_down\DataSource_MYRD_2010_30meter_20240618_16RF.tif')
        if prob_dataset is None:
            print("无法打开概率图文件")
            exit()

        # 确保尺寸一致
        assert prob_dataset.RasterXSize == cols and prob_dataset.RasterYSize == rows, "尺寸不一致"

        # 读取概率图数据
        prob_bands = prob_dataset.RasterCount
        assert prob_bands == 7, f"期望 7 个波段，但实际是 {prob_bands} 个波段"
        prob_data = np.zeros((rows, cols, 7), dtype=np.float32)

        for band_idx in range(7):
            band = prob_dataset.GetRasterBand(band_idx + 1)
            data = band.ReadAsArray(0, 0, cols, rows)
            prob_data[:, :, band_idx] = data

        # 切割参数
        cut_width = 99
        cut_height = 99
        cut_bands = 16
        weights = np.ones((cut_height, cut_width), dtype=np.float32) / (cut_height * cut_width)

        # 应用数据步长
        step_x_app = 33
        step_y_app = 33

        # 训练数据步长
        step_x_train = 99
        step_y_train = 99

        # ========== 处理有效应用数据 ==========
        count_app = 1
        print("开始处理应用数据（步长为 33）...")

        total_app_patches = ((rows - cut_height) // step_y_app + 1) * ((cols - cut_width) // step_x_app + 1)
        app_pbar = tqdm(total=total_app_patches, desc="处理应用数据", unit="patch")

        for y in range(0, rows - cut_height + 1, step_y_app):
            for x in range(0, cols - cut_width + 1, step_x_app):
                cut_data = np.zeros((cut_height, cut_width, cut_bands), dtype=np.float32)

                for band_index in range(1, bands + 1):
                    band = dataset.GetRasterBand(band_index)
                    data = band.ReadAsArray(x, y, cut_width, cut_height)
                    valid_index = min(band_index - 1, cut_data.shape[2] - 1)
                    cut_data[:, :, valid_index] = data

                # 仅保存有效应用数据
                last_band_data = cut_data[:, :, -1]
                if np.any(last_band_data == -999):
                    app_pbar.update(1)
                    continue  # 跳过无效数据

                weighted_features_app = np.zeros(cut_bands, dtype=np.float32)
                for b in range(cut_bands):
                    weighted_features_app[b] = np.sum(cut_data[:, :, b] * weights)
                weighted_features_app = weighted_features_app.reshape((1, 1, cut_bands))

                # 文件名带坐标
                mat_app_filename = os.path.join(
                    application_dir,
                    f'application_{count_app}_x_{x}_y_{y}.mat'
                )
                sio.savemat(mat_app_filename, {
                    'weighted': weighted_features_app,
                    'position': [x, y]
                })

                count_app += 1
                app_pbar.update(1)

        app_pbar.close()
        print(f"应用数据处理完成，共保存 {count_app - 1} 个 application 文件。")

        # ========== 处理有效训练数据 ==========
        count_train = 1
        print("开始处理训练数据（步长为 99）...")

        total_train_patches = ((rows - cut_height) // step_y_train + 1) * ((cols - cut_width) // step_x_train + 1)
        train_pbar = tqdm(total=total_train_patches, desc="处理训练数据", unit="patch")

        for y in range(0, rows - cut_height + 1, step_y_train):
            for x in range(0, cols - cut_width + 1, step_x_train):
                cut_data = np.zeros((cut_height, cut_width, cut_bands), dtype=np.float32)

                for band_index in range(1, bands + 1):
                    band = dataset.GetRasterBand(band_index)
                    data = band.ReadAsArray(x, y, cut_width, cut_height)
                    valid_index = min(band_index - 1, cut_data.shape[2] - 1)
                    cut_data[:, :, valid_index] = data

                # 仅保存有效训练数据
                last_band_data = cut_data[:, :, -1]
                if np.any(last_band_data == -999):
                    train_pbar.update(1)
                    continue  # 跳过无效数据

                weighted_features_train = np.zeros(cut_bands, dtype=np.float32)
                for b in range(cut_bands):
                    weighted_features_train[b] = np.sum(cut_data[:, :, b] * weights)
                weighted_features_train = weighted_features_train.reshape((1, 1, cut_bands))

                # 文件名带坐标 - 训练数据
                mat_train_filename = os.path.join(
                    train_dir,
                    f'train_{count_train}_x_{x}_y_{y}.mat'
                )
                sio.savemat(mat_train_filename, {
                    'weighted': weighted_features_train,
                    'position': [x, y]
                })

                # ========== 新增：保存训练数据对应的概率图切片 ==========
                prob_slice = prob_data[y:y + cut_height, x:x + cut_width, :]
                mat_prob_filename = os.path.join(
                    train_prob_dir,
                    f'train_prob_{count_train}_x_{x}_y_{y}.mat'
                )
                sio.savemat(mat_prob_filename, {'prob_map': prob_slice})

                count_train += 1
                train_pbar.update(1)

        train_pbar.close()
        print(f"训练数据处理完成，共保存 {count_train - 1} 个 train 文件。")

        # ========== 按应用数据方式切割概率图（所有位置）==========
        prob_count = 1
        print("开始按应用数据方式切割概率图...")

        total_prob_patches = ((rows - cut_height) // step_y_app + 1) * ((cols - cut_width) // step_x_app + 1)
        prob_pbar = tqdm(total=total_prob_patches, desc="切割概率图", unit="patch")

        for y in range(0, rows - cut_height + 1, step_y_app):  # 使用 application 步长
            for x in range(0, cols - cut_width + 1, step_x_app):
                prob_slice = prob_data[y:y + cut_height, x:x + cut_width, :]

                # 文件名带坐标 - 应用概率图
                mat_prob_filename = os.path.join(
                    application_prob_dir,
                    f'application_prob_{prob_count}_x_{x}_y_{y}.mat'
                )
                sio.savemat(mat_prob_filename, {'prob_map': prob_slice})
                prob_count += 1
                prob_pbar.update(1)

        prob_pbar.close()
        print(f"概率图切割完成，共保存 {prob_count - 1} 个文件至 {application_prob_dir}")


'下面是分类别进行概率图的加权'
# ========== 构建训练数据与概率图路径的映射关系（封装为函数）==========
def build_train_to_prob_map(train_dir, train_prob_dir):
    mapping = {}
    for filename in os.listdir(train_dir):
        if not filename.endswith('.mat'):
            continue
        base_name = filename.split('_')[-1].split('.')[0]
        if not base_name.isdigit():
            continue
        train_path = os.path.join(train_dir, filename)
        prob_path = os.path.join(train_prob_dir, f'train_prob_{base_name}.mat')
        if os.path.exists(prob_path):
            mapping[train_path] = prob_path
        else:
            print(f"警告：未找到 {train_path} 对应的概率图文件 {prob_path}")
    return mapping

# # ========== 路径设置 ==========
# application_dir = r'F:\output\application'
# train_dir = r'F:\output\train'
# train_prob_dir = r'F:\output\train_prob'
# output_prob_dir = r'F:\output\application_weighted_control_probs_by_class'
#
# os.makedirs(output_prob_dir, exist_ok=True)
#
# # ========== 构建训练数据与概率图路径的映射关系（封装为函数）==========
# def build_train_to_prob_map(train_dir, train_prob_dir):
#     mapping = {}
#     for filename in os.listdir(train_dir):
#         if not filename.endswith('.mat'):
#             continue
#         # 提取编号 + 判断是否有效
#         match = re.search(r'train_(\d+)_x_(\d+)_y_(\d+)', filename)
#         if not match:
#             continue
#         base_num = match.group(1)
#         x_coord = match.group(2)
#         y_coord = match.group(3)
#
#         prob_filename = f'train_prob_{base_num}_x_{x_coord}_y_{y_coord}.mat'
#         train_path = os.path.join(train_dir, filename)
#         prob_path = os.path.join(train_prob_dir, prob_filename)
#
#         if os.path.exists(prob_path):
#             mapping[train_path] = prob_path
#         else:
#             print(f"警告：未找到 {train_path} 对应的概率图文件 {prob_path}")
#     return mapping
#
#
# # 分类区间定义
# class_ranges = [
#     (0.999, 1.585),
#     (1.586, 2.197),
#     (2.198, 2.995),
#     (2.996, 4.086),
#     (4.087, 5.549),
#     (5.500, 8.000)
# ]
#
#
# # ========== 加载训练数据并分类 ==========
# all_train_data = []
# train_files_info = []
#
# for filename in os.listdir(train_dir):
#     if filename.endswith('.mat') and 'train_' in filename:
#         file_path = os.path.join(train_dir, filename)
#         mat_data = sio.loadmat(file_path)
#         weighted_data = mat_data['weighted']
#         value_16th_band = round(float(weighted_data[0, 0, 15]), 2)  # 只保留三位小数
#         features = weighted_data[0, 0, :15]
#
#         all_train_data.append(features)
#         train_files_info.append((file_path, value_16th_band, 'train'))
#
#
# # ========== 加载应用数据 ==========
# all_app_data = []
# app_files_info = []
#
# for filename in os.listdir(application_dir):
#     if filename.endswith('.mat') and 'application_' in filename:
#         file_path = os.path.join(application_dir, filename)
#         mat_data = sio.loadmat(file_path)
#         weighted_data_app = mat_data['weighted']
#         value_16th_band_app = round(float(weighted_data_app[0, 0, 15]), 2)  # 保留三位小数
#         features_app = weighted_data_app[0, 0, :15].astype(np.float32)
#
#         all_app_data.append(features_app)
#         app_files_info.append((file_path, value_16th_band_app, 'application'))
#
#
# # ========== 使用 t-SNE 将所有数据映射到二维空间 ==========
# all_data = np.array(all_train_data + all_app_data)
# print(f"开始对 {len(all_data)} 个样本进行统一的t-SNE降维...")
#
# tsne = TSNE(n_components=2, perplexity=min(30, len(all_data) - 1), n_iter=1000, random_state=42)
# result = tsne.fit_transform(all_data)
#
# # 提取坐标
# train_result = result[:len(all_train_data)]
# app_result = result[len(all_train_data):]
#
# # 更新文件信息中的坐标
# for i, (file_path, value, data_type) in enumerate(train_files_info):
#     train_files_info[i] = (file_path, value, data_type, train_result[i])
#
# for i, (file_path, value, data_type) in enumerate(app_files_info):
#     app_files_info[i] = (file_path, value, data_type, app_result[i])
#
#
# # ========== 构建训练数据与概率图路径的映射关系 ==========
# train_data_to_prob = build_train_to_prob_map(train_dir, train_prob_dir)
#
#
# # ========== 定义每个类别的控制点 ==========
# def classify_value(value, class_ranges):
#     for i, (low, high) in enumerate(class_ranges):
#         if low <= value < high:
#             return i
#     return -1  # 默认类别
#
#
# # 为每个类别分组
# train_by_class = {i: [] for i in range(len(class_ranges))}
# for info in train_files_info:
#     _, value, _, coord = info
#     cls = classify_value(value, class_ranges)
#     if cls != -1:
#         train_by_class[cls].append(info)
#
#
# # ========== 定义23个控制点 ==========
# control_points = [
#     (-100, -100), (-50, -100), (0, -100), (50, -100),
#     (-100, -50), (-50, -50), (0, -50), (50, -50), (100, -50),
#     (-100, 0), (-50, 0), (0, 0), (50, 0), (100, 0),
#     (-100, 50), (-50, 50), (0, 50), (50, 50), (100, 50),
#     (-50, 100), (0, 100), (50, 100), (100, 100)
# ]
#
# # ========== 为每个类别定义独立控制点 ==========
# class_control_neighbors = {}  # {cls: {cp: {'weighted_prob', 'weights'}, ...}}
# class_knn_models = {}  # {cls: NearestNeighbors()}
# class_control_coords = {}  # {cls: np.array([...])}
#
# radius = 40
# min_distance = 2  # 最小距离阈值，避免单个样本权重过高
# max_distance_weight = 0.2
#
# for cls in range(len(class_ranges)):
#     train_group = train_by_class.get(cls, [])
#     if not train_group:
#         print(f"类别 {cls} 无可用训练样本")
#         continue
#
#     control_point_neighbors = {}
#
#     for cp in control_points:
#         cx, cy = cp
#         nearby_samples = []
#
#         for info in train_group:
#             _, _, _, (x, y) = info
#             distance = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
#
#             # 添加最小距离限制，避免单个样本权重过高
#             if min_distance <= distance <= radius:
#                 # 使用反距离权重
#                 weight = 1.0 / (distance + 1e-8)
#                 if weight <= max_distance_weight:
#                     nearby_samples.append((info, weight))
#
#         if not nearby_samples:
#             control_point_neighbors[cp] = None
#             continue
#
#         # 收集 prob_map 和权重
#         prob_maps = []
#         weights = []
#
#         for info, raw_weight in nearby_samples:
#             train_file_path = info[0]
#             prob_file = train_data_to_prob.get(train_file_path)
#             if prob_file and os.path.exists(prob_file):
#                 prob_data = sio.loadmat(prob_file)['prob_map']
#                 prob_maps.append(prob_data)
#                 weights.append(raw_weight)
#
#         if not prob_maps:
#             control_point_neighbors[cp] = None
#             continue
#
#         # 归一化权重
#         weights = np.array(weights)
#         weights /= weights.sum()
#
#         # 使用逻辑回归方法计算加权概率图
#         # 将概率图转换为对数几率形式进行线性加权
#         logit_probs = []
#         for prob_map in prob_maps:
#             # 避免概率为0或1导致对数几率无穷大
#             clipped_prob = np.clip(prob_map, 1e-6, 1 - 1e-6)
#             # 转换为对数几率
#             logit_prob = np.log(clipped_prob / (1 - clipped_prob))
#             logit_probs.append(logit_prob)
#
#         # 线性加权对数几率
#         weighted_logit = np.zeros_like(logit_probs[0], dtype=np.float32)
#         for w, logit_p in zip(weights, logit_probs):
#             weighted_logit += w * logit_p
#
#         # 将加权后的对数几率转换回概率
#         weighted_prob = 1 / (1 + np.exp(-weighted_logit))
#
#         control_point_neighbors[cp] = {
#             'weighted_prob': weighted_prob,
#             'weights': weights
#         }
#
#     valid_cps = [cp for cp in control_points if
#                  cp in control_point_neighbors and control_point_neighbors[cp] is not None]
#     class_control_coords[cls] = np.array(valid_cps)
#     class_control_neighbors[cls] = {
#         'control_points': valid_cps,
#         'control_coords': np.array(valid_cps),
#         'control_prob_maps': {cp: control_point_neighbors[cp]['weighted_prob'] for cp in valid_cps}
#     }
#
#     # 构建KNN模型
#     if valid_cps:
#         knn = NearestNeighbors(n_neighbors=3, metric='euclidean')
#         knn.fit(np.array(valid_cps))
#         class_knn_models[cls] = knn
#
#
# ## ========== 为每个应用样本查找最近的3个控制点 ==========
# app_nearest_control_map = {}
# fallback_used = []  # 存储使用了 fallback 的文件路径
#
# # 确保类别 0 存在
# if 0 not in class_knn_models:
#     raise ValueError("类别 0 无可用控制点，无法作为默认类别")
#
# for app_info in app_files_info:
#     app_file_path, app_value, app_type, app_coord = app_info
#     original_cls = classify_value(app_value, class_ranges)
#     cls = original_cls
#
#     if cls not in class_knn_models:
#         cls = 0  # fallback 到类别 0
#         fallback_used.append(app_file_path)
#         print(f"[回退] 类别 {original_cls} 无可用控制点，使用类别 0 控制点处理：{app_file_path}")
#
#     # 获取该类别的KNN模型和控制点列表
#     knn = class_knn_models[cls]
#     valid_cps = class_control_neighbors[cls]['control_points']
#
#     distances, indices = knn.kneighbors([app_coord])
#     nearest_controls = [valid_cps[i] for i in indices[0]]
#     app_nearest_control_map[app_file_path] = {
#         'nearest_control_points': nearest_controls,
#         'distances': distances[0],
#         'cls': cls
#     }
#
#
# # ========== 生成并保存加权概率图 ==========
# for app_file_path, neighbors_info in app_nearest_control_map.items():
#     nearest_controls = neighbors_info['nearest_control_points']
#     distances = neighbors_info['distances']
#     cls = neighbors_info['cls']
#
#     control_prob_maps = class_control_neighbors[cls]['control_prob_maps']
#
#     prob_maps = []
#     weights = []
#
#     for i, cp in enumerate(nearest_controls):
#         prob_map = control_prob_maps.get(cp)
#         if prob_map is not None:
#             prob_maps.append(prob_map)
#             dist = distances[i]
#             weights.append(1.0 / (dist + 1e-8))  # 反距离权重
#
#     if not prob_maps:
#         print(f"未找到有效的控制点概率图切片，跳过：{app_file_path}")
#         continue
#
#     # 归一化权重
#     weights = np.array(weights)
#     weights /= weights.sum()
#
#     # 加权平均
#     weighted_prob = np.zeros_like(prob_maps[0], dtype=np.float32)
#     for w, p in zip(weights, prob_maps):
#         weighted_prob += w * p
#
#     # 提取原始坐标的 (x, y)，用于保存名称
#     match = re.search(r'application_\d+_x_(\d+)_y_(\d+)', app_file_path)
#     if not match:
#         print(f"无法从文件名提取坐标: {app_file_path}")
#         continue
#     x_pos, y_pos = match.group(1), match.group(2)
#
#     # 构造输出文件名，带原始坐标
#     base_name = f'weighted_prob_x_{x_pos}_y_{y_pos}.mat'
#     output_path = os.path.join(output_prob_dir, base_name)
#     sio.savemat(output_path, {'weighted_prob_map': weighted_prob})
#     print(f"保存加权概率图至：{output_path}")
#
#
# print(f"所有加权概率图已保存至 {output_prob_dir}")
#
#
# # ========== 可视化每个类别的控制点 ==========
# for cls in class_control_neighbors:
#     control_neighbor = class_control_neighbors[cls]
#     control_coords = control_neighbor['control_coords']
#     train_group = train_by_class.get(cls, [])
#
#     if not train_group:
#         continue
#
#     train_coords = np.array([info[3] for info in train_group])
#
#     plt.figure(figsize=(8, 6))
#     plt.scatter(train_coords[:, 0], train_coords[:, 1], c='gray', alpha=0.5, label=f'Class {cls + 1} Train Points')
#     plt.scatter(control_coords[:, 0], control_coords[:, 1], c='red', marker='X', s=100, label=f'Class {cls + 1} Control Points')
#
#     for cp in control_coords:
#         circle = plt.Circle(cp, radius, color='blue', fill=False, linestyle='--', linewidth=1)
#         plt.gca().add_patch(circle)
#
#     plt.title(f"Class {cls + 1} Control Points and Neighborhoods")
#     plt.xlabel("t-SNE Dim 1")
#     plt.ylabel("t-SNE Dim 2")
#     plt.legend()
#     plt.grid(True)
#     plt.axis('equal')
#     plt.tight_layout()
#     plt.show()

#融合图像
# 路径设置
output_prob_dir = r'F:\output\application_weighted_control_probs_by_class'
application_prob_dir = r'F:\output\application_prob'

# 获取加权概率图文件列表
weighted_prob_files = [f for f in os.listdir(output_prob_dir) if f.endswith('.mat')]

# 获取原始应用概率图文件列表
app_prob_files = [f for f in os.listdir(application_prob_dir) if f.endswith('.mat')]

# 读取概率图TIFF文件作为 prob_data
prob_file = r'I:\Scale_down\DataSource_MYRD_2010_30meter_20240618_16RF.tif'
prob_dataset = gdal.Open(prob_file)
if prob_dataset is None:
    raise FileNotFoundError(f"无法打开概率图文件: {prob_file}")

# 获取图像尺寸和波段数
rows = prob_dataset.RasterYSize
cols = prob_dataset.RasterXSize
num_bands = min(7, prob_dataset.RasterCount)  # 最多取7个波段

# 初始化全零数组和计数数组
final_prob_map = np.zeros((rows, cols, num_bands), dtype=np.float32)
count_map = np.zeros((rows, cols), dtype=np.float32)  # 用于记录每个像素被填充的次数

for filename in weighted_prob_files:
    match = re.search(r'weighted_prob_x_(\d+)_y_(\d+)', filename)
    if not match:
        continue
    x_start = int(match.group(1))
    y_start = int(match.group(2))

    mat_path = os.path.join(output_prob_dir, filename)
    data = sio.loadmat(mat_path)['weighted_prob_map']

    # 将数据添加到最终概率图中
    final_prob_map[y_start:y_start + 99, x_start:x_start + 99, :] += data
    # 增加计数
    count_map[y_start:y_start + 99, x_start:x_start + 99] += 1

for filename in app_prob_files:
    match = re.search(r'application_prob_(\d+)_x_(\d+)_y_(\d+)', filename)
    if not match:
        continue
    x_start = int(match.group(2))
    y_start = int(match.group(3))

    mat_path = os.path.join(application_prob_dir, filename)
    data = sio.loadmat(mat_path)['prob_map']

    # 将数据添加到最终概率图中
    final_prob_map[y_start:y_start + 99, x_start:x_start + 99, :] += data
    # 增加计数
    count_map[y_start:y_start + 99, x_start:x_start + 99] += 1

# 对重叠区域取平均值
# 为避免除零错误，将计数为0的位置设为1
count_map[count_map == 0] = 1
# 对每个波段进行平均
for band_idx in range(num_bands):
    final_prob_map[:, :, band_idx] /= count_map

# ========== 获取地理变换和投影信息 ==========
# 单独打开输入文件以获取地理信息
src_file = r'I:\Scale_down\DataSource_MYRD_2010_30meter_20240618_16RF.tif'
src_dataset = gdal.Open(src_file)
if src_dataset is None:
    raise FileNotFoundError(f"无法打开源文件 {src_file} 以获取地理信息")

geo_transform = src_dataset.GetGeoTransform()
projection = src_dataset.GetProjection()

# 输出路径
output_tif = r'F:\output\final_prob_map.tif'

# 创建输出文件
driver = gdal.GetDriverByName('GTiff')
out_dataset = driver.Create(output_tif, cols, rows, num_bands, gdal.GDT_Float32)

# 设置地理变换和投影
out_dataset.SetGeoTransform(geo_transform)
out_dataset.SetProjection(projection)

# 写入每个波段
for band_idx in range(num_bands):
    out_band = out_dataset.GetRasterBand(band_idx + 1)
    out_band.WriteArray(final_prob_map[:, :, band_idx])
    out_band.FlushCache()

print(f"最终概率图已保存至：{output_tif}")
