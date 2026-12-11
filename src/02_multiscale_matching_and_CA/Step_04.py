"1km匹配"
import re
from matplotlib import pyplot as plt
from osgeo import gdal
import numpy as np
import os
import scipy.io as sio
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm  # 引入进度条库

# ========== 路径设置 ==========
application_dir = r'F:\Data\application_processed'
train_dir = r'F:\Data\trains_processed'

# 分类区间定义
class_ranges = [
    (0.999, 1.585),
    (1.586, 2.197),
    (2.198, 2.995),
    (2.996, 4.086),
    (4.087, 5.549),
    (5.500, 8.000)
]

# ========== 加载训练数据并分类 ==========
all_train_data = []
train_files_info = []

for filename in os.listdir(train_dir):
    if filename.endswith('.mat') and 'train_' in filename:
        file_path = os.path.join(train_dir, filename)
        mat_data = sio.loadmat(file_path)
        weighted_data = mat_data['weighted']
        value_16th_band = round(float(weighted_data[0, 0, 15]), 2)  # 只保留三位小数
        features = weighted_data[0, 0, :15]

        all_train_data.append(features)
        train_files_info.append((file_path, value_16th_band, 'train'))

# 将训练数据特征转换为 NumPy 数组
all_train_data_np = np.array(all_train_data)

# ========== 加载应用数据 ==========
all_app_data = []
app_files_info = []

for filename in os.listdir(application_dir):
    if filename.endswith('.mat') and 'application_' in filename:
        file_path = os.path.join(application_dir, filename)
        mat_data = sio.loadmat(file_path)
        weighted_data_app = mat_data['weighted']
        value_16th_band_app = round(float(weighted_data_app[0, 0, 15]), 2)  # 保留三位小数
        features_app = weighted_data_app[0, 0, :15].astype(np.float32)

        all_app_data.append(features_app)
        app_files_info.append((file_path, value_16th_band_app, 'application'))


# 将应用数据特征转换为 NumPy 数组
all_app_data_np = np.array(all_app_data)

# ========== 使用 t-SNE 将所有数据映射到二维空间 ==========
all_data = np.array(all_train_data + all_app_data)
print(f"开始对 {len(all_data)} 个样本进行统一的t-SNE降维...")

tsne = TSNE(n_components=2, perplexity=min(30, len(all_data) - 1), n_iter=1000, random_state=42)
result = tsne.fit_transform(all_data)

# 提取坐标
train_result = result[:len(all_train_data)]
app_result = result[len(all_train_data):]

# ========== 分类函数 ==========
def classify_value(value, class_ranges):
    for i, (low, high) in enumerate(class_ranges):
        if low <= value < high:
            return i
    return -1  # 默认类别


# ========== 更新文件信息中的坐标 ==========
for i, (file_path, value, data_type) in enumerate(train_files_info):
    train_files_info[i] = (file_path, value, data_type, train_result[i])

for i, (file_path, value, data_type) in enumerate(app_files_info):
    app_files_info[i] = (file_path, value, data_type, app_result[i])


# ========== 按类别分组训练数据 ==========
train_by_class = {i: [] for i in range(len(class_ranges))}
for info in train_files_info:
    _, value, _, coord = info
    cls = classify_value(value, class_ranges)
    if cls != -1:
        train_by_class[cls].append(coord)

# ========== 按类别分组应用数据 ==========
app_by_class = {i: [] for i in range(len(class_ranges))}
for info in app_files_info:
    _, value, _, coord = info
    cls = classify_value(value, class_ranges)
    if cls != -1:
        app_by_class[cls].append(coord)

# ========== 可视化每个类别的数据 ==========
print("开始分别可视化每个类别的数据分布...")

# 颜色配置（每个类别一个颜色）
colors = plt.cm.tab10(np.linspace(0, 1, len(class_ranges)))

for cls in range(len(class_ranges)):
    plt.figure(figsize=(8, 6))

    # 绘制训练数据
    if train_by_class[cls]:
        coords = np.array(train_by_class[cls])
        plt.scatter(coords[:, 0], coords[:, 1], c=[colors[cls]], label='Train Data', edgecolor='k', alpha=0.7)

    # 绘制应用数据
    if app_by_class[cls]:
        coords = np.array(app_by_class[cls])
        plt.scatter(coords[:, 0], coords[:, 1], c=[colors[cls]], marker='^', label='Application Data', alpha=0.7)

    low, high = class_ranges[cls]
    plt.title(f"Class {cls + 1}: [{low:.3f}, {high:.3f}]")
    plt.xlabel("t-SNE Dim 1")
    plt.ylabel("t-SNE Dim 2")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()  # 直接显示图像，不保存

# ========== 使用 KNN 查找最近的三个训练样本 ==========
print("🔍 正在为每个类别构建 KNN 模型...")

# 为每个类别创建单独的KNN模型
class_knns = {}
class_train_indices = {}

# 按类别分组训练数据索引
for i, (_, value, _, _) in enumerate(train_files_info):
    train_class = classify_value(value, class_ranges)
    if train_class != -1:
        if train_class not in class_train_indices:
            class_train_indices[train_class] = []
        class_train_indices[train_class].append(i)

# 为每个类别构建KNN模型
for cls, indices in class_train_indices.items():
    if len(indices) >= 3:  # 至少需要3个样本来查找3个最近邻
        class_train_data = all_train_data_np[indices]
        knn = NearestNeighbors(n_neighbors=3, metric='euclidean')
        knn.fit(class_train_data)
        class_knns[cls] = (knn, indices)
    else:
        print(f"⚠️ 类别 {cls} 的训练样本不足3个，无法构建KNN模型")

# ========== 为每个应用数据生成 adjust_middle_predicted_ratio 数据 ==========
print("🔄 正在处理应用数据并生成 adjust_middle_predicted_ratio 字段...")

for i, (app_file_path, app_value, _, _) in enumerate(tqdm(app_files_info, desc="匹配训练样本")):
    # 加载当前应用数据文件
    try:
        mat_data = sio.loadmat(app_file_path)
    except Exception as e:
        print(f"❌ 无法加载文件 {app_file_path}: {e}")
        continue

    # 确定应用数据的类别
    app_class = classify_value(app_value, class_ranges)

    # 检查该类别是否有足够的训练数据
    if app_class not in class_knns:
        print(f"⚠️ 应用文件 {app_file_path} 所在类别 {app_class} 缺少足够的训练数据用于计算。")
        continue

    # 获取当前类别对应的KNN模型和训练数据索引
    knn, train_indices = class_knns[app_class]

    # 查找同类别的最近邻
    try:
        app_features = all_app_data_np[i].reshape(1, -1)
        distances, indices = knn.kneighbors(app_features)
        distances = distances[0]  # 取第一个（也是唯一一个）查询点的结果
        indices = indices[0]
    except Exception as e:
        print(f"⚠️ 应用文件 {app_file_path} 在查找最近邻时出错: {e}")
        continue

    # 存储三个训练样本的 middle_predicted_counts 数据
    predicted_counts_list = []

    for idx in indices:
        # 获取实际的训练数据索引
        actual_train_idx = train_indices[idx]
        train_file_path, _, _, _ = train_files_info[actual_train_idx]

        try:
            train_mat_data = sio.loadmat(train_file_path)
        except Exception as e:
            print(f"❌ 无法加载训练文件 {train_file_path}: {e}")
            continue

        # 提取 middle_predicted_counts 数据
        predicted_counts = train_mat_data.get('middle_predicted_ratio', None)
        if predicted_counts is not None and predicted_counts.size > 0:
            if predicted_counts.ndim == 1:
                predicted_counts = predicted_counts.reshape(-1, 2)
            predicted_counts_list.append(predicted_counts)
        else:
            print(f"⚠️ 文件 {train_file_path} 中没有 'middle_predicted_ratio' 数据。")

    if not predicted_counts_list:
        print(f"⚠️ 应用文件 {app_file_path} 无可用训练数据用于计算。")
        continue

    # 反距离加权方法
    total_weights = sum(1 / (d + 1e-8) for d in distances)  # 避免除零错误
    weighted_sum_dict = {}

    for j, predicted_counts in enumerate(predicted_counts_list):
        weight = 1 / (distances[j] + 1e-8)
        for label, count in predicted_counts:
            label_int = int(label)
            count_float = float(count)
            if label_int in weighted_sum_dict:
                weighted_sum_dict[label_int] += weight * count_float
            else:
                weighted_sum_dict[label_int] = weight * count_float

        # 反距离加权结果归一化处理
    inverse_distance_adjustments = {
        label: total / total_weights for label, total in weighted_sum_dict.items()
    }

    # 构建二维数组格式以保存到 .mat 文件
    inverse_distance_array = np.array(
        [[label, count] for label, count in inverse_distance_adjustments.items()],
        dtype=np.float64
    )

    # 平均加权方法
    average_sum_dict = {}

    for predicted_counts in predicted_counts_list:
        for label, count in predicted_counts:
            label_int = int(label)
            count_float = float(count)
            if label_int in average_sum_dict:
                average_sum_dict[label_int] += count_float
            else:
                average_sum_dict[label_int] = count_float

    # 平均加权结果归一化处理
    num_samples = len(predicted_counts_list)
    average_adjustments = {
        label: total / num_samples for label, total in average_sum_dict.items()
    }

    # 构建二维数组格式以保存到 .mat 文件
    average_array = np.array(
        [[label, count] for label, count in average_adjustments.items()],
        dtype=np.float64
    )

    # 更新当前应用数据文件并添加 adjust 键
    try:
        mat_data['inverse_distance_middle_predicted_ratio'] = inverse_distance_array
        mat_data['average_middle_predicted_ratio'] = average_array
        sio.savemat(app_file_path, mat_data)
    except Exception as e:
        print(f"❌ 无法保存文件 {app_file_path}: {e}")

print("✅ 完成所有应用数据的 adjust_middle_predicted_ratio 字段更新！")