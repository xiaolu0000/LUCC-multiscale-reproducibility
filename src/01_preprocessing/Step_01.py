"这部分是数据预处理，划分训练与应用数据,适宜性也可以通过这个划分获得"
import re
from collections import defaultdict

from matplotlib import pyplot as plt
from osgeo import gdal
import numpy as np
import os
import scipy.io as sio
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm  # 引入进度条库

# 输入和输出文件路径
input_file = r'E:\Scale_down\DataSource_MYRD_2010_30meter_20240618_2010_2020_17.tif'
output_dir = r'D:\new\output_2020'

# 创建输出目录（如果不存在）
train_dir = os.path.join(output_dir, 'trains')
application_dir = os.path.join(output_dir, 'application')

# 检查是否已经存在必要文件夹
if os.path.exists(train_dir) and os.path.exists(application_dir):
    print("所有文件夹已存在，跳过当前处理步骤。")
else:
    # 创建目录（仅 train 和 application）
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(application_dir, exist_ok=True)

    # 打开输入的 TIFF 文件
    dataset = gdal.Open(input_file)
    if dataset is None:
        print("无法打开输入文件")
    else:
        cols = dataset.RasterXSize
        rows = dataset.RasterYSize
        bands = dataset.RasterCount

        # 切割参数
        cut_width = 99
        cut_height = 99
        cut_bands = 17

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

                # 新增：计算加权平均
                weighted = np.mean(cut_data, axis=(0, 1)).reshape((1, 1, cut_bands))

                # 新增：提取中心 33x33 区域
                start = (cut_height - 33) // 2
                end = start + 33
                middle_data = cut_data[start:end, start:end, :]

                # 保存到 .mat 文件
                mat_app_filename = os.path.join(
                    application_dir,
                    f'application_{count_app}_x_{x}_y_{y}.mat'
                )
                sio.savemat(mat_app_filename, {
                    'data': cut_data,
                    'weighted': weighted,
                    'middle': middle_data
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

                # 新增：计算加权平均
                weighted = np.mean(cut_data, axis=(0, 1)).reshape((1, 1, cut_bands))

                # 新增：提取中心 33x33 区域
                start = (cut_height - 33) // 2
                end = start + 33
                middle_data = cut_data[start:end, start:end, :]

                # 保存到 .mat 文件
                mat_train_filename = os.path.join(
                    train_dir,
                    f'train_{count_train}_x_{x}_y_{y}.mat'
                )
                sio.savemat(mat_train_filename, {
                    'data': cut_data,
                    'weighted': weighted,
                    'middle': middle_data
                })

                count_train += 1
                train_pbar.update(1)

        train_pbar.close()
        print(f"训练数据处理完成，共保存 {count_train - 1} 个 train 文件。")


"这部分是马尔可夫预测"

# # 分批处理配置
app_dir = r'D:\降尺度\output_2020\application'
mat_files = [f for f in os.listdir(app_dir) if f.endswith('.mat')]
batch_size = 1024  # 根据内存调整
processed_log = "processed_files.txt"

# 加载已处理的文件列表
if os.path.exists(processed_log):
    with open(processed_log, 'r') as f:
        processed_files = set(f.read().splitlines())
else:
    processed_files = set()

mae_scores = []  # 存储每个样本的MAE得分

def predict_with_local_markov(X, transition_counts):
    """
    X: shape (h, w, bands), 其中第16波段是2010年土地利用标签
    transition_counts: 当前样本的转移频率表
    返回：预测后的2020年土地利用图
    """
    h, w, _ = X.shape
    y_pred = np.zeros((h, w), dtype=np.int32)

    # 转换为概率矩阵
    markov_matrix = {}
    for state in transition_counts:
        total = sum(transition_counts[state].values())
        markov_matrix[state] = {
            to_state: count / total for to_state, count in transition_counts[state].items()
        }

    for i in range(h):
        for j in range(w):
            current_state = int(X[i, j, 15])  # 第16个波段为2010年标签
            if current_state in markov_matrix:
                possible_states = list(markov_matrix[current_state].keys())
                probs = list(markov_matrix[current_state].values())
                y_pred[i, j] = np.random.choice(possible_states, p=probs)
            else:
                y_pred[i, j] = current_state  # 如果无转移信息，保留原状态

    return y_pred


# 分批处理逻辑
num_files = len(mat_files)
for start_idx in tqdm(range(0, num_files, batch_size), desc="分批处理 .mat 文件"):
    end_idx = min(start_idx + batch_size, num_files)
    batch_files = mat_files[start_idx:end_idx]

    for mat_file in batch_files:
        if mat_file in processed_files:
            continue  # 已处理，跳过

        file_path = os.path.join(app_dir, mat_file)
        try:
            data_dict = sio.loadmat(file_path)
        except Exception as e:
            print(f"加载失败: {mat_file}, 错误: {e}")
            continue

        # 获取原始数据
        data = data_dict['data']
        y_2010 = data[:, :, 15]
        y_2020 = data[:, :, 16]

        # 构建局部转移频率
        local_transition_counts = defaultdict(lambda: defaultdict(int))
        for i in range(y_2010.shape[0]):
            for j in range(y_2010.shape[1]):
                from_state = int(y_2010[i, j])
                to_state = int(y_2020[i, j])
                local_transition_counts[from_state][to_state] += 1

        # 预测
        X = data[:, :, :16]  # 输入包括2010年标签
        y_pred = predict_with_local_markov(X, local_transition_counts)

        # 计算各类别占比（预测结果）
        unique, counts = np.unique(y_pred, return_counts=True)
        label_proportions = {int(k): float(v / y_pred.size) for k, v in zip(unique, counts)}

        # ✅【重点修改】将字典转为结构体数组
        # 构造结构体数组
        proportion_list = [(k, v) for k, v in label_proportions.items()]
        proportion_struct = np.array(proportion_list, dtype=[('label', 'int32'), ('proportion', 'float64')])

        # 保存预测结果和占比到 .mat 文件
        data_dict['predicted'] = y_pred
        data_dict['predicted_proportions'] = proportion_struct  # ✅ 使用结构体数组代替原生 dict

        # 重新保存文件（覆盖原文件）
        sio.savemat(file_path, data_dict)

        # 可选：评估 MAE
        y_true = data[:, :, 16]  # 第17个波段是真实标签
        all_labels = np.unique(np.concatenate([y_true.flatten(), y_pred.flatten()]))

        true_props = {}
        pred_props = {}

        for label in all_labels:
            true_props[label] = np.mean(y_true == label)
            pred_props[label] = np.mean(y_pred == label)

        mae = 0.0
        for label in all_labels:
            true_val = true_props.get(label, 0)
            pred_val = pred_props.get(label, 0)
            mae += abs(true_val - pred_val)
        mae /= len(all_labels)
        mae_scores.append(mae)

        # 记录已处理文件
        with open(processed_log, 'a') as f:
            f.write(mat_file + '\n')
        processed_files.add(mat_file)

        # 清理内存
        del data, y_pred, y_true

# 输出平均 MAE
mean_mae = np.mean(mae_scores)
print(f"平均标签占比误差（MAE）: {mean_mae:.4f}")

# # 分批处理配置
app_dir = r'D:\降尺度\output_2020\train'
mat_files = [f for f in os.listdir(app_dir) if f.endswith('.mat')]
batch_size = 512  # 根据内存调整
processed_log = "processed_train_files.txt"

# 加载已处理的文件列表
if os.path.exists(processed_log):
    with open(processed_log, 'r') as f:
        processed_files = set(f.read().splitlines())
else:
    processed_files = set()

mae_scores = []  # 存储每个样本的MAE得分


def predict_with_local_markov(X, transition_counts):
    """
    X: shape (h, w, bands), 其中第16波段是2010年土地利用标签
    transition_counts: 当前样本的转移频率表
    返回：预测后的2020年土地利用图
    """
    h, w, _ = X.shape
    y_pred = np.zeros((h, w), dtype=np.int32)

    # 转换为概率矩阵
    markov_matrix = {}
    for state in transition_counts:
        total = sum(transition_counts[state].values())
        markov_matrix[state] = {
            to_state: count / total for to_state, count in transition_counts[state].items()
        }

    for i in range(h):
        for j in range(w):
            current_state = int(X[i, j, 15])  # 第16个波段为2010年标签
            if current_state in markov_matrix:
                possible_states = list(markov_matrix[current_state].keys())
                probs = list(markov_matrix[current_state].values())
                y_pred[i, j] = np.random.choice(possible_states, p=probs)
            else:
                y_pred[i, j] = current_state  # 如果无转移信息，保留原状态

    return y_pred


# 分批处理逻辑
num_files = len(mat_files)
for start_idx in tqdm(range(0, num_files, batch_size), desc="分批处理 .mat 文件"):
    end_idx = min(start_idx + batch_size, num_files)
    batch_files = mat_files[start_idx:end_idx]

    for mat_file in batch_files:
        if mat_file in processed_files:
            continue  # 已处理，跳过

        file_path = os.path.join(app_dir, mat_file)
        try:
            data_dict = sio.loadmat(file_path)
        except Exception as e:
            print(f"加载失败: {mat_file}, 错误: {e}")
            continue

        # 获取原始数据
        data = data_dict['data']
        middle = data_dict['middle']  # 新增：读取 middle 区域
        y_2010 = data[:, :, 15]
        y_2020 = data[:, :, 16]

        # 构建局部转移频率
        local_transition_counts = defaultdict(lambda: defaultdict(int))
        for i in range(y_2010.shape[0]):
            for j in range(y_2010.shape[1]):
                from_state = int(y_2010[i, j])
                to_state = int(y_2020[i, j])
                local_transition_counts[from_state][to_state] += 1

        # ===== 使用统一的转移矩阵进行预测 =====

        # 对 data 进行预测
        X_data = data[:, :, :16]  # 第16个波段为2010年标签
        y_pred_data = predict_with_local_markov(X_data, local_transition_counts)

        # 计算 data 的占比
        unique_data, counts_data = np.unique(y_pred_data, return_counts=True)
        props_data = {int(k): float(v / y_pred_data.size) for k, v in zip(unique_data, counts_data)}

        # 对 middle 进行预测
        X_middle = middle[:, :, :16]  # middle 的前16波段
        y_pred_middle = predict_with_local_markov(X_middle, local_transition_counts)

        # 计算 middle 的占比
        unique_middle, counts_middle = np.unique(y_pred_middle, return_counts=True)
        props_middle = {int(k): float(v / y_pred_middle.size) for k, v in zip(unique_middle, counts_middle)}

        # 转换为结构体数组以兼容 MATLAB
        props_data_struct = np.array([(k, v) for k, v in props_data.items()],
                                    dtype=[('label', 'int32'), ('proportion', 'float64')])
        props_middle_struct = np.array([(k, v) for k, v in props_middle.items()],
                                      dtype=[('label', 'int32'), ('proportion', 'float64')])

        # 保存到 .mat 文件
        data_dict['predicted'] = y_pred_data
        data_dict['predicted_proportions'] = props_data_struct

        data_dict['middle_predicted'] = y_pred_middle
        data_dict['middle_predicted_proportions'] = props_middle_struct

        # 重新保存文件（覆盖原文件）
        sio.savemat(file_path, data_dict)

        # 可选：评估 MAE
        y_true = data[:, :, 16]  # 第17个波段是真实标签
        all_labels = np.unique(np.concatenate([y_true.flatten(), y_pred_data.flatten()]))

        true_props = {}
        pred_props = {}

        for label in all_labels:
            true_props[label] = np.mean(y_true == label)
            pred_props[label] = np.mean(y_pred_data == label)

        mae = 0.0
        for label in all_labels:
            true_val = true_props.get(label, 0)
            pred_val = pred_props.get(label, 0)
            mae += abs(true_val - pred_val)
        mae /= len(all_labels)
        mae_scores.append(mae)

        # 记录已处理文件
        with open(processed_log, 'a') as f:
            f.write(mat_file + '\n')
        processed_files.add(mat_file)

        # 清理内存
        del data, middle, y_pred_data, y_pred_middle

# 输出平均 MAE
mean_mae = np.mean(mae_scores)
print(f"平均标签占比误差（MAE）: {mean_mae:.4f}")


"计算预测的占比"
# 计算各类别数量
# 设置路径
train_dir = r'D:\降尺度\output_2020\trains'
mat_files = [f for f in os.listdir(train_dir) if f.endswith('.mat')]

# 处理每个 .mat 文件
for mat_file in tqdm(mat_files, desc="处理文件"):
    file_path = os.path.join(train_dir, mat_file)

    try:
        # 加载 .mat 文件
        data_dict = sio.loadmat(file_path)

        # ========== 处理 real_labels（第17波段）==========
        real_labels = data_dict['data'][:, :, 16]  # shape: (99, 99)
        unique_real, counts_real = np.unique(real_labels, return_counts=True)
        real_counts_dict = {int(k): int(v) for k, v in zip(unique_real, counts_real)}

        # 转换为二维数组（[label, count]）
        real_counts_array = np.array(
            [[k, v] for k, v in real_counts_dict.items()],
            dtype=np.int32
        )

        # ========== 处理 predicted_labels（预测结果）==========
        predicted_labels = data_dict.get('predicted', None)
        if predicted_labels is None:
            print(f"文件 {mat_file} 中缺少 'predicted' 字段，跳过该部分。")
        else:
            unique_pred, counts_pred = np.unique(predicted_labels, return_counts=True)
            pred_counts_dict = {int(k): int(v) for k, v in zip(unique_pred, counts_pred)}

            # 转换为二维数组
            pred_counts_array = np.array(
                [[k, v] for k, v in pred_counts_dict.items()],
                dtype=np.int32
            )
            data_dict['predicted_counts'] = pred_counts_array

        # ========== 处理 middle_predicted_labels（middle 预测结果）==========
        middle_predicted_labels = data_dict.get('middle_predicted', None)
        if middle_predicted_labels is None:
            print(f"文件 {mat_file} 中缺少 'middle_predicted' 字段，跳过该部分。")
        else:
            unique_middle_pred, counts_middle_pred = np.unique(middle_predicted_labels, return_counts=True)
            middle_pred_counts_dict = {int(k): int(v) for k, v in zip(unique_middle_pred, counts_middle_pred)}

            # 转换为二维数组
            middle_pred_counts_array = np.array(
                [[k, v] for k, v in middle_pred_counts_dict.items()],
                dtype=np.int32
            )
            data_dict['middle_predicted_counts'] = middle_pred_counts_array

        # ========== 写入 real_counts 并保存回 .mat 文件 ========== #
        data_dict['real_counts'] = real_counts_array
        sio.savemat(file_path, data_dict)

    except Exception as e:
        print(f"处理文件 {mat_file} 出错: {e}")

"计算相对与绝对变化量"
# 设置路径
application_dir = r'D:\new\output_2020\样本'
mat_files = [f for f in os.listdir(application_dir) if f.endswith('.mat')]

# 分批处理配置
batch_size = 512  # 每批次处理512个文件
total_files = len(mat_files)
print(f"共找到 {total_files} 个 .mat 文件，开始分批处理...")

# 进度条
pbar = tqdm(total=total_files, desc="处理文件", unit="file")


# 分批处理
for start_idx in range(0, total_files, batch_size):
    end_idx = min(start_idx + batch_size, total_files)
    batch_files = mat_files[start_idx:end_idx]

    for mat_file in batch_files:
        file_path = os.path.join(application_dir, mat_file)

        try:
            # 加载.mat文件
            data_dict = sio.loadmat(file_path)

            # 获取 middle 和 middle_predicted 数据
            middle = data_dict.get('middle', None)
            middle_predicted = data_dict.get('middle_predicted', None)

            if middle is None or middle_predicted is None:
                pbar.update(1)
                continue

            # 确保 middle 是 33x33x17 的数组
            if middle.shape != (33, 33, 17):
                pbar.update(1)
                continue

            # 获取最后两个波段
            last_band = middle[:, :, -1]       # 最后一个波段 (33, 33)
            second_last_band = middle[:, :, -2]  # 倒数第二个波段 (33, 33)

            # 计算 middle 最后一个波段的各类标签数量
            unique_last, counts_last = np.unique(last_band, return_counts=True)
            last_band_counts = dict(zip(unique_last.astype(int), counts_last.astype(int)))

            # 计算 middle 倒数第二个波段的各类标签数量
            unique_second_last, counts_second_last = np.unique(second_last_band, return_counts=True)
            second_last_band_counts = dict(zip(unique_second_last.astype(int), counts_second_last.astype(int)))

            # 计算 middle_predicted 的各类标签数量
            unique_pred, counts_pred = np.unique(middle_predicted, return_counts=True)
            pred_counts = dict(zip(unique_pred.astype(int), counts_pred.astype(int)))

            # 计算相对变化量：last_band_counts - pred_counts
            relative_changes = {}
            for label in last_band_counts:
                pred_count = pred_counts.get(label, 0)
                relative_changes[label] = last_band_counts[label] - pred_count

            # 计算绝对变化量：last_band_counts - second_last_band_counts
            absolute_changes = {}
            for label in last_band_counts:
                second_last_count = second_last_band_counts.get(label, 0)
                absolute_changes[label] = last_band_counts[label] - second_last_count

            # 将变化量转换为结构化数组以兼容 .mat 文件
            relative_changes_array = np.array(
                [[int(k), int(v)] for k, v in relative_changes.items()],
                dtype=np.int32
            )
            absolute_changes_array = np.array(
                [[int(k), int(v)] for k, v in absolute_changes.items()],
                dtype=np.int32
            )

            # 保存到 .mat 文件
            data_dict['relative_changes'] = relative_changes_array
            data_dict['absolute_changes'] = absolute_changes_array

            # 重新保存文件（覆盖原文件）
            sio.savemat(file_path, data_dict)

        except Exception as e:
            print(f"处理文件 {mat_file} 出错: {e}")

        # 更新进度条
        pbar.update(1)

# 关闭进度条
pbar.close()
print("处理完成！")




