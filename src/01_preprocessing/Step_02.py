import os
import numpy as np
import scipy.io as sio
from tqdm import tqdm
import math
from osgeo import gdal, osr

"计算3km各类占比"
def process_mat_files():
    # 定义输入和输出路径
    input_dir = r'F:\prob\trains'
    output_dir = r'F:\trains_processed'

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 获取所有.mat文件
    mat_files = [f for f in os.listdir(input_dir) if f.endswith('.mat')]
    print(f"找到 {len(mat_files)} 个 .mat 文件")

    # 分批处理，每批512个文件
    batch_size = 512
    total_batches = math.ceil(len(mat_files) / batch_size)

    # 用于累计所有批次的标签总占比
    total_predicted_counts = {}
    total_data_counts = {}

    print("开始分批处理...")

    # 第一轮处理：计算每个文件的标签占比并保存，同时累计总占比
    for batch_idx in range(total_batches):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, len(mat_files))
        batch_files = mat_files[start_idx:end_idx]

        print(f"处理批次 {batch_idx + 1}/{total_batches}，包含 {len(batch_files)} 个文件")

        # 处理当前批次的文件
        for filename in tqdm(batch_files, desc=f"批次 {batch_idx + 1}"):
            file_path = os.path.join(input_dir, filename)

            # 读取.mat文件
            mat_data = sio.loadmat(file_path)

            # 提取predicted和data键的最后一个波段数据
            predicted_data = mat_data['predicted'][:, :]  # predicted键只有一个波段
            data_data = mat_data['data'][:, :, -1]  # data键的最后一个波段

            # 确保数据是整数类型（标签）
            predicted_data = predicted_data.astype(int)
            data_data = data_data.astype(int)

            # 计算各个标签的占比
            unique_labels_pred, counts_pred = np.unique(predicted_data, return_counts=True)
            unique_labels_data, counts_data = np.unique(data_data, return_counts=True)

            # 计算占比（百分比）
            total_pixels = 99 * 99
            pred_ratios = counts_pred / total_pixels
            data_ratios = counts_data / total_pixels

            # 构建第一列是标签第二列是占比的数组（保持浮点数格式）
            pred_ratio_array = np.column_stack((unique_labels_pred.astype(np.int32), pred_ratios))
            data_ratio_array = np.column_stack((unique_labels_data.astype(np.int32), data_ratios))

            # 累计总占比计数
            for label, count in zip(unique_labels_pred, counts_pred):
                if label in total_predicted_counts:
                    total_predicted_counts[label] += count
                else:
                    total_predicted_counts[label] = count

            for label, count in zip(unique_labels_data, counts_data):
                if label in total_data_counts:
                    total_data_counts[label] += count
                else:
                    total_data_counts[label] = count

            # 将占比信息添加到.mat数据中（以数组形式而非字典形式）
            mat_data['predicted_ratio'] = pred_ratio_array
            mat_data['data_ratio'] = data_ratio_array

            # 保存到新的文件
            output_path = os.path.join(output_dir, filename)
            sio.savemat(output_path, mat_data)

    # 计算总体标签占比
    total_pixels_all = len(mat_files) * 99 * 99
    total_pred_ratios = {label: count / total_pixels_all
                         for label, count in total_predicted_counts.items()}
    total_data_ratios = {label: count / total_pixels_all
                         for label, count in total_data_counts.items()}

    print("总体标签占比统计完成")
    print(f"Predicted键的标签: {total_pred_ratios}")
    print(f"Data键的标签: {total_data_ratios}")

    # 第二轮处理：计算绝对占比并添加到文件中
    print("开始计算绝对占比...")

    for batch_idx in range(total_batches):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, len(mat_files))
        batch_files = mat_files[start_idx:end_idx]

        print(f"更新批次 {batch_idx + 1}/{total_batches} 的绝对占比")

        # 处理当前批次的文件
        for filename in tqdm(batch_files, desc=f"批次 {batch_idx + 1} 绝对占比"):
            file_path = os.path.join(output_dir, filename)

            # 读取已处理的.mat文件
            mat_data = sio.loadmat(file_path)

            # 获取已保存的占比信息
            pred_ratio_array = mat_data['predicted_ratio']
            data_ratio_array = mat_data['data_ratio']

            # 转换数组为字典以便计算
            # 注意：这里我们需要正确处理浮点数格式的数据
            pred_ratio_dict = {}
            for item in pred_ratio_array:
                label = int(item[0])
                ratio = float(item[1])
                pred_ratio_dict[label] = ratio

            # 计算绝对占比 - 修复：确保所有标签都被处理
            absolute_ratio_list = []
            # 处理predicted_ratio中存在的所有标签
            for label, ratio_value in pred_ratio_dict.items():
                if label in total_pred_ratios and total_pred_ratios[label] > 0:
                    # 绝对占比 = (单个文件中Predicted键某标签占比 / 所有文件中Predicted键该标签总占比) * 所有文件中Data键该标签总占比
                    absolute_ratio = (ratio_value / total_pred_ratios[label]) * total_data_ratios.get(label, 0)
                    absolute_ratio_list.append([label, absolute_ratio])
                else:
                    # 即使不能计算绝对占比，也要保留该标签（绝对占比为0）
                    absolute_ratio_list.append([label, 0.0])

            # 转换为numpy数组
            if absolute_ratio_list:
                absolute_ratio_array = np.array(absolute_ratio_list)
            else:
                absolute_ratio_array = np.empty((0, 2))

            # 添加绝对占比到数据中
            mat_data['absolute_ratio'] = absolute_ratio_array

            # 保存更新后的文件
            sio.savemat(file_path, mat_data)

    print("所有文件处理完成！")

if __name__ == "__main__":
    # 处理.mat文件
    process_mat_files()



