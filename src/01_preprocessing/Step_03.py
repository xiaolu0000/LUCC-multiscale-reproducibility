"计算middle_predicted_ratio"
import os
import numpy as np
import scipy.io as sio
from tqdm import tqdm
import math


def process_predicted_ratios():
    # 定义输入和输出路径
    input_dir = r'F:\Data\trains_processed'
    output_dir = r'F:\Data\trains_processed'

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 获取所有.mat文件
    mat_files = [f for f in os.listdir(input_dir) if f.endswith('.mat')]
    print(f"找到 {len(mat_files)} 个 .mat 文件")

    # 分批处理，每批512个文件
    batch_size = 512
    total_batches = math.ceil(len(mat_files) / batch_size)

    print("开始分批处理...")

    # 处理：只计算predicted键的占比并保存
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

            # 提取predicted键数据（假设只有一个波段）
            predicted_data = mat_data['middle_predicted'][:, :]

            # 确保数据是整数类型（标签）
            predicted_data = predicted_data.astype(int)

            # 计算各个标签的占比
            unique_labels_pred, counts_pred = np.unique(predicted_data, return_counts=True)

            # 计算占比（百分比）
            total_pixels = 33 * 33
            pred_ratios = counts_pred / total_pixels

            # 构建第一列是标签第二列是占比的数组（保持浮点数格式）
            pred_ratio_array = np.column_stack((unique_labels_pred.astype(np.int32), pred_ratios))

            # 将占比信息添加到.mat数据中（以数组形式而非字典形式）
            mat_data['middle_predicted_ratio'] = pred_ratio_array

            # 保存到新的文件
            output_path = os.path.join(output_dir, filename)
            sio.savemat(output_path, mat_data)

    print("所有文件处理完成！")


if __name__ == "__main__":
    process_predicted_ratios()