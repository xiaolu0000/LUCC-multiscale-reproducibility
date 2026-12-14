import scipy.io as sio
import os
import numpy as np

"计算初始和最终的占比"
def process_mat_data_for_initial_2010():
    """
    读取指定文件夹下的所有.mat文件，提取data键的倒数第二个波段数据，
    统计各个标签的占比，为每个文件添加Initial_2010键，第一列是标签，第二列是占比
    """
    # 定义路径
    mat_folder = r'F:\Data\application_adjusted'

    # 获取所有.mat文件
    mat_files = [f for f in os.listdir(mat_folder) if f.endswith('.mat')]
    print(f"找到 {len(mat_files)} 个.mat文件")

    # 处理每个.mat文件
    for i, mat_file in enumerate(mat_files):
        # 每1000个文件打印一次进度
        if (i + 1) % 1000 == 0 or (i + 1) == len(mat_files):
            print(f"处理进度: {i + 1}/{len(mat_files)} ({(i + 1) / len(mat_files) * 100:.2f}%)")

        # 读取.mat文件
        file_path = os.path.join(mat_folder, mat_file)
        mat_data = sio.loadmat(file_path)

        if 'middle' in mat_data:
            data = mat_data['middle']

            # 获取倒数第二个波段的数据
            # data通常是(height, width, bands)的形状
            if len(data.shape) >= 3:
                # 如果是多维数组，取倒数第二个波段
                band_data = data[:, :, -2] if data.shape[2] >= 2 else data[:, :, 0]
                # 获取最后一个波段的数据
                last_band_data = data[:, :, -1]
            elif len(data.shape) == 2:
                # 如果只有二维数据，直接使用
                band_data = data
                # 对于二维数据，使用相同的数据作为最后一个波段
                last_band_data = data
            else:
                # 其他情况跳过
                print(f"文件 {mat_file} 的data键形状不符合预期: {data.shape}")
                continue

            # 统计标签
            # 展平数组以进行统计
            flat_data = band_data.flatten()

            # 统计每个标签的数量
            unique_labels, counts = np.unique(flat_data, return_counts=True)

            # 计算总像素数（不包括标签0）
            total_pixels = np.sum(counts[unique_labels != 0])

            # 过滤掉标签0（通常表示无数据）
            non_zero_indices = unique_labels != 0
            unique_labels = unique_labels[non_zero_indices]
            counts = counts[non_zero_indices]

            # 计算各个标签的占比
            if total_pixels > 0:
                label_ratios = counts / total_pixels

                # 按标签排序
                sorted_indices = np.argsort(unique_labels)
                sorted_labels = unique_labels[sorted_indices]
                sorted_ratios = label_ratios[sorted_indices]

                # 创建结果数组：第一列是标签，第二列是占比
                initial_2010 = np.zeros((len(sorted_labels), 2))
                initial_2010[:, 0] = sorted_labels
                initial_2010[:, 1] = sorted_ratios

                # 将结果添加到原始数据中
                mat_data['Initial_2010'] = initial_2010

                # 处理最后一个波段的数据
                # 展平最后一个波段数据
                flat_last_band_data = last_band_data.flatten()

                # 统计每个标签的数量
                last_unique_labels, last_counts = np.unique(flat_last_band_data, return_counts=True)

                # 计算总像素数（不包括标签0）
                last_total_pixels = np.sum(last_counts[last_unique_labels != 0])

                # 过滤掉标签0
                last_non_zero_indices = last_unique_labels != 0
                last_unique_labels = last_unique_labels[last_non_zero_indices]
                last_counts = last_counts[last_non_zero_indices]

                # 计算各个标签的占比
                if last_total_pixels > 0:
                    last_label_ratios = last_counts / last_total_pixels

                    # 按标签排序
                    last_sorted_indices = np.argsort(last_unique_labels)
                    last_sorted_labels = last_unique_labels[last_sorted_indices]
                    last_sorted_ratios = last_label_ratios[last_sorted_indices]

                    # 创建结果数组：第一列是标签，第二列是占比
                    finall_2020 = np.zeros((len(last_sorted_labels), 2))
                    finall_2020[:, 0] = last_sorted_labels
                    finall_2020[:, 1] = last_sorted_ratios

                    # 将结果添加到原始数据中
                    mat_data['finall_2020'] = finall_2020

                # 保存更新后的.mat文件（覆盖原文件）
                sio.savemat(file_path, mat_data)

                # 详细信息只在需要时打印（例如每1000次或出错时）
                if (i + 1) % 1000 == 0:
                    print(f"已处理文件: {mat_file}")
                    print(f"  数据形状: {band_data.shape}")
                    print(f"  标签数量: {len(sorted_labels)}")
                    print(f"  总像素数: {total_pixels}")
            else:
                if (i + 1) % 1000 == 0:
                    print(f"文件 {mat_file} 中没有有效标签数据")
        else:
            if (i + 1) % 1000 == 0:
                print(f"文件 {mat_file} 中未找到 'data' 键")

    print("所有文件处理完成")


if __name__ == "__main__":
    process_mat_data_for_initial_2010()


import scipy.io as sio
import os
import numpy as np
'计算McFoM'
def calculate_accuracy_metrics():
    """
    计算.mat数据的精度评估结果：mcFOM、UA、PA
    """
    # 定义路径
    mat_folder = r'F:\Data\application_adjusted'

    # 获取所有.mat文件
    mat_files = [f for f in os.listdir(mat_folder) if f.endswith('.mat')]
    print(f"找到 {len(mat_files)} 个.mat文件")

    # 初始化总和变量
    A_total = 0.0
    B_total = 0.0
    C_total = 0.0
    D_total = 0.0

    # 用于调试的计数器
    processed_files = 0
    total_labels = 0

    # 处理每个.mat文件
    for i, mat_file in enumerate(mat_files):
        if (i + 1) % 1000 == 0 or (i + 1) == len(mat_files):
            print(f"处理进度: {i + 1}/{len(mat_files)} ({(i + 1) / len(mat_files) * 100:.2f}%)")

        # 读取.mat文件
        file_path = os.path.join(mat_folder, mat_file)
        try:
            mat_data = sio.loadmat(file_path)
        except Exception as e:
            print(f"无法读取文件 {mat_file}: {e}")
            continue

        # 检查必需的键是否存在
        required_keys = ['adjusted_ratio', 'finall_2020', 'Initial_2010']
        if not all(key in mat_data for key in required_keys):
            missing_keys = [key for key in required_keys if key not in mat_data]
            print(f"文件 {mat_file} 缺少键: {missing_keys}")
            continue

        # 提取数据
        adjusted_ratio = mat_data['adjusted_ratio']  # 模拟的成分
        finall_2020 = mat_data['finall_2020']         # 地面的真实成分
        initial_2010 = mat_data['Initial_2010']     # 初始的成分

        # 确保数据格式正确（第一列是标签，第二列是占比）
        # 我们需要将所有数据按照标签对齐

        # 创建字典以便快速查找
        sim_dict = dict(zip(adjusted_ratio[:, 0].astype(int), adjusted_ratio[:, 1]))
        real_dict = dict(zip(finall_2020[:, 0].astype(int), finall_2020[:, 1]))
        init_dict = dict(zip(initial_2010[:, 0].astype(int), initial_2010[:, 1]))

        # 获取所有出现的标签
        all_labels = set(sim_dict.keys()) | set(real_dict.keys()) | set(init_dict.keys())
        total_labels += len(all_labels)

        # 计算每个标签的DA和DS
        for label in all_labels:
            # 获取各成分的占比，如果不存在则为0
            S_ki = sim_dict.get(label, 0.0)
            G_ki = real_dict.get(label, 0.0)
            I_ki = init_dict.get(label, 0.0)

            # 计算DA和DS
            DA_ki = G_ki - I_ki  # 实际变化 = 地面真实成分 - 初始的成分
            DS_ki = S_ki - I_ki  # 模拟变化 = 模拟的成分 - 初始的成分

            # Score each class within this mixed cell before aggregating.
            abs_DA = abs(DA_ki)
            abs_DS = abs(DS_ki)
            opposite_direction = (DA_ki < 0 < DS_ki) or (DS_ki < 0 < DA_ki)

            if opposite_direction:
                # C: all observed and simulated change is in the wrong direction.
                # Do not also count any of it as agreement.
                C_total += abs_DA + abs_DS
            else:
                # B: overlapping magnitude of changes in the same direction.
                # When either side has no change, agreement is zero.
                agreement = min(abs_DA, abs_DS)
                B_total += agreement
                A_total += abs_DA - agreement  # A: missed or underestimated change
                D_total += abs_DS - agreement  # D: false alarm or overestimated change

        processed_files += 1

    print(f"\n处理了 {processed_files} 个文件，共 {total_labels} 个标签组合")

    # 计算最终的mcFOM, PA, UA
    denominator_mcFOM = A_total + B_total + C_total + D_total
    denominator_PA = A_total + B_total + C_total
    denominator_UA = B_total + C_total + D_total

    if denominator_mcFOM > 0:
        mcFOM = B_total / denominator_mcFOM
    else:
        mcFOM = 0.0

    if denominator_PA > 0:
        PA = B_total / denominator_PA
    else:
        PA = 0.0

    if denominator_UA > 0:
        UA = B_total / denominator_UA
    else:
        UA = 0.0

    # 输出结果
    print("\n精度评估结果:")
    print(f"A (低估误差): {A_total:.6f}")
    print(f"B (正确区域): {B_total:.6f}")
    print(f"C (方向误差): {C_total:.6f}")
    print(f"D (高估误差): {D_total:.6f}")
    print(f"mcFOM: {mcFOM:.6f}")
    print(f"PA: {PA:.6f}")
    print(f"UA: {UA:.6f}")

    # 验证计算
    print(f"\n验证:")
    print(f"A+B+C+D = {denominator_mcFOM:.6f}")
    print(f"A+B+C = {denominator_PA:.6f}")
    print(f"B+C+D = {denominator_UA:.6f}")

    # 保存结果到文件
    result_file = os.path.join(mat_folder, 'accuracy_metrics.txt')
    with open(result_file, 'w', encoding='utf-8') as f:
        f.write("精度评估结果:\n")
        f.write(f"A (低估误差): {A_total:.6f}\n")
        f.write(f"B (正确区域): {B_total:.6f}\n")
        f.write(f"C (方向误差): {C_total:.6f}\n")
        f.write(f"D (高估误差): {D_total:.6f}\n")
        f.write(f"mcFOM: {mcFOM:.6f}\n")
        f.write(f"PA: {PA:.6f}\n")
        f.write(f"UA: {UA:.6f}\n")
        f.write(f"\n验证:\n")
        f.write(f"A+B+C+D = {denominator_mcFOM:.6f}\n")
        f.write(f"A+B+C = {denominator_PA:.6f}\n")
        f.write(f"B+C+D = {denominator_UA:.6f}\n")

    print(f"\n结果已保存到: {result_file}")

    return mcFOM, PA, UA

if __name__ == "__main__":
    calculate_accuracy_metrics()
