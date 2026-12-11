import os
import re
import random
import numpy as np
import scipy.io as sio
"修正1km占比"

def parse_filename(filename):
    """
    解析文件名，提取编号和坐标信息
    """
    # 匹配编号和坐标
    pattern = r'(train|application)_(\d+)_x_(\d+)_y_(\d+)'
    match = re.search(pattern, filename)
    if match:
        data_type = match.group(1)
        number = int(match.group(2))
        x = int(match.group(3))
        y = int(match.group(4))
        return data_type, number, x, y
    return None, None, None, None


def map_application_to_train(train_dir, application_dir):
    """
    将应用数据映射到训练数据
    """
    # 存储训练数据信息
    train_data = {}

    # 读取所有训练数据文件
    for filename in os.listdir(train_dir):
        if filename.endswith('.mat') and 'train_' in filename:
            data_type, number, x, y = parse_filename(filename)
            if data_type and x is not None and y is not None:
                train_data[(x, y)] = filename  # 使用坐标作为键，忽略编号

    # 存储应用数据信息
    app_data = []

    # 读取所有应用数据文件
    for filename in os.listdir(application_dir):
        if filename.endswith('.mat') and 'application_' in filename:
            data_type, number, x, y = parse_filename(filename)
            if data_type and x is not None and y is not None:
                app_data.append((filename, x, y))

    # 建立映射关系
    mappings = {}

    # 对每个训练数据找到对应的应用数据
    for (train_x, train_y), train_filename in train_data.items():
        # 计算训练数据对应的3x3应用数据区域
        # 训练数据步长为99，应用数据步长为33
        # 所以一个训练数据对应9个应用数据

        # 左上角应用数据的坐标
        base_x = train_x  # 99/2 - 33/2 = 49
        base_y = train_y  # 99/2 - 33/2 = 49

        # 对应的9个应用数据坐标
        expected_coords = [
            (base_x, base_y), (base_x + 33, base_y), (base_x + 66, base_y),
            (base_x, base_y + 33), (base_x + 33, base_y + 33), (base_x + 66, base_y + 33),
            (base_x, base_y + 66), (base_x + 33, base_y + 66), (base_x + 66, base_y + 66)
        ]

        # 查找这些坐标对应的应用数据
        matched_apps = []
        for app_filename, app_x, app_y in app_data:
            if (app_x, app_y) in expected_coords:
                matched_apps.append({
                    'filename': app_filename,
                    'x': app_x,
                    'y': app_y,
                    'position': expected_coords.index((app_x, app_y))
                })

        # 保存映射关系（只保存完整匹配的）
        if len(matched_apps) == 9:
            mappings[train_filename] = {
                'train_coords': (train_x, train_y),
                'application_files': matched_apps
            }

    return mappings


def calculate_adjusted_ratios(train_dir, application_dir, mappings):
    """
    计算映射数据的修正占比

    步骤1: 读取九个映射数据的middle_predicted_ratio和average_middle_predicted_ratio键里的值
    步骤2: 检查并补全数据，确保两个键中都有相同的标签
    步骤3: 计算九个映射数据中各标签占比的总和以及所有标签的总占比
    步骤4: 根据公式计算最终修正占比
    """
    adjusted_mappings = {}

    for train_filename, mapping_info in mappings.items():
        print(f"处理训练数据: {train_filename}")

        # 步骤1: 读取九个映射数据的值
        app_files = mapping_info['application_files']

        # 存储所有应用数据的比率数据
        middle_predicted_ratios = []
        average_middle_predicted_ratios = []

        # 读取每个应用数据文件的比率数据
        for app_info in app_files:
            app_file_path = os.path.join(application_dir, app_info['filename'])
            try:
                mat_data = sio.loadmat(app_file_path)
                middle_pred_ratio = mat_data.get('middle_predicted_ratio', np.array([]))
                avg_middle_pred_ratio = mat_data.get('average_middle_predicted_ratio', np.array([]))

                # 确保数据是二维数组格式
                if middle_pred_ratio.size > 0:
                    if middle_pred_ratio.ndim == 1:
                        middle_pred_ratio = middle_pred_ratio.reshape(-1, 2)
                    middle_predicted_ratios.append(middle_pred_ratio)
                else:
                    middle_predicted_ratios.append(np.array([]))

                if avg_middle_pred_ratio.size > 0:
                    if avg_middle_pred_ratio.ndim == 1:
                        avg_middle_pred_ratio = avg_middle_pred_ratio.reshape(-1, 2)
                    average_middle_predicted_ratios.append(avg_middle_pred_ratio)
                else:
                    average_middle_predicted_ratios.append(np.array([]))

            except Exception as e:
                print(f"读取文件 {app_file_path} 出错: {e}")
                middle_predicted_ratios.append(np.array([]))
                average_middle_predicted_ratios.append(np.array([]))

        # 步骤2: 检查并补全数据
        # 获取所有在average_middle_predicted_ratio中出现的标签
        all_labels = set()
        for avg_ratio in average_middle_predicted_ratios:
            if avg_ratio.size > 0:
                for label, _ in avg_ratio:
                    all_labels.add(int(label))

        # 确保middle_predicted_ratio中也包含这些标签，如果没有则设置为0
        adjusted_middle_predicted_ratios = []
        for i, middle_ratio in enumerate(middle_predicted_ratios):
            if middle_ratio.size > 0:
                # 创建一个字典以便快速查找
                middle_dict = {int(label): float(ratio) for label, ratio in middle_ratio}
            else:
                middle_dict = {}

            # 确保所有标签都存在
            adjusted_ratio_list = []
            for label in all_labels:
                ratio = middle_dict.get(label, 0.0)
                adjusted_ratio_list.append([label, ratio])

            adjusted_middle_predicted_ratios.append(np.array(adjusted_ratio_list))

        # 步骤3: 计算九个映射数据中各标签占比的总和以及所有标签的总占比
        # 计算每个标签在所有应用数据中的总和
        label_sums = {}
        total_ratio_sum = 0.0

        for adjusted_ratio in adjusted_middle_predicted_ratios:
            for label, ratio in adjusted_ratio:
                label_int = int(label)
                ratio_float = float(ratio)
                if label_int in label_sums:
                    label_sums[label_int] += ratio_float
                else:
                    label_sums[label_int] = ratio_float
                total_ratio_sum += ratio_float

        # 步骤4: 计算最终修正占比
        # 读取训练数据的absolute_ratio
        train_file_path = os.path.join(train_dir, train_filename)
        try:
            train_mat_data = sio.loadmat(train_file_path)
            absolute_ratio = train_mat_data.get('absolute_ratio', np.array([]))
            if absolute_ratio.size > 0 and absolute_ratio.ndim == 1:
                absolute_ratio = absolute_ratio.reshape(-1, 2)
        except Exception as e:
            print(f"读取训练文件 {train_file_path} 出错: {e}")
            absolute_ratio = np.array([])

        # 将absolute_ratio转换为字典以便查找
        absolute_ratio_dict = {}
        if absolute_ratio.size > 0:
            for label, ratio in absolute_ratio:
                absolute_ratio_dict[int(label)] = float(ratio)

        # 计算每个应用数据的修正比率
        adjusted_application_ratios = []

        for i, (adjusted_ratio, app_info) in enumerate(zip(adjusted_middle_predicted_ratios, app_files)):
            adjusted_app_ratio_list = []

            # 计算该应用数据中所有标签的总和
            app_total_ratio = sum(float(ratio) for _, ratio in adjusted_ratio)

            for label, ratio in adjusted_ratio:
                label_int = int(label)
                ratio_float = float(ratio)

                # 使用修改后的公式计算修正值
                # 公式: 修正值 = 原始占比 + [(absolute_ratio - 九个映射数据中该标签总和/9) / 所有标签总占比 * 原始占比 / 九个映射数据中该标签总和]
                absolute_ratio_value = absolute_ratio_dict.get(label_int, 0.0)
                label_sum_in_all_apps = label_sums.get(label_int, 0.0)

                if total_ratio_sum > 0 and app_total_ratio > 0 and label_sum_in_all_apps > 0:
                    # 应用修正公式
                    avg_label_sum = label_sum_in_all_apps / 9  # 九个映射数据中该标签的平均值
                    correction_term = ((absolute_ratio_value - avg_label_sum) / total_ratio_sum) * (
                                ratio_float / label_sum_in_all_apps)
                    adjusted_value = ratio_float + correction_term
                else:
                    adjusted_value = ratio_float

                # 确保修正后的值非负
                adjusted_value = max(0.0, adjusted_value)
                adjusted_app_ratio_list.append([label_int, adjusted_value])

            adjusted_application_ratios.append({
                'filename': app_info['filename'],
                'adjusted_ratios': np.array(adjusted_app_ratio_list)
            })

        # 保存结果
        adjusted_mappings[train_filename] = {
            'train_coords': mapping_info['train_coords'],
            'application_files': app_files,
            'adjusted_application_ratios': adjusted_application_ratios,
            'label_sums': label_sums,
            'total_ratio_sum': total_ratio_sum
        }

        print(f"完成训练数据 {train_filename} 的处理")

    return adjusted_mappings


def save_adjusted_ratios(train_dir, application_dir, mappings, output_dir):
    """
    保存所有应用数据的修正比率

    步骤1: 处理所有映射数据并计算修正比率
    步骤2: 对于未映射的应用数据，直接使用average_middle_predicted_ratio作为修正比率
    步骤3: 保存所有应用数据到新的文件夹
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 获取所有映射的应用文件名
    mapped_app_files = set()
    for train_filename, mapping_info in mappings.items():
        for app_info in mapping_info['application_files']:
            mapped_app_files.add(app_info['filename'])

    print(f"总共映射了 {len(mapped_app_files)} 个应用文件")

    # 处理映射的应用数据并保存修正比率
    print("开始处理映射的应用数据...")
    adjusted_mappings = calculate_adjusted_ratios(train_dir, application_dir, mappings)

    # 保存映射应用数据的修正比率
    for train_filename, mapping_info in adjusted_mappings.items():
        for adjusted_ratio_info in mapping_info['adjusted_application_ratios']:
            app_filename = adjusted_ratio_info['filename']
            adjusted_ratios = adjusted_ratio_info['adjusted_ratios']

            # 读取原始应用数据
            original_app_path = os.path.join(application_dir, app_filename)
            app_data = sio.loadmat(original_app_path)

            # 更新修正比率
            app_data['adjusted_ratio'] = adjusted_ratios

            # 保存到新文件夹
            output_path = os.path.join(output_dir, app_filename)
            sio.savemat(output_path, app_data)

    print(f"已完成处理 {len(mapped_app_files)} 个映射的应用文件")

    # 处理未映射的应用数据
    print("开始处理未映射的应用数据...")
    unmapped_count = 0

    for filename in os.listdir(application_dir):
        if filename.endswith('.mat') and 'application_' in filename:
            if filename not in mapped_app_files:
                # 读取原始应用数据
                original_app_path = os.path.join(application_dir, filename)
                app_data = sio.loadmat(original_app_path)

                # 使用average_middle_predicted_ratio作为adjusted_ratio
                if 'average_middle_predicted_ratio' in app_data:
                    app_data['adjusted_ratio'] = app_data['average_middle_predicted_ratio']
                else:
                    # 如果没有average_middle_predicted_ratio，则创建空的adjusted_ratio
                    app_data['adjusted_ratio'] = np.array([])

                # 保存到新文件夹
                output_path = os.path.join(output_dir, filename)
                sio.savemat(output_path, app_data)
                unmapped_count += 1

    print(f"已完成处理 {unmapped_count} 个未映射的应用文件")
    print(f"所有处理后的应用数据已保存到: {output_dir}")


# 路径设置
train_dir = r'F:\Data\trains_processed'
application_dir = r'F:\Data\application_processed'
output_dir = r'F:\Data\application_adjusted'  # 新增输出目录

# 执行映射处理
if __name__ == "__main__":
    print("开始映射应用数据到训练数据...")
    mappings = map_application_to_train(train_dir, application_dir)

    # 输出映射统计信息
    print(f"映射完成，总共 {len(mappings)} 个训练数据文件")

    # 显示随机一组映射关系
    if mappings:
        random_train_file = random.choice(list(mappings.keys()))
        random_mapping = mappings[random_train_file]
        print(f"\n随机示例映射关系:")
        print(f"训练数据: {random_train_file}")
        print(f"坐标: {random_mapping['train_coords']}")
        print("关联的应用数据:")
        for app_info in random_mapping['application_files']:
            print(f"  {app_info['filename']} (位置: {app_info['position']})")

        # 计算修正比率
        print("\n开始计算修正比率...")
        adjusted_mappings = calculate_adjusted_ratios(train_dir, application_dir, mappings)

        # 显示一个示例结果
        sample_train_file = list(adjusted_mappings.keys())[0]
        sample_result = adjusted_mappings[sample_train_file]
        print(f"\n示例修正结果 ({sample_train_file}):")
        print(f"标签总和: {sample_result['label_sums']}")
        print(f"所有标签总占比: {sample_result['total_ratio_sum']}")
        print("各应用数据修正后的比率:")
        for adjusted_ratio_info in sample_result['adjusted_application_ratios']:
            print(f"  {adjusted_ratio_info['filename']}:")
            for label, ratio in adjusted_ratio_info['adjusted_ratios']:
                print(f"    标签 {int(label)}: {ratio:.6f}")

        # 保存所有应用数据的修正比率
        print("\n开始保存所有应用数据的修正比率...")
        save_adjusted_ratios(train_dir, application_dir, mappings, output_dir)