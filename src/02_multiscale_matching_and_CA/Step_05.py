"修正3km"
import scipy.io as sio
import os
import numpy as np


def process_adjusted_ratios_for_counts():
    """
    读取F:\Data\application_adjusted_processed文件夹下的所有.mat文件，
    处理adjusted_ratio键中的值，将其转换为实际的栅格数量并进行修正
    """
    # 定义输入路径
    input_dir = r'F:\Data\application_adjusted_processed'

    # 获取所有.mat文件
    mat_files = [f for f in os.listdir(input_dir) if f.endswith('.mat')]
    print(f"找到 {len(mat_files)} 个 .mat 文件")

    # 统计变量
    count_total_1089 = 0  # 总数为1089的文件数量
    count_all_zero = 0  # 所有类型都为0的文件数量

    # 处理每个.mat文件
    for filename in mat_files:
        file_path = os.path.join(input_dir, filename)

        try:
            # 读取.mat文件
            mat_data = sio.loadmat(file_path)

            # 获取adjusted_ratio键值
            if 'adjusted_ratio' in mat_data:
                adjusted_ratio = mat_data['adjusted_ratio']

                # 创建修正后的数据副本
                corrected_data = np.copy(adjusted_ratio)

                # 检查是否所有占比都为0
                ratios = corrected_data[:, 1].astype(float)
                if np.all(ratios == 0):
                    # 如果所有值都是0，则不处理
                    count_all_zero += 1
                    # 保存原始数据（无需修正）
                    mat_data['corrected_count'] = corrected_data
                else:
                    # 转换为实际的栅格数量（占比*1089）
                    counts = ratios * 1089

                    # 先对所有值进行四舍五入取整
                    counts = np.round(counts)

                    # 计算总数量与差值
                    total_count = np.sum(counts)
                    diff = 1089 - total_count

                    # 如果差值不为0，则需要修正
                    if diff != 0:  # 差值为整数
                        # 找到栅格数量最多的类型
                        max_count_index = np.argmax(counts)

                        # 将差值加到栅格数量最多的类型上
                        counts[max_count_index] += diff

                    # 更新修正后的数据
                    corrected_data[:, 1] = counts

                    # 保存修正后的数据
                    mat_data['corrected_count'] = corrected_data

                    # 检查修正后的总数是否为1089
                    if np.sum(counts) == 1089:
                        count_total_1089 += 1

                # 保存更新后的.mat文件（覆盖原文件）
                sio.savemat(file_path, mat_data)

            else:
                print(f"文件 {filename} 中未找到 'adjusted_ratio' 键")

        except Exception as e:
            print(f"处理文件 {filename} 时出错: {e}")

    # 输出统计结果
    print(f"修正后总数量为1089的文件数: {count_total_1089}")
    print(f"所有类型都为0的文件数: {count_all_zero}")
    print("所有文件处理完成！")


# 主程序
if __name__ == "__main__":
    process_adjusted_ratios_for_counts()
