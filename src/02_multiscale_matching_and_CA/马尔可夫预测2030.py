from osgeo import gdal
import numpy as np
from collections import defaultdict
import pandas as pd


def read_tiff_bands(tiff_path):
    """
    读取TIFF文件的倒数第一个和倒数第二个波段
    """
    # 打开TIFF文件
    dataset = gdal.Open(tiff_path)
    if dataset is None:
        raise Exception(f"无法打开文件: {tiff_path}")

    # 获取波段数量
    band_count = dataset.RasterCount
    print(f"总波段数: {band_count}")

    # 读取倒数第二个波段(2010年)和倒数第一个波段(2020年)
    band_2010 = dataset.GetRasterBand(band_count - 1)
    band_2020 = dataset.GetRasterBand(band_count)

    # 读取数据为numpy数组
    data_2010 = band_2010.ReadAsArray()
    data_2020 = band_2020.ReadAsArray()

    # 获取地理信息
    geotransform = dataset.GetGeoTransform()
    projection = dataset.GetProjection()

    # 关闭数据集
    dataset = None

    return data_2010, data_2020, geotransform, projection


def calculate_transition_matrix(data_2010, data_2020):
    """
    计算土地利用类型转移矩阵
    """
    # 获取所有唯一的土地利用类型
    unique_types = np.unique(np.concatenate([data_2010.flatten(), data_2020.flatten()]))
    unique_types = unique_types[unique_types != 0]  # 去除0值(通常表示无效值)

    print(f"土地利用类型: {unique_types}")

    # 初始化转移计数矩阵
    transition_count = defaultdict(lambda: defaultdict(int))
    from_count = defaultdict(int)

    # 确保两个数组形状相同
    assert data_2010.shape == data_2020.shape, "两个年份的数据形状不一致"

    # 遍历每个像素，统计转移情况
    rows, cols = data_2010.shape
    for i in range(rows):
        for j in range(cols):
            from_type = data_2010[i, j]
            to_type = data_2020[i, j]

            # 忽略0值
            if from_type != 0 and to_type != 0:
                transition_count[from_type][to_type] += 1
                from_count[from_type] += 1

    # 计算转移概率矩阵
    transition_prob = {}
    for from_type in unique_types:
        transition_prob[from_type] = {}
        for to_type in unique_types:
            if from_count[from_type] > 0:
                prob = transition_count[from_type][to_type] / from_count[from_type]
                transition_prob[from_type][to_type] = prob
            else:
                transition_prob[from_type][to_type] = 0.0

    return transition_prob, unique_types


def predict_2030(transition_prob, data_2020, unique_types):
    """
    使用马尔可夫链预测2030年的土地利用类型
    """
    # 计算2020年各类型的像素数量
    unique, counts = np.unique(data_2020[data_2020 != 0], return_counts=True)
    current_distribution = dict(zip(unique, counts))

    print("2020年各类型数量:")
    for land_type in unique_types:
        count = current_distribution.get(land_type, 0)
        print(f"类型 {land_type}: {count} 像素")

    # 预测2030年分布
    predicted_distribution = {}
    for from_type in unique_types:
        predicted_distribution[from_type] = 0
        for to_type in unique_types:
            prob = transition_prob.get(from_type, {}).get(to_type, 0)
            count = current_distribution.get(from_type, 0)
            predicted_distribution[from_type] += prob * count

    return predicted_distribution


def main():
    # TIFF文件路径
    tiff_path = r"F:\DataSource_MYRD_2010_30meter_20240618_2010_2020_17.tif"

    try:
        # 读取数据
        print("正在读取TIFF文件...")
        data_2010, data_2020, geotransform, projection = read_tiff_bands(tiff_path)
        print(f"2010年数据形状: {data_2010.shape}")
        print(f"2020年数据形状: {data_2020.shape}")

        # 计算转移矩阵
        print("\n正在计算转移矩阵...")
        transition_prob, unique_types = calculate_transition_matrix(data_2010, data_2020)

        # 显示转移概率矩阵
        print("\n转移概率矩阵:")
        df = pd.DataFrame(transition_prob).T
        print(df)

        # 预测2030年
        print("\n正在预测2030年...")
        predicted_2030 = predict_2030(transition_prob, data_2020, unique_types)

        # 输出结果
        print("\n预测结果 - 2030年各类型数量:")
        total_pixels = sum(predicted_2030.values())
        for land_type, count in predicted_2030.items():
            percentage = (count / total_pixels) * 100 if total_pixels > 0 else 0
            print(f"类型 {land_type}: {int(count)} 像素 ({percentage:.2f}%)")

        print(f"\n总像素数: {int(total_pixels)}")

    except Exception as e:
        print(f"发生错误: {e}")


if __name__ == "__main__":
    main()