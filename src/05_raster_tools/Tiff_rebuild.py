import numpy as np
import os
import re
from osgeo import gdal
from scipy.io import loadmat


def create_empty_tiff_like_reference(reference_tiff_path, output_path):
    """
    创建一个与参考TIFF文件具有相同尺寸和地理信息的单波段TIFF文件，填充值为-999

    Parameters:
    reference_tiff_path: 参考TIFF文件路径
    output_path: 输出TIFF文件路径
    """
    # 打开参考TIFF文件
    ref_dataset = gdal.Open(reference_tiff_path)
    if ref_dataset is None:
        raise FileNotFoundError(f"无法打开参考TIFF文件: {reference_tiff_path}")

    # 获取参考文件的尺寸和地理信息
    width = ref_dataset.RasterXSize
    height = ref_dataset.RasterYSize
    geo_transform = ref_dataset.GetGeoTransform()
    projection = ref_dataset.GetProjection()

    print(f"参考TIFF文件信息:")
    print(f"  尺寸: {width} x {height}")
    print(f"  地理变换参数: {geo_transform}")
    print(f"  投影信息: {projection}")

    # 创建新的TIFF文件
    driver = gdal.GetDriverByName('GTiff')
    dataset = driver.Create(output_path, width, height, 1, gdal.GDT_Float32)

    # 设置与参考文件相同的地理信息
    dataset.SetGeoTransform(geo_transform)
    dataset.SetProjection(projection)

    # 填充-999
    band = dataset.GetRasterBand(1)
    band.Fill(-999)
    band.SetNoDataValue(-999)

    # 关闭数据集
    dataset = None
    ref_dataset = None

    print(f"已创建空TIFF文件: {output_path}")


def parse_xy_from_filename(filename):
    """
    从文件名中解析x和y坐标

    Parameters:
    filename: 文件名，格式如 result_x_132_y_9240.mat

    Returns:
    x, y: 坐标值
    """
    pattern = r'result_x_(\d+)_y_(\d+)\.mat'
    match = re.search(pattern, filename)
    if match:
        x = int(match.group(1))
        y = int(match.group(2))
        return x, y
    return None, None


def fill_tiff_with_mat_data(tiff_path, mat_folder):
    """
    使用.mat文件中的result_map数据填充TIFF文件

    Parameters:
    tiff_path: TIFF文件路径
    mat_folder: 包含.mat文件的文件夹路径
    """
    # 打开TIFF文件用于更新
    dataset = gdal.Open(tiff_path, gdal.GA_Update)
    if dataset is None:
        raise FileNotFoundError(f"无法打开TIFF文件: {tiff_path}")

    band = dataset.GetRasterBand(1)

    # 获取所有.mat文件
    mat_files = [f for f in os.listdir(mat_folder) if f.endswith('.mat')]
    print(f"找到 {len(mat_files)} 个.mat文件")

    # 计数器，用于每处理10000次打印一次
    count = 0

    # 处理每个.mat文件
    for filename in mat_files:
        filepath = os.path.join(mat_folder, filename)

        # 解析文件名中的坐标
        x, y = parse_xy_from_filename(filename)
        if x is None or y is None:
            print(f"警告: 无法从文件名 {filename} 中解析坐标，跳过该文件")
            continue

        # 根据新规则，x和y坐标都需要加33
        x += 33
        y += 33

        try:
            # 加载.mat文件
            mat_data = loadmat(filepath)

            # 检查是否存在result_map键
            if 'result_map' not in mat_data:
                print(f"警告: 文件 {filename} 中未找到 'result_map' 键，跳过该文件")
                continue

            # 获取result_map数据
            result_map = mat_data['result_map']

            # 检查数据大小是否为33*33
            if result_map.shape != (33, 33):
                print(f"警告: 文件 {filename} 中的 result_map 大小不是 33*33: {result_map.shape}，跳过该文件")
                continue

            # 检查坐标是否在边界内
            if (x + 33 > dataset.RasterXSize) or (y + 33 > dataset.RasterYSize):
                print(f"警告: 文件 {filename} 的坐标({x}, {y})超出边界，跳过该文件")
                continue

            # 将数据写入TIFF文件
            band.WriteArray(result_map, x, y)

            count += 1
            # 每处理10000次打印一次
            if count % 10000 == 0:
                print(f"已处理 {count} 个.mat文件")

        except Exception as e:
            print(f"处理文件 {filename} 时出错: {str(e)}")

    # 刷新缓存
    band.FlushCache()

    # 关闭数据集
    dataset = None

    print(f"总共处理了 {count} 个.mat文件")


def main():
    # 定义路径
    reference_tiff_path = r'F:\DataSource_MYRD_2010_30meter_20240618_2010_2020_17.tif'
    output_tiff_path = r'F:\Code\Output\Data_predicted_2020_4.0.tif'
    mat_data_folder = r'F:\Result_3.0'

    # 创建与参考TIFF文件相同尺寸和地理信息的空TIFF文件
    create_empty_tiff_like_reference(reference_tiff_path, output_tiff_path)

    # 使用.mat文件中的数据填充TIFF文件
    fill_tiff_with_mat_data(output_tiff_path, mat_data_folder)

    print("处理完成!")


if __name__ == "__main__":
    main()