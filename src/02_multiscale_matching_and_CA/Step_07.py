import scipy.io as sio
import os
import numpy as np
from osgeo import gdal
from tqdm import tqdm

'调整1km的标签'
def process_mat_files(folder_path):
    """
    处理指定文件夹中的所有.mat文件
    :param folder_path: .mat文件所在的文件夹路径
    :return: 处理后的结果
    """
    # 获取文件夹中所有.mat文件
    mat_files = [f for f in os.listdir(folder_path) if f.endswith('.mat')]

    results = {}

    for mat_file in mat_files:
        file_path = os.path.join(folder_path, mat_file)
        # 加载.mat文件
        try:
            mat_data = sio.loadmat(file_path)

            # 提取adjusted_ratio键值
            if 'adjusted_ratio' in mat_data:
                adjusted_ratio = mat_data['adjusted_ratio']

                # 处理数据
                processed_data = adjust_ratio(adjusted_ratio)
                results[mat_file] = {
                    'original': adjusted_ratio,
                    'processed': processed_data
                }
            else:
                print(f"文件 {mat_file} 中未找到 'adjusted_ratio' 键")

        except Exception as e:
            print(f"处理文件 {mat_file} 时出错: {e}")

    return results


def adjust_ratio(data):
    """
    根据规则调整占比数据
    :param data: 包含标签和占比的数组，第一列是标签，第二列是占比
    :return: 调整后的数据
    """
    if len(data) == 0:
        return data

    # 复制数据以避免修改原始数据
    adjusted_data = np.copy(data)

    # 检查是否所有占比都为0
    ratios = adjusted_data[:, 1].astype(float)
    if np.all(ratios == 0):
        # 如果所有值都是0，则不处理
        return adjusted_data

    # 计算总和与差值
    total_ratio = np.sum(ratios)
    diff = 1.0 - total_ratio

    if diff != 0:  # 只有当总和不为1时才需要调整
        if len(adjusted_data) == 1:
            # 只有一个标签的情况
            adjusted_data[0, 1] = float(adjusted_data[0, 1]) + diff
        else:
            # 多个标签的情况
            # 找到占比最高的两个标签
            ratio_indices = np.argsort(ratios)[-2:]  # 获取最大两个的索引

            # 将差值的一半加到最高的两个标签上
            adjustment = diff / 2
            adjusted_data[ratio_indices[0], 1] = float(adjusted_data[ratio_indices[0], 1]) + adjustment

            if len(ratio_indices) > 1:  # 确保有第二个元素
                adjusted_data[ratio_indices[1], 1] = float(adjusted_data[ratio_indices[1], 1]) + adjustment

    return adjusted_data


def save_results(results, output_folder):
    """
    保存处理后的结果到新的.mat文件
    :param results: 处理结果
    :param output_folder: 输出文件夹路径
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for filename, data in results.items():
        output_path = os.path.join(output_folder, filename)
        # 保存处理后的数据
        sio.savemat(output_path, {'adjusted_ratio': data['processed']})
        print(f"已保存处理后的文件: {output_path}")


def create_tiff_from_adjusted_ratios():
    """
    读取调整后的占比，然后保存为一个八个波段的TIFF数据
    步长改为33，创建33*33的块数据，提取99*99最中心的33*33的块
    基于参考TIFF图像的尺寸和坐标系创建输出TIFF
    """
    # 定义输入路径
    input_dir = r'F:\Data\application_adjusted_processed'
    reference_tiff_path = r'F:\DataSource_MYRD_2010_30meter_20240618_2010_2020_17.tif'

    # 获取所有.mat文件
    mat_files = [f for f in os.listdir(input_dir) if f.endswith('.mat')]
    print(f"找到 {len(mat_files)} 个处理后的 .mat 文件")

    # 读取参考TIFF的尺寸和坐标系信息
    print("正在读取参考TIFF图像信息...")
    ref_dataset = gdal.Open(reference_tiff_path)
    if ref_dataset is None:
        print("无法打开参考TIFF文件")
        return

    width = ref_dataset.RasterXSize
    height = ref_dataset.RasterYSize
    geo_transform = ref_dataset.GetGeoTransform()
    projection = ref_dataset.GetProjection()

    print(f"参考图像尺寸: {width} x {height}")
    print(f"地理变换参数: {geo_transform}")

    ref_dataset = None  # 关闭数据集

    # 创建TIFF文件但不立即分配整个数组内存
    output_tiff_path = r'F:\Data\adjusted_ratios_output.tif'
    print(f"正在创建TIFF文件到: {output_tiff_path}")

    # 初始化8个波段的图像数据（假设标签为1-8）
    num_bands = 8

    # 创建GDAL数据集
    driver = gdal.GetDriverByName('GTiff')
    dataset = driver.Create(output_tiff_path, width, height, num_bands, gdal.GDT_Float32)

    # 设置地理变换和投影信息
    dataset.SetGeoTransform(geo_transform)
    dataset.SetProjection(projection)

    # 为每个波段设置描述
    for band_idx in range(num_bands):
        band = dataset.GetRasterBand(band_idx + 1)
        band.SetDescription(f'Label_{band_idx + 1}')
        # 初始化为0
        band.Fill(0)

    # 分块处理每个.mat文件并直接写入TIFF
    print("开始构建TIFF图像...")
    for filename in tqdm(mat_files, desc="处理文件"):
        file_path = os.path.join(input_dir, filename)

        # 读取.mat文件
        mat_data = sio.loadmat(file_path)

        # 获取调整后的占比数据
        adjusted_ratio_array = mat_data['adjusted_ratio']

        # 从文件名中提取坐标
        parts = filename.split('_')
        try:
            x_idx = parts.index('x')
            y_idx = parts.index('y')
            x = int(parts[x_idx + 1])
            y = int(parts[y_idx + 1].split('.')[0])
        except (ValueError, IndexError):
            print(f"无法解析文件名坐标: {filename}")
            continue

        # 创建99x99的块数据
        patch_data = np.zeros((99, 99, num_bands), dtype=np.float32)

        # 填充各个波段的数据
        for item in adjusted_ratio_array:
            label = int(item[0])
            ratio_value = float(item[1])
            if 1 <= label <= num_bands:
                # 将比例值填充到对应波段
                patch_data[:, :, label - 1] = ratio_value

        # 提取中心33x33区域
        center_patch_data = patch_data[33:66, 33:66, :]  # 提取中心33x33区域

        # 计算在新TIFF中的位置（基于步长33）
        new_x = x // 3  # 原来每99步进，现在变为每33步进
        new_y = y // 3  # 原来每99步进，现在变为每33步进

        # 确保不会超出图像边界
        if new_x + 33 <= width and new_y + 33 <= height:
            # 将块数据写入到TIFF文件的正确位置
            # 写入各个波段
            for band_idx in range(num_bands):
                band = dataset.GetRasterBand(band_idx + 1)
                band.WriteArray(
                    center_patch_data[:, :, band_idx],
                    xoff=new_x,
                    yoff=new_y
                )
        else:
            print(f"警告：文件 {filename} 的位置 ({new_x}, {new_y}) 超出图像边界")

    # 关闭数据集
    dataset = None
    print("TIFF文件保存完成!")


# 主程序
if __name__ == "__main__":
    # 指定.mat文件所在的文件夹
    input_folder = r"F:\Data\application_adjusted"

    # # 处理.mat文件
    # results = process_mat_files(input_folder)
    #
    # # 显示处理结果
    # for filename, data in results.items():
    #     print(f"\n文件: {filename}")
    #     print("原始数据:")
    #     print(data['original'])
    #     print("处理后数据:")
    #     print(data['processed'])
    #     print(f"原始总和: {np.sum(data['original'][:, 1].astype(float))}")
    #     print(f"处理后总和: {np.sum(data['processed'][:, 1].astype(float))}")
    #
    # # 保存处理后的文件
    # output_folder = r"F:\Data\1km"
    # save_results(results, output_folder)
    # print("\n所有文件处理完成！")

    # 创建TIFF文件
    create_tiff_from_adjusted_ratios()