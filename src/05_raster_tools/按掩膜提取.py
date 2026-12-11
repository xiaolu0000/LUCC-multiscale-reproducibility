import arcpy
from arcpy import env
from arcpy.sa import *
import os

# 设置工作空间环境
arcpy.env.workspace = r"E:\Arcgis_pro_project\MyProject\MyProject.gdb"
arcpy.env.overwriteOutput = True

# 输入栅格文件路径
raster_2970_path = r'E:\BaiduNetdiskDownload\DataSource_MYRD_2970meter.tif'
raster_990_path = r'E:\BaiduNetdiskDownload\DataSource_MYRD_990meter.tif'

# 掩膜要素路径 (con_rasterca作为提取范围)
mask_feature = r'E:\BaiduNetdiskDownload\Data_predicted_2020_4.0.tif'

# 输出文件路径
output_2970_path = r'E:\BaiduNetdiskDownload\DataSource_MYRD_2970meter_masked.tif'
output_990_path = r'E:\BaiduNetdiskDownload\DataSource_MYRD_990meter_masked.tif'


def extract_multiband_by_mask(input_raster_path, mask_feature, output_path):
    """
    对多波段栅格数据按掩膜进行提取

    参数:
    input_raster_path: 输入的多波段栅格文件路径
    mask_feature: 掩膜要素路径
    output_path: 输出文件路径
    """

    try:
        # 检查输入栅格是否存在
        if not arcpy.Exists(input_raster_path):
            print(f"输入栅格文件不存在: {input_raster_path}")
            return False

        # 检查掩膜要素是否存在
        if not arcpy.Exists(mask_feature):
            print(f"掩膜要素不存在: {mask_feature}")
            return False

        # 直接对整个多波段栅格进行掩膜提取
        print("正在处理多波段栅格数据...")
        masked_raster = ExtractByMask(input_raster_path, mask_feature)

        # 保存结果
        masked_raster.save(output_path)

        print(f"掩膜提取完成，结果保存至: {output_path}")
        return True

    except Exception as e:
        print(f"处理过程中出现错误: {str(e)}")
        return False


# 处理 2970 米分辨率的栅格数据
print("开始处理 2970 米分辨率栅格数据...")
extract_multiband_by_mask(raster_2970_path, mask_feature, output_2970_path)

# 处理 990 米分辨率的栅格数据
print("开始处理 990 米分辨率栅格数据...")
extract_multiband_by_mask(raster_990_path, mask_feature, output_990_path)

print("所有处理完成！")