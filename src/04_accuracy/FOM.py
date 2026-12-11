import os

import numpy as np
from osgeo import gdal


def calculate_land_use_accuracy(base_path, ref_path, sim_path):
    """
    计算土地利用模拟精度指标（Kappa, FOM, Overall Accuracy）

    参数:
    base_path (str): 2010年真实土地利用图路径 (历史基准)
    ref_path (str): 2020年真实土地利用图路径 (参考数据)
    sim_path (str): 2020年模拟结果图路径

    返回:
    dict: 包含Kappa, FOM, Overall Accuracy的字典
    """
    # 检查文件是否存在
    for path in [base_path, ref_path, sim_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"文件不存在: {path}")

    # 打开GDAL数据集
    base_ds = gdal.Open(base_path)
    ref_ds = gdal.Open(ref_path)
    sim_ds = gdal.Open(sim_path)

    if not base_ds or not ref_ds or not sim_ds:
        raise RuntimeError("无法打开TIFF文件，请检查文件格式")

    # 获取波段数据
    base_band = base_ds.GetRasterBand(1)
    ref_band = ref_ds.GetRasterBand(1)
    sim_band = sim_ds.GetRasterBand(1)

    # 读取NoData值
    base_nodata = base_band.GetNoDataValue()
    ref_nodata = ref_band.GetNoDataValue()
    sim_nodata = sim_band.GetNoDataValue()

    # 读取数组数据
    base_arr = base_band.ReadAsArray()
    ref_arr = ref_band.ReadAsArray()
    sim_arr = sim_band.ReadAsArray()

    # 检查尺寸是否一致
    if base_arr.shape != ref_arr.shape or base_arr.shape != sim_arr.shape:
        raise ValueError("输入图像尺寸不一致，请确保所有TIFF文件具有相同尺寸")

    # 创建有效数据掩膜（排除NoData区域）
    mask = np.ones_like(base_arr, dtype=bool)
    if base_nodata is not None:
        mask &= (base_arr != base_nodata)
    if ref_nodata is not None:
        mask &= (ref_arr != ref_nodata)
    if sim_nodata is not None:
        mask &= (sim_arr != sim_nodata)

    # 应用掩膜
    base_valid = base_arr[mask]
    ref_valid = ref_arr[mask]
    sim_valid = sim_arr[mask]

    # 检查是否有有效数据
    if len(base_valid) == 0:
        raise ValueError("没有有效数据可用于计算精度")

    print(f"有效像元数量: {len(base_valid)}")

    # ================== 计算总体精度 (Overall Accuracy) ==================
    # 比较2020年真实数据与模拟结果
    correct_pixels = np.sum(ref_valid == sim_valid)
    overall_accuracy = correct_pixels / len(ref_valid)

    # ================== 计算Kappa系数 ==================
    # 创建混淆矩阵
    classes = [1, 2, 3, 4, 5, 7, 8, 9]  # 您指定的8个类别标签
    n_classes = len(classes)

    # 初始化混淆矩阵
    confusion_matrix = np.zeros((n_classes, n_classes), dtype=int)

    # 填充混淆矩阵
    for i, cls_true in enumerate(classes):
        for j, cls_pred in enumerate(classes):
            confusion_matrix[i, j] = np.sum(
                (ref_valid == cls_true) & (sim_valid == cls_pred)
            )

    # 计算Kappa
    total = len(ref_valid)
    p0 = np.sum(np.diag(confusion_matrix)) / total  # 观察一致率

    # 计算期望一致率
    pe = 0
    for i in range(n_classes):
        row_sum = np.sum(confusion_matrix[i, :])
        col_sum = np.sum(confusion_matrix[:, i])
        pe += (row_sum * col_sum) / (total * total)

    kappa = (p0 - pe) / (1 - pe) if (1 - pe) != 0 else 0

    # ================== 计算FOM (Figure of Merit) ==================
    # 1. 计算实际变化区域 (2010->2020真实变化)
    actual_change = (base_valid != ref_valid)

    # 2. 计算模拟变化区域 (2010->2020模拟变化)
    simulated_change = (base_valid != sim_valid)

    # 3. 计算FOM所需参数
    # C: 正确预测的变化像元 (实际变化且模拟也预测为变化)
    C = np.sum(np.logical_and(actual_change, simulated_change))

    # B: 漏预测的像元 (实际变化但模拟预测为未变化)
    B = np.sum(np.logical_and(actual_change, ~simulated_change))

    # A: 过预测的像元 (实际未变化但模拟预测为变化)
    A = np.sum(np.logical_and(~actual_change, simulated_change))

    # 4. 计算FOM
    denominator = A + B + C
    fom = C / denominator if denominator > 0 else 0

    # ================== 生成详细报告 ==================
    report = {
        "overall_accuracy": overall_accuracy,
        "kappa": kappa,
        "fom": fom,
        "change_statistics": {
            "actual_changes": np.sum(actual_change),
            "simulated_changes": np.sum(simulated_change),
            "correct_predictions": C,
            "missed_changes": B,
            "false_alarms": A,
            "total_valid_pixels": len(ref_valid)
        }
    }

    # 清理GDAL资源
    base_ds = ref_ds = sim_ds = None

    return report


def print_report(report):
    """打印格式化的精度报告"""
    print("\n" + "=" * 50)
    print("土地利用模拟精度评估报告")
    print("=" * 50)
    print(f"总体精度 (Overall Accuracy): {report['overall_accuracy']:.4f} ({report['overall_accuracy'] * 100:.2f}%)")
    print(f"Kappa系数: {report['kappa']:.4f}")
    print(f"FOM值: {report['fom']:.4f} ({report['fom'] * 100:.2f}%)")
    print("-" * 50)
    print("变化区域统计:")
    print(f"  实际变化像元数: {report['change_statistics']['actual_changes']}")
    print(f"  模拟变化像元数: {report['change_statistics']['simulated_changes']}")
    print(f"  正确预测的变化: {report['change_statistics']['correct_predictions']}")
    print(f"  漏预测的变化: {report['change_statistics']['missed_changes']}")
    print(f"  过预测的变化: {report['change_statistics']['false_alarms']}")
    print(f"  有效像元总数: {report['change_statistics']['total_valid_pixels']}")
    print("=" * 50)


# ====================== 使用示例 ======================
if __name__ == "__main__":
    # 设置您的文件路径
    base_path = "E:\\BaiduNetdiskDownload\\精度验证\\data_2010"  # 2010年真实土地利用图
    ref_path = "E:\\BaiduNetdiskDownload\\精度验证\\data_2020"  # 2020年真实土地利用图
    sim_path = "E:\\BaiduNetdiskDownload\\Data_predicted_2020_4.0.tif"  # 2020年模拟结果图

    try:
        # 计算精度指标
        report = calculate_land_use_accuracy(base_path, ref_path, sim_path)

        # 打印报告
        print_report(report)

        # 附加解释
        print("\n结果解释:")
        print("- 总体精度 > 0.80 通常表示良好模拟效果")
        print("- Kappa > 0.60 通常表示显著一致性")
        print("- FOM > 0.25 通常表示变化预测能力良好")
        print("- FOM 值越高，表示模型捕捉实际变化区域的能力越强")

    except Exception as e:
        print(f"计算过程中出错: {str(e)}")
        import traceback

        traceback.print_exc()