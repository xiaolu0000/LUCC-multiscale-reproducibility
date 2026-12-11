# -*- coding: utf-8 -*-
'CA预测部分'
import sys
import datetime
from time import time
import numpy as np
import rasterio
import rasterio.shutil
import cupy as cp
import scipy.io as sio
import os
import re
from multiprocessing import Pool, cpu_count
from functools import partial

cp.random.seed(100)


def count_neighbour_vectorize(img, moor_radius=3, weight_of_neighbour=[0.5, 0.4, 0.4, 0.4, 0.5, 0.5, 1],
                              land_use_count=7):
    '''
    使用向量化方法计算每个像元周围不同土地利用类型像元的数量

    Parameters:
    -------------------
    img: cupy array
        土地利用数组
    moor_radius: int
        邻域半径大小
    weight_of_neighbour: array
        每种土地利用类型的邻域权重
    land_use_count: int
        土地利用类型数量


    Returns:
    ------------------

    返回一个ndarray
    result[:,:,land_type] 表示土地利用类型k的邻域概率

    '''

    dead_span = moor_radius // 2
    new_m = img.shape[0] + (dead_span * 2)
    new_n = img.shape[1] + (dead_span * 2)

    neighbour_img_list = []
    for index in range(land_use_count):
        land_type = index + 1

        landuse_img = cp.zeros((new_m, new_n), dtype=cp.int8)
        landuse_img[dead_span:-dead_span, dead_span:-dead_span] = (img == land_type).astype(cp.int8)

        neighbour_img = cp.zeros(img.shape, dtype=cp.float16)
        for row in range(0, moor_radius):
            for col in range(0, moor_radius):
                if row == dead_span and col == dead_span:
                    continue
                row_end = new_m - (moor_radius - 1 - row)
                col_end = new_n - (moor_radius - 1 - col)
                neighbour_img += landuse_img[row:row_end, col:col_end]

        neighbour_img = neighbour_img / (moor_radius * moor_radius - 1) * weight_of_neighbour[index]
        neighbour_img_list.append(neighbour_img)

    neighbour_img = cp.stack(neighbour_img_list, axis=2)
    return neighbour_img


def read_img(img_path, data_type='landuse'):
    '''
    读取.mat或tiff图像

    Parameters:
    -------------------
    img_path: str
        图像路径
    data_type: str
        数据类型: 'landuse' 表示土地利用数据, 'prob' 表示概率数据

    Returns:
    -----------------
    band: ndarray
        图像ndarray
    con：ndarray
        有效数据ndarray
    '''
    if img_path.endswith('.mat'):
        # 读取.mat文件
        mat_data = sio.loadmat(img_path)

        if data_type == 'landuse' and 'middle_map' in mat_data:
            # 读取middle_map数据的倒数第二个波段作为土地利用数据
            middle_map = mat_data['middle_map']
            # 获取倒数第二个波段（索引为-2）
            band_data = middle_map[:, :, -2] if middle_map.ndim == 3 else middle_map
            band = cp.asarray(band_data, dtype=cp.uint8)
            con = cp.ones((band.shape[0], band.shape[1]), dtype=cp.bool_)
            return band, con

        elif data_type == 'prob' and 'prob_map' in mat_data:
            # 读取prob_map数据作为概率图
            prob_map = mat_data['prob_map']
            band = cp.asarray(prob_map, dtype=cp.float16)
            con = cp.ones((band.shape[0], band.shape[1]), dtype=cp.bool_)
            return band, con

        else:
            # 默认处理
            for key in mat_data:
                if not key.startswith('__') and isinstance(mat_data[key], np.ndarray):
                    data = mat_data[key]
                    if data.ndim >= 2:
                        if data.ndim == 2:
                            band = cp.asarray(data, dtype=cp.uint8)
                        else:
                            band = cp.asarray(data, dtype=cp.float16)
                        con = cp.ones((band.shape[0], band.shape[1]), dtype=cp.bool_)
                        return band, con
    else:
        # 原有的tiff文件读取逻辑
        with rasterio.open(img_path) as dst:
            count = dst.count
            width = dst.width
            height = dst.height
            if count == 1:
                band = cp.asarray(dst.read(1), dtype=cp.uint8)
                nodata = dst.nodata
                con = (band != nodata)
                return band, con
            else:
                band_list = []
                con = None
                nodata = dst.nodata
                for idx in range(count):
                    band = cp.asarray(dst.read(idx + 1), dtype=cp.float16)
                    band_list.append(band)
                    if idx == 0:
                        con = (band != nodata)
                    else:
                        con &= (band != nodata)
                band = cp.stack(band_list, axis=2)
                return band, con


def read_goal_list(goal_path):
    '''
    从.mat文件中读取corrected_count键获取目标数量列表

    Parameters:
    -------------------
    goal_path: str
        .mat文件路径

    Returns:
    -----------------
    goal_list: cupy array
        目标数量列表，包含标签1、2、3、4、5、7、8的数量
    '''
    # 初始化为0的数组
    goal_list = cp.array([0, 0, 0, 0, 0, 0, 0], dtype=cp.int32)

    # 需要的标签列表（注意：标签7和8对应数组的索引5和6）
    required_labels = [1, 2, 3, 4, 5, 7, 8]

    # 读取.mat文件
    mat_data = sio.loadmat(goal_path)

    # 检查是否存在corrected_count键
    if 'corrected_count' in mat_data:
        corrected_count = mat_data['corrected_count']
        # corrected_count应该是Nx2的数组，第一列是标签，第二列是数量
        for i in range(corrected_count.shape[0]):
            label = int(corrected_count[i, 0])
            count = int(corrected_count[i, 1])
            # 如果标签是我们需要的，就将其添加到goal_list中
            if label in required_labels:
                # 标签1-5对应索引0-4，标签7对应索引5，标签8对应索引6
                if label <= 5:
                    goal_list[label - 1] = count
                elif label == 7:
                    goal_list[5] = count
                elif label == 8:
                    goal_list[6] = count

    return goal_list


def change_effect_of_inertia(cur_diff_list, pre_diff_list, accelerate_rate=0.1, effect_of_inertia=None):
    '''
    改变每种土地利用类型的惯性系数

    Parameters:
    ---------------------
    cur_diff_list: list
        goal - cur
    pre_diff_list: list
        goal - pre
    accelerate_rate: float
        加速度率
    effect_of_inertia: cupy array
        惯性系数数组
    '''

    for idx in range(len(cur_diff_list)):
        cur_diff = float(cur_diff_list[idx])
        pre_diff = float(pre_diff_list[idx])

        if abs(cur_diff) < abs(pre_diff):
            adj_rate = cur_diff / pre_diff + accelerate_rate
            if adj_rate > 1:
                if cur_diff < 0:
                    effect_of_inertia[idx] /= adj_rate
                elif cur_diff > 0:
                    effect_of_inertia[idx] *= adj_rate

        elif cur_diff < pre_diff < 0:
            effect_of_inertia[idx] *= (pre_diff / cur_diff)
        elif cur_diff > pre_diff > 0:
            effect_of_inertia[idx] *= (cur_diff / pre_diff)


def count_land_use(img, landuse_count=7):
    '''
    返回每种土地利用类型的数量

    Parameters:
    ------------------
    img: ndarray
        土地利用图像
    landuse_count: int
        土地利用类型数量
    '''

    land_use_count_list = []
    for idx in range(landuse_count):
        landuse = idx + 1
        land_use_count_list.append(int(cp.count_nonzero(img == landuse)))
    return cp.array(land_use_count_list)


# CHANGE_COST = cp.array([
#     [0.9, 0.6, 0.2, 0.2, 0.7, 0.8, 0.3],
#     [0.5, 0.9, 0.2, 0.2, 0.4, 0.7, 0.8],
#     [0.5, 0.4, 0.9, 0.3, 0.4, 0.75, 0.85],
#     [0.5, 0.4, 0.4, 0.9, 0.4, 0.75, 0.85],
#     [0, 0, 0, 0, 1, 0, 0], #
#     [0.4, 0.5, 0.4, 0.3, 0.6, 0.9, 0.2],
#     [0, 0, 0, 0, 0, 0, 1],#
# ], dtype=cp.float16)

CHANGE_COST = cp.array([
    [1, 1, 1, 1, 0, 1, 1],
    [1, 1, 1, 1, 0, 1, 1],
    [1, 1, 1, 1, 0, 1, 1],
    [1, 1, 1, 1, 0, 1, 1],
    [0, 0, 0, 0, 1, 0, 0],
    [1, 1, 1, 1, 0, 1, 1],
    [0, 0, 0, 0, 0, 0, 1],
], dtype=cp.float16)


def get_change_cost_and_inertia_mtx(img_begin, effect_of_inertia):
    img_cost_all = cp.zeros((img_begin.shape[0], img_begin.shape[1], 7), dtype=cp.float16)
    for from_land_idx in range(7):  #
        con = (img_begin == (from_land_idx + 1))
        to_cost_list = CHANGE_COST[from_land_idx]
        img_cost_list = []
        for to_idx, to_cost in enumerate(to_cost_list):
            img_cost = cp.zeros((img_begin.shape[0], img_begin.shape[1]), dtype=cp.float16)
            img_cost[con] = to_cost
            if from_land_idx == to_idx:
                img_cost[con] *= effect_of_inertia[from_land_idx]
            img_cost_list.append(img_cost)
        img_cost = cp.stack(img_cost_list, axis=2)
        img_cost_all += img_cost

    return img_cost_all


def write_img(img, out_filename, dst_filename):
    '''
    写入.mat或tiff图像

    img: ndarray
        土地利用数组
    filename: str
        图像的文件名
    dst_filename: str
        参考图像的文件名(为了获取文件格式信息)
    '''
    if out_filename.endswith('.mat'):
        # 写入.mat文件
        # 确保输出目录存在
        output_dir = os.path.dirname(out_filename)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)

        mat_dict = {'result_map': cp.asnumpy(img)}
        sio.savemat(out_filename, mat_dict)
    else:
        # 原有的tiff文件写入逻辑
        with rasterio.open(dst_filename) as dst:
            profile = dst.profile

        if rasterio.shutil.exists(out_filename):
            rasterio.shutil.delete(out_filename)

        with rasterio.open(out_filename, 'w', **profile) as dst:
            dst.write(img, 1)


def extract_identifier(filename):
    '''
    从文件名中提取标识符（编号和坐标）

    Parameters:
    -------------------
    filename: str
        文件名

    Returns:
    -----------------
    identifier: str
        标识符（编号_x_y坐标）
    '''
    # 使用更通用的正则表达式匹配坐标部分
    # 匹配如: x_15774_y_4026 这样的坐标格式
    match = re.search(r'x_(\d+)_y_(\d+)', filename)
    if match:
        # 返回坐标部分作为标识符
        x_coord = match.group(1)
        y_coord = match.group(2)
        identifier = f"x_{x_coord}_y_{y_coord}"
        return identifier
    return None


def find_matching_files(data_dir, prob_dir, verbose=False):
    '''
    查找匹配的文件对

    Parameters:
    -------------------
    data_dir: str
        数据文件目录
    prob_dir: str
        概率文件目录
    verbose: bool
        是否打印详细信息

    Returns:
    -----------------
    file_pairs: list
        匹配的文件对列表
    '''
    # 获取数据文件，以坐标为键
    data_files = {}
    if verbose:
        print("扫描数据文件...")
    for file in os.listdir(data_dir):
        if file.endswith('.mat'):
            identifier = extract_identifier(file)
            if identifier:
                data_files[identifier] = os.path.join(data_dir, file)
                if verbose:
                    print(f"数据文件: {file} -> 坐标标识符: {identifier}")

    # 获取概率文件并匹配
    file_pairs = []
    if verbose:
        print("扫描概率文件并匹配...")
    for file in os.listdir(prob_dir):
        if file.endswith('.mat'):
            identifier = extract_identifier(file)
            if identifier:
                if verbose:
                    print(f"概率文件: {file} -> 坐标标识符: {identifier}")
                if identifier in data_files:
                    file_pairs.append({
                        'identifier': identifier,
                        'data_file': data_files[identifier],
                        'prob_file': os.path.join(prob_dir, file)
                    })
                    if verbose:
                        print(f"匹配成功: {identifier}")
                elif verbose:
                    print(f"未找到匹配的数据文件: {identifier}")

    return file_pairs

def process_single_file_pair(pair, number_of_iter=100, neighrbour_radius=7, output_dir=r'F:\Result'):
    '''
    处理单个文件对

    Parameters:
    -------------------
    pair: dict
        包含identifier、data_file和prob_file的字典
    number_of_iter: int
        迭代次数
    neighrbour_radius: int
        邻域半径
    output_dir: str
        输出目录

    Returns:
    -----------------
    identifier: str
        处理的标识符
    '''
    identifier = pair['identifier']
    data_file = pair['data_file']
    prob_file = pair['prob_file']

    # 构造输出文件名
    out_filename = os.path.join(output_dir, f'result_{identifier}.mat')

    # 如果输出文件已存在，则跳过
    if os.path.exists(out_filename):
        print(f"跳过 {identifier} - 结果文件已存在")
        return identifier

    # 执行主要处理逻辑
    try:
        print(f"开始处理: {identifier}")
        main_single(
            begin_img_path=prob_file,
            p_path=prob_file,
            number_of_iter=number_of_iter,
            goal_list_path=data_file,
            out_filename=out_filename,
            dst_filename=prob_file,
            neighrbour_radius=neighrbour_radius
        )
        print(f"完成处理: {identifier}")
        return identifier
    except Exception as e:
        print(f"处理 {identifier} 时出错: {str(e)}")
        return None


def main_single(begin_img_path='../data/2000.tif', p_path='../data/p.tif', number_of_iter=50,
                goal_list_path='', out_filename='../output/re3.tif',
                dst_filename='../data/2000.tif',
                neighrbour_radius=5):
    '''
    单个文件处理的主要函数（优化版本）
    '''
    # 为每个进程初始化CUDA上下文
    cp.cuda.Device(0).use()

    effect_of_inertia = cp.array([1, 1, 1, 1, 1, 1, 1], dtype=cp.float16)

    # 读取土地利用数据（倒数第二个波段）
    img_begin, con1 = read_img(begin_img_path, data_type='landuse')

    # 读取概率数据（7个波段）
    img_possibility_of_occurence, con2 = read_img(p_path, data_type='prob')

    valid_con = con1 & con2

    del con1, con2

    land_use_count_begin = count_land_use(img_begin)
    land_use_count_cur = land_use_count_begin.copy()
    land_use_count_pre = land_use_count_begin.copy()

    # 从.mat文件读取目标列表
    if goal_list_path and goal_list_path.endswith('.mat'):
        land_use_count_goal = read_goal_list(goal_list_path)
    else:
        # 默认目标列表
        land_use_count_goal = cp.array([1340450, 2976920, 96875, 420815, 609349, 1886, 0])

    for iter_idx in range(number_of_iter):
        land_use_count_cur = count_land_use(img_begin)  # 每种土地利用类型的当前像素数

        cur_diff_list = land_use_count_goal - land_use_count_cur  # t-1 diff
        pre_diff_list = land_use_count_goal - land_use_count_pre  # t-2 diff
        change_effect_of_inertia(cur_diff_list, pre_diff_list, effect_of_inertia=effect_of_inertia)
        land_use_count_pre = land_use_count_cur.copy()

        if cp.all(land_use_count_cur == land_use_count_goal):
            break
        if cp.sum(cp.abs((land_use_count_cur - land_use_count_pre))) == 0 and iter_idx > 50:
            break

        img_tmp = img_begin.copy()

        # 邻域概率
        img_neighbour = count_neighbour_vectorize(img_begin, moor_radius=neighrbour_radius)

        # 转换成本和惯性
        img_cost_inertia = get_change_cost_and_inertia_mtx(img_begin, effect_of_inertia)

        possibility_of_change_mtx = img_neighbour * img_possibility_of_occurence * img_cost_inertia
        possibility_of_change_mtx = possibility_of_change_mtx / cp.sum(possibility_of_change_mtx, axis=2, keepdims=True)

        roulette_r = (cp.cumsum(possibility_of_change_mtx, axis=2) > cp.random.uniform(
            size=(possibility_of_change_mtx.shape[0], possibility_of_change_mtx.shape[1], 1), dtype=cp.float32)).astype(
            cp.int8)  # 获得轮盘结果
        roulette_r = (7 - cp.sum(roulette_r, axis=2)) + 1

        # 保存更改
        land_type_list_1 = cp.arange(1, 8)
        cp.random.shuffle(land_type_list_1)

        land_type_list_2 = cp.arange(1, 8)
        cp.random.shuffle(land_type_list_2)

        for old_land_type in land_type_list_1:
            for new_land_type in land_type_list_2:
                if old_land_type == new_land_type:
                    continue

                old_begin_count = land_use_count_begin[old_land_type - 1]
                old_goal_count = land_use_count_goal[old_land_type - 1]
                old_cur_count = land_use_count_cur[old_land_type - 1]

                new_begin_count = land_use_count_begin[new_land_type - 1]
                new_goal_count = land_use_count_goal[new_land_type - 1]
                new_cur_count = land_use_count_cur[new_land_type - 1]

                if iter_idx > 10:
                    if old_cur_count <= old_goal_count:
                        continue
                    if new_cur_count >= new_goal_count:
                        continue

                if (old_begin_count >= old_goal_count) and (old_cur_count <= old_goal_count):
                    effect_of_inertia[old_land_type - 1] = 1
                    continue
                if (new_begin_count <= new_goal_count) and (new_cur_count >= new_goal_count):
                    effect_of_inertia[new_land_type - 1] = 1
                    continue

                con4 = img_possibility_of_occurence[:, :, new_land_type - 1] > (
                        (cp.random.rand() + 1 / 4.0 + 0.1) / (iter_idx + 1))  #
                con5 = roulette_r == new_land_type  #
                con6 = img_begin == old_land_type  #

                con_all = valid_con & con4 & con5 & con6
                del con4, con5, con6

                new_p_list = img_possibility_of_occurence[:, :, new_land_type - 1][con_all]

                limit_cnt = 100000
                if new_p_list.size > limit_cnt:
                    new_p_list.astype(cp.float32).sort()
                    con7 = img_possibility_of_occurence[:, :, new_land_type - 1] > new_p_list[limit_cnt - 1]
                    con_all = con_all & con7

                count_of_change = cp.count_nonzero(con_all)

                old_tmp_count = old_cur_count - count_of_change  #
                new_tmp_count = new_cur_count + count_of_change  #

                if ((old_begin_count >= old_goal_count) and (old_tmp_count < old_goal_count)) or \
                        ((new_begin_count <= new_goal_count) and (new_tmp_count > new_goal_count)):
                    diff_old = old_cur_count - old_goal_count
                    diff_new = new_goal_count - new_cur_count

                    count_of_change_adj = min(diff_old, diff_new)
                    diff_count_of_change = count_of_change - count_of_change_adj

                    row_list, col_list = cp.where(con_all)
                    randomize = cp.arange(len(row_list))
                    cp.random.shuffle(randomize)
                    randomize = randomize[:diff_count_of_change]
                    row_list_adj = row_list[randomize]
                    col_list_adj = col_list[randomize]

                    con_all[row_list_adj, col_list_adj] = False

                adj_count_of_change = cp.count_nonzero(con_all)

                land_use_count_cur[old_land_type - 1] -= adj_count_of_change
                land_use_count_cur[new_land_type - 1] += adj_count_of_change

                img_tmp[con_all] = new_land_type

        img_begin = img_tmp

        del roulette_r, img_neighbour, img_cost_inertia, possibility_of_change_mtx

    write_img(cp.asnumpy(img_begin), out_filename, dst_filename)


def main(begin_img_path='../data/2000.tif', p_path='../data/p.tif', number_of_iter=50,
         goal_list_path='', out_filename='../output/re3.tif',
         dst_filename='../data/2000.tif',
         neighrbour_radius=5):
    global EFFECT_OF_INERTIA
    EFFECT_OF_INERTIA = cp.array([1, 1, 1, 1, 1, 1, 1], dtype=cp.float16)

    # 读取土地利用数据（倒数第二个波段）
    img_begin, con1 = read_img(begin_img_path, data_type='landuse')

    # 读取概率数据（7个波段）
    img_possibility_of_occurence, con2 = read_img(p_path, data_type='prob')

    valid_con = con1 & con2

    del con1, con2

    land_use_count_begin = count_land_use(img_begin)
    land_use_count_cur = land_use_count_begin.copy()
    land_use_count_pre = land_use_count_begin.copy()

    # 从.mat文件读取目标列表
    if goal_list_path and goal_list_path.endswith('.mat'):
        land_use_count_goal = read_goal_list(goal_list_path)
    else:
        # 默认目标列表
        land_use_count_goal = cp.array([1340450, 2976920, 96875, 420815, 609349, 1886, 0])

    ca_tick = time()

    n_time_all = 0
    c_time_all = 0
    r_time_all = 0
    iter_cnt = 0
    begin_tick = time()
    for iter_idx in range(number_of_iter):

        # mempool.free_all_blocks()
        # pinned_mempool.free_all_blocks()

        land_use_count_cur = count_land_use(img_begin)  # 每种土地利用类型的当前像素数

        cur_diff_list = land_use_count_goal - land_use_count_cur  # t-1 diff
        pre_diff_list = land_use_count_goal - land_use_count_pre  # t-2 diff
        change_effect_of_inertia(cur_diff_list, pre_diff_list)
        land_use_count_pre = land_use_count_cur.copy()

        print('{0}: '.format(iter_idx), land_use_count_cur)  #

        if cp.all(land_use_count_cur == land_use_count_goal):
            break
        if cp.sum(cp.abs((land_use_count_cur - land_use_count_pre))) == 0 and iter_idx > 50:
            break

        img_tmp = img_begin.copy()

        tick = time()
        # 邻域概率
        img_neighbour = count_neighbour_vectorize(img_begin, moor_radius=neighrbour_radius)
        n_time = time() - tick
        n_time_all += n_time
        print('neighbour-', n_time)
        # 转换成本和惯性

        tick = time()
        img_cost_inertia = get_change_cost_and_inertia_mtx(img_begin)
        c_time = time() - tick
        c_time_all += c_time
        print('cost-', c_time)

        tick = time()

        possibility_of_change_mtx = img_neighbour * img_possibility_of_occurence * img_cost_inertia

        possibility_of_change_mtx = possibility_of_change_mtx / cp.sum(possibility_of_change_mtx, axis=2, keepdims=True)

        roulette_r = (cp.cumsum(possibility_of_change_mtx, axis=2) > cp.random.uniform(
            size=(possibility_of_change_mtx.shape[0], possibility_of_change_mtx.shape[1], 1), dtype=cp.float32)).astype(
            cp.int8)  # 获得轮盘结果
        roulette_r = (7 - cp.sum(roulette_r, axis=2)) + 1

        r_time = time() - tick
        r_time_all += r_time
        print('roulette-', r_time)

        # 保存更改
        land_type_list_1 = cp.arange(1, 8)
        cp.random.shuffle(land_type_list_1)

        land_type_list_2 = cp.arange(1, 8)
        cp.random.shuffle(land_type_list_2)

        for old_land_type in land_type_list_1:
            for new_land_type in land_type_list_2:

                if old_land_type == new_land_type:
                    continue

                old_begin_count = land_use_count_begin[old_land_type - 1]
                old_goal_count = land_use_count_goal[old_land_type - 1]
                old_cur_count = land_use_count_cur[old_land_type - 1]

                new_begin_count = land_use_count_begin[new_land_type - 1]
                new_goal_count = land_use_count_goal[new_land_type - 1]
                new_cur_count = land_use_count_cur[new_land_type - 1]

                if iter_idx > 10:
                    if old_cur_count <= old_goal_count:
                        continue
                    if new_cur_count >= new_goal_count:
                        continue

                if (old_begin_count >= old_goal_count) and (old_cur_count <= old_goal_count):
                    EFFECT_OF_INERTIA[old_land_type - 1] = 1
                    continue
                if (new_begin_count <= new_goal_count) and (new_cur_count >= new_goal_count):
                    EFFECT_OF_INERTIA[new_land_type - 1] = 1
                    continue

                con4 = img_possibility_of_occurence[:, :, new_land_type - 1] > (
                        (cp.random.rand() + 1 / 4.0 + 0.1) / (iter_idx + 1))  #
                con5 = roulette_r == new_land_type  #
                con6 = img_begin == old_land_type  #

                con_all = valid_con & con4 & con5 & con6
                del con4, con5, con6

                new_p_list = img_possibility_of_occurence[:, :, new_land_type - 1][con_all]

                limit_cnt = 100000
                if new_p_list.size > limit_cnt:
                    new_p_list.astype(cp.float32).sort()
                    con7 = img_possibility_of_occurence[:, :, new_land_type - 1] > new_p_list[limit_cnt - 1]
                    con_all = con_all & con7

                count_of_change = cp.count_nonzero(con_all)

                old_tmp_count = old_cur_count - count_of_change  #
                new_tmp_count = new_cur_count + count_of_change  #

                if ((old_begin_count >= old_goal_count) and (old_tmp_count < old_goal_count)) or \
                        ((new_begin_count <= new_goal_count) and (new_tmp_count > new_goal_count)):
                    diff_old = old_cur_count - old_goal_count
                    diff_new = new_goal_count - new_cur_count

                    count_of_change_adj = min(diff_old, diff_new)
                    diff_count_of_change = count_of_change - count_of_change_adj

                    row_list, col_list = cp.where(con_all)
                    randomize = cp.arange(len(row_list))
                    cp.random.shuffle(randomize)
                    randomize = randomize[:diff_count_of_change]
                    row_list_adj = row_list[randomize]
                    col_list_adj = col_list[randomize]

                    con_all[row_list_adj, col_list_adj] = False

                adj_count_of_change = cp.count_nonzero(con_all)

                land_use_count_cur[old_land_type - 1] -= adj_count_of_change
                land_use_count_cur[new_land_type - 1] += adj_count_of_change

                img_tmp[con_all] = new_land_type

        img_begin = img_tmp

        del roulette_r, img_neighbour, img_cost_inertia, possibility_of_change_mtx
        print('ca time', time() - ca_tick)
        iter_cnt += 1

    print('n_time: ', n_time_all)
    print('c_time: ', c_time_all)
    print('r_time: ', r_time_all)

    write_img(cp.asnumpy(img_begin), out_filename, dst_filename)

def batch_process(data_dir=r'F:\Data\application_adjusted_processed',
                  prob_dir=r'F:\prob\train_prob_updated',
                  output_dir=r'F:\Result',
                  number_of_iter=100,
                  neighrbour_radius=7,
                  max_workers=4):
    '''
    批量处理文件 (为RTX 3080优化)

    Parameters:
    -------------------
    data_dir: str
        数据文件目录
    prob_dir: str
        概率文件目录
    output_dir: str
        输出文件目录
    number_of_iter: int
        迭代次数
    neighrbour_radius: int
        邻域半径
    max_workers: int
        最大工作进程数，RTX 3080建议设置为2
    '''
    # 查找匹配的文件对
    file_pairs = find_matching_files(data_dir, prob_dir, verbose=False)

    print(f"找到 {len(file_pairs)} 对匹配的文件")

    # 创建输出目录
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 过滤掉已经处理过的文件
    remaining_pairs = []
    for pair in file_pairs:
        identifier = pair['identifier']
        out_filename = os.path.join(output_dir, f'result_{identifier}.mat')
        if not os.path.exists(out_filename):
            remaining_pairs.append(pair)
        else:
            print(f"跳过 {identifier} - 结果文件已存在")

    print(f"需要处理 {len(remaining_pairs)} 个文件对")

    if len(remaining_pairs) == 0:
        print("所有文件都已处理完成，无需进一步处理")
        return

    # 对于RTX 3080，建议设置为2个进程以平衡GPU内存使用
    if max_workers is None:
        max_workers = 4  # RTX 3080的最佳设置

    print(f"使用 {max_workers} 个进程进行并行处理")

    # 使用多进程处理文件对
    process_func = partial(
        process_single_file_pair,
        number_of_iter=number_of_iter,
        neighrbour_radius=neighrbour_radius,
        output_dir=output_dir
    )

    completed_count = 0
    if max_workers > 1:
        with Pool(processes=max_workers, maxtasksperchild=10) as pool:
            for result in pool.imap_unordered(process_func, remaining_pairs):
                if result is not None:
                    completed_count += 1
                    if completed_count % 10 == 0:  # 每处理10个文件打印一次进度
                        print(f"已完成处理: {completed_count}/{len(remaining_pairs)}")
    else:
        # 单进程处理
        for pair in remaining_pairs:
            result = process_func(pair)
            if result is not None:
                completed_count += 1
                if completed_count % 10 == 0:  # 每处理10个文件打印一次进度
                    print(f"已完成处理: {completed_count}/{len(remaining_pairs)}")

    print(f"批量处理完成，共处理 {completed_count} 个文件对")

if __name__ == '__main__':
    # 批量处理模式，为RTX 3080优化
    batch_process(
        # data_dir=r'F:\Data\application_adjusted_processed_corrected',
        data_dir=r"G:\预测202030\application_adjusted_processed",
        prob_dir=r'G:\预测202030\train_prob_updated',
        output_dir=r'G:\Result_final',
        number_of_iter=100,
        neighrbour_radius=7,
        max_workers=3  # RTX 3080的最佳设置
    )

    # 如果需要单独处理一个文件对，可以取消注释下面的代码
    # main(
    #     begin_img_path=r'F:\prob\train_prob_updated\combined_train_prob_1743_x_3828_y_66.mat',
    #     p_path=r'F:\prob\train_prob_updated\combined_train_prob_1743_x_3828_y_66.mat',
    #     number_of_iter=100,
    #     goal_list_path=r'F:\Data\application_adjusted_processed\application_1_x_3828_y_66.mat',
    #     out_filename=r'F:\Result\result_2020_CNN.mat',
    #     dst_filename=r'F:\prob\train_prob_updated\combined_train_prob_1743_x_3828_y_66.mat',
    #     neighrbour_radius=7
    # )