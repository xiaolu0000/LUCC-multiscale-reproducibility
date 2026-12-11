import numpy as np
import pandas as pd
from osgeo import gdal
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import joblib

def read_tiff(file_path):
    dataset = gdal.Open(file_path)
    if dataset is None:
        raise ValueError(f"无法打开文件: {file_path}")

    width = dataset.RasterXSize
    height = dataset.RasterYSize

    bands = [dataset.GetRasterBand(i + 1).ReadAsArray() for i in range(15)]
    # label_band = dataset.GetRasterBand(16).ReadAsArray()
    label_band = dataset.GetRasterBand(17).ReadAsArray()
    # 创建一个包含行列号的网格
    row_indices, col_indices = np.indices((height, width))

    # 将所有数据展平并堆叠
    features = np.stack(bands + [row_indices, col_indices], axis=-1).reshape(-1, 17)
    labels = label_band.reshape(-1, 1)

    valid_indices = labels != -999
    features = features[valid_indices.flatten()]
    labels = labels[valid_indices]

    return features, labels, width, height

def split_data(features, labels, test_size=0.2, random_state=42, max_train_samples=800000):
    labels = np.asarray(labels)
    # 按土地利用类别进行比例分层随机划分
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=test_size,
        random_state=random_state, stratify=labels.ravel()
    )
    all_classes = np.unique(labels)
    if (not np.array_equal(np.unique(y_train), all_classes)
            or not np.array_equal(np.unique(y_test), all_classes)):
        raise ValueError("某些类别样本过少，无法保证训练集和测试集均包含所有类别")

    # 仅在训练集内再次进行比例分层随机抽样，保留独立测试集
    if len(X_train) > max_train_samples:
        classes, inverse, counts = np.unique(
            y_train.ravel(), return_inverse=True, return_counts=True
        )
        if max_train_samples < len(classes):
            raise ValueError("训练样本上限不能小于土地利用类别数")
        ideal = counts * (max_train_samples / len(y_train))
        quotas = np.maximum(1, np.floor(ideal).astype(int))
        # 调整整数配额，确保样本总数准确且每类至少保留一个样本
        while quotas.sum() < max_train_samples:
            j = np.argmax(np.where(quotas < counts, ideal - quotas, -np.inf))
            quotas[j] += 1
        while quotas.sum() > max_train_samples:
            j = np.argmax(np.where(quotas > 1, quotas - ideal, -np.inf))
            quotas[j] -= 1

        rng = np.random.default_rng(random_state)
        indices = np.concatenate([
            rng.choice(np.flatnonzero(inverse == j), size=quota, replace=False)
            for j, quota in enumerate(quotas)
        ])
        rng.shuffle(indices)
        X_train = X_train[indices]
        y_train = y_train[indices]

    return X_train, X_test, y_train, y_test


def train_random_forest(X_train, y_train, n_estimators=150, random_state=42):
    X_train_df = pd.DataFrame(X_train)
    y_train_df = pd.Series(y_train.ravel())

    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)

    with tqdm(total=n_estimators, desc="Training Random Forest", unit="tree") as pbar:
        class TqdmHandler:
            def __call__(self, *args, **kwargs):
                pbar.update(1)

        model.set_params(warm_start=True)
        for i in range(n_estimators):
            model.n_estimators = i + 1
            model.fit(X_train_df, y_train_df)
            pbar.update(1)

    return model

def save_model(model, file_path):
    joblib.dump(model, file_path)
    print(f"模型已保存到: {file_path}")

def load_model(file_path):
    model = joblib.load(file_path)
    print(f"模型已从 {file_path} 加载")
    return model

def predict_full_sample(model, features):
    features_df = pd.DataFrame(features)
    probabilities = model.predict_proba(features_df)
    return probabilities

def save_prediction_as_tiff(predictions, row_indices, col_indices, width, height, output_file_path, num_classes):
    driver = gdal.GetDriverByName('GTiff')
    out_dataset = driver.Create(output_file_path, width, height, num_classes, gdal.GDT_Float32)

    original_dataset = gdal.Open('D:\\降尺度\\DataSource_MYRD_2010_30meter_20240618_16.tif')
    geotransform = original_dataset.GetGeoTransform()
    projection = original_dataset.GetProjection()
    out_dataset.SetGeoTransform(geotransform)
    out_dataset.SetProjection(projection)

    # 创建一个空的预测数组
    predictions_array = np.zeros((height, width, num_classes))

    # 填充预测数组
    for i in range(len(row_indices)):
        row = int(row_indices[i])  # 确保行索引是整数
        col = int(col_indices[i])  # 确保列索引是整数
        predictions_array[row, col, :] = predictions[i]

    for i in range(num_classes):
        out_band = out_dataset.GetRasterBand(i + 1)
        out_band.WriteArray(predictions_array[:, :, i])
        out_band.FlushCache()

    print(f"预测结果已保存到: {output_file_path}")


def main():
    tiff_file_path = r'F:\DataSource_MYRD_2010_30meter_20240618_2010_2020_17.tif'

    features, labels, width, height = read_tiff(tiff_file_path)

    # 提取行列号
    row_indices = features[:, -2]
    col_indices = features[:, -1]

    # 只保留特征值
    features = features[:, :-2]

    X_train, X_test, y_train, y_test = split_data(features, labels, max_train_samples=4000000)

    model = train_random_forest(X_train, y_train)

    model_file_path = 'random_forest_model.pkl'
    save_model(model, model_file_path)

    loaded_model = load_model(model_file_path)

    full_predictions = predict_full_sample(loaded_model, features)

    num_classes = loaded_model.n_classes_
    output_tiff_path = r'D:\降尺度\DataSource_MYRD_2010_30meter_20240618_16RF_2030.tif'
    save_prediction_as_tiff(full_predictions, row_indices, col_indices, width, height, output_tiff_path, num_classes)

    score = loaded_model.score(X_test, y_test.ravel())
    print(f"模型在测试集上的准确率: {score:.4f}")

if __name__ == "__main__":
    main()