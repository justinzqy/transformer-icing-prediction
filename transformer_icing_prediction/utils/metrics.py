# utils/metrics.py
"""
评价指标计算
对应论文中的MSE、RMSE、MAE计算公式
"""

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def calculate_metrics(y_true, y_pred):
    """
    计算多种评价指标
    对应论文公式(12)-(14)

    Parameters:
    -----------
    y_true : array-like, 真实值
    y_pred : array-like, 预测值

    Returns:
    --------
    metrics_dict : dict, 包含各种指标的字典
    """
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()

    # 移除NaN值
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    if len(y_true) == 0 or len(y_pred) == 0:
        return {
            'mse': np.nan,
            'rmse': np.nan,
            'mae': np.nan,
            'r2': np.nan,
            'mape': np.nan,
            'smape': np.nan,
            'correlation': np.nan
        }

    # 1. 均方误差 MSE (公式12)
    mse = mean_squared_error(y_true, y_pred)

    # 2. 均方根误差 RMSE (公式13)
    rmse = np.sqrt(mse)

    # 3. 平均绝对误差 MAE (公式14)
    mae = mean_absolute_error(y_true, y_pred)

    # 4. 决定系数 R²
    r2 = r2_score(y_true, y_pred)

    # 5. 平均绝对百分比误差 MAPE
    # 避免除零
    mask_mape = y_true != 0
    if mask_mape.any():
        mape = np.mean(np.abs((y_true[mask_mape] - y_pred[mask_mape]) / y_true[mask_mape])) * 100
    else:
        mape = np.nan

    # 6. 对称平均绝对百分比误差 sMAPE
    denominator = np.abs(y_true) + np.abs(y_pred)
    mask_smape = denominator != 0
    if mask_smape.any():
        smape = 200 * np.mean(np.abs(y_pred - y_true) / denominator)
    else:
        smape = np.nan

    # 7. 相关系数
    correlation = np.corrcoef(y_true, y_pred)[0, 1] if len(y_true) > 1 else np.nan

    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'mape': mape,
        'smape': smape,
        'correlation': correlation,
        'n_samples': len(y_true)
    }


def print_metrics(metrics_dict, model_name=""):
    """打印评价指标"""
    if model_name:
        print(f"\n📊 {model_name} 评价指标:")
    print("-" * 40)
    print(f"均方误差 (MSE): {metrics_dict['mse']:.6f}")
    print(f"均方根误差 (RMSE): {metrics_dict['rmse']:.6f}")
    print(f"平均绝对误差 (MAE): {metrics_dict['mae']:.6f}")
    print(f"决定系数 (R²): {metrics_dict['r2']:.4f}")
    if not np.isnan(metrics_dict['mape']):
        print(f"平均绝对百分比误差 (MAPE): {metrics_dict['mape']:.2f}%")
    print(f"样本数量: {metrics_dict['n_samples']}")
    print("-" * 40)


def compare_models(metrics_dicts, model_names):
    """比较多个模型的指标"""
    print("\n" + "=" * 60)
    print("模型性能对比")
    print("=" * 60)

    # 创建对比表格
    headers = ["模型", "MSE", "RMSE", "MAE", "R²", "MAPE"]
    rows = []

    for name, metrics in zip(model_names, metrics_dicts):
        rows.append([
            name,
            f"{metrics['mse']:.6f}",
            f"{metrics['rmse']:.6f}",
            f"{metrics['mae']:.6f}",
            f"{metrics['r2']:.4f}",
            f"{metrics.get('mape', 'N/A'):.2f}%" if not np.isnan(metrics.get('mape', np.nan)) else "N/A"
        ])

    # 打印表格
    col_widths = [max(len(str(row[i])) for row in rows + [headers]) for i in range(len(headers))]

    # 打印表头
    header_str = " | ".join(h.ljust(w) for h, w in zip(headers, col_widths))
    print(header_str)
    print("-" * len(header_str))

    # 打印数据行
    for row in rows:
        print(" | ".join(str(r).ljust(w) for r, w in zip(row, col_widths)))

    # 找出最佳模型（按RMSE排序）
    valid_models = [(name, metrics) for name, metrics in zip(model_names, metrics_dicts)
                    if not np.isnan(metrics['rmse'])]

    if valid_models:
        best_model = min(valid_models, key=lambda x: x[1]['rmse'])
        print(f"\n🏆 最佳模型: {best_model[0]} (RMSE: {best_model[1]['rmse']:.6f})")

    return rows


def save_metrics_to_csv(metrics_dicts, model_names, filename='model_metrics.csv'):
    """保存指标到CSV文件"""
    import pandas as pd

    data = []
    for name, metrics in zip(model_names, metrics_dicts):
        row = {'Model': name}
        row.update(metrics)
        data.append(row)

    df = pd.DataFrame(data)
    df.to_csv(filename, index=False, encoding='utf-8-sig')
    print(f"✅ 指标已保存到 {filename}")

    return df