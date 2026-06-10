"""
归一化能力权重脚本
将2023_ai_result.xlsx中的C1-C18列从L1归一化改为L2归一化

当前归一化方式：
- 行归一化：每行 C1 + C2 + ... + C18 = 1 (L1归一化)
- 列归一化：每列之和 = N / 18

目标归一化方式：
- 行归一化：每行 sqrt(C1² + C2² + ... + C18²) = 1 (L2归一化)
- 列归一化：每列之和 = N / 18
"""

import pandas as pd
import numpy as np
from pathlib import Path


def normalize_l2_by_row(df, col_start_idx=3):
    """
    对DataFrame的指定列进行L2行归一化
    
    Args:
        df: DataFrame
        col_start_idx: 开始归一化的列索引（前3列保持不变）
    
    Returns:
        归一化后的DataFrame
    """
    df = df.copy()
    
    # 获取需要归一化的列（C1-C18）
    ability_cols = df.columns[col_start_idx:col_start_idx + 18].tolist()
    
    # 提取需要归一化的数据
    ability_data = df[ability_cols].values.astype(float)
    
    # 计算每行的L2范数
    l2_norms = np.linalg.norm(ability_data, axis=1, keepdims=True)
    
    # 避免除以0
    l2_norms = np.where(l2_norms == 0, 1, l2_norms)
    
    # L2归一化：每行除以该行的L2范数
    normalized_data = ability_data / l2_norms
    
    # 更新DataFrame
    df[ability_cols] = normalized_data
    
    return df


def normalize_columns_to_target_sum(df, col_start_idx=3, target_sum_ratio=1/18):
    """
    对DataFrame的指定列进行列归一化，使得每列之和 = N * target_sum_ratio
    
    Args:
        df: DataFrame
        col_start_idx: 开始归一化的列索引
        target_sum_ratio: 目标列和的比例（默认1/18，即N/18）
    
    Returns:
        归一化后的DataFrame
    """
    df = df.copy()
    
    # 获取需要归一化的列（C1-C18）
    ability_cols = df.columns[col_start_idx:col_start_idx + 18].tolist()
    
    # 提取需要归一化的数据
    ability_data = df[ability_cols].values.astype(float)
    
    N = len(df)  # 总行数
    target_sum = N * target_sum_ratio  # 目标列和 = N / 18
    
    # 对每一列进行归一化
    for i, col in enumerate(ability_cols):
        col_sum = ability_data[:, i].sum()
        if col_sum != 0:
            # 缩放使得列和等于目标值
            scale_factor = target_sum / col_sum
            ability_data[:, i] = ability_data[:, i] * scale_factor
    
    # 更新DataFrame
    df[ability_cols] = ability_data
    
    return df


def main():
    # 文件路径
    input_file = Path("result/Task1/2023_ee_result.xlsx")
    output_file = Path("result/Task1/2023_ee_result_new.xlsx")
    
    print(f"正在读取文件: {input_file}")
    
    # 读取Excel文件
    df = pd.read_excel(input_file)
    
    print(f"原始数据形状: {df.shape}")
    print(f"列名: {df.columns.tolist()}")
    
    # 检查列数
    if len(df.columns) < 21:
        raise ValueError(f"文件列数不足，期望至少21列（3个描述列 + 18个能力列），实际{len(df.columns)}列")
    
    # 提取前3列（保持不变）
    info_cols = df.columns[:3].tolist()
    print(f"\n保持不变的前3列: {info_cols}")
    
    # 提取C1-C18列
    ability_cols = df.columns[3:21].tolist()
    print(f"需要归一化的列 (C1-C18): {ability_cols}")
    
    # 验证原始数据的归一化状态
    print("\n=== 原始数据验证 ===")
    ability_data_orig = df[ability_cols].values.astype(float)
    
    # 检查行归一化（L1）
    row_sums_l1 = ability_data_orig.sum(axis=1)
    print(f"行L1和 (C1+...+C18) - 最小值: {row_sums_l1.min():.6f}, 最大值: {row_sums_l1.max():.6f}, 平均值: {row_sums_l1.mean():.6f}")
    
    # 检查行L2范数
    row_l2_norms = np.linalg.norm(ability_data_orig, axis=1)
    print(f"行L2范数 - 最小值: {row_l2_norms.min():.6f}, 最大值: {row_l2_norms.max():.6f}, 平均值: {row_l2_norms.mean():.6f}")
    
    # 检查列和
    col_sums = ability_data_orig.sum(axis=0)
    N = len(df)
    target_col_sum = N / 18
    print(f"列和 - 最小值: {col_sums.min():.6f}, 最大值: {col_sums.max():.6f}, 平均值: {col_sums.mean():.6f}")
    print(f"目标列和 (N/18): {target_col_sum:.6f}")
    
    # 步骤1: L2行归一化
    print("\n=== 步骤1: 进行L2行归一化 ===")
    df_l2_normalized = normalize_l2_by_row(df, col_start_idx=3)
    
    # 验证L2行归一化结果
    ability_data_l2 = df_l2_normalized[ability_cols].values.astype(float)
    row_l2_norms_after = np.linalg.norm(ability_data_l2, axis=1)
    print(f"L2行归一化后 - L2范数最小值: {row_l2_norms_after.min():.10f}, 最大值: {row_l2_norms_after.max():.10f}, 平均值: {row_l2_norms_after.mean():.10f}")
    print(f"L2范数应该都接近1.0")
    
    # 步骤2: 列归一化（使得每列之和 = N/18）
    print("\n=== 步骤2: 进行列归一化（列和 = N/18） ===")
    df_final = normalize_columns_to_target_sum(df_l2_normalized, col_start_idx=3, target_sum_ratio=1/18)
    
    # 验证最终结果
    print("\n=== 最终结果验证 ===")
    ability_data_final = df_final[ability_cols].values.astype(float)
    
    # 检查行L2范数（应该仍然接近1）
    row_l2_norms_final = np.linalg.norm(ability_data_final, axis=1)
    print(f"最终行L2范数 - 最小值: {row_l2_norms_final.min():.10f}, 最大值: {row_l2_norms_final.max():.10f}, 平均值: {row_l2_norms_final.mean():.10f}")
    
    # 检查列和（应该都等于N/18）
    col_sums_final = ability_data_final.sum(axis=0)
    print(f"最终列和 - 最小值: {col_sums_final.min():.10f}, 最大值: {col_sums_final.max():.10f}, 平均值: {col_sums_final.mean():.10f}")
    print(f"目标列和: {target_col_sum:.10f}")
    print(f"列和与目标的差异 - 最大: {abs(col_sums_final - target_col_sum).max():.10f}")
    
    # 保存结果
    print(f"\n正在保存结果到: {output_file}")
    df_final.to_excel(output_file, index=False)
    
    print("\n=== 处理完成 ===")
    print(f"输出文件: {output_file}")
    print(f"输出数据形状: {df_final.shape}")
    
    # 显示前几行数据示例
    print("\n前3行数据示例（前5列）:")
    print(df_final.iloc[:3, :5])


if __name__ == "__main__":
    main()

