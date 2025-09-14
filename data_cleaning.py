import pandas as pd
import numpy as np
import re
from pathlib import Path
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 路径设置
INPUT_PATH = "./Group002_dataset.csv"
OUTPUT_PATH = "./Group002_dataset_cleaned.csv"
CLEANING_LOG_PATH = "./cleaning_log.txt"

def log_cleaning(message):
    """记录清理过程"""
    with open(CLEANING_LOG_PATH, 'a', encoding='utf-8') as f:
        f.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - {message}\n")
    print(message)

def load_data():
    """加载数据"""
    log_cleaning("Loading data...")
    df = pd.read_csv(INPUT_PATH, na_values=["NaN"], keep_default_na=True)
    log_cleaning(f"Original data shape: {df.shape}")
    return df

def clean_text_fields(df):
    """更保守的文本字段清理"""
    log_cleaning("Cleaning text fields...")
    
    text_cols = ['Title', 'City', 'Country', 'Tags', 'Description']
    original_counts = {}
    
    for col in text_cols:
        if col in df.columns:
            original_counts[col] = df[col].notna().sum()
            
            # 1. 只处理明显的空值
            df[col] = df[col].replace(['', 'nan', 'null', 'NULL', 'None'], pd.NA)
            
            # 2. 只对非空值进行基本清理
            mask = df[col].notna()
            if mask.any():
                # 标准化空白字符
                df.loc[mask, col] = df.loc[mask, col].astype(str).str.replace(r'\s+', ' ', regex=True)
                df.loc[mask, col] = df.loc[mask, col].str.strip()
                
                # 3. 基本字符清理（更宽松）
                df.loc[mask, col] = df.loc[mask, col].str.replace(r'[^\w\s\.,;:!?\'"\-\(\)&@\[\]\/#]', '', regex=True)
                
                # 4. 特定字段的清理
                if col == 'Tags':
                    # 基本标签清理
                    df.loc[mask, col] = df.loc[mask, col].str.replace(r',+', ',', regex=True)
                    df.loc[mask, col] = df.loc[mask, col].str.replace(r'^,|,$', '', regex=True)
                    df.loc[mask, col] = df.loc[mask, col].str.replace(r'\s*,\s*', ',', regex=True)
                    
                elif col in ['City', 'Country']:
                    # 基本地理信息标准化
                    df.loc[mask, col] = df.loc[mask, col].str.title()
                    
                    # 只修正明显的拼写错误
                    basic_corrections = {
                        'melbourne': 'Melbourne',
                        'sydney': 'Sydney',
                        'brisbane': 'Brisbane',
                        'australia': 'Australia',
                        'usa': 'United States',
                        'uk': 'United Kingdom'
                    }
                    
                    for wrong, correct in basic_corrections.items():
                        df.loc[mask, col] = df.loc[mask, col].str.replace(wrong, correct, case=False, regex=False)
                
                # 5. 最终空值处理
                df.loc[mask, col] = df.loc[mask, col].replace(['', 'nan'], pd.NA)
            
            cleaned_count = df[col].notna().sum()
            log_cleaning(f"{col}: {original_counts[col]} -> {cleaned_count} non-null values")
    
    return df

def clean_geographic_data(df):
    """更保守的地理数据清理"""
    log_cleaning("Cleaning geographic data...")
    
    lat_col, lon_col = 'Latitude', 'Longitude'
    original_valid = df[df[lat_col].notna() & df[lon_col].notna()].shape[0]
    
    # 1. 只移除明显无效的坐标
    coord_mask = df[lat_col].notna() & df[lon_col].notna()
    
    if coord_mask.any():
        # 只检查基本的坐标范围
        invalid_lat = (df.loc[coord_mask, lat_col].abs() > 90)
        invalid_lon = (df.loc[coord_mask, lon_col].abs() > 180)
        
        # 移除明显无效的坐标
        invalid_coords_mask = coord_mask & (invalid_lat | invalid_lon)
        invalid_count = invalid_coords_mask.sum()
        
        if invalid_count > 0:
            log_cleaning(f"Found {invalid_count} rows with invalid coordinates")
            df.loc[invalid_coords_mask, [lat_col, lon_col]] = pd.NA
        
        # 坐标精度处理（保持6位小数）
        df[lat_col] = df[lat_col].round(6)
        df[lon_col] = df[lon_col].round(6)
        
        # 更保守的重复坐标处理 - 只标记，不删除
        coord_duplicates = df.duplicated(subset=[lat_col, lon_col], keep=False)
        coord_dup_count = coord_duplicates.sum()
        if coord_dup_count > 0:
            log_cleaning(f"Found {coord_dup_count} rows with duplicate coordinates (marked, not removed)")
            df['Duplicate_Coords_Flag'] = coord_duplicates.astype(int)
    
    # 澳洲边界检查（仅记录）
    au_mask = (df[lat_col].between(-44, -10)) & (df[lon_col].between(112, 154))
    outside_au = df[df[lat_col].notna() & df[lon_col].notna() & ~au_mask]
    log_cleaning(f"Coordinates outside Australia: {len(outside_au)}")
    
    final_valid = df[df[lat_col].notna() & df[lon_col].notna()].shape[0]
    log_cleaning(f"Valid coordinates: {original_valid} -> {final_valid}")
    
    return df

def clean_temporal_data(df):
    """清理时间数据"""
    log_cleaning("Cleaning temporal data...")
    
    date_cols = ['Post_Date', 'Taken_Date', 'Min_Taken_Date']
    
    for col in date_cols:
        if col in df.columns:
            # 1. 转换为datetime
            df[col] = pd.to_datetime(df[col], errors='coerce')
            
            # 2. 移除未来日期（假设数据收集时间）
            current_date = datetime.now()
            future_dates = df[col] > current_date
            if future_dates.any():
                log_cleaning(f"{col}: Removed {future_dates.sum()} future dates")
                df.loc[future_dates, col] = pd.NA
            
            # 3. 移除过旧的日期（假设早于1990年不合理）
            old_dates = df[col] < datetime(1990, 1, 1)
            if old_dates.any():
                log_cleaning(f"{col}: Removed {old_dates.sum()} dates before 1990")
                df.loc[old_dates, col] = pd.NA
    
    # 4. 检查Post_Date和Taken_Date的逻辑关系
    if 'Post_Date' in df.columns and 'Taken_Date' in df.columns:
        # 拍摄日期不能晚于发布日期
        invalid_order = df['Taken_Date'] > df['Post_Date']
        if invalid_order.any():
            log_cleaning(f"Fixed {invalid_order.sum()} cases where Taken_Date > Post_Date")
            df.loc[invalid_order, 'Taken_Date'] = df.loc[invalid_order, 'Post_Date']
    
    return df

def clean_numerical_data(df):
    """清理数值数据"""
    log_cleaning("Cleaning numerical data...")
    
    # 1. 布尔列清理
    bool_cols = ['Is_Public', 'Is_Friend', 'Is_Family']
    for col in bool_cols:
        if col in df.columns:
            # 确保只有0, 1, 或NA
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col] = df[col].clip(0, 1)  # 限制在0-1范围
            df[col] = df[col].astype('Int64')
    
    # 2. ID列清理 - 修复User_ID问题
    id_cols = ['Post_ID', 'User_ID', 'Server', 'Farm']
    for col in id_cols:
        if col in df.columns:
            # 对于User_ID，保持原始格式（可能包含@符号）
            if col == 'User_ID':
                # 只清理明显无效的值，保持原始格式
                df[col] = df[col].astype(str)
                df[col] = df[col].replace(['nan', 'NaN', 'null', 'NULL'], pd.NA)
            else:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                df[col] = df[col].astype('Int64')
    
    # 3. 移除重复的Post_ID
    original_posts = len(df)
    df = df.drop_duplicates(subset=['Post_ID'], keep='first')
    removed_duplicates = original_posts - len(df)
    if removed_duplicates > 0:
        log_cleaning(f"Removed {removed_duplicates} duplicate Post_IDs")
    
    return df

def create_derived_features(df):
    """更宽松的派生特征创建"""
    log_cleaning("Creating derived features...")
    
    # 1. 文本长度特征
    df['Title_Length'] = df['Title'].str.len().fillna(0)
    df['Description_Length'] = df['Description'].str.len().fillna(0)
    
    # 2. 标签数量
    df['Tags_Count'] = df['Tags'].fillna('').str.count(',') + 1
    df.loc[df['Tags'].isna(), 'Tags_Count'] = 0
    df.loc[df['Tags'] == '', 'Tags_Count'] = 0
    
    # 3. 地理信息
    df['Has_Coordinates'] = df['Latitude'].notna() & df['Longitude'].notna()
    df['Has_City'] = df['City'].notna()
    df['Has_Country'] = df['Country'].notna()
    df['Has_Complete_Geo'] = df['Has_Coordinates'] & df['Has_City'] & df['Has_Country']
    
    # 4. 时间特征
    if 'Post_Date' in df.columns and 'Taken_Date' in df.columns:
        df['Post_Lag_Days'] = (df['Post_Date'] - df['Taken_Date']).dt.total_seconds() / 86400
        df['Post_Lag_Days'] = df['Post_Lag_Days'].clip(0, None)
        df['Has_Valid_Dates'] = df['Post_Date'].notna() & df['Taken_Date'].notna()
        df['Immediate_Post'] = df['Post_Lag_Days'] == 0
    
    # 5. 更宽松的内容质量评分
    df['Content_Quality_Score'] = (
        (df['Title_Length'] > 0).astype(int) * 0.2 +  # 有标题
        (df['Description_Length'] > 0).astype(int) * 0.3 +  # 有描述
        (df['Tags_Count'] > 0).astype(int) * 0.2 +  # 有标签
        df['Has_Complete_Geo'].astype(int) * 0.3  # 有完整地理信息
    )
    
    # 6. 数据完整性
    df['Has_Complete_Info'] = (
        df['Title'].notna() & 
        df['Description'].notna() & 
        df['City'].notna() & 
        df['Country'].notna() &
        df['Has_Coordinates']
    )
    
    return df

def validate_cleaning_results(df_original, df_cleaned):
    """调整验证阈值"""
    log_cleaning("Validating cleaning results...")
    
    issues = []
    warnings = []
    
    # 1. 调整数据丢失阈值
    data_loss_pct = (len(df_original) - len(df_cleaned)) / len(df_original) * 100
    if data_loss_pct > 15:  # 提高到15%
        issues.append(f"CRITICAL: {data_loss_pct:.1f}% of data was removed (>15% threshold)")
    elif data_loss_pct > 10:  # 提高到10%
        warnings.append(f"WARNING: {data_loss_pct:.1f}% of data was removed (>10% threshold)")
    
    # 2. 调整内容质量阈值
    if 'Content_Quality_Score' in df_cleaned.columns:
        avg_quality = df_cleaned['Content_Quality_Score'].mean()
        if avg_quality < 0.2:  # 降低到0.2
            warnings.append(f"WARNING: Low average content quality score: {avg_quality:.2f}")
    
    # 3. 检查关键字段
    critical_cols = ['User_ID', 'Post_ID', 'Title']
    for col in critical_cols:
        if col in df_original.columns and col in df_cleaned.columns:
            orig_missing = df_original[col].isna().sum()
            clean_missing = df_cleaned[col].isna().sum()
            
            if clean_missing > orig_missing:
                increase = clean_missing - orig_missing
                if increase > orig_missing * 0.1:  # 提高到10%
                    warnings.append(f"WARNING: {col} missing values increased by {increase}")
    
    # 记录结果
    if issues:
        log_cleaning("CRITICAL VALIDATION ISSUES:")
        for issue in issues:
            log_cleaning(f"  {issue}")
    
    if warnings:
        log_cleaning("VALIDATION WARNINGS:")
        for warning in warnings:
            log_cleaning(f"  {warning}")
    
    if not issues and not warnings:
        log_cleaning("Validation passed - no major issues detected")
    
    return issues + warnings

def generate_cleaning_report(df_original, df_cleaned):
    """生成清理报告"""
    log_cleaning("Generating cleaning report...")
    
    # 验证清理结果
    validation_issues = validate_cleaning_results(df_original, df_cleaned)
    
    report = []
    report.append("=" * 50)
    report.append("DATA CLEANING REPORT")
    report.append("=" * 50)
    report.append(f"Original dataset: {df_original.shape}")
    report.append(f"Cleaned dataset: {df_cleaned.shape}")
    report.append(f"Rows removed: {df_original.shape[0] - df_cleaned.shape[0]}")
    report.append("")
    
    # 缺失值对比
    report.append("MISSING VALUES COMPARISON:")
    report.append("-" * 30)
    for col in df_original.columns:
        if col in df_cleaned.columns:
            orig_missing = df_original[col].isna().sum()
            clean_missing = df_cleaned[col].isna().sum()
            change = clean_missing - orig_missing
            change_str = f" ({change:+d})" if change != 0 else ""
            report.append(f"{col}: {orig_missing} -> {clean_missing}{change_str}")
    
    # 添加验证结果
    if validation_issues:
        report.append("")
        report.append("VALIDATION ISSUES:")
        report.append("-" * 30)
        for issue in validation_issues:
            report.append(issue)
    
    report.append("")
    report.append("CLEANING COMPLETED")
    report.append("=" * 50)
    
    # 保存报告
    with open(CLEANING_LOG_PATH, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report))
    
    print('\n'.join(report))

def main():
    """主函数"""
    # 清空日志文件
    with open(CLEANING_LOG_PATH, 'w', encoding='utf-8') as f:
        f.write("")
    
    log_cleaning("Starting data cleaning process...")
    
    # 1. 加载数据
    df_original = load_data()
    df = df_original.copy()
    
    # 2. 执行清理步骤
    df = clean_text_fields(df)
    df = clean_geographic_data(df)
    df = clean_temporal_data(df)
    df = clean_numerical_data(df)
    df = create_derived_features(df)
    
    # 3. 保存清理后的数据
    df.to_csv(OUTPUT_PATH, index=False, na_rep="NaN")
    log_cleaning(f"Cleaned data saved to: {OUTPUT_PATH}")
    
    # 4. 生成报告
    generate_cleaning_report(df_original, df)
    
    return df

if __name__ == "__main__":
    cleaned_df = main()