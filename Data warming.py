import pandas as pd
import numpy as np
import re
import xml.etree.ElementTree as ET
import csv

JSON_PATH = "./Group002.json"
XML_PATH  = "./Group002.xml"
OUT_PATH  = "./Group002_dataset.csv"

# 内部字段（与原始数据一致）
IN_COLUMNS = [
    "PostID","UserID","secret","server","title","ispublic","isfriend","isfamily","farm",
    "City","Country","Post_date","Taken_date","tags","latitude","longitude","description","min_taken_date"
]

# 导出字段名（与 sample_output.csv 完全一致）
OUT_COLUMNS = [
    "Post_ID","User_ID","Secret","Server","Title","Is_Public","Is_Friend","Is_Family","Farm",
    "City","Country","Post_Date","Taken_Date","Tags","Latitude","Longitude","Description","Min_Taken_Date"
]

LOWER_COLS = {"title","City","Country","tags","description"}

# 允许大写字母、@、[]、换行；保留常见英文标点
TAG_RE       = re.compile(r"<[^>]+>")
ALLOWED_RE   = re.compile(r"[^a-zA-Z0-9 \t\n\.\,;:!\?\'\"/\-\(\)_&@\[\]]+")
SPACE_TAB_RE = re.compile(r"[ \t]+")

def clean_text(col, val):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return pd.NA
    s = str(val)
    if col in LOWER_COLS:
        s = s.lower()
    s = TAG_RE.sub(" ", s)
    s = ALLOWED_RE.sub("", s)
    # 仅压缩空格和制表符；保留换行
    s = SPACE_TAB_RE.sub(" ", s)
    # 去除每行首尾空格，保留行内换行
    s = "\n".join(line.strip() for line in s.split("\n"))
    s = s.strip()
    return s if s else pd.NA

def read_json(path):
    return pd.read_json(path)

def read_xml(path):
    rows = []
    for event, elem in ET.iterparse(path, events=("end",)):
        if elem.tag == "Record":
            row = {}
            for child in elem:
                row[child.tag] = child.text if child.text not in (None, "") else None
            rows.append(row)
            elem.clear()
    return pd.DataFrame(rows)

def unify_columns(df):
    for c in IN_COLUMNS:
        if c not in df.columns:
            df[c] = pd.NA
    return df[IN_COLUMNS]

def coalesce_group(series):
    for v in series:
        if v is not None and not (isinstance(v, float) and pd.isna(v)) and str(v).strip() != "":
            return v
    return pd.NA

# =============================================================================
# Part 1: Load data files
# =============================================================================
# 1) 读取
df_json = read_json(JSON_PATH)
df_xml  = read_xml(XML_PATH)

# =============================================================================
# Part 2: Merge dataset
# =============================================================================
# 2) 对齐列并合并
df_json = unify_columns(df_json)
df_xml  = unify_columns(df_xml)
df = pd.concat([df_json, df_xml], ignore_index=True)

# 3) 按 PostID 合并去重
df = df.groupby("PostID", as_index=False).agg(coalesce_group)

# 4) 文本清洗（仅 5 列）
for c in ["title","City","Country","tags","description"]:
    df[c] = df[c].map(lambda v: clean_text(c, v))

# 5) 数值与日期类型标准化
# 整型列
for c in ["PostID","server","ispublic","isfriend","isfamily","farm"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
    # PostID、server、is*、farm 应输出为整数
    if c == "PostID":
        # 有些来源为 43994483064.0 这类浮点，转为整数
        df[c] = df[c].round().astype("Int64")
    else:
        df[c] = df[c].astype("Int64")

# 浮点列
for c in ["latitude","longitude"]:
    df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)

# 日期列（作为字符串原样输出）
for c in ["Post_date","Taken_date","min_taken_date"]:
    df[c] = df[c].astype("string")

# 6) 重命名并严格按 sample 的列顺序导出
rename_map = {
    "PostID":"Post_ID",
    "UserID":"User_ID",
    "secret":"Secret",
    "server":"Server",
    "title":"Title",
    "ispublic":"Is_Public",
    "isfriend":"Is_Friend",
    "isfamily":"Is_Family",
    "farm":"Farm",
    "City":"City",
    "Country":"Country",
    "Post_date":"Post_Date",
    "Taken_date":"Taken_Date",
    "tags":"Tags",
    "latitude":"Latitude",
    "longitude":"Longitude",
    "description":"Description",
    "min_taken_date":"Min_Taken_Date"
}
df_out = df.rename(columns=rename_map)

df_out = df_out[OUT_COLUMNS]

# 7) 导出：缺失值写成字面量 'NaN'；最小引用以兼容换行/逗号
df_out.to_csv(OUT_PATH, index=False, na_rep="NaN", quoting=csv.QUOTE_MINIMAL)
print(f"Saved: {OUT_PATH}")