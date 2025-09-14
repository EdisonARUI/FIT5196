import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

# 路径
DATA_PATH = "./Group002_dataset_cleaned.csv"
OUT_DIR = Path("./eda_figs")
OUT_DIR.mkdir(exist_ok=True)

# 读取
df = pd.read_csv(
    DATA_PATH,
    na_values=["NaN"],
    keep_default_na=True
)

# 统一列名变量
COLS = {
    "id": "Post_ID",
    "user": "User_ID",
    "title": "Title",
    "city": "City",
    "country": "Country",
    "post": "Post_Date",
    "taken": "Taken_Date",
    "tags": "Tags",
    "lat": "Latitude",
    "lon": "Longitude",
    "desc": "Description",
    "pub": "Is_Public",
    "fri": "Is_Friend",
    "fam": "Is_Family",
}

# 解析日期
for c in [COLS["post"], COLS["taken"]]:
    df[c] = pd.to_datetime(df[c], errors="coerce")

# 基本派生特征
def safe_len(s):
    return 0 if pd.isna(s) else len(str(s))

def count_tags(s):
    if pd.isna(s):
        return 0
    parts = [t.strip() for t in str(s).split(",")]
    return len([p for p in parts if p])

df["title_len"] = df[COLS["title"]].map(safe_len)
df["desc_len"]  = df[COLS["desc"]].map(safe_len)
df["tags_count"] = df[COLS["tags"]].map(count_tags)
df["has_geo"] = (~df[COLS["lat"]].isna()) & (~df[COLS["lon"]].isna())
df["lag_days"] = (df[COLS["post"]] - df[COLS["taken"]]).dt.total_seconds() / 86400.0

# 1) Dataset overview
print("Rows, Cols:", df.shape)
print("Missing ratio (top 10):")
print(df.isna().mean().sort_values(ascending=False).head(10))
print("Duplicate Post_ID:", df.duplicated(subset=[COLS["id"]]).sum())

# 简要导出概览样本
df.head(10).to_csv(OUT_DIR / "overview_head.csv", index=False)

# 2) Univariate

sns.set_theme(style="whitegrid")

# 2.1 数值分布：经纬度、tags_count、desc_len、lag_days
num_cols = ["tags_count", "title_len", "desc_len", "lag_days", COLS["lat"], COLS["lon"]]
for c in num_cols:
    plt.figure(figsize=(6,4))
    sns.histplot(df[c].dropna(), bins=50, kde=True)
    plt.title(f"Distribution of {c}")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"uni_{c}_hist.png", dpi=150)
    plt.close()

# 2.2 类别 TOP：City、Country
for c in [COLS["city"], COLS["country"]]:
    vc = df[c].dropna().str.strip().replace("", np.nan).dropna().str.lower().value_counts().head(20)
    plt.figure(figsize=(7,6))
    sns.barplot(x=vc.values, y=vc.index, orient="h")
    plt.title(f"Top 20 {c}")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"uni_top_{c}.png", dpi=150)
    plt.close()

# 2.3 TOP tags
def top_tags(df, topn=30):
    s = df[COLS["tags"]].dropna().astype(str)
    tokens = []
    for line in s:
        tokens.extend([t.strip().lower() for t in line.split(",") if t.strip()])
    return pd.Series(tokens).value_counts().head(topn)

tt = top_tags(df, 30)
if not tt.empty:
    plt.figure(figsize=(7,8))
    sns.barplot(x=tt.values, y=tt.index, orient="h")
    plt.title("Top 30 Tags")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "uni_top_tags.png", dpi=150)
    plt.close()

# 3) Bivariate

# 3.1 经纬度散点（抽样避免爆图）
sample = df[df["has_geo"]].sample(min(50000, df["has_geo"].sum()), random_state=42) if df["has_geo"].any() else df.head(0)
plt.figure(figsize=(6,6))
plt.scatter(sample[COLS["lon"]], sample[COLS["lat"]], s=5, alpha=0.3)
plt.xlabel("Longitude"); plt.ylabel("Latitude"); plt.title("Geo scatter (sample)")
plt.tight_layout(); plt.savefig(OUT_DIR / "bi_geo_scatter.png", dpi=150); plt.close()

# 3.2 tags_count vs desc_len
plt.figure(figsize=(6,5))
sns.scatterplot(data=df, x="tags_count", y="desc_len", alpha=0.3)
plt.title("Tags count vs Description length")
plt.tight_layout(); plt.savefig(OUT_DIR / "bi_tags_desc.png", dpi=150); plt.close()

# 3.3 lag_days by Country（箱线图，TOP国家）
top_countries = df[COLS["country"]].str.lower().value_counts().head(10).index if df[COLS["country"]].notna().any() else []
tmp = df[df[COLS["country"]].str.lower().isin(top_countries)]
plt.figure(figsize=(8,5))
sns.boxplot(data=tmp, x=COLS["country"], y="lag_days")
plt.title("Lag days by Country (top10)")
plt.xticks(rotation=45); plt.tight_layout()
plt.savefig(OUT_DIR / "bi_lag_by_country.png", dpi=150); plt.close()

# 3.4 City vs tags_count（TOP城市）
top_cities = df[COLS["city"]].str.lower().value_counts().head(15).index if df[COLS["city"]].notna().any() else []
tmp2 = df[df[COLS["city"]].str.lower().isin(top_cities)]
plt.figure(figsize=(9,5))
sns.boxplot(data=tmp2, x=COLS["city"], y="tags_count")
plt.title("Tags count by City (top15)")
plt.xticks(rotation=45); plt.tight_layout()
plt.savefig(OUT_DIR / "bi_tags_by_city.png", dpi=150); plt.close()

# 3.5 相关性热力图
corr_cols = ["tags_count","title_len","desc_len","lag_days",COLS["lat"],COLS["lon"], COLS["pub"], COLS["fri"], COLS["fam"]]
corr_df = df[corr_cols].apply(pd.to_numeric, errors="coerce")
plt.figure(figsize=(8,6))
sns.heatmap(corr_df.corr(), annot=False, cmap="coolwarm", center=0)
plt.title("Correlation heatmap")
plt.tight_layout(); plt.savefig(OUT_DIR / "bi_corr_heatmap.png", dpi=150); plt.close()

# 4) Multivariate

# 4.1 PCA（数值特征标准化）
X = corr_df.dropna()
if len(X) > 10:
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    pca = PCA(n_components=2, random_state=42)
    Z = pca.fit_transform(Xs)
    plt.figure(figsize=(6,5))
    plt.scatter(Z[:,0], Z[:,1], s=6, alpha=0.3)
    plt.title(f"PCA (2D) - explained_var={pca.explained_variance_ratio_.sum():.2f}")
    plt.tight_layout(); plt.savefig(OUT_DIR / "mv_pca.png", dpi=150); plt.close()

    # 4.2 可选：KMeans 聚类
    km = KMeans(n_clusters=4, n_init="auto", random_state=42)
    lab = km.fit_predict(Xs)
    plt.figure(figsize=(6,5))
    plt.scatter(Z[:,0], Z[:,1], c=lab, s=8, cmap="tab10", alpha=0.5)
    plt.title("PCA colored by KMeans (k=4)")
    plt.tight_layout(); plt.savefig(OUT_DIR / "mv_pca_kmeans.png", dpi=150); plt.close()

# 5) 质量与异常（供报告引用）
# 坐标合法性与澳洲边界外点
invalid_geo = df[(df[COLS["lat"]].abs() > 90) | (df[COLS["lon"]].abs() > 180)]
au_mask = (df[COLS["lat"]].between(-44, -10)) & (df[COLS["lon"]].between(112, 154))
outside_au = df[df["has_geo"] & (~au_mask)]

print("\nData quality quick check:")
print("Invalid geo rows:", len(invalid_geo))
print("Geo outside AU bounding box:", len(outside_au))
print("Rows missing City or Country:", df[COLS["city"]].isna().sum(), df[COLS["country"]].isna().sum())

# 导出质量样例
invalid_geo.head(50).to_csv(OUT_DIR / "quality_invalid_geo.csv", index=False)
outside_au.head(200).to_csv(OUT_DIR / "quality_outside_au.csv", index=False)

print(f"\nFigures saved to: {OUT_DIR.resolve()}")