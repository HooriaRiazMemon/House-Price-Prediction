
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv(
    r"C:\Users\LENOVO\Desktop\house_prediction_DtCleaning\house_prediction_DtCleaning\train_cleaned.csv",
    keep_default_na=False
)

output_folder = r"C:\Users\LENOVO\Desktop\house_prediction_DtCleaning"

print("Dataset loaded successfully!")

# ==========================================
# 2. DATASET OVERVIEW
# ==========================================

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

# ==========================================
# 3. PROFESSIONAL GREEN THEME
# ==========================================

sns.set_theme(style="whitegrid")

GREEN = "#176B50"
DARK_GREEN = "#124734"
MINT = "#A3D9A5"
LIGHT_GREEN = "#E8F5E9"
BACKGROUND = "#F7FAF7"

plt.rcParams["figure.facecolor"] = BACKGROUND
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["axes.edgecolor"] = "#D5E5D8"
plt.rcParams["axes.labelcolor"] = DARK_GREEN
plt.rcParams["text.color"] = DARK_GREEN
plt.rcParams["axes.titlecolor"] = DARK_GREEN
plt.rcParams["axes.titlesize"] = 17
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["xtick.labelsize"] = 10
plt.rcParams["ytick.labelsize"] = 10
plt.rcParams["grid.color"] = "#E5EEE6"
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["grid.linewidth"] = 0.7
plt.rcParams["savefig.facecolor"] = BACKGROUND

def save_graph(filename):
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_folder, filename),
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
    print(filename, "saved successfully!")

# ==========================================
# GRAPH 1: HOUSE PRICE DISTRIBUTION
# ==========================================

plt.figure(figsize=(11, 6))

sns.histplot(
    data=df,
    x="SalePrice",
    bins=30,
    kde=True,
    color=GREEN,
    edgecolor="white",
    linewidth=0.7,
    alpha=0.85
)

plt.axvline(
    df["SalePrice"].median(),
    color="#D97706",
    linestyle="--",
    linewidth=2,
    label="Median House Price"
)

plt.title("Distribution of House Prices", pad=18)
plt.xlabel("House Sale Price ($)")
plt.ylabel("Number of Houses")
plt.legend(frameon=False)

save_graph("saleprice_distribution.png")

# ==========================================
# GRAPH 2: CORRELATION HEATMAP
# ==========================================

numeric_df = df.select_dtypes(include=np.number)
correlation = numeric_df.corr()

plt.figure(figsize=(16, 12))

sns.heatmap(
    correlation,
    cmap="YlGn",
    annot=True,
    fmt=".1f",
    annot_kws={"size": 6},
    linewidths=0.3,
    linecolor="white",
    cbar_kws={"shrink": 0.8}
)

plt.title("Correlation Analysis of House Features", pad=20)

save_graph("correlation_heatmap.png")

# ==========================================
# GRAPH 3: TOP 10 FEATURES CORRELATED WITH SALEPRICE
# ==========================================

price_corr = correlation["SalePrice"].drop("SalePrice")
price_corr = price_corr.drop(labels=["Id"], errors="ignore")

top10 = price_corr.abs().sort_values(ascending=False).head(10)
top10_values = price_corr.loc[top10.index].sort_values()

plt.figure(figsize=(11, 7))

bars = plt.barh(
    top10_values.index,
    top10_values.values,
    color=[
        GREEN if value >= 0 else "#D97706"
        for value in top10_values.values
    ]
)

plt.axvline(0, color=DARK_GREEN, linewidth=0.8)

for bar, value in zip(bars, top10_values.values):
    offset = 0.015 if value >= 0 else -0.015
    plt.text(
        value + offset,
        bar.get_y() + bar.get_height()/2,
        f"{value:.2f}",
        va="center",
        ha="left" if value >= 0 else "right",
        fontsize=9
    )

plt.title("Top 10 Features Related to House Prices", pad=18)
plt.xlabel("Correlation with SalePrice")
plt.ylabel("House Features")

save_graph("top10_saleprice_correlation.png")

# ==========================================
# GRAPH 4: LIVING AREA VS HOUSE PRICE
# ==========================================

plt.figure(figsize=(10, 6))

sns.regplot(
    data=df,
    x="GrLivArea",
    y="SalePrice",
    scatter_kws={"color": GREEN, "alpha": 0.55, "s": 35},
    line_kws={"color": "#D97706", "linewidth": 2}
)

plt.title("Living Area vs House Price", pad=18)
plt.xlabel("Above Ground Living Area (sq ft)")
plt.ylabel("House Sale Price ($)")

save_graph("living_area_vs_price.png")

# ==========================================
# GRAPH 5: OVERALL QUALITY VS HOUSE PRICE
# ==========================================

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df,
    x="OverallQual",
    y="SalePrice",
    color=MINT,
    width=0.65,
    showfliers=False,
    medianprops={"color": DARK_GREEN, "linewidth": 2}
)

plt.title("Overall Quality vs House Price", pad=18)
plt.xlabel("Overall Quality Rating")
plt.ylabel("House Sale Price ($)")

save_graph("quality_vs_price.png")

# ==========================================
# GRAPH 6: HOUSE AGE VS HOUSE PRICE
# ==========================================

df["HouseAge"] = df["YrSold"] - df["YearBuilt"]

plt.figure(figsize=(10, 6))

sns.regplot(
    data=df,
    x="HouseAge",
    y="SalePrice",
    scatter_kws={"color": GREEN, "alpha": 0.5, "s": 35},
    line_kws={"color": "#D97706", "linewidth": 2}
)

plt.title("House Age vs House Price", pad=18)
plt.xlabel("House Age (Years)")
plt.ylabel("House Sale Price ($)")

save_graph("house_age_vs_price.png")

# ==========================================
# GRAPH 7: GARAGE AREA VS HOUSE PRICE
# ==========================================

plt.figure(figsize=(10, 6))

sns.regplot(
    data=df,
    x="GarageArea",
    y="SalePrice",
    scatter_kws={"color": GREEN, "alpha": 0.5, "s": 35},
    line_kws={"color": "#D97706", "linewidth": 2}
)

plt.title("Garage Area vs House Price", pad=18)
plt.xlabel("Garage Area (sq ft)")
plt.ylabel("House Sale Price ($)")

save_graph("garage_area_vs_price.png")

# ==========================================
# GRAPH 8: BUILDING TYPE VS HOUSE PRICE
# ==========================================

plt.figure(figsize=(11, 6))

sns.boxplot(
    data=df,
    x="BldgType",
    y="SalePrice",
    color=MINT,
    showfliers=False,
    medianprops={"color": DARK_GREEN, "linewidth": 2}
)

plt.title("Building Type vs House Price", pad=18)
plt.xlabel("Building Type")
plt.ylabel("House Sale Price ($)")
plt.xticks(rotation=20)

save_graph("building_type_vs_price.png")

# ==========================================
# FINAL MESSAGE
# ==========================================

print("\n===================================")
print("ALL 8 PROFESSIONAL EDA GRAPHS SAVED!")
print("Theme: Forest Green + Mint")
print("Location:", output_folder)
print("===================================")

# ==========================================
# EDA FINDINGS AND INSIGHTS
# ==========================================

print("\n========== EDA FINDINGS ==========")

# 1. House Price Statistics
print("\n1. HOUSE PRICE STATISTICS")
print("Average Price:", round(df["SalePrice"].mean(), 2))
print("Median Price:", round(df["SalePrice"].median(), 2))
print("Minimum Price:", df["SalePrice"].min())
print("Maximum Price:", df["SalePrice"].max())

# 2. Top 10 Features Related to SalePrice
print("\n2. TOP 10 FEATURES RELATED TO SALE PRICE")

price_corr = numeric_df.corr()["SalePrice"].drop("SalePrice")
price_corr = price_corr.drop(labels=["Id"], errors="ignore")

print(
    price_corr.reindex(
        price_corr.abs().sort_values(ascending=False).head(10).index
    ).round(3)
)

# 3. Living Area Relationship
print("\n3. LIVING AREA RELATIONSHIP")
print("Correlation:", round(df["GrLivArea"].corr(df["SalePrice"]), 3))

# 4. Quality Relationship
print("\n4. QUALITY RELATIONSHIP")
print("Correlation:", round(df["OverallQual"].corr(df["SalePrice"]), 3))

# 5. House Age Relationship
print("\n5. HOUSE AGE RELATIONSHIP")
print("Correlation:", round(df["HouseAge"].corr(df["SalePrice"]), 3))

# 6. Garage Area Relationship
print("\n6. GARAGE AREA RELATIONSHIP")
print("Correlation:", round(df["GarageArea"].corr(df["SalePrice"]), 3))

# 7. Building Type Average Prices
print("\n7. BUILDING TYPE AVERAGE PRICES")
print(df.groupby("BldgType")["SalePrice"].mean().round(2).sort_values(ascending=False))

print("\n========== FINDINGS COMPLETED ==========")
