"""
Data Cleaning & Visualization Project
======================================
- Handle missing values, outliers, and duplicates
- Use Pandas, Matplotlib, and Seaborn
- Create dashboards / visual reports of key findings
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ── Reproducibility ──────────────────────────────────────────────────────────
np.random.seed(42)

# ═══════════════════════════════════════════════════════════════════════════════
# 1.  GENERATE RAW (MESSY) DATASET
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("  STEP 1 – GENERATING RAW DATASET")
print("=" * 60)

n = 300
departments = ["Engineering", "Marketing", "Sales", "HR", "Finance"]

raw_data = {
    "employee_id": list(range(1001, 1001 + n)),
    "name": [f"Employee_{i}" for i in range(n)],
    "department": np.random.choice(departments, n),
    "age": np.random.randint(22, 60, n).astype(float),
    "salary": np.random.normal(70_000, 15_000, n),
    "performance_score": np.random.uniform(1, 10, n),
    "years_at_company": np.random.randint(0, 20, n).astype(float),
    "satisfaction_score": np.random.randint(1, 11, n).astype(float),
}

df_raw = pd.DataFrame(raw_data)

# --- Inject problems ---
# Missing values
missing_idx_age  = np.random.choice(n, 20, replace=False)
missing_idx_sal  = np.random.choice(n, 15, replace=False)
missing_idx_sat  = np.random.choice(n, 10, replace=False)
df_raw.loc[missing_idx_age, "age"]               = np.nan
df_raw.loc[missing_idx_sal, "salary"]            = np.nan
df_raw.loc[missing_idx_sat, "satisfaction_score"] = np.nan

# Outliers
outlier_idx = np.random.choice(n, 10, replace=False)
df_raw.loc[outlier_idx[:5], "salary"]            = np.random.uniform(200_000, 300_000, 5)
df_raw.loc[outlier_idx[5:], "performance_score"] = np.random.uniform(15, 25, 5)

# Duplicates
duplicate_rows = df_raw.sample(15, random_state=1)
df_raw = pd.concat([df_raw, duplicate_rows], ignore_index=True)

print(f"Raw dataset shape : {df_raw.shape}")
print(f"Missing values    :\n{df_raw.isnull().sum()}\n")
print(f"Duplicate rows    : {df_raw.duplicated().sum()}\n")


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  DATA CLEANING
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("  STEP 2 – DATA CLEANING")
print("=" * 60)

df = df_raw.copy()

# 2-a  Remove duplicates
before_dedup = len(df)
df = df.drop_duplicates()
print(f"Duplicates removed : {before_dedup - len(df)}")

# 2-b  Handle missing values
df["age"]               = df["age"].fillna(df["age"].median())
df["salary"]            = df["salary"].fillna(df["salary"].median())
df["satisfaction_score"]= df["satisfaction_score"].fillna(df["satisfaction_score"].median())
print(f"Missing values after imputation:\n{df.isnull().sum()}\n")

# 2-c  Remove outliers using IQR
def remove_outliers_iqr(dataframe, column):
    Q1  = dataframe[column].quantile(0.25)
    Q3  = dataframe[column].quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    return dataframe[(dataframe[column] >= lower) & (dataframe[column] <= upper)]

before_out = len(df)
df = remove_outliers_iqr(df, "salary")
df = remove_outliers_iqr(df, "performance_score")
print(f"Outlier rows removed : {before_out - len(df)}")
print(f"Clean dataset shape  : {df.shape}\n")

# 2-d  Type corrections & derived columns
df["age"]              = df["age"].astype(int)
df["salary"]           = df["salary"].round(2)
df["salary_band"]      = pd.cut(df["salary"],
                                bins=[0, 55_000, 70_000, 85_000, np.inf],
                                labels=["Low", "Mid", "High", "Senior"])
df["experience_level"] = pd.cut(df["years_at_company"],
                                bins=[-1, 2, 5, 10, np.inf],
                                labels=["Junior", "Mid", "Senior", "Veteran"])

print("Derived columns added: salary_band, experience_level")
print("\nCleaned dataset summary:")
print(df.describe().round(2))


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  STEP 3 – KEY INSIGHTS")
print("=" * 60)

dept_stats = df.groupby("department").agg(
    avg_salary       = ("salary", "mean"),
    avg_performance  = ("performance_score", "mean"),
    avg_satisfaction = ("satisfaction_score", "mean"),
    headcount        = ("employee_id", "count"),
).round(2)

print("\nDepartment-level statistics:")
print(dept_stats)

corr = df[["salary", "performance_score", "satisfaction_score",
           "age", "years_at_company"]].corr().round(2)
print("\nCorrelation matrix:")
print(corr)


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  DASHBOARD  (2 × 3 grid)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  STEP 4 – BUILDING VISUAL DASHBOARD")
print("=" * 60)

palette = {
    "Engineering": "#4C6EF5",
    "Marketing"  : "#F76707",
    "Sales"      : "#2FB344",
    "HR"         : "#E64980",
    "Finance"    : "#7950F2",
}
dept_colors = [palette[d] for d in departments]

fig = plt.figure(figsize=(18, 14), facecolor="#F8F9FA")
fig.suptitle(
    "Employee Data · Cleaning & Visualization Report",
    fontsize=20, fontweight="bold", color="#1A1A2E", y=0.98
)

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# ── Plot 1 : Salary Distribution by Department (violin) ──────────────────────
ax1 = fig.add_subplot(gs[0, :2])
dept_order = dept_stats["avg_salary"].sort_values(ascending=False).index.tolist()
sns.violinplot(data=df, x="department", y="salary", order=dept_order,
               palette=palette, inner="quartile", ax=ax1, linewidth=1.2)
ax1.set_title("Salary Distribution by Department", fontweight="bold", fontsize=13)
ax1.set_xlabel("")
ax1.set_ylabel("Salary (USD)")
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
ax1.tick_params(axis="x", rotation=15)
ax1.set_facecolor("#FFFFFF")
ax1.grid(axis="y", linestyle="--", alpha=0.4)

# ── Plot 2 : Headcount Pie ────────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 2])
counts = df["department"].value_counts()
ax2.pie(counts, labels=counts.index, autopct="%1.1f%%",
        colors=[palette[d] for d in counts.index],
        startangle=140, wedgeprops={"edgecolor": "white", "linewidth": 1.5},
        textprops={"fontsize": 9})
ax2.set_title("Headcount by Dept.", fontweight="bold", fontsize=13)

# ── Plot 3 : Performance vs Satisfaction (scatter) ───────────────────────────
ax3 = fig.add_subplot(gs[1, :2])
for dept in departments:
    sub = df[df["department"] == dept]
    ax3.scatter(sub["performance_score"], sub["satisfaction_score"],
                c=palette[dept], label=dept, alpha=0.65, edgecolors="white",
                linewidths=0.4, s=55)
m, b = np.polyfit(df["performance_score"], df["satisfaction_score"], 1)
x_line = np.linspace(df["performance_score"].min(), df["performance_score"].max(), 100)
ax3.plot(x_line, m * x_line + b, color="#FF6B6B", linewidth=2,
         linestyle="--", label="Trend")
ax3.set_title("Performance vs. Satisfaction Score", fontweight="bold", fontsize=13)
ax3.set_xlabel("Performance Score")
ax3.set_ylabel("Satisfaction Score")
ax3.legend(fontsize=8, ncol=3, framealpha=0.8)
ax3.set_facecolor("#FFFFFF")
ax3.grid(linestyle="--", alpha=0.35)

# ── Plot 4 : Salary Band Stacked Bar by Dept ─────────────────────────────────
ax4 = fig.add_subplot(gs[1, 2])
band_data = (df.groupby(["department", "salary_band"], observed=True)
               .size().unstack(fill_value=0))
band_colors = {"Low": "#FF6B6B", "Mid": "#FFA94D",
               "High": "#51CF66", "Senior": "#339AF0"}
band_data.plot(kind="bar", stacked=True, ax=ax4,
               color=[band_colors[c] for c in band_data.columns],
               edgecolor="white", linewidth=0.5, legend=True)
ax4.set_title("Salary Bands\nper Department", fontweight="bold", fontsize=12)
ax4.set_xlabel("")
ax4.tick_params(axis="x", rotation=30)
ax4.legend(title="Band", fontsize=7, title_fontsize=8)
ax4.set_facecolor("#FFFFFF")
ax4.grid(axis="y", linestyle="--", alpha=0.35)

# ── Plot 5 : Avg Salary by Experience Level (bar) ────────────────────────────
ax5 = fig.add_subplot(gs[2, 0])
exp_sal = df.groupby("experience_level", observed=True)["salary"].mean().reset_index()
exp_colors = ["#74C0FC", "#4DABF7", "#228BE6", "#1864AB"]
bars = ax5.bar(exp_sal["experience_level"], exp_sal["salary"],
               color=exp_colors, edgecolor="white", linewidth=0.8)
ax5.set_title("Avg Salary by\nExperience Level", fontweight="bold", fontsize=12)
ax5.set_ylabel("Avg Salary (USD)")
ax5.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
for bar in bars:
    h = bar.get_height()
    ax5.text(bar.get_x() + bar.get_width() / 2, h + 300,
             f"${h:,.0f}", ha="center", va="bottom", fontsize=8)
ax5.set_facecolor("#FFFFFF")
ax5.grid(axis="y", linestyle="--", alpha=0.35)

# ── Plot 6 : Correlation Heatmap ─────────────────────────────────────────────
ax6 = fig.add_subplot(gs[2, 1])
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, ax=ax6, linewidths=0.5, cbar_kws={"shrink": 0.8},
            annot_kws={"size": 9})
ax6.set_title("Correlation Heatmap", fontweight="bold", fontsize=12)
ax6.tick_params(axis="x", rotation=30, labelsize=8)
ax6.tick_params(axis="y", rotation=0,  labelsize=8)

# ── Plot 7 : Age Distribution (KDE + hist) ───────────────────────────────────
ax7 = fig.add_subplot(gs[2, 2])
ax7.hist(df["age"], bins=20, color="#A9E34B", edgecolor="white",
         alpha=0.7, density=True)
# Manual KDE using numpy (no scipy needed)
age_vals = df["age"].dropna().values
age_range = np.linspace(age_vals.min(), age_vals.max(), 200)
bandwidth = 1.06 * age_vals.std() * len(age_vals) ** -0.2
kde = np.mean(np.exp(-0.5 * ((age_range[:, None] - age_vals) / bandwidth) ** 2), axis=1)
kde /= bandwidth * np.sqrt(2 * np.pi)
ax7.plot(age_range, kde, color="#5C7CFA", linewidth=2.5)
ax7.set_title("Age Distribution", fontweight="bold", fontsize=12)
ax7.set_xlabel("Age")
ax7.set_ylabel("Density")
ax7.set_facecolor("#FFFFFF")
ax7.grid(linestyle="--", alpha=0.35)

# ── Footer ────────────────────────────────────────────────────────────────────
fig.text(0.5, 0.005,
         f"Dataset: {len(df)} employees after cleaning  |  "
         f"Removed: {before_dedup - len(df_raw.drop_duplicates())} duplicates, "
         f"{df_raw.isnull().sum().sum()} nulls imputed, "
         f"{before_out - len(df)} outliers dropped",
         ha="center", fontsize=9, color="#6C757D")

output_path = "data_dashboard.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()
print(f"\nDashboard saved → {output_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  CLEANED CSV
# ═══════════════════════════════════════════════════════════════════════════════
csv_path = "cleaned_employee_data.csv"
df.to_csv(csv_path, index=False)
print(f"Cleaned CSV saved → {csv_path}")

print("\n" + "=" * 60)
print("  PROJECT COMPLETE ✓")
print("=" * 60)
