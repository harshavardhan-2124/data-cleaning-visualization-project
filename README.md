# data-cleaning-visualization-project
A Python project to clean, process, and visualize insights from raw employee data using Pandas, Matplotlib, and Seaborn.
# Data Cleaning & Visualization Project — Python | Pandas | Matplotlib | Seaborn

A Python project to clean, process, and visualize insights from a raw employee dataset.

## Key Features
- Handle missing values, outliers, and duplicates
- Uses Python libraries: Pandas, Matplotlib, Seaborn
- Creates a visual dashboard of key findings

## Project Steps
1. **Raw Dataset** — 315 records with injected missing values, duplicates, and outliers
2. **Data Cleaning** — Removed duplicates, imputed nulls, dropped outliers via IQR
3. **Analysis** — Department-level stats and correlation matrix
4. **Dashboard** — 6-chart visual report saved as PNG

## Output
![Dashboard](data_dashboard.png)

## How to Run
```bash
pip install pandas matplotlib seaborn numpy
python data_project.py
```
