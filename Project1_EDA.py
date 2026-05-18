# ==========================================
# Retail Sales Data Analysis Project
# Oasis Infobyte Internship
# ==========================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Graph Style
plt.style.use('ggplot')

# ------------------------------------------
# Load Dataset
# ------------------------------------------

df = pd.read_csv("retail_sales_dataset.csv")

# ------------------------------------------
# First 5 Rows
# ------------------------------------------

print("========== First 5 Rows ==========")
print(df.head())

# ------------------------------------------
# Dataset Information
# ------------------------------------------

print("\n========== Dataset Information ==========")
print(df.info())

# ------------------------------------------
# Check Missing Values
# ------------------------------------------

print("\n========== Missing Values ==========")
print(df.isnull().sum())

# ------------------------------------------
# Remove Duplicates
# ------------------------------------------

df = df.drop_duplicates()

print("\nDuplicates Removed Successfully")

# ------------------------------------------
# Convert Date Column
# ------------------------------------------

df['Date'] = pd.to_datetime(df['Date'])

# ------------------------------------------
# Descriptive Statistics
# ------------------------------------------

print("\n========== Descriptive Statistics ==========")
print(df.describe())

# Mean
print("\n========== Mean Values ==========")
print(df.mean(numeric_only=True))

# Median
print("\n========== Median Values ==========")
print(df.median(numeric_only=True))

# Mode
print("\n========== Mode Values ==========")
print(df.mode().iloc[0])

# Standard Deviation
print("\n========== Standard Deviation ==========")
print(df.std(numeric_only=True))

# ------------------------------------------
# Time Series Analysis
# ------------------------------------------

# Monthly Sales Trend
monthly_sales = df.groupby(df['Date'].dt.month)['Total Amount'].sum()

plt.figure(figsize=(10,5))

monthly_sales.plot(marker='o')

plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales")

plt.grid(True)

plt.savefig("monthly_sales_trend.png")

plt.show()

# ------------------------------------------
# Customer Analysis
# ------------------------------------------

# Gender Distribution
plt.figure(figsize=(6,5))

sns.countplot(x='Gender', data=df)

plt.title("Customer Gender Distribution")

plt.savefig("gender_distribution.png")

plt.show()

# ------------------------------------------
# Age Distribution
# ------------------------------------------

plt.figure(figsize=(8,5))

sns.histplot(df['Age'], bins=10, kde=True)

plt.title("Customer Age Distribution")

plt.xlabel("Age")
plt.ylabel("Count")

plt.savefig("age_distribution.png")

plt.show()

# ------------------------------------------
# Product Analysis
# ------------------------------------------

# Top Selling Product Categories
top_products = df.groupby('Product Category')['Total Amount'].sum().sort_values(ascending=False)

plt.figure(figsize=(10,5))

top_products.plot(kind='bar')

plt.title("Top Selling Product Categories")
plt.xlabel("Product Category")
plt.ylabel("Total Sales")

plt.xticks(rotation=45)

plt.savefig("top_selling_products.png")

plt.show()

# ------------------------------------------
# Purchasing Behavior Analysis
# ------------------------------------------

# Quantity Purchased Distribution
plt.figure(figsize=(8,5))

sns.boxplot(x=df['Quantity'])

plt.title("Quantity Purchased Distribution")

plt.savefig("quantity_distribution.png")

plt.show()

# ------------------------------------------
# Correlation Heatmap
# ------------------------------------------

plt.figure(figsize=(10,6))

numeric_df = df.select_dtypes(include=np.number)

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")

plt.savefig("correlation_heatmap.png")

plt.show()

# ------------------------------------------
# Additional Visualization
# ------------------------------------------

# Sales Distribution by Gender
sales_gender = df.groupby('Gender')['Total Amount'].sum()

plt.figure(figsize=(6,5))

sales_gender.plot(
    kind='pie',
    autopct='%1.1f%%'
)

plt.title("Sales Distribution by Gender")

plt.ylabel("")

plt.savefig("sales_by_gender.png")

plt.show()

# ------------------------------------------
# Recommendations
# ------------------------------------------

print("\n========== Recommendations ==========")

print("1. Focus more on high-selling product categories.")

print("2. Increase marketing campaigns during high-sales months.")

print("3. Target customers based on age and gender preferences.")

print("4. Improve sales strategies for low-performing categories.")

print("5. Monitor customer purchasing patterns regularly.")

print("6. Use seasonal offers and discounts to improve monthly sales.")

# ------------------------------------------
# Final Message
# ------------------------------------------

print("\n========== Project Completed Successfully ==========")

print("All graphs have been saved in the project folder.")