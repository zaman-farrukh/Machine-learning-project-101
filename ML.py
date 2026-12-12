import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


# STEP:1 => LOAD RAW DATA (USING PANDAS)
raw_data = {
    "Area_Marla": [5, 7, 10, 12, np.nan, 15, 20, 8, 10, 14, 18, 25, 100, 6, 9, 11],
    "Bedrooms":   [2, 3, 3, 4, 3, 4, 5, 2, np.nan, 4, 5, 6, 4, 2, 3, 3],
    "City":       ["Islamabad", "Lahore", "Islamabad", "Karachi", "Islamabad", 
                   "Lahore", "Islamabad", "Karachi", "Lahore", "Islamabad", 
                   "Lahore", "Karachi", "Islamabad", "Lahore", "Islamabad", "Karachi"],
    "Price_Lakhs": [120, 150, 230, 260, 210, 310, 450, 165, 215, 315, 380, 510, 220, 130, 205, 240]
}

df = pd.DataFrame(raw_data)
# print(df.head())


# STEP:2 => EXPLORATORY DATA ANALYSIS (EDA)
print("SUMMARY STATS & MISSING VALUES")
# print(df.describe()) # Show Mean, Std Dev, Min, Mean (50%), Max

# print out missing values in the data
# print(f"{df.isnull().sum()}")

# Visulize raw data before cleaning to spot out weird outliers
plt.figure(figsize=(8,4))
plt.scatter(df['Area_Marla'], df['Price_Lakhs'], color="Crimson", alpha=0.7)
plt.title("RAW area vs price (Notice the 100 Marla Outliers!)")
plt.xlabel("Area (Marla)")
plt.ylabel("Price (PKR Lakhs)")
# plt.show()


# STEP 3 => Data cleaning and preprocessing

# Fixing missing values using MEDIAN
df['Area_Marla'] = df["Area_Marla"].fillna(df['Area_Marla'].median())

# Use MODE for discrete count
df['Bedrooms'] = df['Bedrooms'].fillna(df["Bedrooms"].mode()[0])

# Remove the extreme outliers
df = df[df["Area_Marla"] < 50]

# All the nulls removed from the data 
# print(df.isnull().sum())

# Convert Text category in Numbers (One-Hot encoding)
df_clean = pd.get_dummies(df, columns=['City'], drop_first=True)

print("Cleaned & Encoded Data")
# print(df_clean.head())

# STEP 4 => TRAIN / TEST SPLIT

# Separate Features (X) from the Target we want to predict (y)
X = df_clean.drop("Price_Lakhs", axis=1)
y = df_clean['Price_Lakhs']


# print(f"X values: ${X}")
# print(f"Y values: ${y}")

# Hold back 20% of data as a "Final Exam" the model has never seen before
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Data Split: Training Rows: {len(X_train)} | Testing Rows: {X_test}")

# STEP 5 => FEATURE SCALING (Mean & Std Deviation)

# IMPORTANT: Fit ONLY on training data so test data doesn't leak informationl

# StandardScaler is a preprocessing tool from scikit-learn that transforms your numerical features so they have a mean of 0 and a standard deviation of 1 (a process called standardization or z-score normalization).
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.fit_transform(X_test)


# STEP 6 => MODEL TRAINING
model = LinearRegression()
model.fit(X_train_scaled, y_train)
print("Model Trained Successfully!")



