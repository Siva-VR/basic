# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.model_selection import train_test_split
# from sklearn.linear_model import LinearRegression
# from sklearn.metrics import mean_squared_error
# import os

# # Step 1: Load the Data
# # Get the directory where the script is located and construct the path to weather.csv
# script_dir = os.path.dirname(os.path.abspath(__file__))
# csv_path = os.path.join(script_dir, 'weather.csv')
# df = pd.read_csv(csv_path)

# # Step 2: Data Exploration
# print(df.head())
# print(df.info())
# print(df.describe())

# # Step 3: Data Visualization
# sns.pairplot(df[['MinTemp', 'MaxTemp', 'Rainfall']])
# plt.show()

# # Step 4: Feature Engineering (if needed)

# # Step 5: Data Analysis (analyze each term)
# # Example: Calculate average MaxTemp by month
# # Create a date column starting from Jan 1, 2024 (366 days = leap year)
# df['Date'] = pd.date_range(start='2024-01-01', periods=len(df), freq='D')
# df['Month'] = df['Date'].dt.month
# monthly_avg_max_temp = df.groupby('Month')['MaxTemp'].mean()

# # Step 6: Data Visualization (Part 2)
# plt.figure(figsize=(10, 5))
# plt.plot(monthly_avg_max_temp.index, monthly_avg_max_temp.values, marker='o')
# plt.xlabel('Month')
# plt.ylabel('Average Max Temperature')
# plt.title('Monthly Average Max Temperature')
# plt.grid(True)
# plt.show()

# # Step 7: Advanced Analysis (e.g., predict Rainfall)
# # Prepare the data for prediction
# X = df[['MinTemp', 'MaxTemp']]
# y = df['Rainfall']

# # Split the data into training and testing sets
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# # Create and train a linear regression model
# model = LinearRegression()
# model.fit(X_train, y_train)

# # Make predictions and calculate the Mean Squared Error
# y_pred = model.predict(X_test)
# mse = mean_squared_error(y_test, y_pred)
# print(f'Mean Squared Error for Rainfall Prediction: {mse}')

# # Step 8: Conclusions and Insights (analyze each term)
# # Example: Identify the highest and lowest rainfall months
# highest_rainfall_month = monthly_avg_max_temp.idxmax()
# lowest_rainfall_month = monthly_avg_max_temp.idxmin()
# print(f'Highest rainfall month: {highest_rainfall_month}, Lowest rainfall month: {lowest_rainfall_month}')

# # Step 9: Communication (Optional)

# # Step 10: Future Work (Optional)

# # Save or display the results and potentially export to a report or presentation.

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import os

# -------------------------------
# Step 1: Load the Data
# -------------------------------

script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, 'weather.csv')

df = pd.read_csv(csv_path)

print("\nDataset Loaded Successfully!\n")

# -------------------------------
# Step 2: Data Exploration
# -------------------------------

print("First 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

# -------------------------------
# Step 3: Data Cleaning
# -------------------------------

# Fill missing numerical values with mean
numeric_cols = df.select_dtypes(include='number').columns

for col in numeric_cols:
    df[col].fillna(df[col].mean(), inplace=True)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# -------------------------------
# Step 4: Data Visualization
# -------------------------------

# Pair Plot
pd.plotting.scatter_matrix(
    df[['MinTemp', 'MaxTemp', 'Rainfall']],
    figsize=(10, 8)
)

plt.suptitle("Scatter Matrix of Weather Features")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(8, 6))

correlation = df[['MinTemp', 'MaxTemp', 'Rainfall']].corr()

plt.imshow(correlation, cmap='coolwarm', interpolation='nearest')
plt.colorbar()

plt.xticks(range(len(correlation.columns)), correlation.columns)
plt.yticks(range(len(correlation.columns)), correlation.columns)

plt.title("Correlation Heatmap")

for i in range(len(correlation.columns)):
    for j in range(len(correlation.columns)):
        plt.text(j, i,
                 round(correlation.iloc[i, j], 2),
                 ha='center',
                 va='center',
                 color='black')

plt.show()

# -------------------------------
# Step 5: Feature Engineering
# -------------------------------

# Create Date Column
df['Date'] = pd.date_range(
    start='2024-01-01',
    periods=len(df),
    freq='D'
)

df['Month'] = df['Date'].dt.month

# Monthly Statistics
monthly_avg_max_temp = df.groupby('Month')['MaxTemp'].mean()
monthly_avg_rainfall = df.groupby('Month')['Rainfall'].mean()

# -------------------------------
# Step 6: Data Visualization Part 2
# -------------------------------

# Monthly Average Max Temperature
plt.figure(figsize=(10, 5))

plt.plot(
    monthly_avg_max_temp.index,
    monthly_avg_max_temp.values,
    marker='o'
)

plt.xlabel('Month')
plt.ylabel('Average Max Temperature')
plt.title('Monthly Average Max Temperature')
plt.grid(True)

plt.show()

# Monthly Average Rainfall
plt.figure(figsize=(10, 5))

plt.bar(
    monthly_avg_rainfall.index,
    monthly_avg_rainfall.values
)

plt.xlabel('Month')
plt.ylabel('Average Rainfall')
plt.title('Monthly Average Rainfall')
plt.grid(True)

plt.show()

# -------------------------------
# Step 7: Advanced Analysis
# -------------------------------

# Prepare Data
X = df[['MinTemp', 'MaxTemp']]
y = df['Rainfall']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nMean Squared Error: {mse}")
print(f"R2 Score: {r2}")

# -------------------------------
# Step 8: Model Visualization
# -------------------------------

# Actual vs Predicted
plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Rainfall")
plt.ylabel("Predicted Rainfall")
plt.title("Actual vs Predicted Rainfall")

plt.grid(True)
plt.show()

# -------------------------------
# Step 9: Conclusions & Insights
# -------------------------------

highest_rainfall_month = monthly_avg_rainfall.idxmax()
lowest_rainfall_month = monthly_avg_rainfall.idxmin()

print("\nWeather Insights:")
print(f"Highest Rainfall Month: {highest_rainfall_month}")
print(f"Lowest Rainfall Month: {lowest_rainfall_month}")

print(f"Average Max Temperature: {df['MaxTemp'].mean():.2f}")
print(f"Average Min Temperature: {df['MinTemp'].mean():.2f}")

# Feature Importance
coefficients = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
})

print("\nFeature Importance:")
print(coefficients)

# -------------------------------
# Step 10: Communication / Report
# -------------------------------

report_path = os.path.join(script_dir, 'weather_analysis_report.txt')

with open(report_path, 'w') as report:

    report.write("WEATHER DATA ANALYSIS REPORT\n")
    report.write("=" * 40 + "\n\n")

    report.write("Dataset Summary\n")
    report.write(str(df.describe()))
    report.write("\n\n")

    report.write(f"Mean Squared Error: {mse}\n")
    report.write(f"R2 Score: {r2}\n\n")

    report.write(f"Highest Rainfall Month: {highest_rainfall_month}\n")
    report.write(f"Lowest Rainfall Month: {lowest_rainfall_month}\n\n")

    report.write("Feature Importance:\n")
    report.write(str(coefficients))

print(f"\nReport Saved Successfully at:\n{report_path}")

# -------------------------------
# Step 11: Save Processed Dataset
# -------------------------------

processed_csv = os.path.join(
    script_dir,
    'processed_weather.csv'
)

df.to_csv(processed_csv, index=False)

print(f"\nProcessed Dataset Saved at:\n{processed_csv}")

# -------------------------------
# Step 12: Future Work
# -------------------------------

print("\nFuture Improvements:")
print("- Use larger weather datasets")
print("- Try Random Forest or XGBoost")
print("- Add humidity and wind features")
print("- Deploy model using Flask or Streamlit")
print("- Build interactive dashboards")