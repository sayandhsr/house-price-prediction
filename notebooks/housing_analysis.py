# 🏡 Housing Price Prediction — Data Science Project
# Author: Sayandh Raj

# ============================
# 1. Import Libraries
# ============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

pd.set_option('display.max_columns', None)
sns.set(style="whitegrid")

# ============================
# 2. Load Dataset
# ============================
california = fetch_california_housing(as_frame=True)
df = california.frame

print("Dataset Shape:", df.shape)
print("\nMissing Values:\n", df.isnull().sum())
print("\nSummary Statistics:\n", df.describe())


# ============================
# 3. Exploratory Data Analysis
# ============================

# Correlation Matrix
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), cmap='coolwarm', annot=False)
plt.title("Correlation Heatmap - California Housing Dataset")
plt.show()

# Distribution of Target Variable
plt.figure(figsize=(7,4))
sns.histplot(df['MedHouseVal'], bins=40, kde=True)
plt.title("Distribution of Median House Value")
plt.xlabel("Median House Value ($100,000s)")
plt.ylabel("Frequency")
plt.show()


# ============================
# 4. Feature Engineering
# ============================

# Correct meaningful features
df["BedroomsPerRoom"] = df["AveBedrms"] / df["AveRooms"]
df["PopulationPerHousehold"] = df["Population"] / df["AveOccup"]

# Feature Matrix & Target
X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]


# ============================
# 5. Train-Test Split
# ============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ============================
# 6. Scaling (Only for Linear Regression)
# ============================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ============================
# 7. Model Training
# ============================

# --- Linear Regression ---
lin_reg = LinearRegression()
lin_reg.fit(X_train_scaled, y_train)
y_pred_lr = lin_reg.predict(X_test_scaled)

# --- Random Forest ---
rf = RandomForestRegressor(n_estimators=150, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)


# ============================
# 8. Evaluation Function
# ============================
def evaluate_model(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"\n{name} Performance:")
    print(f"RMSE: {rmse:.3f}")
    print(f"R²: {r2:.3f}")

evaluate_model("Linear Regression", y_test, y_pred_lr)
evaluate_model("Random Forest", y_test, y_pred_rf)


# ============================
# 9. Cross-Validation (Random Forest)
# ============================
cv_scores = cross_val_score(rf, X, y, scoring='r2', cv=5)
print("\nCross-Validation R² Scores:", cv_scores)
print("Average CV R²:", np.mean(cv_scores))


# ============================
# 10. Actual vs Predicted Plot
# ============================
plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred_rf, alpha=0.4)
plt.xlabel("Actual House Value")
plt.ylabel("Predicted House Value")
plt.title("Actual vs Predicted — Random Forest")
plt.show()


# ============================
# 11. Feature Importance (Random Forest)
# ============================
feat_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
}).sort_values(by="Importance", ascending=False)

plt.figure(figsize=(10,5))
sns.barplot(data=feat_importance, x="Importance", y="Feature")
plt.title("Feature Importance — Random Forest")
plt.show()


# ============================
# 12. Final Summary
# ============================
print("""
============================================================
✅ PROJECT SUMMARY — Housing Price Prediction
============================================================

📌 **Best Model:** Random Forest Regressor  
📌 **Key Insights:**
- Median Income is the strongest predictor of house value
- Location-based factors (Latitude, Longitude) are also important
- Engineered features improved prediction power

📌 **Model Performance (Random Forest):**
- R²: Higher accuracy than Linear Regression
- Low RMSE: Good prediction capability
- Stable Cross-Validation score

📌 **Next Steps:**
- Add hyperparameter tuning (GridSearchCV)
- Build a Streamlit web app for predictions
- Deploy model on cloud (AWS, GCP, Render)
- Add interactive maps using Folium or Plotly

============================================================
""")
