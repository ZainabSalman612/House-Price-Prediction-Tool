import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import pickle


# Get the project root directory (parent of src)
project_root = Path(__file__).parent.parent
data_path = project_root / "data" / "house_data.csv"

df = pd.read_csv(data_path)

print(df.head())
print(df.shape)

print(df.info())
print(df.describe())

print(df.isnull().sum())

# Numeric columns
numeric_cols = df.select_dtypes(include=np.number).columns
for col in numeric_cols:
    median_value = df[col].median()
    if pd.notna(median_value):
        df[col] = df[col].fillna(median_value)
    else:
        # If all values are NaN, fill with 0
        df[col] = df[col].fillna(0)

# Categorical columns
categorical_cols = df.select_dtypes(include=["object", "string"]).columns
for col in categorical_cols:
    mode_values = df[col].mode()
    if len(mode_values) > 0:
        df[col] = df[col].fillna(mode_values[0])
    else:
        # If no mode exists (all unique values or all NaN), fill with 'Unknown'
        df[col] = df[col].fillna('Unknown')

# Encode categorical columns and save encoders
encoders = {}
for col in categorical_cols:
    encoder = LabelEncoder()
    df[col] = encoder.fit_transform(df[col])
    encoders[col] = encoder

print(df.isnull().sum())
print(df.head())

X = df.drop("price", axis=1)
y = df["price"]

print(X.shape)
print(y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean Absolute Error:", mae)
print("R2 Score:", r2)

# Create model directory if it doesn't exist
model_dir = project_root / "model"
model_dir.mkdir(exist_ok=True)

model_path = model_dir / "model.pkl"
with open(model_path, "wb") as file:
    pickle.dump(model, file)

# Save encoders
encoders_path = model_dir / "encoders.pkl"
with open(encoders_path, "wb") as file:
    pickle.dump(encoders, file)

print("Model and encoders saved successfully!")





