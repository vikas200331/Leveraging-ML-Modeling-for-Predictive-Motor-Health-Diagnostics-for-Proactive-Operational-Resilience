import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle

print("Loading dataset...")
df = pd.read_csv('engine_failure_dataset.csv')

print(f"Dataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# Prepare features
df['Vibration_Magnitude'] = np.sqrt(df['Vibration_X']**2 + df['Vibration_Y']**2 + df['Vibration_Z']**2)
df['Power_Torque_Ratio'] = df['Power_Output (kW)'] / (df['Torque'] + 1e-6)
df['RPM_Stress'] = df['RPM'] * df['Torque']
df['Thermal_Load'] = df['Temperature (°C)'] * df['RPM']
df['Efficiency_Drop'] = 50.0 - df['Fuel_Efficiency']

# Encode Operational_Mode
le = LabelEncoder()
df['Operational_Mode_Encoded'] = le.fit_transform(df['Operational_Mode'])

# Select features (matching your app.py logic)
feature_cols = [
    'Temperature (°C)', 'RPM', 'Fuel_Efficiency', 'Torque', 'Power_Output (kW)',
    'Operational_Mode_Encoded', 'Vibration_Magnitude',
    'Power_Torque_Ratio', 'RPM_Stress', 'Thermal_Load', 'Efficiency_Drop'
]

X = df[feature_cols]
y = df['Fault_Condition']

print(f"\nFeatures: {X.shape}")
print(f"Target distribution:\n{y.value_counts()}")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nTraining Random Forest model...")
model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
model.fit(X_train, y_train)

# Evaluate
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)

print(f"\nTraining Accuracy: {train_score:.4f}")
print(f"Testing Accuracy: {test_score:.4f}")

# Save model
print("\nSaving model...")
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('Operational_Mode.pkl', 'wb') as f:
    pickle.dump(le, f)

print("✓ Model saved successfully as 'model.pkl'")
print("✓ Label encoder saved as 'Operational_Mode.pkl'")
print("\nYou can now restart the Flask app!")
