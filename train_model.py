import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier
import joblib

print("Loading data...")
df = pd.read_csv("ObesityDataSet_raw_and_data_sinthetic.csv")

# Feature Engineering
# Calculate BMI as an extra feature to help model make stronger decisions
df["BMI"] = df["Weight"] / (df["Height"] ** 2)

# Encoding categorical parameters cleanly
encoders = {}
# Use 'str' instead of 'object' to avoid Pandas warning
object_cols = df.select_dtypes(include=['object', 'string']).columns

for col in object_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# Target variable is NObeyesdad (7 distinct classes)
X = df.drop("NObeyesdad", axis=1)
y = df["NObeyesdad"]

feature_names = X.columns.tolist()

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Training Random Forest Machine Learning model...")
# Training RandomForestClassifier
model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_scaled, y_train)

# Evaluate model
y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
print(f"Model Accuracy on Test Set: {acc*100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=encoders['NObeyesdad'].classes_))

# Save model, scaler, encoders and feature list to files
print("Saving the Random Forest model and preprocessors to disk...")
joblib.dump(model, 'model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(encoders, 'encoders.pkl')
joblib.dump(feature_names, 'feature_names.pkl')
print("Model training completed successfully! Your app is ready to use it.")
