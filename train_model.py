import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import LabelEncoder
import joblib

# ---------------------------
# 1. Load dataset
# ---------------------------
df = pd.read_csv("reusability_score.csv")

# ---------------------------
# 2. Handle categorical columns properly
# ---------------------------

# Label encoders for each categorical column
part_encoder = LabelEncoder()
material_encoder = LabelEncoder()

# Encode Part_Type
df["Part_Type"] = df["Part_Type"].fillna("Other")
df["Part_Type"] = part_encoder.fit_transform(df["Part_Type"])


# Encode Material_Quality
df["Material_Quality"] = df["Material_Quality"].fillna("Other")
df["Material_Quality"] = material_encoder.fit_transform(df["Material_Quality"])




# ---------------------------
# 3. Fill missing numeric values
# ---------------------------
df = df.fillna(df.mean(numeric_only=True))

# ---------------------------
# 4. Split features and target
# ---------------------------
X = df.drop("Reusability_Score", axis=1)
y = df["Reusability_Score"]

# ---------------------------
# 5. Train-test split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------
# 6. Train Model
# ---------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# ---------------------------
# 7. Evaluate Model
# ---------------------------
y_pred = model.predict(X_test)
print("R2 Score:", r2_score(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))

# ---------------------------
# 8. Save model + encoders
# ---------------------------
joblib.dump(model, "model.pkl")
joblib.dump(part_encoder, "part_encoder.pkl")
joblib.dump(material_encoder, "material_encoder.pkl")

print("Model saved as model.pkl")
print("Encoders saved as part_encoder.pkl and material_encoder.pkl")


