import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

# Example training data (replace with your real dataset)
data = pd.DataFrame({
    "age": [25, 40, 55, 60, 30],
    "weight": [65, 80, 90, 85, 70],
    "bp": [120, 140, 160, 150, 130],
    "sugar": [90, 110, 150, 170, 100],
    "label": [0, 1, 1, 1, 0]   # 0 = Healthy, 1 = Unhealthy
})

X = data[["age", "weight", "bp", "sugar"]]
y = data["label"]

# Train model
model = RandomForestClassifier()
model.fit(X, y)

# Save model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained and saved as model.pkl")
