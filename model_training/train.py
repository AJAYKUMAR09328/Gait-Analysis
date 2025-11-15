import pandas as pd
import numpy as np
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, log_loss, make_scorer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression

# === Make paths relative to this script file ===
try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    # Fallback for interactive environments
    SCRIPT_DIR = os.getcwd()

DATASET_PATH = os.path.join(SCRIPT_DIR, "dataset1.csv")

# Paths for saving the models (one directory UP)
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR) 
model_path = os.path.join(PROJECT_ROOT, "gait_model.pkl")
encoder_path = os.path.join(PROJECT_ROOT, "label_encoder.pkl")
# ===================================================


# === Step 1: Load dataset ===
try:
    df = pd.read_csv(DATASET_PATH) 
except FileNotFoundError:
    print(f"Error: 'dataset1.csv' not found at {DATASET_PATH}")
    print("Please run 'cds.py' first to create the dataset.")
    exit()

if df.empty:
    print(f"Error: The file '{DATASET_PATH}' contains no data.")
    print("Please double-check the 'dataset1.csv' file manually.")
    exit()

print("✅ Successfully loaded 'dataset1.csv'.")

# === Remove 'Circumduction' class (Logic from second script) ===
df = df[df["Label"] != "Circumduction"]

print("✅ Classes in dataset:", df["Label"].unique())
print("\n📊 Label distribution:\n", df["Label"].value_counts())

# === Step 2: Features and labels ===
X = df.drop("Label", axis=1)
y = df["Label"]

# === Step 3: Encode labels ===
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# === Step 4: Train/Test split (Logic from second script) ===
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.25, random_state=42, stratify=y_encoded
)

print(f"\nTotal samples: {len(y)}")
print(f"Training samples: {len(y_train)}")
print(f"Testing samples: {len(y_test)}")

# === Step 5: Define models with tuned hyperparameters (Logic from second script) ===
rf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
gb = GradientBoostingClassifier(n_estimators=250, learning_rate=0.03, max_depth=4, random_state=42)
lr = LogisticRegression(max_iter=2000)

# === Step 6: Ensemble with soft voting ===
model = VotingClassifier(
    estimators=[('rf', rf), ('gb', gb), ('lr', lr)],
    voting='soft'
)

# === Step 7: Fit model ===
print("\n⏳ Training the ensemble model...")
model.fit(X_train, y_train)
print("✅ Model training complete.")

# === Step 8: Save model (Using paths from first script) ===
joblib.dump(model, model_path)
joblib.dump(label_encoder, encoder_path)
print(f"\n✅ Model saved to: {model_path}")
print(f"✅ Label Encoder saved to: {encoder_path}")

# === Step 9: Predict ===
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)

# === Step 10: Evaluation ===
print("\n📊 Classification Report:")
target_names = label_encoder.inverse_transform(np.unique(y_test))
print(classification_report(y_test, y_pred, target_names=target_names))

# === Confusion matrix ===
conf_matrix = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=target_names, yticklabels=target_names)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# === Accuracy ===
acc = accuracy_score(y_test, y_pred)
print(f"✅ Accuracy: {acc * 100:.2f}%")

# === Step 11: Show per-sample confidence scores ===
print("\n🔍 Prediction Confidence:")
for i in range(len(y_test)):
    pred_label = label_encoder.inverse_transform([y_pred[i]])[0]
    actual_label = label_encoder.inverse_transform([y_test[i]])[0]
    confidence = np.max(y_proba[i]) * 100
    print(f"  → Actual: {actual_label:15s} | Predicted: {pred_label:15s} | Confidence: {confidence:.2f}%")

# === Optional: Cross-validation accuracy ===
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X, y_encoded, cv=cv)
print(f"\n📈 Cross-Validation Accuracy: {np.mean(cv_scores) * 100:.2f}% ± {np.std(cv_scores) * 100:.2f}%")

# === Final Accuracy Summary ===
print(f"\n🎯 Final Model Accuracy on Test Set: {acc * 100:.2f}%")


# === 📊 Plot Cross-Validation Scores ===
plt.figure(figsize=(6, 4))
plt.plot(cv_scores, marker='o', linestyle='-', label='Cross-Validation Accuracy')
plt.axhline(np.mean(cv_scores), color='red', linestyle='--', label='Mean Accuracy')
plt.title("Cross-Validation Accuracy per Fold")
plt.xlabel("Fold")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()
plt.show()


# === Plot Cross-Validation Loss ===
# Use negative log loss (sklearn uses score = higher is better → so loss is negated)
log_loss_scorer = make_scorer(log_loss, greater_is_better=False, needs_proba=True)

# Get negative log loss scores
cv_loss_scores = cross_val_score(model, X, y_encoded, cv=cv, scoring=log_loss_scorer)

# Convert to positive loss values
cv_loss_scores = -cv_loss_scores

plt.figure(figsize=(6, 4))
plt.plot(cv_loss_scores, marker='s', linestyle='-', color='orange', label='Cross-Validation Loss')
plt.axhline(np.mean(cv_loss_scores), color='red', linestyle='--', label='Mean Loss')
plt.title("Cross-Validation Loss per Fold")
plt.xlabel("Fold")
plt.ylabel("Log Loss")
plt.legend()
plt.tight_layout()
plt.show()