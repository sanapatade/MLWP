import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score

print("=== Student Performance Predictor Workflow ===")

# 1. Data Collection
print("\n1. Loading Dataset...")
df = pd.read_csv('StudentsPerformance.csv')
print("Dataset loaded successfully!")

# 2. Data Understanding (EDA)
print("\n2. Data Understanding (EDA)...")
print("--- Info ---")
print(df.info())
print("\n--- Describe ---")
print(df.describe())
print("\n--- Null Values ---")
print(df.isnull().sum())

# 3. Data Preprocessing
print("\n3. Data Preprocessing...")
# Convert target to Pass (1) or Fail (0) based on math score
# Condition: Pass = 1 if math score >= 40 else 0
df['Pass'] = df['math score'].apply(lambda x: 1 if x >= 40 else 0)

# We drop 'math score' so the model doesn't cheat (it's what we are predicting basically)
# Wait, let's keep reading and writing scores to predict if they pass math? 
# Usually we use all features to predict the outcome.
X = df.drop(['math score', 'Pass'], axis=1)
y = df['Pass']

# 4. Feature Engineering
print("\n4. Feature Engineering (Encoding and Scaling)...")

# Calculate dataset averages for explainability
averages = {
    'gender': X['gender'].mode()[0],
    'parental level of education': X['parental level of education'].mode()[0],
    'test preparation course': X['test preparation course'].mode()[0],
    'class attendance percentage': X['class attendance percentage'].mean(),
    'pervious exam marks percentage': X['pervious exam marks percentage'].mean(),
    'previous year result (percentage)': X['previous year result (percentage)'].mean()
}
joblib.dump(averages, 'averages.pkl')
print("Saved dataset averages to 'averages.pkl' for Streamlit comparison.")

# Handle Categorical Variables using Label Encoding
categorical_cols = ['gender', 'parental level of education', 'test preparation course']
numeric_cols = ['class attendance percentage', 'pervious exam marks percentage', 'previous year result (percentage)']

encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    encoders[col] = le

# Save encoders for Streamlit app
joblib.dump(encoders, 'label_encoders.pkl')

# Feature Scaling using StandardScaler
scaler = StandardScaler()
X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

# Save scaler
joblib.dump(scaler, 'scaler.pkl')

# 5. Train-Test Split
print("\n5. Train-Test Split...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training data shape: {X_train.shape}")
print(f"Testing data shape: {X_test.shape}")

# 6. Model Training
print("\n6. Model Training...")

# Logistic Regression
lr_model = LogisticRegression()
lr_model.fit(X_train, y_train)

# Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
print("Models trained successfully!")

# 7. Model Evaluation
print("\n7. Model Evaluation...")
def evaluate_model(model, name, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    
    print(f"\n--- {name} Performance ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    
    return {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1-score': f1, 'ROC-AUC': roc_auc}, y_pred

lr_metrics, lr_preds = evaluate_model(lr_model, "Logistic Regression", X_test, y_test)
rf_metrics, rf_preds = evaluate_model(rf_model, "Random Forest", X_test, y_test)

# 8. Model Comparison
print("\n8. Model Comparison...")
comparison_df = pd.DataFrame([lr_metrics, rf_metrics], index=['Logistic Regression', 'Random Forest'])
print(comparison_df)

# We choose Random Forest as our best model and save it
joblib.dump(rf_model, 'best_model.pkl')
print("\nRandom Forest model saved as 'best_model.pkl'")

# 9. Prediction on new input (Sample)
print("\n9. Prediction on new sample input...")
sample_data = {
    'gender': 'female',
    'class attendance percentage': 85,
    'parental level of education': "bachelor's degree",
    'test preparation course': 'none',
    'pervious exam marks percentage': 72,
    'previous year result (percentage)': 74
}

sample_df = pd.DataFrame([sample_data])
# Apply saved encoders
for col in categorical_cols:
    sample_df[col] = encoders[col].transform(sample_df[col])
# Apply saved scaler
sample_df[numeric_cols] = scaler.transform(sample_df[numeric_cols])

pred = rf_model.predict(sample_df)
print(f"Sample Input Prediction: {'Pass' if pred[0] == 1 else 'Fail'}")

# 10. Visualization
print("\n10. Generating Visualizations...")
sns.set_style("whitegrid")

# Correlation Heatmap
plt.figure(figsize=(10, 6))
# For correlation, we need to add the target variable back temporarily
corr_data = X.copy()
corr_data['Pass'] = y
sns.heatmap(corr_data.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
print("Saved correlation_heatmap.png")
plt.close()

# Confusion Matrix Plot
plt.figure(figsize=(6, 4))
cm = confusion_matrix(y_test, rf_preds)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Fail', 'Pass'], yticklabels=['Fail', 'Pass'])
plt.title("Confusion Matrix - Random Forest")
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig("confusion_matrix.png")
print("Saved confusion_matrix.png")
plt.close()

# Feature Importance Plot
plt.figure(figsize=(8, 5))
feature_importances = pd.Series(rf_model.feature_importances_, index=X.columns)
feature_importances.sort_values(ascending=True).plot(kind='barh', color='skyblue')
plt.title("Feature Importance - Random Forest")
plt.tight_layout()
plt.savefig("feature_importance.png")
print("Saved feature_importance.png")
plt.close()

print("\nWorkflow Completed Successfully!")
