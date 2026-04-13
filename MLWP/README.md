# Student Performance Predictor using Machine Learning

This is a complete, beginner-friendly Machine Learning project that determines whether a student will **Pass** or **Fail** their math exam based on their background and other test scores. 

## 📌 Project Overview
We converted the "Students Performance in Exams" Kaggle dataset into a classification problem:
- **Pass (1)**: Math score >= 40
- **Fail (0)**: Math score < 40

We followed a straightforward data science workflow:
1. **Data Collection**: Loaded the dataset utilizing `pandas`.
2. **Data Understanding (EDA)**: Analyzed null values, dataset info, and descriptive stats.
3. **Data Preprocessing**: Created a custom `Pass/Fail` target variable.
4. **Feature Engineering**: Converted categorical variables into numerical form using `LabelEncoder`. Scaled continuous features (`class attendance percentage`, `pervious exam marks percentage`, `previous year result (percentage)`) via `StandardScaler`.
5. **Model Training**: Trained a basic `Logistic Regression` and a robust `Random Forest Classifier`.
6. **Model Evaluation & Comparison**: Random Forest achieved superior accuracy and was chosen as the ultimate model.
7. **UI**: Hosted locally using a simple-to-use **Streamlit** dashboard.

## ⚙️ How to Run This Project

### Step 1: Install Dependencies
Open your terminal (Command Prompt/PowerShell) and install the relevant libraries:
```bash
pip install -r requirements.txt
```

### Step 2: Extract & Train the Model
Run the Python workflow script. This will print out EDA metrics, apply feature engineering, train two distinct models, compare them, and save the absolute "best" model along with its matching tools (`best_model.pkl`, `scaler.pkl`, `label_encoders.pkl`). It also automatically generates helpful charts (confusion matrix, feature importance, and correlation heatmap).
```bash
python train_model.py
```

### Step 3: Run the User Interface (UI)
Now launch the Streamlit frontend. Keep your terminal open and run:
```bash
streamlit run app.py
```
This will automatically spawn a new tab in your default browser hosting your student predictor UI. Take a look, plug in some example student stats, and observe your predictive model in action!
