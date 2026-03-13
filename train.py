import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV
import joblib
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor

# Step 1: Load the dataset from a CSV file
# Replace 'your_data.csv' with the actual CSV file path
df = pd.read_csv('expense_data_1.csv')

# Step 2: Preprocess the data

# Convert 'Date' column to datetime format
df['Date'] = pd.to_datetime(df['Date'])

# Encode categorical columns: 'Category', 'Note', and 'Income/Expense'
le_category = LabelEncoder()
df['Category'] = le_category.fit_transform(df['Category'])

le_note = LabelEncoder()
df['Note'] = le_note.fit_transform(df['Note'])

le_income_expense = LabelEncoder()
df['Income/Expense'] = le_income_expense.fit_transform(df['Income/Expense'])

# We will predict the 'Amount' using other features
X = df[['Category', 'Note', 'Income/Expense']]  # Features
y = df['Amount']  # Target variable

# Step 3: Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Initialize and train multiple machine learning models

models = {
    'Random Forest': RandomForestRegressor(random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(random_state=42),
    'Linear Regression': LinearRegression(),
    'Support Vector Machine': SVR(),
    'Decision Tree': DecisionTreeRegressor(random_state=42),
    'KNN': KNeighborsRegressor()
}

best_model = None
best_model_name = ''
best_mae = float('inf')  # Initialize with a large number

# Step 5: Train each model and evaluate
for model_name, model in models.items():
    print(f"Training model: {model_name}")
    
    # Hyperparameter tuning (optional, can be commented if not needed)
    if model_name == 'Random Forest':
        param_grid = {
            'n_estimators': [50, 100, 150],
            'max_depth': [10, 20, 30],
            'min_samples_split': [2, 5, 10]
        }
        grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=3, n_jobs=-1, scoring='neg_mean_absolute_error')
        grid_search.fit(X_train, y_train)
        model = grid_search.best_estimator_
    
    elif model_name == 'Gradient Boosting':
        param_grid = {
            'n_estimators': [50, 100],
            'learning_rate': [0.01, 0.1, 0.2],
            'max_depth': [3, 4, 5]
        }
        grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=3, n_jobs=-1, scoring='neg_mean_absolute_error')
        grid_search.fit(X_train, y_train)
        model = grid_search.best_estimator_

    # Train the model
    model.fit(X_train, y_train)
    
    # Step 6: Evaluate the model using Mean Absolute Error (MAE)
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    print(f"Mean Absolute Error for {model_name}: {mae}")

    # Check if the current model is the best model based on MAE
    if mae < best_mae:
        best_mae = mae
        best_model = model
        best_model_name = model_name

# Step 7: Save the best model
joblib.dump(best_model, 'best_model.pkl')
print(f"\nBest model is {best_model_name} with MAE: {best_mae}")
print("Model saved as 'best_model.pkl'")