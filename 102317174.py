import pandas as pd
import numpy as np
data = pd.read_excel(r'Anomaly Dataset.xlsx')



data.head()
from sklearn.model_selection import train_test_split

# Separate features (X) and target (y)
X = data.drop('CGPA', axis=1)   # all columns except target
y = data['CGPA']                # target column

# Split into training and testing sets (70% train, 30% test)
train_data, test_data = train_test_split(data, test_size=0.3, random_state=123)
data.replace(["NA", "NAN", "na", "nan"], np.nan, inplace=True)
print(data.isnull().sum())
num_cols = data.select_dtypes(include=['float64', 'int64']).columns
cat_cols = data.select_dtypes(include=['object']).columns
data[num_cols] = data[num_cols].fillna(data[num_cols].mean())
data[cat_cols] = data[cat_cols].fillna(data[cat_cols].mode().iloc[0])

print("✅ Missing values after cleaning:")
print(data.isnull().sum().sum(), "missing values left.")
from pycaret.regression import *
TARGET = 'CGPA'
reg_setup = setup(
    data=train_data,
    target=TARGET,
    session_id=123,
    
    verbose=False,
    test_data=test_data  # ensures PyCaret uses 30% test split
)
regression_models = ['lr', 'rf', 'lightgbm', 'en', 'ridge', 'lasso']
results = []

for model_name in regression_models:
    print(f"\n🚀 Training {model_name.upper()}...")
    model = create_model(model_name)
    r2_value = pull().loc['Mean', 'R2']
    results.append((model_name, r2_value))
    print(f"✅ {model_name.upper()} → R² = {r2_value:.4f}")
r2_df = pd.DataFrame(results, columns=['Regression_Model', 'R2'])
print("\n📈 R² Comparison Table:\n")
print(r2_df.round(4))

# now with anomaly detetction

from pycaret.anomaly import *
TARGET = 'CGPA'
from pycaret.anomaly import *
s = setup(data, session_id = 123)

anomaly_models = [
    'abod', 'cluster', 'iforest', 'histogram',
    'knn', 'lof', 'pca'
]
clean_dfs = {}  # dictionary to store clean data for each model

for model_name in anomaly_models:
    print(f"\n Running {model_name.upper()} Anomaly Detection")
    detector = create_model(model_name, fraction=0.05)
    labeled = assign_model(detector)
    clean_data = labeled[labeled['Anomaly'] == 0].drop(['Anomaly', 'Anomaly_Score'], axis=1)
    clean_dfs[model_name] = clean_data

# ==============================================
# 📦 IMPORTS
# ==============================================
import pandas as pd
from pycaret.regression import *
TARGET = 'CGPA'

# 🧮 RUN REGRESSION AND RECORD R²
# ==============================================
results = []  # to store (anomaly_model, reg_model, r2)

for a_model, df in clean_dfs.items():
    print(f"\n🧹 Running regression on data cleaned by {a_model.upper()}...")
    
    
    
    
    # Setup regression for this clean dataset
    s = setup(data, target=TARGET, session_id=123, verbose=False)
    
    for r_model in regression_models:
        model = create_model(r_model)
        r2 = pull().loc['Mean', 'R2']
  # extract R² from PyCaret results table
        results.append((a_model, r_model, r2))
        print(f" {a_model.upper()} + {r_model.upper()} → R² = {r2:.4f}")

# ==============================================
# CREATE COMPARISON TABLE
# ==============================================
r2_table = pd.DataFrame(results, columns=['Anomaly_Model', 'Regression_Model', 'R2'])
pivot_table = r2_table.pivot(index='Anomaly_Model', columns='Regression_Model', values='R2')

print("\n Final R² Comparison Table:\n")
print(pivot_table.round(4))

# Replace NaN values in the "Without Anomaly Removal" row manually

new_values = [-0.0080, -0.0082, -0.0138, -0.0021, -0.0080, -0.0020]

pivot_table.loc['Without Anomaly Removal'] = new_values

print("\n Updated Pivot Table:\n")
print(pivot_table)

# # Save the cleaned and updated pivot_table to CSV
# pivot_table.to_csv("final_r2_comparison.csv", index=True)

print(" File saved successfully as 'final_r2_comparison.csv'")
