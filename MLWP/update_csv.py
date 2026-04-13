import pandas as pd
import numpy as np

file_path = 'StudentsPerformance.csv'
df = pd.read_csv(file_path)

if 'lunch' in df.columns:
    df.drop('lunch', axis=1, inplace=True)

df.rename(columns={
    'race/ethnicity': 'class attendance percentage',
    'reading score': 'pervious exam marks percentage',
    'writing score': 'previous year result (percentage)'
}, inplace=True)

np.random.seed(42)
df['class attendance percentage'] = np.random.randint(50, 101, size=len(df))

df.to_csv(file_path, index=False)
print("CSV updated successfully.")
