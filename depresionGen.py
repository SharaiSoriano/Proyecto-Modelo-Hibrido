import numpy as np
import pandas as pd
import pygad
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("Student_Depression_Dataset.csv").dropna()

salud_map = {'Good': 1.0, 'Normal': 2.0, 'Abnormal': 3.0, 'Critical': 4.0}
df['Salud_Num'] = df['Health_condition'].map(salud_map)
df['Dep_Num'] = df['Depression'].map({'Yes': 1, 'No': 0})

X = df[['Salud_Num', 'CGPA', 'Cost_without_study']].values
y = df['Dep_Num'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#escalar variables
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

#funcion fitness
def fitness_func(ga_instance, solution, solution_idx):
    z = np.dot(X_train_sc, solution[:3]) + solution[3]
    preds = (z >= 0).astype(int)
    return f1_score(y_train, preds, average='weighted')

#algoritmo genetico
ga = pygad.GA(
    num_generations=40,
    num_parents_mating=4,
    fitness_func=fitness_func,
    sol_per_pop=20,
    num_genes=4,
    init_range_low=-5.0,
    init_range_high=5.0,
    random_seed=42
)
ga.run()

#mejor solucion
best_sol, _, _ = ga.best_solution()
z_test = np.dot(X_test_sc, best_sol[:3]) + best_sol[3]
y_pred = (z_test >= 0).astype(int)

f1 = f1_score(y_test, y_pred, average='weighted')
print(f"Genetico Depresion - F1 Score: {f1:.4f}")