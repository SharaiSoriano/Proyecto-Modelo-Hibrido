import numpy as np
import pandas as pd
import pygad
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from scipy.stats import pearsonr
import warnings
warnings.filterwarnings("ignore")

#cargar datos
df = pd.read_csv("insurance.csv")
df['smoker_num'] = df['smoker'].map({'yes': 1, 'no': 0})

X = df[['age', 'bmi', 'smoker_num']].values
y = df['charges'].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#funcion fitness
def fitness_func(ga_instance, solution, solution_idx):
    preds = np.dot(X_train, solution[:3]) + solution[3]
    return r2_score(y_train, preds)

#algoritmo genetico
ga = pygad.GA(
    num_generations=50,
    num_parents_mating=4,
    fitness_func=fitness_func,
    sol_per_pop=25,
    num_genes=4,
    init_range_low=-2000,
    init_range_high=25000,
    random_seed=42
)
ga.run()

#evaluar mejor solucion
sol, _, _ = ga.best_solution()
y_pred = np.dot(X_test, sol[:3]) + sol[3]

r2 = r2_score(y_test, y_pred)
r_val, _ = pearsonr(y_test, y_pred)
print(f"Genetico Costos - R: {r_val:.4f} | R2: {r2:.4f}")