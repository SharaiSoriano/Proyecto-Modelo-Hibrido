import numpy as np
import pandas as pd
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import pygad
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("Student_Depression_Dataset.csv").dropna()

salud_map = {'Good': 1.0, 'Normal': 2.0, 'Abnormal': 3.0, 'Critical': 4.0}
df['Salud_Num'] = df['Health_condition'].map(salud_map)
df['Dep_Num'] = df['Depression'].map({'Yes': 1, 'No': 0})

X = df[['Salud_Num', 'CGPA', 'Cost_without_study']].values
y = df['Dep_Num'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

def construir_fis(params):
    s_mid, c_mid, g_mid, umbral = params
    
    salud = ctrl.Antecedent(np.arange(1, 4.1, 0.2), 'salud')
    cgpa = ctrl.Antecedent(np.arange(2.0, 4.1, 0.1), 'cgpa')
    gasto = ctrl.Antecedent(np.arange(0, 33000, 500), 'gasto')
    riesgo = ctrl.Consequent(np.arange(0, 1.1, 0.1), 'riesgo')

    salud['buena'] = fuzz.trimf(salud.universe, [1, 1, s_mid])
    salud['regular'] = fuzz.trimf(salud.universe, [1, s_mid, 4])
    salud['critica'] = fuzz.trimf(salud.universe, [s_mid, 4, 4])

    cgpa['bajo'] = fuzz.trimf(cgpa.universe, [2.0, 2.0, c_mid])
    cgpa['medio'] = fuzz.trimf(cgpa.universe, [2.2, c_mid, 3.9])
    cgpa['alto'] = fuzz.trimf(cgpa.universe, [c_mid, 4.0, 4.0])

    gasto['bajo'] = fuzz.trimf(gasto.universe, [0, 0, g_mid])
    gasto['medio'] = fuzz.trimf(gasto.universe, [4000, g_mid, 28000])
    gasto['alto'] = fuzz.trimf(gasto.universe, [g_mid, 32000, 32000])

    riesgo['bajo'] = fuzz.trimf(riesgo.universe, [0, 0, 0.5])
    riesgo['alto'] = fuzz.trimf(riesgo.universe, [0.4, 1, 1])

    r1 = ctrl.Rule(salud['critica'], riesgo['alto'])
    r2 = ctrl.Rule(salud['regular'] & cgpa['bajo'], riesgo['alto'])
    r3 = ctrl.Rule(salud['regular'] & gasto['alto'], riesgo['alto'])
    r4 = ctrl.Rule(salud['buena'], riesgo['bajo'])
    r5 = ctrl.Rule(salud['regular'] & cgpa['alto'] & gasto['bajo'], riesgo['bajo'])

    return ctrl.ControlSystemSimulation(ctrl.ControlSystem([r1, r2, r3, r4, r5])), umbral

def predecir(sim, umbral, X_data):
    preds = []
    for fila in X_data:
        sim.input['salud'] = np.clip(fila[0], 1, 4)
        sim.input['cgpa'] = np.clip(fila[1], 2.0, 4.0)
        sim.input['gasto'] = np.clip(fila[2], 0, 32000)
        try:
            sim.compute()
            preds.append(1 if sim.output['riesgo'] >= umbral else 0)
        except:
            preds.append(0)
    return np.array(preds)

X_sub, y_sub = X_train[:300], y_train[:300]

gene_space = [
    {'low': 1.5, 'high': 3.5},
    {'low': 2.5, 'high': 3.7},
    {'low': 6000, 'high': 24000},
    {'low': 0.3, 'high': 0.7}
]

def fitness_hibrido(ga_instance, solution, solution_idx):
    sim, umbral = construir_fis(solution)
    preds = predecir(sim, umbral, X_sub)
    return f1_score(y_sub, preds, average='weighted')

ga = pygad.GA(
    num_generations=15,
    num_parents_mating=4,
    fitness_func=fitness_hibrido,
    sol_per_pop=10,
    num_genes=4,
    gene_space=gene_space,
    random_seed=42
)
ga.run()

best_params, _, _ = ga.best_solution()
sim_opt, umbral_opt = construir_fis(best_params)
y_pred = predecir(sim_opt, umbral_opt, X_test)

f1 = f1_score(y_test, y_pred, average='weighted')
print(f"Hibrido Depresion - F1 Score: {f1:.4f}")
print(f"Parametros: {np.round(best_params, 3)}")

ga.plot_fitness(title="Evolucion Fitness - Depresion")
plt.savefig("fitness_depresion.png", dpi=300)