import numpy as np
import pandas as pd
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import pygad
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("insurance.csv")
df['smoker_num'] = df['smoker'].map({'yes': 1, 'no': 0})

X = df[['age', 'bmi', 'smoker_num']].values
y = df['charges'].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

def construir_fis(params):
    age_mid, bmi_mid, chg_low_end, chg_mid_peak, chg_high_start = params
    
    #asegura orden a <= b <= c
    c_mid_a = min(chg_low_end * 0.5, chg_mid_peak)
    c_mid_c = max(chg_mid_peak, min(65000, chg_high_start * 1.2))
    
    age = ctrl.Antecedent(np.arange(18, 65, 1), 'age')
    bmi = ctrl.Antecedent(np.arange(15, 55, 1), 'bmi')
    smoker = ctrl.Antecedent(np.arange(0, 1.1, 0.1), 'smoker')
    charges = ctrl.Consequent(np.arange(1000, 65000, 100), 'charges')

    age['baja'] = fuzz.trimf(age.universe, [18, 18, age_mid])
    age['media'] = fuzz.trimf(age.universe, [18, age_mid, 64])
    age['alta'] = fuzz.trimf(age.universe, [age_mid, 64, 64])

    bmi['bajo'] = fuzz.trimf(bmi.universe, [15, 15, bmi_mid])
    bmi['medio'] = fuzz.trimf(bmi.universe, [15, bmi_mid, 54])
    bmi['alto'] = fuzz.trimf(bmi.universe, [bmi_mid, 54, 54])

    smoker['no'] = fuzz.trimf(smoker.universe, [0, 0, 0.5])
    smoker['si'] = fuzz.trimf(smoker.universe, [0.5, 1, 1])

    charges['bajo'] = fuzz.trimf(charges.universe, [1000, 1000, chg_low_end])
    charges['medio'] = fuzz.trimf(charges.universe, [c_mid_a, chg_mid_peak, c_mid_c])
    charges['alto'] = fuzz.trimf(charges.universe, [chg_high_start, 65000, 65000])

    r1 = ctrl.Rule(smoker['no'] & age['baja'], charges['bajo'])
    r2 = ctrl.Rule(smoker['no'] & age['media'], charges['medio'])
    r3 = ctrl.Rule(smoker['no'] & age['alta'], charges['medio'])
    r4 = ctrl.Rule(smoker['si'] & bmi['bajo'], charges['medio'])
    r5 = ctrl.Rule(smoker['si'] & bmi['medio'], charges['alto'])
    r6 = ctrl.Rule(smoker['si'] & bmi['alto'], charges['alto'])
    r7 = ctrl.Rule(age['alta'] & bmi['alto'], charges['alto'])

    return ctrl.ControlSystemSimulation(ctrl.ControlSystem([r1, r2, r3, r4, r5, r6, r7]))

def predecir(sim, X_data):
    preds = []
    for fila in X_data:
        sim.input['age'] = np.clip(fila[0], 18, 64)
        sim.input['bmi'] = np.clip(fila[1], 15, 54)
        sim.input['smoker'] = fila[2]
        try:
            sim.compute()
            preds.append(sim.output['charges'])
        except:
            preds.append(np.mean(y_train))
    return np.array(preds)

gene_space = [
    {'low': 25, 'high': 55},
    {'low': 22, 'high': 42},
    {'low': 3000, 'high': 18000},
    {'low': 8000, 'high': 25000},
    {'low': 22000, 'high': 48000}
]

X_sub, y_sub = X_train[:250], y_train[:250]

def fitness_hibrido(ga_instance, solution, solution_idx):
    sim = construir_fis(solution)
    preds = predecir(sim, X_sub)
    return r2_score(y_sub, preds)

ga = pygad.GA(
    num_generations=15,
    num_parents_mating=4,
    fitness_func=fitness_hibrido,
    sol_per_pop=10,
    num_genes=5,
    gene_space=gene_space,
    random_seed=42
)
ga.run()

#modelo hibrido
best_params, _, _ = ga.best_solution()
sim_opt = construir_fis(best_params)
y_pred = predecir(sim_opt, X_test)

r2 = r2_score(y_test, y_pred)
r_val, _ = pearsonr(y_test, y_pred)
print(f"Hibrido Costos - R: {r_val:.4f} | R2: {r2:.4f}")
print(f"Vertices: {np.round(best_params, 2)}")

ga.plot_fitness(title="Evolucion Fitness - Costos")
plt.savefig("fitness_costos.png", dpi=300)