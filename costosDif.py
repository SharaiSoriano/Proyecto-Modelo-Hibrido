import numpy as np
import pandas as pd
import skfuzzy as fuzz
from skfuzzy import control as ctrl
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

#variables difusas
age = ctrl.Antecedent(np.arange(18, 65, 1), 'age')
bmi = ctrl.Antecedent(np.arange(15, 55, 1), 'bmi')
smoker = ctrl.Antecedent(np.arange(0, 1.1, 0.1), 'smoker')
charges = ctrl.Consequent(np.arange(1000, 65000, 100), 'charges')

age['baja'] = fuzz.trimf(age.universe, [18, 18, 41])
age['media'] = fuzz.trimf(age.universe, [18, 41, 64])
age['alta'] = fuzz.trimf(age.universe, [41, 64, 64])

bmi['bajo'] = fuzz.trimf(bmi.universe, [15, 15, 34])
bmi['medio'] = fuzz.trimf(bmi.universe, [15, 34, 54])
bmi['alto'] = fuzz.trimf(bmi.universe, [34, 54, 54])

smoker['no'] = fuzz.trimf(smoker.universe, [0, 0, 0.5])
smoker['si'] = fuzz.trimf(smoker.universe, [0.5, 1, 1])

charges['bajo'] = fuzz.trimf(charges.universe, [1000, 1000, 20000])
charges['medio'] = fuzz.trimf(charges.universe, [10000, 32000, 48000])
charges['alto'] = fuzz.trimf(charges.universe, [40000, 65000, 65000])

#reglas
r1 = ctrl.Rule(smoker['no'] & age['baja'], charges['bajo'])
r2 = ctrl.Rule(smoker['no'] & age['media'], charges['medio'])
r3 = ctrl.Rule(smoker['no'] & age['alta'], charges['medio'])
r4 = ctrl.Rule(smoker['si'] & bmi['bajo'], charges['medio'])
r5 = ctrl.Rule(smoker['si'] & bmi['medio'], charges['alto'])
r6 = ctrl.Rule(smoker['si'] & bmi['alto'], charges['alto'])
r7 = ctrl.Rule(age['alta'] & bmi['alto'], charges['alto'])

sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem([r1, r2, r3, r4, r5, r6, r7]))

#evaluar modelo
preds = []
for fila in X_test:
    sim.input['age'] = np.clip(fila[0], 18, 64)
    sim.input['bmi'] = np.clip(fila[1], 15, 54)
    sim.input['smoker'] = fila[2]
    try:
        sim.compute()
        preds.append(sim.output['charges'])
    except:
        preds.append(np.mean(y_train))

r2 = r2_score(y_test, preds)
r_val, _ = pearsonr(y_test, preds)
print(f"Difuso Costos - R: {r_val:.4f} | R2: {r2:.4f}")