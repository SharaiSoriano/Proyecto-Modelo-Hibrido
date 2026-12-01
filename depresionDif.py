import numpy as np
import pandas as pd
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from sklearn.model_selection import train_test_split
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

#variables difusas
salud = ctrl.Antecedent(np.arange(1, 4.1, 0.2), 'salud')
cgpa = ctrl.Antecedent(np.arange(2.0, 4.1, 0.1), 'cgpa')
gasto = ctrl.Antecedent(np.arange(0, 33000, 500), 'gasto')
riesgo = ctrl.Consequent(np.arange(0, 1.1, 0.1), 'riesgo')

salud['buena'] = fuzz.trimf(salud.universe, [1, 1, 2.5])
salud['regular'] = fuzz.trimf(salud.universe, [1, 2.5, 4])
salud['critica'] = fuzz.trimf(salud.universe, [2.5, 4, 4])

cgpa['bajo'] = fuzz.trimf(cgpa.universe, [2.0, 2.0, 3.2])
cgpa['medio'] = fuzz.trimf(cgpa.universe, [2.5, 3.3, 3.8])
cgpa['alto'] = fuzz.trimf(cgpa.universe, [3.4, 4.0, 4.0])

gasto['bajo'] = fuzz.trimf(gasto.universe, [0, 0, 12000])
gasto['medio'] = fuzz.trimf(gasto.universe, [5000, 15000, 25000])
gasto['alto'] = fuzz.trimf(gasto.universe, [18000, 32000, 32000])

riesgo['bajo'] = fuzz.trimf(riesgo.universe, [0, 0, 0.5])
riesgo['alto'] = fuzz.trimf(riesgo.universe, [0.4, 1, 1])

#reglas
r1 = ctrl.Rule(salud['critica'], riesgo['alto'])
r2 = ctrl.Rule(salud['regular'] & cgpa['bajo'], riesgo['alto'])
r3 = ctrl.Rule(salud['regular'] & gasto['alto'], riesgo['alto'])
r4 = ctrl.Rule(salud['buena'], riesgo['bajo'])
r5 = ctrl.Rule(salud['regular'] & cgpa['alto'] & gasto['bajo'], riesgo['bajo'])

sistema = ctrl.ControlSystemSimulation(ctrl.ControlSystem([r1, r2, r3, r4, r5]))

#modelo
preds = []
for fila in X_test:
    sistema.input['salud'] = np.clip(fila[0], 1, 4)
    sistema.input['cgpa'] = np.clip(fila[1], 2.0, 4.0)
    sistema.input['gasto'] = np.clip(fila[2], 0, 32000)
    try:
        sistema.compute()
        preds.append(1 if sistema.output['riesgo'] >= 0.5 else 0)
    except:
        preds.append(0)

f1 = f1_score(y_test, preds, average='weighted')
print(f"Difuso Depresion - F1 Score: {f1:.4f}")