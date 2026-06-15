"""
QUESTAO 1 - Heart Failure
INFERENCIA (item "c"): receber um paciente DESCONHECIDO e indicar a qual
grupo (cluster) ele pertence / e mais similar.

O paciente novo passa EXATAMENTE pelo mesmo pre-processamento do treino:
  - as colunas continuas sao normalizadas com o MESMO normalizador salvo;
  - as colunas binarias permanecem como 0/1;
  - a ordem das colunas e a mesma usada no treino.
"""

import pickle
import pandas as pd

colunas_continuas = ['age', 'creatinine_phosphokinase', 'ejection_fraction',
                     'platelets', 'serum_creatinine', 'serum_sodium']
colunas_binarias = ['anaemia', 'diabetes', 'high_blood_pressure', 'sex', 'smoking']

# ---------------------------------------------------------------------------
# 1) Paciente desconhecido (num sistema real, viria de um formulario/API)
# ---------------------------------------------------------------------------
paciente_novo = pd.DataFrame([{
    'age': 65.0,
    'creatinine_phosphokinase': 146,
    'ejection_fraction': 20,
    'platelets': 162000.0,
    'serum_creatinine': 1.3,
    'serum_sodium': 129,
    'anaemia': 1,
    'diabetes': 0,
    'high_blood_pressure': 0,
    'sex': 1,
    'smoking': 0,
}])

# ---------------------------------------------------------------------------
# 2) Pre-processar igual ao treino
# ---------------------------------------------------------------------------
normalizador = pickle.load(open('normalizador_heart.pkl', 'rb'))
ordem_colunas = pickle.load(open('ordem_colunas_heart.pkl', 'rb'))

continuos_norm = normalizador.transform(paciente_novo[colunas_continuas])
continuos_norm = pd.DataFrame(continuos_norm, columns=colunas_continuas)

paciente_norm = continuos_norm.join(
    paciente_novo[colunas_binarias].reset_index(drop=True)
)
# garantir a MESMA ordem de colunas do treino
paciente_norm = paciente_norm[ordem_colunas]

# ---------------------------------------------------------------------------
# 3) Inferir o grupo
# ---------------------------------------------------------------------------
cluster_heart = pickle.load(open('cluster_heart.pkl', 'rb'))
grupo = cluster_heart.predict(paciente_norm)[0]

print('Paciente desconhecido pertence ao GRUPO (cluster):', grupo)

# Bonus: distancia a cada centroide (quao "certo" e o encaixe)
import numpy as np
dists = np.linalg.norm(cluster_heart.cluster_centers_ - paciente_norm.values, axis=1)
print('\nDistancia do paciente a cada centroide:')
for g, d in enumerate(dists):
    marca = '  <-- mais proximo' if g == grupo else ''
    print(f'  grupo {g}: {d:.4f}{marca}')
