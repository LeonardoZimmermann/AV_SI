# Questao 1 - Heart Failure
# Recebe um paciente novo e diz a qual grupo ele pertence.

import pickle
import numpy as np
import pandas as pd

colunas_continuas = ['age', 'creatinine_phosphokinase', 'ejection_fraction',
                     'platelets', 'serum_creatinine', 'serum_sodium']
colunas_binarias = ['anaemia', 'diabetes', 'high_blood_pressure', 'sex', 'smoking']

# paciente desconhecido (num sistema real viria de um formulario)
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

# mesmo pre-processamento do treino
normalizador = pickle.load(open('normalizador_heart.pkl', 'rb'))
ordem_colunas = pickle.load(open('ordem_colunas_heart.pkl', 'rb'))

continuos_norm = normalizador.transform(paciente_novo[colunas_continuas])
continuos_norm = pd.DataFrame(continuos_norm, columns=colunas_continuas)

paciente_norm = continuos_norm.join(paciente_novo[colunas_binarias].reset_index(drop=True))
paciente_norm = paciente_norm[ordem_colunas]

# inferir o grupo
cluster_heart = pickle.load(open('cluster_heart.pkl', 'rb'))
grupo = cluster_heart.predict(paciente_norm)[0]
print('Paciente desconhecido pertence ao GRUPO (cluster):', grupo)

# distancia a cada centroide (quao bom e o encaixe)
dists = np.linalg.norm(cluster_heart.cluster_centers_ - paciente_norm.values, axis=1)
print('\nDistancia a cada centroide:')
for g, d in enumerate(dists):
    marca = '  <-- mais proximo' if g == grupo else ''
    print(f'  grupo {g}: {d:.4f}{marca}')
