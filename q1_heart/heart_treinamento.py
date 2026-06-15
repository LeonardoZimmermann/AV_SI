# Questao 1 - Heart Failure
# Treina o agrupamento (KMeans) de pacientes e salva o modelo.

import pandas as pd
import numpy as np
import math
import pickle
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist

dados = pd.read_csv('heart_failure.csv')
print('Dados originais:', dados.shape)

# binarias ficam como 0/1; normalizo so as continuas.
# DEATH_EVENT (desfecho) e time (acompanhamento) saem: um paciente novo nao os tem.
colunas_binarias = ['anaemia', 'diabetes', 'high_blood_pressure', 'sex', 'smoking']
colunas_continuas = ['age', 'creatinine_phosphokinase', 'ejection_fraction',
                     'platelets', 'serum_creatinine', 'serum_sodium']

dados_continuos = dados[colunas_continuas]
dados_binarios = dados[colunas_binarias]

# normaliza so as continuas e salva o normalizador p/ usar na inferencia
scaler = MinMaxScaler()
normalizador = scaler.fit(dados_continuos)
pickle.dump(normalizador, open('normalizador_heart.pkl', 'wb'))

continuos_norm = normalizador.transform(dados_continuos)
continuos_norm = pd.DataFrame(continuos_norm, columns=colunas_continuas)

# junta continuas normalizadas + binarias e guarda a ordem das colunas
dados_norm = continuos_norm.join(dados_binarios.reset_index(drop=True))
ordem_colunas = list(dados_norm.columns)
pickle.dump(ordem_colunas, open('ordem_colunas_heart.pkl', 'wb'))

print('\nMatriz de atributos (10 primeiras linhas):')
print(dados_norm.head(10))

# numero otimo de clusters pelo metodo do cotovelo (igual ao exemplo iris)
distorcoes = []
K = range(1, 21)
for i in K:
    cluster = KMeans(n_clusters=i, random_state=42, n_init=10).fit(dados_norm)
    distorcoes.append(
        sum(np.min(cdist(dados_norm, cluster.cluster_centers_, 'euclidean'),
                   axis=1)) / dados_norm.shape[0]
    )

x0, y0 = K[0], distorcoes[0]
xn, yn = K[-1], distorcoes[-1]
distancias = []
for i in range(len(distorcoes)):
    x, y = K[i], distorcoes[i]
    numerador = abs((yn - y0) * x - (xn - x0) * y + xn * y0 - yn * x0)
    denominador = math.sqrt((yn - y0) ** 2 + (xn - x0) ** 2)
    distancias.append(numerador / denominador)

numero_clusters_otimo = K[distancias.index(np.max(distancias))]
print('\nNumero otimo de clusters =', numero_clusters_otimo)

# treina o modelo final e salva
cluster_heart = KMeans(n_clusters=numero_clusters_otimo,
                       random_state=42, n_init=10).fit(dados_norm)
pickle.dump(cluster_heart, open('cluster_heart.pkl', 'wb'))

rotulos = pd.Series(cluster_heart.labels_, name='grupo')
print('\nPacientes por grupo:')
print(rotulos.value_counts().sort_index().to_string())
