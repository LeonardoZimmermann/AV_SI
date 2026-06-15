"""
QUESTAO 1 - Heart Failure Clinical Records
TREINAMENTO do sistema de agrupamento (clusterizacao) de pacientes.

Objetivo: treinar um sistema que recebe os dados de um paciente desconhecido
e indica a qual GRUPO (cluster) ele pertence / e mais similar.

------------------------------------------------------------------------------
JUSTIFICATIVA DO METAESTIMADOR (item "a")
------------------------------------------------------------------------------
A tarefa NAO tem um rotulo de "grupo" para ser predito: queremos DESCOBRIR
agrupamentos naturais de pacientes parecidos. Isso e aprendizado NAO
supervisionado -> usamos CLUSTERIZACAO.

Escolhemos o K-Means porque:
  - e um metaestimador: ele se ajusta iterativamente, recolocando os centroides
    ate convergir (mesmo papel do KMeans usado no exemplo Iris em sala);
  - opera sobre distancia euclidiana num espaco normalizado, o que se encaixa
    nas variaveis numericas dos pacientes;
  - expoe o metodo .predict(), que permite atribuir um PACIENTE NOVO ao
    centroide mais proximo (exatamente o que a questao pede na inferencia);
  - o numero otimo de grupos (k) e escolhido pelo metodo do "cotovelo"
    (distorcao), o mesmo procedimento visto em sala no exemplo Iris.

------------------------------------------------------------------------------
TRATAMENTO DOS ATRIBUTOS BINARIOS (atencao pedida no enunciado, item "b")
------------------------------------------------------------------------------
A base tem atributos continuos e atributos BINARIOS (0/1):
  binarios : anaemia, diabetes, high_blood_pressure, sex, smoking, DEATH_EVENT
  continuos: age, creatinine_phosphokinase, ejection_fraction, platelets,
             serum_creatinine, serum_sodium, time

Decisoes (e o porque):
  1) NAO aplicar one-hot nos binarios. Eles JA sao indicadores 0/1; aplicar
     get_dummies criaria colunas redundantes e dobraria o peso desses atributos
     na distancia euclidiana, distorcendo os grupos.
  2) NAO normalizar os binarios com MinMax. Eles JA estao na escala [0,1].
     Normalizamos APENAS as colunas continuas para [0,1], de modo que todos os
     atributos (continuos normalizados e binarios) contribuam de forma
     comparavel para a distancia euclidiana. Se nao normalizassemos as continuas,
     'platelets' (~250000) dominaria completamente a distancia e os binarios
     seriam ignorados.
  3) Remover DEATH_EVENT e time do espaco de atributos do agrupamento:
       - DEATH_EVENT e o DESFECHO do estudo (variavel alvo), nao um descritor
         clinico do paciente. Um paciente "desconhecido" que chega para
         atendimento ainda nao tem esse dado.
       - time e o periodo de acompanhamento (follow-up), tambem so conhecido
         apos o estudo; um paciente novo nao possui esse valor.
     Mantemos apenas atributos disponiveis no momento do atendimento.
"""

import pandas as pd
import numpy as np
import math
import pickle
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist

# ---------------------------------------------------------------------------
# 1) Abrir os dados
# ---------------------------------------------------------------------------
dados = pd.read_csv('heart_failure.csv')   # separador padrao = ','
print('Dados originais:', dados.shape)

# ---------------------------------------------------------------------------
# 2) Definir os grupos de colunas
# ---------------------------------------------------------------------------
colunas_binarias = ['anaemia', 'diabetes', 'high_blood_pressure', 'sex', 'smoking']
# DEATH_EVENT e time NAO entram (ver justificativa no cabecalho)
colunas_excluidas = ['DEATH_EVENT', 'time']
colunas_continuas = ['age', 'creatinine_phosphokinase', 'ejection_fraction',
                     'platelets', 'serum_creatinine', 'serum_sodium']

dados_continuos = dados[colunas_continuas]
dados_binarios = dados[colunas_binarias]

# ---------------------------------------------------------------------------
# 3) Pre-processamento: normalizar SOMENTE as continuas
# ---------------------------------------------------------------------------
scaler = MinMaxScaler()
normalizador = scaler.fit(dados_continuos)
# salvar o normalizador para reutilizar na inferencia (paciente novo)
pickle.dump(normalizador, open('normalizador_heart.pkl', 'wb'))

continuos_norm = normalizador.transform(dados_continuos)
continuos_norm = pd.DataFrame(continuos_norm, columns=colunas_continuas)

# Recompor: continuas normalizadas + binarias (inalteradas)
dados_norm = continuos_norm.join(dados_binarios.reset_index(drop=True))
# guardar a ordem das colunas usada no treino (a inferencia precisa respeitar)
ordem_colunas = list(dados_norm.columns)
pickle.dump(ordem_colunas, open('ordem_colunas_heart.pkl', 'wb'))

print('\nMatriz de atributos para o agrupamento (10 primeiras linhas):')
print(dados_norm.head(10))
print('\nColunas usadas no agrupamento:', ordem_colunas)

# ---------------------------------------------------------------------------
# 4) Hiperparametrizacao: numero otimo de clusters (metodo do cotovelo)
#    Mesmo metodo do exemplo Iris: maior distancia perpendicular a reta que
#    liga o primeiro ao ultimo ponto da curva de distorcao.
# ---------------------------------------------------------------------------
distorcoes = []
K = range(1, 21)  # 1..20 clusters (299 pacientes nao pedem mais que isso)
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

# ---------------------------------------------------------------------------
# 5) Treinar o modelo final e salvar
# ---------------------------------------------------------------------------
cluster_heart = KMeans(n_clusters=numero_clusters_otimo,
                       random_state=42, n_init=10).fit(dados_norm)
pickle.dump(cluster_heart, open('cluster_heart.pkl', 'wb'))

# Quantos pacientes ficaram em cada grupo
rotulos = pd.Series(cluster_heart.labels_, name='grupo')
print('\nPacientes por grupo:')
print(rotulos.value_counts().sort_index().to_string())
print('\nModelos salvos: cluster_heart.pkl, normalizador_heart.pkl, '
      'ordem_colunas_heart.pkl')
