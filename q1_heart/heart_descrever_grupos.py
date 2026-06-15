# Questao 1 - Heart Failure
# Mostra o perfil medio de cada grupo (desnormalizando os centroides).

import pickle
import pandas as pd

colunas_continuas = ['age', 'creatinine_phosphokinase', 'ejection_fraction',
                     'platelets', 'serum_creatinine', 'serum_sodium']
colunas_binarias = ['anaemia', 'diabetes', 'high_blood_pressure', 'sex', 'smoking']

cluster_heart = pickle.load(open('cluster_heart.pkl', 'rb'))
normalizador = pickle.load(open('normalizador_heart.pkl', 'rb'))
ordem_colunas = pickle.load(open('ordem_colunas_heart.pkl', 'rb'))

centroides = pd.DataFrame(cluster_heart.cluster_centers_, columns=ordem_colunas)

# volta as continuas para a unidade original
cont = normalizador.inverse_transform(centroides[colunas_continuas])
cont = pd.DataFrame(cont, columns=colunas_continuas).round(1)

# binarias: proporcao media dentro do grupo
bina = centroides[colunas_binarias].round(2)

perfil = cont.join(bina)
perfil.index.name = 'grupo'
pd.set_option('display.width', 160)
pd.set_option('display.max_columns', 20)
print('Perfil medio de cada grupo:\n')
print(perfil)
