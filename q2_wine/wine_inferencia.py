"""
QUESTAO 2 - Wine Quality
PASSO 3: modulo de inferencia. Demonstra o modelo treinado em funcionamento,
recebendo um vinho novo e prevendo sua qualidade, com grau de certeza.
"""

import pickle
import numpy as np
import pandas as pd

modelo = pickle.load(open('wine_modelo.pkl', 'rb'))
colunas = pickle.load(open('wine_colunas.pkl', 'rb'))

# Vinho novo (num sistema real, viria de um sensor/laboratorio/formulario).
# A ordem das colunas deve bater com 'colunas'.
vinho_novo = pd.DataFrame([{
    'fixed acidity': 7.0,
    'volatile acidity': 0.27,
    'citric acid': 0.36,
    'residual sugar': 20.7,
    'chlorides': 0.045,
    'free sulfur dioxide': 45.0,
    'total sulfur dioxide': 170.0,
    'density': 1.001,
    'pH': 3.0,
    'sulphates': 0.45,
    'alcohol': 8.8,
    'type': 0,   # 0 = branco, 1 = tinto
}])[colunas]

pred = modelo.predict(vinho_novo)[0]
proba = modelo.predict_proba(vinho_novo)[0]
classes = modelo.classes_

# grau de certeza = maior probabilidade
certeza = proba.max()

print('Qualidade prevista (quality):', pred)
print(f'Grau de certeza: {certeza*100:.1f}%')
print('\nProbabilidade por classe:')
for c, p in sorted(zip(classes, proba), key=lambda t: -t[1]):
    print(f'  quality={c}: {p*100:5.1f}%')
