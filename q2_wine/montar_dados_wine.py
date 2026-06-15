# Questao 2 - Wine Quality
# Junta tinto + branco num unico arquivo. Alvo = quality.

import pandas as pd

tinto = pd.read_csv('winequality-red.csv', sep=';')
branco = pd.read_csv('winequality-white.csv', sep=';')

# coluna type guarda a origem (0 = branco, 1 = tinto)
tinto['type'] = 1
branco['type'] = 0

vinhos = pd.concat([tinto, branco], ignore_index=True)
vinhos.to_csv('winequality-all.csv', index=False)

print('Tintos:', tinto.shape, '| Brancos:', branco.shape)
print('Combinado:', vinhos.shape)
print('\nDistribuicao do alvo (quality):')
print(vinhos['quality'].value_counts().sort_index().to_string())
