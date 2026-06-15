"""
QUESTAO 2 - Wine Quality
PASSO 1: montar UM unico arquivo com os dados de vinhos tintos e brancos,
mantendo os nomes das colunas.

Os arquivos originais usam separador ';'. Acrescentamos a coluna 'type'
(0 = branco, 1 = tinto), pois a origem do vinho e uma informacao util e
disponivel; ela passa a ser mais um atributo do modelo.
"""

import pandas as pd

tinto = pd.read_csv('winequality-red.csv', sep=';')
branco = pd.read_csv('winequality-white.csv', sep=';')

tinto['type'] = 1     # tinto
branco['type'] = 0    # branco

vinhos = pd.concat([tinto, branco], ignore_index=True)

# salvar o arquivo combinado (separador ',' e nomes de colunas no cabecalho)
vinhos.to_csv('winequality-all.csv', index=False)

print('Tintos:', tinto.shape, '| Brancos:', branco.shape)
print('Combinado:', vinhos.shape)
print('Colunas:', list(vinhos.columns))
print('\nDistribuicao do alvo (quality):')
print(vinhos['quality'].value_counts().sort_index().to_string())
print('\nArquivo salvo: winequality-all.csv')
