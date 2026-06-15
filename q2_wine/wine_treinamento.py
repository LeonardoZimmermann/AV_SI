"""
QUESTAO 2 - Wine Quality
PASSO 2: pipeline de treinamento + avaliacao de varios classificadores.

Atende aos itens:
  a) fluxo de procedimentos ate o treinamento (pipeline);
  b) acuracia global, acuracia por classe (via matriz de confusao) e f1-score;
  c) justificar qual modelo e o mais adequado para implantacao.

Alvo (classe): coluna 'quality'.
"""

import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             classification_report)

# ---------------------------------------------------------------------------
# 1) Carregar o arquivo unico montado no passo anterior
# ---------------------------------------------------------------------------
dados = pd.read_csv('winequality-all.csv')
X = dados.drop(columns=['quality'])
y = dados['quality']

print('Atributos:', list(X.columns))
print('Classes (quality):', sorted(y.unique()))

# ---------------------------------------------------------------------------
# 2) Separar treino/teste (estratificado: preserva a proporcao das classes,
#    importante porque 'quality' e bem desbalanceado)
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# ---------------------------------------------------------------------------
# 3) Definir os metaestimadores candidatos.
#    Cada um vai dentro de um Pipeline com MinMaxScaler (a normalizacao ajuda
#    KNN e Regressao Logistica; nas arvores e indiferente).
# ---------------------------------------------------------------------------
candidatos = {
    'DecisionTree': DecisionTreeClassifier(random_state=42),
    'RandomForest': RandomForestClassifier(n_estimators=300, random_state=42,
                                           n_jobs=-1),
    'KNN': KNeighborsClassifier(n_neighbors=7),
    'GradientBoosting': HistGradientBoostingClassifier(random_state=42),
    'LogisticRegression': LogisticRegression(max_iter=2000),
}

resultados = {}
for nome, modelo in candidatos.items():
    pipe = Pipeline([('scaler', MinMaxScaler()), ('clf', modelo)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, pred)
    f1w = f1_score(y_test, pred, average='weighted')
    f1m = f1_score(y_test, pred, average='macro')
    resultados[nome] = {'pipe': pipe, 'acc': acc, 'f1w': f1w, 'f1m': f1m}
    print(f'{nome:20s} acc={acc:.4f}  f1_weighted={f1w:.4f}  f1_macro={f1m:.4f}')

# ---------------------------------------------------------------------------
# 4) Selecionar o melhor (criterio: maior f1_weighted; desempate por acuracia)
# ---------------------------------------------------------------------------
melhor_nome = max(resultados,
                  key=lambda n: (resultados[n]['f1w'], resultados[n]['acc']))
melhor = resultados[melhor_nome]['pipe']
print('\n==> MELHOR MODELO:', melhor_nome)

# ---------------------------------------------------------------------------
# 5) Metricas detalhadas do melhor modelo (item b)
# ---------------------------------------------------------------------------
pred = melhor.predict(X_test)
classes = sorted(y.unique())
cm = confusion_matrix(y_test, pred, labels=classes)

print('\nAcuracia global:', round(accuracy_score(y_test, pred), 4))
print('F1-score (weighted):', round(f1_score(y_test, pred, average='weighted'), 4))
print('F1-score (macro)   :', round(f1_score(y_test, pred, average='macro'), 4))

print('\nMatriz de confusao (linhas = real, colunas = predito):')
print(pd.DataFrame(cm, index=[f'real_{c}' for c in classes],
                   columns=[f'pred_{c}' for c in classes]).to_string())

# Acuracia POR CLASSE = acertos da classe / total real da classe (diagonal/linha)
print('\nAcuracia por classe (a partir da matriz de confusao):')
for i, c in enumerate(classes):
    total_real = cm[i].sum()
    acertos = cm[i, i]
    taxa = acertos / total_real if total_real else 0.0
    print(f'  quality={c}: {acertos}/{total_real} = {taxa:.3f}')

print('\nRelatorio completo (precision/recall/f1 por classe):')
print(classification_report(y_test, pred, zero_division=0))

# ---------------------------------------------------------------------------
# 6) Salvar o melhor modelo (pipeline ja inclui o scaler)
# ---------------------------------------------------------------------------
pickle.dump(melhor, open('wine_modelo.pkl', 'wb'))
pickle.dump(list(X.columns), open('wine_colunas.pkl', 'wb'))
print('\nModelo salvo: wine_modelo.pkl (pipeline com scaler + classificador)')
