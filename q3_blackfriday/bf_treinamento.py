"""
QUESTAO 3 - Black Friday Sales
TREINAMENTO dos tres classificadores e calculo de TODAS as metricas pedidas.

O sistema preve, a partir da circunstancia de uma venda:
  - product_category  (categoria do produto)
  - payment_method    (forma de pagamento)
  - age_group         (faixa etaria do comprador)

Para cada alvo demonstramos (itens a e b):
  a) o pipeline ate o treinamento;
  b) acuracia global, acuracia por classe (matriz de confusao), f1-score,
     alem de especificidade e sensibilidade (macro, one-vs-rest).

------------------------------------------------------------------------------
PRE-PROCESSAMENTO IMPORTANTE (parte do item "a")
------------------------------------------------------------------------------
A base traz colunas IDENTIFICADORAS que NAO podem entrar como atributos:
  - transaction_id (100k valores unicos), customer_id, product_id.
Motivos:
  1) sao identificadores: aplicar one-hot criaria dezenas de milhares de
     colunas (estouro de memoria) e nao generalizam;
  2) VAZAMENTO DE DADO: product_id determina sozinho a product_category
     (cada produto pertence a uma unica categoria). Mante-lo daria uma
     acuracia artificialmente perfeita, sem valor real.
Regra automatica adotada: descartar colunas cujo nome termina em "id" e
qualquer coluna textual (nao-alvo) com cardinalidade alta (> 50 categorias).

DECISAO DE PROJETO: ao treinar um alvo, os outros dois alvos NAO entram como
atributos (demonstracoes independentes, sem usar uma predicao como entrada de
outra).
"""

import re
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             classification_report)


def achar_coluna(df, candidatos):
    norm = {c.lower().replace('_', '').replace(' ', ''): c for c in df.columns}
    for cand in candidatos:
        chave = cand.lower().replace('_', '').replace(' ', '')
        if chave in norm:
            return norm[chave]
    return None


def espec_sens_macro(cm):
    """especificidade e sensibilidade (macro, one-vs-rest) da matriz de confusao."""
    espec, sens = [], []
    total = cm.sum()
    for i in range(len(cm)):
        vp = cm[i, i]
        fn = cm[i, :].sum() - vp
        fp = cm[:, i].sum() - vp
        vn = total - vp - fn - fp
        sens.append(vp / (vp + fn) if (vp + fn) else 0.0)
        espec.append(vn / (vn + fp) if (vn + fp) else 0.0)
    return np.mean(espec), np.mean(sens), espec, sens


dados = pd.read_csv('black_friday.csv')
print('Dados:', dados.shape)

alvos = {
    'product_category': achar_coluna(dados, ['product_category', 'category']),
    'payment_method':   achar_coluna(dados, ['payment_method', 'payment']),
    'age_group':        achar_coluna(dados, ['age_group', 'age']),
}
colunas_alvo = [c for c in alvos.values() if c]
print('Colunas-alvo:', alvos)

ids = [c for c in dados.columns
       if re.search(r'id$', c, re.I) and c not in colunas_alvo]
alta_card = [c for c in dados.columns
             if c not in colunas_alvo and c not in ids
             and dados[c].dtype == object and dados[c].nunique() > 50]
descartar = ids + alta_card
print('Colunas descartadas (identificadores/alta cardinalidade):', descartar, '\n')

for nome_alvo, coluna_alvo in alvos.items():
    if coluna_alvo is None:
        print(f'!! alvo "{nome_alvo}" nao encontrado - pulando.\n')
        continue

    print('=' * 70)
    print(f'ALVO: {nome_alvo}  (coluna real: "{coluna_alvo}")')
    print('=' * 70)

    X = dados.drop(columns=colunas_alvo + descartar)
    y = dados[coluna_alvo].astype(str)

    col_num = X.select_dtypes(include=[np.number]).columns.tolist()
    col_cat = X.select_dtypes(exclude=[np.number]).columns.tolist()

    pre = ColumnTransformer([
        ('num', MinMaxScaler(), col_num),
        ('cat', OneHotEncoder(handle_unknown='ignore'), col_cat),
    ])
    modelo = Pipeline([
        ('pre', pre),
        # arvores podadas: modelo menor (cabe em repositorio Git) e menos
        # overfitting -> generaliza melhor que a floresta totalmente crescida.
        ('clf', RandomForestClassifier(n_estimators=120, max_depth=18,
                                       min_samples_leaf=20, random_state=42,
                                       n_jobs=-1)),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    modelo.fit(X_train, y_train)
    pred = modelo.predict(X_test)

    classes = sorted(y.unique())
    cm = confusion_matrix(y_test, pred, labels=classes)
    acc = accuracy_score(y_test, pred)
    baseline = y_test.value_counts(normalize=True).max()
    f1w = f1_score(y_test, pred, average='weighted')
    f1m = f1_score(y_test, pred, average='macro')
    espec_m, sens_m, espec, sens = espec_sens_macro(cm)

    print(f'\nAtributos usados: {list(X.columns)}')
    print(f'\nAcuracia global : {acc:.4f}   (baseline/maior classe: {baseline:.4f})')
    print(f'F1-score (weighted): {f1w:.4f}   F1-score (macro): {f1m:.4f}')
    print(f'Especificidade (macro): {espec_m:.4f}')
    print(f'Sensibilidade  (macro): {sens_m:.4f}')

    print('\nMatriz de confusao (linha=real, coluna=predito):')
    print(pd.DataFrame(cm, index=[f'real:{c}' for c in classes],
                       columns=[f'pred:{c}' for c in classes]).to_string())

    print('\nPor classe (acuracia=sensibilidade, especificidade):')
    for i, c in enumerate(classes):
        total_real = cm[i].sum()
        print(f'  {c:16s} acert={cm[i, i]}/{total_real} '
              f'sens={sens[i]:.3f} espec={espec[i]:.3f}')

    print('\nRelatorio (precision/recall/f1 por classe):')
    print(classification_report(y_test, pred, zero_division=0))

    arq = f'bf_modelo_{nome_alvo}.pkl'
    pickle.dump(modelo, open(arq, 'wb'))
    print(f'Modelo salvo: {arq}\n')

pickle.dump(colunas_alvo, open('bf_colunas_alvo.pkl', 'wb'))
pickle.dump(descartar, open('bf_colunas_descartar.pkl', 'wb'))
print('Treinamento concluido.')
