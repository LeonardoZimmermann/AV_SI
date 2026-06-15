"""
QUESTAO 3 - Black Friday Sales
INFERENCIA (item c): dada a circunstancia de uma venda, o sistema indica
  - a categoria de produto mais provavel
  - a forma de pagamento mais provavel
  - a faixa etaria mais provavel do comprador
Cada indicacao vem com um GRAU DE CERTEZA, baseado no score (probabilidade)
da classificacao.

Observacao honesta: nesta base, apenas 'product_category' e previsivel acima
do acaso. Para 'payment_method' e 'age_group' o modelo opera no nivel do
baseline (a propria base nao tem padrao aprendivel para esses dois alvos), e
o grau de certeza sera baixo e pouco discriminante - o que e o resultado
correto a reportar.
"""

import pickle
import pandas as pd

modelos = {
    'Categoria do produto': pickle.load(open('bf_modelo_product_category.pkl', 'rb')),
    'Forma de pagamento':   pickle.load(open('bf_modelo_payment_method.pkl', 'rb')),
    'Faixa etaria':         pickle.load(open('bf_modelo_age_group.pkl', 'rb')),
}

# Circunstancia de uma venda (num sistema real, viria do ponto de venda).
# Basta informar os ATRIBUTOS da venda (sem os alvos e sem os identificadores).
venda = pd.DataFrame([{
    'gender': 'Female',
    'city': 'San Francisco',
    'customer_segment': 'Loyal',
    'original_price': 820.00,
    'discount_pct': 30,
    'final_price': 574.00,
    'quantity': 1,
    'purchase_amount': 574.00,
    'purchase_date': '2025-11-24',
    'purchase_hour': 20,
    'is_weekend': 0,
    'is_black_friday': 1,
}])


def prever(modelo, venda):
    pred = modelo.predict(venda)[0]
    proba = modelo.predict_proba(venda)[0]
    certeza = proba.max()
    ranking = sorted(zip(modelo.classes_, proba), key=lambda t: -t[1])
    return pred, certeza, ranking


print('Circunstancia da venda:')
print(venda.to_string(index=False))
print()

for titulo, modelo in modelos.items():
    pred, certeza, ranking = prever(modelo, venda)
    print(f'>> {titulo}: {pred}  (certeza {certeza*100:.1f}%)')
    detalhe = ', '.join(f'{c}={p*100:.0f}%' for c, p in ranking[:3])
    print(f'   top probabilidades: {detalhe}')
    print()
