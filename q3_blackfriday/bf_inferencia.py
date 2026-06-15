# Questao 3 - Black Friday
# Dada a circunstancia de uma venda, indica categoria, pagamento e faixa etaria,
# cada um com grau de certeza.

import pickle
import pandas as pd

modelos = {
    'Categoria do produto': pickle.load(open('bf_modelo_product_category.pkl', 'rb')),
    'Forma de pagamento':   pickle.load(open('bf_modelo_payment_method.pkl', 'rb')),
    'Faixa etaria':         pickle.load(open('bf_modelo_age_group.pkl', 'rb')),
}

# circunstancia da venda (informar so os atributos, sem os alvos e sem ids)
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

for titulo, modelo in modelos.items():
    pred = modelo.predict(venda)[0]
    proba = modelo.predict_proba(venda)[0]
    certeza = proba.max()
    ranking = sorted(zip(modelo.classes_, proba), key=lambda t: -t[1])
    print(f'>> {titulo}: {pred}  (certeza {certeza*100:.1f}%)')
    detalhe = ', '.join(f'{c}={p*100:.0f}%' for c, p in ranking[:3])
    print(f'   top probabilidades: {detalhe}\n')
