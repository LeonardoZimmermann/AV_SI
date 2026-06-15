# Avaliação Semestral — Parte Prática (Aprendizado de Máquina)

Três sistemas inteligentes implementados em Python (scikit-learn), um por questão.
Estrutura organizada por pasta, cada uma com scripts de **treinamento** e de
**inferência** separados, no mesmo estilo dos exemplos vistos em sala.

```
trabalho/
├── q1_heart/          Questão 1 — Heart Failure (clusterização)
├── q2_wine/           Questão 2 — Wine Quality (classificação)
├── q3_blackfriday/    Questão 3 — Black Friday (3 classificadores)
├── dados/             cópias dos datasets baixados
└── requirements.txt
```

## Como rodar

```bash
pip install -r requirements.txt

# Questão 1
cd q1_heart
python heart_treinamento.py        # pré-processa, escolhe k e treina
python heart_inferencia.py         # classifica um paciente novo
python heart_descrever_grupos.py   # interpreta o perfil de cada grupo

# Questão 2
cd ../q2_wine
python montar_dados_wine.py        # junta tinto + branco em um único CSV
python wine_treinamento.py         # compara 5 modelos, mede tudo, salva o melhor
python wine_inferencia.py          # prevê a qualidade de um vinho novo

# Questão 3
cd ../q3_blackfriday
python bf_treinamento.py           # descarta ids, treina os 3 alvos, mede tudo
python bf_inferencia.py            # prevê categoria, pagamento e faixa etária
```

---

## Questão 1 — Heart Failure (agrupamento de pacientes)

**a) Justificativa do metaestimador.** A tarefa não tem um rótulo de "grupo" a
ser predito — queremos *descobrir* agrupamentos de pacientes semelhantes. É
aprendizado **não supervisionado**, então usamos **clusterização com K-Means**.
O K-Means é um metaestimador (ajusta os centroides iterativamente até convergir,
mesmo papel do exemplo Iris de sala), opera por distância euclidiana num espaço
normalizado e expõe `.predict()`, o que permite encaixar um **paciente novo** no
centroide mais próximo. O número de grupos (k) é escolhido pelo **método do
cotovelo** (distorção + maior distância perpendicular à reta), idêntico ao Iris.
O resultado foi **k = 6**.

**b) Pré-processamento e o tratamento dos atributos binários** (o ponto que o
enunciado pede atenção):

| Tipo | Colunas | Tratamento |
|------|---------|------------|
| Binárias | anaemia, diabetes, high_blood_pressure, sex, smoking | **mantidas como 0/1** |
| Contínuas | age, creatinine_phosphokinase, ejection_fraction, platelets, serum_creatinine, serum_sodium | **MinMax → [0,1]** |
| Excluídas | DEATH_EVENT, time | removidas (ver abaixo) |

- **Não aplicar one-hot** nas binárias: elas já são indicadores 0/1; `get_dummies`
  criaria colunas redundantes e dobraria o peso desses atributos na distância.
- **Normalizar só as contínuas**: as binárias já estão em [0,1]. Sem normalizar as
  contínuas, `platelets` (~250 000) dominaria a distância e as binárias seriam
  ignoradas. Normalizando, todos os atributos contribuem de forma comparável.
- **Excluir DEATH_EVENT e time**: `DEATH_EVENT` é o *desfecho* do estudo (variável
  alvo, não um descritor clínico) e `time` é o tempo de acompanhamento — nenhum
  dos dois está disponível para um paciente novo no momento do atendimento.

**c) Inferência.** `heart_inferencia.py` recebe um paciente desconhecido, aplica o
mesmo pré-processamento (normalizador salvo) e retorna o grupo, além da distância
a cada centroide. `heart_descrever_grupos.py` desnormaliza os centroides e revela
perfis interpretáveis (ex.: um grupo concentra fumantes, outro hipertensos).

---

## Questão 2 — Wine Quality (classificação)

Os arquivos de tinto e branco (separador `;`) são unidos em
`winequality-all.csv`, com a coluna `type` (0 = branco, 1 = tinto). Alvo: `quality`.

**a) Pipeline.** Cada modelo roda dentro de um `Pipeline(MinMaxScaler → classificador)`.
Split estratificado 70/30 (preserva a proporção das classes, que é bem desbalanceada).

**b) Resultados** (conjunto de teste):

| Modelo | Acurácia | F1 (weighted) | F1 (macro) |
|--------|---------:|--------------:|-----------:|
| **RandomForest** | **0,686** | **0,676** | **0,407** |
| GradientBoosting | 0,660 | 0,653 | 0,400 |
| DecisionTree | 0,584 | 0,584 | 0,353 |
| KNN | 0,553 | 0,540 | 0,268 |
| LogisticRegression | 0,527 | 0,489 | 0,207 |

A acurácia por classe (diagonal da matriz de confusão) e o `classification_report`
completo são impressos pelo script. As classes raras (quality 3 e 9, com pouquíssimos
exemplos) têm recall baixo — comportamento esperado num alvo tão desbalanceado.

**c) Modelo mais adequado.** O **RandomForest** tem a melhor acurácia global e o melhor
F1 ponderado, é robusto a atributos em escalas diferentes, lida bem com o
desbalanceamento e fornece `predict_proba` (grau de certeza) para a inferência —
por isso é o escolhido para implantação. O modelo salvo (`wine_modelo.pkl`) já
inclui o scaler dentro do pipeline.

---

## Questão 3 — Black Friday (três classificadores)

Base real: `retail_black_friday_sales_100k.csv` (100 000 vendas, 18 colunas),
salva como `black_friday.csv` na pasta.

**Pré-processamento essencial.** O pipeline **descarta automaticamente os
identificadores** (`transaction_id`, `customer_id`, `product_id`). Isso é
crítico: além de evitarem o estouro de memória no one-hot, o `product_id`
*determina* a `product_category` (cada produto é de uma única categoria) — mantê-lo
seria **vazamento de dado** e daria acurácia falsamente perfeita. As florestas
são **podadas** (`max_depth=18`, `min_samples_leaf=20`) para gerar modelos
pequenos (caberem no Git) e generalizarem melhor.

O sistema treina três classificadores (RandomForest), um por alvo:
`product_category`, `payment_method`, `age_group`. Ao treinar um alvo, os outros
dois são removidos dos atributos.

**a) Pipeline.** `ColumnTransformer` (MinMax nas numéricas + OneHot nas
categóricas) → RandomForest, split estratificado 70/30.

**b) Resultados reais** (conjunto de teste):

| Alvo | Acurácia | Baseline | F1 (weighted) | Especificidade | Sensibilidade |
|------|---------:|---------:|--------------:|---------------:|--------------:|
| product_category | **0,338** | 0,102 | 0,324 | 0,926 | 0,338 |
| payment_method | 0,162 | 0,168 | 0,162 | 0,832 | 0,162 |
| age_group | 0,202 | 0,202 | 0,201 | 0,800 | 0,202 |

> **Leitura honesta dos resultados:** só **`product_category` é previsível** (acurácia
> ~3× o baseline). **`payment_method` e `age_group` ficam no nível do acaso** — nesta
> base, a forma de pagamento e a faixa etária são atribuídas de forma essencialmente
> aleatória em relação à circunstância da venda, então nenhum modelo prevê acima do
> chute. Isso é uma **propriedade do dataset, não do código**, e é o resultado correto
> a reportar. Vale registrar isso na entrega (com a matriz de confusão "borrada"
> desses dois alvos como evidência).

**c) Funcionamento.** `bf_inferencia.py` recebe a circunstância de uma venda e
indica os três alvos, **cada um com grau de certeza** (maior probabilidade). Repare
que a certeza de `product_category` é alta e discriminante, enquanto a de
`payment_method`/`age_group` fica achatada perto do uniforme — o próprio score
*demonstra* a ausência de padrão nesses dois.

---

## Nota de integridade

Este código é uma implementação de referência completa e testada nas bases reais.
Como é avaliação valendo nota, rode você mesmo antes de entregar, confira os números
no seu ambiente e esteja preparado para explicar as decisões — sobretudo o tratamento
dos atributos binários na Q1, a escolha do modelo na Q2, e o **descarte de
identificadores (anti-vazamento) na Q3**, além da leitura honesta de que dois dos três
alvos da Q3 não têm padrão aprendível. O professor cobra esse raciocínio.
