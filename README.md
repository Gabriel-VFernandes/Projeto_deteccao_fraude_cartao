# Detecção de Fraudes em Cartão de Crédito

Projeto de classificação desbalanceada em Python (desenvolvido para Google Colab / Jupyter) voltado à identificação de transações fraudulentas no dataset **Credit Card Fraud Detection**, comparando modelos lineares e baseados em árvores, ajustando limiar de decisão e aplicando explicabilidade global e local com **SHAP**.

## Visão Geral do Dataset

- **Fonte:** 'https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv'
- **Dimensões:** `284.807` linhas e `31` colunas (`Time`, `V1`–`V28`, `Amount` e alvo `Class`)
- **Valores nulos:** `0`
- **Distribuição de classes:**
  - `0` (normal): `284.315` (`99,8273%`)
  - `1` (fraude): `492` (`0,1727%`)

## Estrutura do Notebook

1. **Bibliotecas:** importação de `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `xgboost` e `shap` (com instalação automática de `xgboost` e `shap` caso não estejam presentes), fixando `RANDOM_STATE = 42`.
2. **Carregamento dos dados:** inspeção inicial, proporção/contagem de classes, checagem de nulos, gráfico de contagem em escala logarítmica e boxplot de `Amount` (sem outliers).
3. **Preparação:** criação de `Amount_log = np.log1p(Amount)`, divisão estratificada `80/20` (`56.962` amostras de teste; taxa de fraude de `0,1729%` no treino e `0,1720%` no teste) e padronização de referência (`StandardScaler`).
4. **Treinamento:** comparação de **Logistic Regression (Baseline)**, **Random Forest (balanced)** e **XGBoost** (com `scale_pos_weight` calculado no treino) no limiar `0.5`.
5. **Avaliação:** curvas **ROC** e **Precision-Recall** no conjunto de teste[cite: 4].
6. **Ajustes:** `Pipeline` (`StandardScaler` + `RandomForestClassifier` com `max_samples=0.5`) otimizado via `GridSearchCV` (`StratifiedKFold`, `3` folds, `scoring="recall"`) e comparação dos limiares `0.5` e `0.3`.
7. **Explicação:** importância de variáveis (Top 15) e explicação global (`summary_plot`) e local (`waterfall`) com `shap.TreeExplainer`.

## Resultados Comparativos (Limiar `0.5`)

Conjunto de teste: `56.962` transações (`56.864` normais e `98` fraudes).

| Modelo | Recall (Fraude) | Precision (Fraude) | F1 (Fraude) | PR-AUC | ROC-AUC | Matriz de Confusão |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | 0.9184 | 0.0612 | 0.1147 | 0.7194 | 0.9719 | `[[55483, 1381], [8, 90]]` |
| XGBoost | 0.8673 | 0.8416 | 0.8543 | 0.8767 | 0.9814 | `[[56848, 16], [13, 85]]` |
| Random Forest (balanced) | 0.8061 | 0.8404 | 0.8229 | 0.8272 | 0.9810 | `[[56849, 15], [19, 79]]` |

- A **Logistic Regression** obteve o maior recall, porém com alta quantidade de falsos positivos (`1.381`), resultando em precisão baixa (`0.0612`).
- O **XGBoost** apresentou o melhor equilíbrio geral entre detecção e precisão (`F1 = 0.8543`, `PR-AUC = 0.8767`).

## Ajuste de Hiperparâmetros e Limiar (Random Forest)

- **Melhores hiperparâmetros (`GridSearchCV`):** `{'rf__max_depth': 8, 'rf__min_samples_leaf': 3, 'rf__n_estimators': 150}`
- **Melhor Recall médio (CV):** `0.7868`

| Limiar | Recall (Fraude) | Precision (Fraude) | F1 (Fraude) |
| :---: | :---: | :---: | :---: |
| `0.5` | 0.8265 | 0.7788 | 0.8020 |
| `0.3` | 0.8878 | 0.5210 | 0.6566 |

Reduzir o limiar de `0.5` para `0.3` eleva o recall para `0.8878`, mas reduz a precisão de `0.7788` para `0.5210`.

## Como Executar

1. Abra o notebook no **Google Colab** ou em um ambiente **Jupyter** com Python 3[cite: 4].
2. Execute as células em sequência (é necessário acesso à internet para baixar o CSV e, se necessário, instalar `xgboost` e `shap`).

## Observações Técnicas e Próximos Passos

- Na célula de ajustes, o `GridSearchCV` foi aplicado ao `RandomForestClassifier`; aplicar o mesmo ajuste de limiar e validação ao `XGBoost` pode melhorar ainda mais o trade-off de negócio.
- Como o notebook usa `StandardScaler` apenas na etapa de explicação local/amostral para árvores e `Amount_log` é criado antes do split, vale revisar se há necessidade de padronização para modelos baseados em árvores ou de consolidar todo o pré-processamento dentro do `Pipeline`.
