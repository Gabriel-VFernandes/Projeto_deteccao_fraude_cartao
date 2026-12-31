# Detecção de Fraudes em Cartão de Crédito

Projeto de classificação desbalanceada em Python (desenvolvido para Google Colab / Jupyter) voltado à identificação de transações fraudulentas no dataset **Credit Card Fraud Detection**, comparando modelos lineares e baseados em árvores, ajustando limiar de decisão e aplicando explicabilidade global e local com **SHAP**.

## O Problema e Por Que a Acurácia Engana

No conjunto de dados, **99,83%** das transações são normais (`0`) e apenas **0,17%** são fraudes (`1`). Um modelo ingênuo que previsse "não é fraude" para tudo passaria de 99% de acurácia, mas não detectaria nenhuma fraude. Por isso, o foco da avaliação sai da acurácia global e vai para **Recall**, **Precision** e **F1-score** da classe `1` (além de **PR-AUC** e **ROC-AUC**).

## Visão Geral do Dataset

- **Fonte:** https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv *(lido diretamente via URL no notebook; o CSV não é versionado por exceder o limite de 100 MB do GitHub)*
- **Dimensões:** `284.807` linhas e `31` colunas (`Time`, `V1`–`V28`, `Amount` e alvo `Class`)
- **Valores nulos:** `0`
- **Distribuição de classes:**
  - `0` (normal): `284.315` (`99,8273%`)
  - `1` (fraude): `492` (`0,1727%`)

## Estrutura do Notebook

1. **Bibliotecas:** importação de `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `xgboost` e `shap` (com instalação automática de `xgboost` e `shap` caso não estejam presentes), fixando `RANDOM_STATE = 42`.
2. **Carregamento dos dados:** inspeção inicial, proporção/contagem de classes, checagem de nulos, gráfico de contagem em escala logarítmica e boxplot de `Amount` (sem outliers).
3. **Preparação:** criação de `Amount_log = np.log1p(Amount)` e divisão estratificada `80/20` (`56.962` amostras de teste; taxa de fraude de `0,1729%` no treino e `0,1720%` no teste).
4. **Treinamento:** comparação de **Logistic Regression (Baseline)**, **Random Forest (balanced)** e **XGBoost** (com `scale_pos_weight` calculado no treino) no limiar `0.5`.
5. **Avaliação:** relatório de classificação, curvas **ROC** e **Precision-Recall** no conjunto de teste.
6. **Ajustes, Limiar e Explicabilidade:** `Pipeline` (`StandardScaler` + `RandomForestClassifier` com `max_samples=0.5`) otimizado via `GridSearchCV` (`StratifiedKFold`, `3` folds, `scoring="recall"`), comparação dos limiares `0.5` e `0.3`, importância de variáveis (Top 15) e análise global (`summary_plot`) e local (`waterfall`) com `shap.TreeExplainer`.

## Resultados Comparativos (Limiar `0.5`)

Conjunto de teste: `56.962` transações (`56.864` normais e `98` fraudes).

| Modelo | Recall (Fraude) | Precision (Fraude) | F1 (Fraude) | PR-AUC | ROC-AUC | Matriz de Confusão |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | 0.9184 | 0.0612 | 0.1147 | 0.7194 | 0.9719 | `[[55483, 1381], [8, 90]]` |
| XGBoost | 0.8673 | 0.8416 | 0.8543 | 0.8767 | 0.9814 | `[[56848, 16], [13, 85]]` |
| Random Forest (balanced) | 0.8061 | 0.8404 | 0.8229 | 0.8272 | 0.9810 | `[[56849, 15], [19, 79]]` |

- A **Logistic Regression** obteve o maior recall, porém com excesso de falsos positivos (`1.381`), resultando em precisão baixa (`0.0612`).
- O **XGBoost** apresentou o melhor equilíbrio geral entre detecção e precisão (`F1 = 0.8543`, `PR-AUC = 0.8767`).

## Ajuste de Hiperparâmetros, Limiar e SHAP

- **Melhores hiperparâmetros (`GridSearchCV` no Random Forest):** `{'rf__max_depth': 8, 'rf__min_samples_leaf': 3, 'rf__n_estimators': 150}`
- **Melhor Recall médio (CV):** `0.7868`

| Limiar | Recall (Fraude) | Precision (Fraude) | F1 (Fraude) |
| :---: | :---: | :---: | :---: |
| `0.5` | 0.8265 | 0.7788 | 0.8020 |
| `0.3` | 0.8878 | 0.5210 | 0.6566 |

- **Escolha do limiar:** baixar de `0.5` para `0.3` eleva o recall para `0.8878`, mas derruba a precisão de `0.7788` para `0.5210`. Na prática, o corte ideal depende do custo operacional de revisar falsos positivos frente ao custo de deixar uma fraude passar.
- **O que o SHAP mostrou:** os gráficos de importância (`Top 15`), `summary_plot` (impacto global e direção do efeito) e `waterfall` (auditoria de uma transação específica) estão salvos nas saídas do notebook. *(Confirme e preencha aqui as 2–3 variáveis anonimizadas `V1`–`V28` que lideraram o seu gráfico final.)*

## O Que Mudei em Relação à Expert

- **Busca e limiar no `Pipeline`:** concentrei o `GridSearchCV` (foco em `recall`) e o teste de limiares (`0.5` vs. `0.3`) dentro de um `Pipeline` com `StandardScaler` + `RandomForestClassifier`, em vez de parar apenas no comparativo inicial.
- **Transformação explícita de valor:** adicionei `Amount_log = np.log1p(Amount)` para lidar com a assimetria do valor das transações.
- **Auditoria dupla com SHAP:** mantive tanto a visão global (`summary_plot` e Top 15) quanto a explicação caso a caso (`waterfall`).

## Como Executar

1. Abra o notebook no **Google Colab** ou em um ambiente **Jupyter** com Python 3.
2. Execute todas as células em sequência (é necessário acesso à internet para ler o CSV direto da URL e, se necessário, instalar `xgboost` e `shap`).

## Limitações e Próximos Passos

- Consolidar todo o pré-processamento (`Amount_log` e escalonamento) dentro do `Pipeline` e revisar se o `StandardScaler` é necessário apenas para modelos lineares/comparações, evitando duplicidade de etapas fora do fluxo principal.
- Replicar o ajuste de limiar e a validação cruzada no **XGBoost**, já que ele liderou o `F1` (`0.8543`) e o `PR-AUC` (`0.8767`) no corte padrão.
