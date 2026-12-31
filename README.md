# Projeto_Dados_IA_Python

Detecção de Fraude em Cartão de Crédito com Machine Learning

Projeto prático desenvolvido durante o curso Santander — Dados com Python e IA, com o objetivo de treinar, comparar e explicar modelos de classificação em um cenário real de detecção de fraudes com desbalanceamento severo.

1. O Problema e Por Que o Desbalanceamento Muda Tudo
A base de dados contém transações reais de cartão de crédito, onde:
99,83% são transações normais (Class = 0)
0,17% são fraudes (Class = 1)
Em um problema tão desbalanceado, a acurácia engana: um modelo ingênuo que classifica todas as transações como "não fraude" atinge mais de 99% de acurácia, mas não captura nenhuma fraude real.
Por isso, a avaliação do projeto é focada exclusivamente na classe de fraude (1):
Recall: Das fraudes reais, quantas o modelo conseguiu capturar? (Métrica principal, pois deixar passar uma fraude gera prejuízo direto).
Precisão: Das transações sinalizadas como fraude, quantas eram realmente fraude? (Controla o número de alertas falsos).
F1-Score: Equilíbrio harmônico entre Recall e Precisão.
Curva Precision-Recall (PR-AUC): Mais informativa que a curva ROC em cenários altamente desbalanceados.


2. Preparação dos Dados

Carregamento direto via URL: O arquivo creditcard.csv é lido diretamente pelo pd.read_csv() a partir do link público no Google Cloud Storage. Ele não é armazenado no repositório por ultrapassar o limite de 100 MB do GitHub.
Divisão Estratificada: Uso de train_test_split(..., test_size=0.2, stratify=y) para garantir que a proporção de 0,17% de fraudes seja mantida tanto no treino quanto no teste.
Padronização sem Vazamento (Data Leakage): Aplicação de StandardScaler integrada dentro de um Pipeline do scikit-learn.

Transformação Logarítmica: Criação da variável Amount_log = np.log1p(Amount) para reduzir a assimetria de valores muito altos.
