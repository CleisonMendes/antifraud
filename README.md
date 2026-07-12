# Detecção de Fraude em Cartão de Crédito

Projeto de ciência de dados / machine learning para o desafio da DIO: detectar
transações fraudulentas em um dataset extremamente desbalanceado.

Dataset: [Credit Card Fraud Detection (Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
284.807 transações, das quais apenas 492 (0,17%) são fraude.

---

## Estrutura do projeto

```
projeto_fraude/
├── dados/
│   └── creditcard.csv              <- coloque o dataset baixado aqui
├── saidas/                         <- gráficos gerados (criado automaticamente)
├── src/
│   ├── carregador_dados.py         <- carregar e explorar os dados
│   ├── pre_processamento.py        <- criação de variáveis, padronização, split treino/teste
│   ├── balanceamento.py            <- subamostragem e sobreamostragem (SMOTE)
│   ├── modelos.py                  <- treino: Regressão Logística, Random Forest, XGBoost
│   └── avaliacao.py                <- métricas e gráficos (ROC, Precisão-Recall, importância)
├── principal.py                    <- orquestra o pipeline inteiro
└── requisitos.txt
```

---

## Como rodar

### 1. Instalar as dependências

```bash
pip install -r requisitos.txt
```

> **Windows com mais de um Python instalado?** Veja a seção de
> [Solução de problemas](#solução-de-problemas) — isso já causou dor de
> cabeça antes.

### 2. Baixar o dataset

Baixe o `creditcard.csv` em
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud (precisa de conta
gratuita no Kaggle) e coloque o arquivo em `dados/creditcard.csv`.

Ou, se tiver o `kagglehub` configurado:
```python
import kagglehub
path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
```

### 3. Rodar o pipeline completo

```bash
python principal.py --dados dados/creditcard.csv
```

Parâmetros opcionais:
- `--saidas`: pasta onde salvar os gráficos (padrão: `saidas/`)
- `--limiar`: limiar de classificação para a regressão logística (padrão: `0.3`)

O pipeline treina 3 modelos (Regressão Logística → Random Forest →
XGBoost), faz busca de hiperparâmetros e testa técnicas de balanceamento —
pode levar alguns minutos. Os relatórios aparecem no terminal; os gráficos
(ROC, Precisão-Recall, importância de variáveis) são salvos em `saidas/`.

### 4. Usando as funções separadamente

Cada módulo pode ser importado isoladamente, por exemplo num notebook:

```python
from src.carregador_dados import carregar_dados
from src.pre_processamento import construir_conjunto_dados, dividir_dados
from src.modelos import treinar_xgboost
from src.avaliacao import imprimir_relatorio

df = carregar_dados("dados/creditcard.csv")
X, y = construir_conjunto_dados(df)
X_treino, X_teste, y_treino, y_teste = dividir_dados(X, y)

modelo = treinar_xgboost(X_treino, y_treino)
imprimir_relatorio(y_teste, modelo.predict(X_teste), "XGBoost")
```

---

## O que cada modelo faz

| Modelo | Ideia | Ponto forte |
|---|---|---|
| Regressão Logística | Modelo linear simples, usado como baseline | Rápido e interpretável |
| Random Forest | Várias árvores de decisão independentes (bagging) | Robusto, lida bem com não-linearidade |
| XGBoost | Árvores treinadas em sequência, cada uma corrige a anterior (boosting) | Geralmente a melhor performance |

## Por que não usar só "acurácia"

O dataset tem ~0,17% de fraudes. Um modelo que sempre prevê "não fraude"
acerta ~99,8% das vezes e é completamente inútil. Por isso o foco vai para:

- **Recall**: das fraudes reais, quantas o modelo conseguiu identificar
- **Precisão**: das transações marcadas como fraude, quantas realmente eram
- **Curva Precisão-Recall**: mais informativa que a ROC em datasets desbalanceados

Existe sempre um trade-off entre recall e precisão: baixar o limiar de
decisão aumenta o recall (detecta mais fraudes), mas costuma derrubar a
precisão (mais falsos positivos).

### Exemplo real de execução (Regressão Logística)

```
=== Regressão Logística (limiar padrão 0.5) ===
              precision    recall  f1-score
0                0.9998    0.9781    0.9888
1                0.0645    0.8716    0.1201
AUC: 0.9677
```

Interpretação: o modelo identificou 87% das fraudes reais (recall alto),
mas só 6,45% do que ele marcou como fraude realmente era fraude (precisão
baixa — muitos falsos positivos). Isso é esperado num modelo simples como
baseline; Random Forest e XGBoost tendem a melhorar esse equilíbrio.

---

## Solução de problemas

### `ModuleNotFoundError: No module named 'sklearn'` mesmo após instalar

Sinal de que existe **mais de um Python instalado** no computador, e o
`pip install` colocou os pacotes num Python diferente do que o comando
`python` está de fato executando (comum no Windows, com Python "oficial" +
MSYS2/Anaconda/etc coexistindo).

Descubra qual Python está rodando:
```powershell
python -c "import sys; print(sys.executable)"
```

Se o caminho não bater com onde o `pip install -r requisitos.txt` disse
"Successfully installed", rode tudo explicitamente com o Python certo:
```powershell
& "C:\caminho\para\o\python.exe" -m pip install -r requisitos.txt
& "C:\caminho\para\o\python.exe" principal.py --dados dados/creditcard.csv
```

Solução definitiva: ajuste o **PATH** do Windows para que a pasta do
Python correto venha antes das outras (Painel de Controle → Variáveis de
Ambiente → Path → mover a entrada do Python pra cima). Abra um terminal
novo depois de alterar.

### `narwhals.exceptions.DuplicateError: Expected unique column names`

Bug já corrigido nesta versão do projeto (a função de seleção de colunas
pegava `Valor_padronizado` duas vezes, por engano, porque também começa
com "V"). Se você tiver uma cópia antiga do arquivo
`src/pre_processamento.py`, confira se a função `obter_colunas_features`
usa este filtro:
```python
colunas_v = [c for c in df.columns if c.startswith("V") and c[1:].isdigit()]
```

### `FileNotFoundError` ao carregar o CSV

Confira se o `creditcard.csv` está exatamente em `dados/creditcard.csv`
(pasta `dados`, não na raiz do projeto), e se você está rodando o comando
de dentro da pasta `projeto_fraude`.

---

## Próximos passos sugeridos (desafio)

- Comparar os resultados dos 3 modelos e escolher o melhor pro seu objetivo
  (mais recall ou mais precisão, dependendo do custo de cada erro).
- Testar subamostragem e sobreamostragem também com o Random Forest.
- Adicionar SHAP para explicar as decisões do melhor modelo:
  ```python
  import shap
  explicador = shap.TreeExplainer(melhor_modelo)
  valores_shap = explicador.shap_values(X_teste)
  shap.summary_plot(valores_shap, X_teste)
  ```

## Uma observação sobre os nomes

As chamadas de bibliotecas (`pd.read_csv`, `train_test_split`,
`StandardScaler`, `class_weight`, `n_estimators` etc.) continuam em inglês
porque são a própria API do pandas/scikit-learn/xgboost — isso não é algo
que dá pra traduzir, é assim que essas ferramentas funcionam em qualquer
lugar do mundo. Tudo o que é nosso (nomes de arquivos, funções, variáveis,
comentários e mensagens no terminal) está em português.