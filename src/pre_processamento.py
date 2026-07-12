"""
pre_processamento.py
Criação de variáveis, padronização e divisão treino/teste.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def adicionar_variaveis_derivadas(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cria novas variáveis a partir das originais:
    - Valor_log: transformação logarítmica do valor da transação
                 (reduz o efeito de valores muito grandes/discrepantes)
    """
    df = df.copy()
    df["Valor_log"] = np.log1p(df["Amount"])  # log1p evita erro com valor 0
    return df


def padronizar_variaveis(df: pd.DataFrame, colunas: list) -> pd.DataFrame:
    """
    Padroniza colunas (média 0, desvio padrão 1) usando StandardScaler.
    Retorna o dataframe com as colunas escaladas adicionadas como *_padronizado.
    """
    df = df.copy()
    padronizador = StandardScaler()
    valores_padronizados = padronizador.fit_transform(df[colunas])
    for i, coluna in enumerate(colunas):
        df[f"{coluna}_padronizado"] = valores_padronizados[:, i]
    return df


def obter_colunas_features(df: pd.DataFrame) -> list:
    """
    Define quais colunas serão usadas como features do modelo:
    todas as V1..V28 (já vêm de PCA) + Valor_padronizado + Time_padronizado.

    Observação: o filtro exige que, depois do "V", venha só um número
    (ex: V1, V2, ..., V28). Isso evita pegar por engano colunas como
    "Valor_padronizado" ou "Valor_log", que também começam com "V".
    """
    colunas_v = [c for c in df.columns if c.startswith("V") and c[1:].isdigit()]
    return colunas_v + ["Valor_padronizado", "Time_padronizado"]


def construir_conjunto_dados(df: pd.DataFrame, coluna_alvo: str = "Class"):
    """
    Pipeline completo de preparação: criação de variáveis + padronização + seleção de colunas.
    Retorna X (features) e y (alvo).
    """
    df = adicionar_variaveis_derivadas(df)
    df = padronizar_variaveis(df, ["Valor_log", "Time"])
    df = df.rename(columns={"Valor_log_padronizado": "Valor_padronizado"})

    colunas_features = obter_colunas_features(df)
    X = df[colunas_features]
    y = df[coluna_alvo]
    return X, y


def dividir_dados(X: pd.DataFrame, y: pd.Series, tamanho_teste: float = 0.3, semente_aleatoria: int = 42):
    """
    Divide os dados em treino e teste, mantendo a proporção de fraudes
    igual nos dois conjuntos (stratify=y) — essencial em dados desbalanceados.
    """
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X, y, test_size=tamanho_teste, random_state=semente_aleatoria, stratify=y
    )
    print(f"[pre_processamento] Treino: {X_treino.shape} | Teste: {X_teste.shape}")
    print(f"[pre_processamento] Proporção de fraude - treino: {y_treino.mean():.5f} | teste: {y_teste.mean():.5f}")
    return X_treino, X_teste, y_treino, y_teste
