"""
carregador_dados.py
Responsável por carregar o dataset e mostrar informações iniciais.
"""

import pandas as pd


def carregar_dados(caminho: str) -> pd.DataFrame:
    """
    Carrega o dataset de transações de cartão de crédito.

    Parâmetros
    ----------
    caminho : str
        Caminho para o arquivo creditcard.csv

    Retorna
    -------
    pd.DataFrame
    """
    df = pd.read_csv(caminho)
    print(f"[carregador_dados] Dataset carregado: {df.shape[0]} linhas, {df.shape[1]} colunas")
    return df


def descrever_dados(df: pd.DataFrame) -> None:
    """Imprime um resumo rápido do dataset: primeiras linhas, tipos e estatísticas."""
    print(df.head())
    print(df.info())
    print(df.describe())


def distribuicao_classes(df: pd.DataFrame, coluna_alvo: str = "Class") -> pd.Series:
    """
    Retorna a proporção de cada classe (normal vs fraude).
    Útil para confirmar o desbalanceamento do dataset.
    """
    distribuicao = df[coluna_alvo].value_counts(normalize=True)
    print("[carregador_dados] Distribuição das classes:")
    print(distribuicao)
    return distribuicao
