"""
balanceamento.py
Técnicas para lidar com o desbalanceamento de classes.
"""

from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE


def subamostragem(X_treino, y_treino, semente_aleatoria: int = 42):
    """
    Reduz a classe majoritária (transações normais) para ficar do mesmo
    tamanho da classe minoritária (fraudes).
    Vantagem: simples e rápido. Desvantagem: perde dados normais.
    """
    amostrador = RandomUnderSampler(random_state=semente_aleatoria)
    X_resultado, y_resultado = amostrador.fit_resample(X_treino, y_treino)
    print(f"[balanceamento] Subamostragem -> {y_resultado.value_counts().to_dict()}")
    return X_resultado, y_resultado


def sobreamostragem_smote(X_treino, y_treino, semente_aleatoria: int = 42):
    """
    Gera exemplos sintéticos da classe minoritária (fraudes) usando SMOTE.
    Vantagem: não perde dados normais. Desvantagem: dados sintéticos podem
    introduzir ruído.
    """
    smote = SMOTE(random_state=semente_aleatoria)
    X_resultado, y_resultado = smote.fit_resample(X_treino, y_treino)
    print(f"[balanceamento] Sobreamostragem SMOTE -> {y_resultado.value_counts().to_dict()}")
    return X_resultado, y_resultado
