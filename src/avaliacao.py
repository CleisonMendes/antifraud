"""
avaliacao.py
Métricas e gráficos para avaliar os modelos.
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)


def imprimir_relatorio(y_teste, y_previsto, nome_modelo: str = "Modelo") -> None:
    """Imprime precisão, recall, f1-score e suporte para cada classe."""
    print(f"=== {nome_modelo} ===")
    print(classification_report(y_teste, y_previsto, digits=4))


def imprimir_auc(modelo, X_teste, y_teste, nome_modelo: str = "Modelo") -> float:
    """Calcula e imprime a AUC (área sob a curva ROC)."""
    auc = roc_auc_score(y_teste, modelo.predict_proba(X_teste)[:, 1])
    print(f"[{nome_modelo}] AUC: {auc:.4f}")
    return auc


def plotar_curva_roc(modelo, X_teste, y_teste, nome_modelo: str = "Modelo", caminho_saida: str = None):
    """
    Plota a curva ROC (Taxa de Falsos Positivos x Taxa de Verdadeiros Positivos).
    Quanto mais próxima do canto superior esquerdo, melhor o modelo.
    """
    fpr, tpr, _ = roc_curve(y_teste, modelo.predict_proba(X_teste)[:, 1])
    plt.figure()
    plt.plot(fpr, tpr, label=nome_modelo)
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Aleatório")
    plt.xlabel("Taxa de Falsos Positivos")
    plt.ylabel("Taxa de Verdadeiros Positivos")
    plt.title(f"Curva ROC - {nome_modelo}")
    plt.legend()
    if caminho_saida:
        plt.savefig(caminho_saida, bbox_inches="tight")
    plt.close()


def plotar_curva_precisao_recall(modelo, X_teste, y_teste, nome_modelo: str = "Modelo", caminho_saida: str = None):
    """
    Plota a curva Precisão-Recall, mais informativa que a ROC em
    problemas desbalanceados como este.
    """
    precisao, recall, _ = precision_recall_curve(y_teste, modelo.predict_proba(X_teste)[:, 1])
    plt.figure()
    plt.plot(recall, precisao, label=nome_modelo)
    plt.xlabel("Recall")
    plt.ylabel("Precisão")
    plt.title(f"Curva Precisão-Recall - {nome_modelo}")
    plt.legend()
    if caminho_saida:
        plt.savefig(caminho_saida, bbox_inches="tight")
    plt.close()


def plotar_importancia_variaveis(modelo, colunas_features: list, top_n: int = 15, caminho_saida: str = None):
    """
    Plota as variáveis mais importantes para o modelo (apenas modelos
    baseados em árvore: Random Forest, XGBoost).
    """
    importancias = pd.Series(modelo.feature_importances_, index=colunas_features)
    importancias = importancias.sort_values(ascending=False).head(top_n)

    plt.figure()
    importancias.plot(kind="barh")
    plt.gca().invert_yaxis()
    plt.title(f"Top {top_n} variáveis mais importantes")
    if caminho_saida:
        plt.savefig(caminho_saida, bbox_inches="tight")
    plt.close()
    return importancias
