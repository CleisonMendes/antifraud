"""
principal.py
Orquestra o pipeline completo de detecção de fraude em cartão de crédito.

Como rodar:
    python principal.py --dados dados/creditcard.csv

Isso vai:
1. Carregar e explorar os dados
2. Preparar as variáveis (criação de variáveis + padronização)
3. Separar treino/teste
4. Treinar Regressão Logística, Random Forest e XGBoost
5. Ajustar hiperparâmetros do XGBoost
6. Avaliar todos os modelos (relatórios + gráficos salvos em saidas/)
7. Comparar subamostragem vs sobreamostragem (SMOTE)
"""

import argparse
import os

from src.carregador_dados import carregar_dados, descrever_dados, distribuicao_classes
from src.pre_processamento import construir_conjunto_dados, dividir_dados
from src.modelos import (
    treinar_regressao_logistica,
    treinar_pipeline_logistico,
    prever_com_limiar,
    treinar_random_forest,
    treinar_xgboost,
    otimizar_xgboost,
)
from src.avaliacao import (
    imprimir_relatorio,
    imprimir_auc,
    plotar_curva_roc,
    plotar_curva_precisao_recall,
    plotar_importancia_variaveis,
)
from src.balanceamento import subamostragem, sobreamostragem_smote


def ler_argumentos():
    parser = argparse.ArgumentParser(description="Detecção de fraude em cartão de crédito")
    parser.add_argument("--dados", type=str, default="dados/creditcard.csv", help="Caminho do CSV")
    parser.add_argument("--saidas", type=str, default="saidas", help="Pasta para salvar gráficos")
    parser.add_argument("--limiar", type=float, default=0.3, help="Limiar para classificar fraude")
    return parser.parse_args()


def principal():
    argumentos = ler_argumentos()
    os.makedirs(argumentos.saidas, exist_ok=True)

    # 1) Coleta e exploração
    df = carregar_dados(argumentos.dados)
    descrever_dados(df)
    distribuicao_classes(df)

    # 2) Preparação dos dados
    X, y = construir_conjunto_dados(df)
    X_treino, X_teste, y_treino, y_teste = dividir_dados(X, y)

    # 3) Regressão Logística (baseline)
    modelo_logistico = treinar_regressao_logistica(X_treino, y_treino)
    previsoes_logistico = modelo_logistico.predict(X_teste)
    imprimir_relatorio(y_teste, previsoes_logistico, "Regressão Logística")
    imprimir_auc(modelo_logistico, X_teste, y_teste, "Regressão Logística")
    plotar_curva_roc(modelo_logistico, X_teste, y_teste, "Regressão Logística",
                      caminho_saida=f"{argumentos.saidas}/roc_regressao_logistica.png")

    # 3b) Pipeline com limiar customizado
    pipeline = treinar_pipeline_logistico(X_treino, y_treino)
    previsoes_limiar = prever_com_limiar(pipeline, X_teste, limiar=argumentos.limiar)
    imprimir_relatorio(y_teste, previsoes_limiar, f"Regressão Logística (limiar={argumentos.limiar})")

    # 4) Random Forest
    modelo_rf = treinar_random_forest(X_treino, y_treino)
    previsoes_rf = modelo_rf.predict(X_teste)
    imprimir_relatorio(y_teste, previsoes_rf, "Random Forest")
    imprimir_auc(modelo_rf, X_teste, y_teste, "Random Forest")

    # 5) XGBoost
    modelo_xgb = treinar_xgboost(X_treino, y_treino)
    previsoes_xgb = modelo_xgb.predict(X_teste)
    imprimir_relatorio(y_teste, previsoes_xgb, "XGBoost")
    imprimir_auc(modelo_xgb, X_teste, y_teste, "XGBoost")

    # 6) Otimização do XGBoost
    melhor_xgb = otimizar_xgboost(X_treino, y_treino)
    previsoes_melhor = melhor_xgb.predict(X_teste)
    imprimir_relatorio(y_teste, previsoes_melhor, "XGBoost (otimizado)")

    plotar_curva_roc(melhor_xgb, X_teste, y_teste, "XGBoost (otimizado)",
                      caminho_saida=f"{argumentos.saidas}/roc_xgboost.png")
    plotar_curva_precisao_recall(melhor_xgb, X_teste, y_teste, "XGBoost (otimizado)",
                                  caminho_saida=f"{argumentos.saidas}/precisao_recall_xgboost.png")
    plotar_importancia_variaveis(melhor_xgb, list(X.columns),
                                  caminho_saida=f"{argumentos.saidas}/importancia_variaveis.png")

    # 7) Balanceamento: subamostragem vs sobreamostragem
    X_sub, y_sub = subamostragem(X_treino, y_treino)
    xgb_sub = treinar_xgboost(X_sub, y_sub)
    imprimir_relatorio(y_teste, xgb_sub.predict(X_teste), "XGBoost + Subamostragem")

    X_sobre, y_sobre = sobreamostragem_smote(X_treino, y_treino)
    xgb_sobre = treinar_xgboost(X_sobre, y_sobre)
    imprimir_relatorio(y_teste, xgb_sobre.predict(X_teste), "XGBoost + SMOTE")

    print(f"\nGráficos salvos em: {argumentos.saidas}/")


if __name__ == "__main__":
    principal()
