"""
modelos.py
Treinamento dos modelos: Regressão Logística, Random Forest e XGBoost.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBClassifier


def treinar_regressao_logistica(X_treino, y_treino, max_iteracoes: int = 1000):
    """
    Modelo baseline. Simples e rápido, serve de referência para os demais.
    class_weight='balanced' compensa o desbalanceamento das classes.
    """
    modelo = LogisticRegression(max_iter=max_iteracoes, class_weight="balanced")
    modelo.fit(X_treino, y_treino)
    return modelo


def treinar_pipeline_logistico(X_treino, y_treino, max_iteracoes: int = 1000):
    """
    Mesmo modelo, mas dentro de um Pipeline (padronizador + regressão logística).
    Útil para aplicar o mesmo pré-processamento de forma consistente em
    treino/teste/produção, e para usar depois com limiar customizado.
    """
    pipeline = Pipeline([
        ("padronizador", StandardScaler()),
        ("classificador", LogisticRegression(max_iter=max_iteracoes, class_weight="balanced")),
    ])
    pipeline.fit(X_treino, y_treino)
    return pipeline


def prever_com_limiar(modelo, X_teste, limiar: float = 0.3):
    """
    Aplica um limiar (threshold) customizado, em vez do padrão 0.5, para
    decidir se uma transação é fraude. Baixar o limiar aumenta o recall
    (detecta mais fraudes), mas tende a aumentar falsos positivos.
    """
    probabilidades = modelo.predict_proba(X_teste)[:, 1]
    return (probabilidades >= limiar).astype(int)


def treinar_random_forest(X_treino, y_treino, n_arvores: int = 50, profundidade_maxima: int = 10):
    """
    Modelo baseado em várias árvores de decisão independentes (bagging).
    class_weight='balanced' dá mais peso à classe rara (fraude).
    """
    modelo = RandomForestClassifier(
        n_estimators=n_arvores,
        max_depth=profundidade_maxima,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    modelo.fit(X_treino, y_treino)
    return modelo


def treinar_xgboost(X_treino, y_treino, n_arvores: int = 100, profundidade_maxima: int = 5):
    """
    Modelo baseado em boosting: árvores treinadas em sequência, cada uma
    corrigindo os erros da anterior. scale_pos_weight compensa o
    desbalanceamento (peso maior para a classe fraude).
    """
    peso_classe_positiva = (y_treino == 0).sum() / (y_treino == 1).sum()
    modelo = XGBClassifier(
        n_estimators=n_arvores,
        max_depth=profundidade_maxima,
        scale_pos_weight=peso_classe_positiva,
        eval_metric="logloss",
        random_state=42,
    )
    modelo.fit(X_treino, y_treino)
    return modelo


def otimizar_xgboost(X_treino, y_treino, n_combinacoes: int = 5, dobras_validacao: int = 3):
    """
    Busca automática de hiperparâmetros (RandomizedSearchCV), otimizando
    recall — a métrica mais importante para detecção de fraude.
    """
    grade_parametros = {
        "max_depth": [3, 4, 5],
        "n_estimators": [50, 100],
        "learning_rate": [0.01, 0.1, 0.2],
    }
    busca = RandomizedSearchCV(
        XGBClassifier(eval_metric="logloss", random_state=42),
        param_distributions=grade_parametros,
        n_iter=n_combinacoes,
        scoring="recall",
        cv=dobras_validacao,
        random_state=42,
        n_jobs=-1,
    )
    busca.fit(X_treino, y_treino)
    print(f"[modelos] Melhores parâmetros XGBoost: {busca.best_params_}")
    return busca.best_estimator_
