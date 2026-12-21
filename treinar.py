from pathlib import Path
import pandas as pd
import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score

AQUI = Path(__file__).parent

# 1. Carrega a base Breast Cancer Wisconsin (569 pacientes, 30 variáveis)
dataset = load_breast_cancer(as_frame=True)
df = dataset.frame.copy()

# No sklearn: 0 = Maligno, 1 = Benigno.
# Vamos criar o alvo "maligno" (1 = Maligno, 0 = Benigno) para facilitar a interpretação clínica
X = dataset.data
y = (dataset.target == 0).astype(int)
colunas = list(X.columns)

# Salva uma amostra em CSV (com as 30 variáveis) para demonstração e teste de upload
df_amostra = X.copy()
df_amostra["paciente_id"] = [f"PAC-{i+1:03d}" for i in range(len(df_amostra))]
df_amostra.to_csv(AQUI / "dados_amostra.csv", index=False)

# 2. Divide em treino e teste e treina o modelo
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

modelo = RandomForestClassifier(n_estimators=200, random_state=42)
modelo.fit(X_train, y_train)

# 3. Avalia (métricas ficam APENAS aqui no treino, não vão para a tela do usuário)
probs = modelo.predict_proba(X_test)[:, 1]
preds = (probs >= 0.5).astype(int)
print(f"Acurácia no teste: {accuracy_score(y_test, preds):.3f}")
print(f"AUC no teste: {roc_auc_score(y_test, probs):.3f}")

# 4. Salva o modelo e a lista exata de colunas esperadas
pacote = {
    "modelo": modelo,
    "colunas": colunas,
    "treinado_em": "20/12/2026"
}
joblib.dump(pacote, AQUI / "modelo.pkl")
print("Arquivos 'modelo.pkl' e 'dados_amostra.csv' salvos com sucesso!")