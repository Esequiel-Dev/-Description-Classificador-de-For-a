import joblib
import pandas as pd
import os
from feature_engineering import extract_features

def check_password_strength(password):
    if not os.path.exists('models/password_model.pkl'):
        return "Erro: Modelo não encontrado. Execute train_model.py primeiro."
    model = joblib.load('models/password_model.pkl')
    features = extract_features(password)
    df_input = pd.DataFrame([features])
    prediction = model.predict(df_input)[0]
    proba = model.predict_proba(df_input)[0]
    labels = {0: "🔴 Fraca", 1: "🟡 Média", 2: "🟢 Forte"}
    return {
        'senha': password,
        'classificacao': labels[prediction],
        'confianca': f"{max(proba)*100:.2f}%"
    }

if __name__ == "__main__":
    print("🛡️  Verificador de Senhas com IA")
    while True:
        pwd = input("\nDigite uma senha (ou 'sair'): ")
        if pwd.lower() == 'sair':
            break
        result = check_password_strength(pwd)
        print(f"Resultado: {result['classificacao']} (Confiança: {result['confianca']})")