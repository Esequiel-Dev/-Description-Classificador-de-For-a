import pandas as pd
import random
import string
import joblib
import os
from feature_engineering import extract_features, label_password, COMMON_PASSWORDS
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

def generate_synthetic_passwords(n=3000):
    """Gera senhas sintéticas MAIS REALISTAS."""
    passwords = []
    labels = []
    
    # 1. Senhas MUITO fracas (40%)
    weak_passwords = [
        '123', '1234', '12345', '123456', '1234567', '12345678', '123456789',
        'password', 'admin', 'qwerty', 'letmein', 'welcome', 'monkey',
        'dragon', 'master', 'login', 'abc123', '111111', '123123',
        '000000', '121212', '654321', '666666', '7777777',
        'a', 'ab', 'abc', 'abcd', 'abcde', '1', '12', '1234',
        'aaa', 'bbb', 'ccc', 'test', 'guest', 'root', 'user'
    ]
    
    for _ in range(int(n * 0.40)):
        pwd = random.choice(weak_passwords)
        if random.random() > 0.5:
            pwd = pwd + str(random.randint(0, 99))
        passwords.append(pwd)
        labels.append(0)  # Fraca
    
    # 2. Senhas médias (30%)
    for _ in range(int(n * 0.30)):
        length = random.randint(8, 11)
        chars = string.ascii_lowercase + string.digits
        pwd = ''.join(random.choices(chars, k=length))
        if random.random() > 0.5:
            pwd = pwd.capitalize()
        passwords.append(pwd)
        labels.append(1)  # Média
    
    # 3. Senhas fortes (30%)
    for _ in range(int(n * 0.30)):
        length = random.randint(12, 20)
        chars = string.ascii_letters + string.digits + "!@#$%^&*()_+-=[]{}|;:,.<>?"
        pwd = ''.join(random.choices(chars, k=length))
        # Garantir que tem pelo menos 1 de cada
        if not re.search(r'[A-Z]', pwd):
            pwd = pwd[:-1] + random.choice(string.ascii_uppercase)
        if not re.search(r'[0-9]', pwd):
            pwd = pwd[:-1] + random.choice(string.digits)
        if not re.search(r'[^a-zA-Z0-9]', pwd):
            pwd = pwd[:-1] + random.choice("!@#$%")
        passwords.append(pwd)
        labels.append(2)  # Forte
    
    # Embaralhar
    combined = list(zip(passwords, labels))
    random.shuffle(combined)
    passwords, labels = zip(*combined)
    
    return pd.DataFrame({'password': passwords, 'label': labels})

def main():
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    print("🔄 Gerando dataset sintético MELHORADO...")
    df = generate_synthetic_passwords(3000)
    
    print("🧠 Extraindo features...")
    features_df = df['password'].apply(extract_features).apply(pd.Series)
    X = features_df
    y = df['label']
    
    df.to_csv('data/passwords_dataset.csv', index=False)
    
    print("🚀 Treinando Random Forest...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    print("\n📊 Relatório de Classificação:\n")
    print(classification_report(y_test, y_pred, target_names=['Fraca', 'Média', 'Forte']))
    
    # Testar casos específicos
    print("\n🧪 Testes Específicos:")
    test_passwords = ['123', '123456', 'password', 'Senha123', 'Tr0c@d0rF0rt3!2026']
    for pwd in test_passwords:
        features = extract_features(pwd)
        features_df = pd.DataFrame([features])
        pred = model.predict(features_df)[0]
        labels = {0: 'Fraca', 1: 'Média', 2: 'Forte'}
        print(f"  '{pwd}' → {labels[pred]}")
    
    joblib.dump(model, 'models/password_model.pkl')
    print("\n✅ Modelo salvo em models/password_model.pkl")

if __name__ == "__main__":
    import re
    main()