import re
import math

KEYBOARD_PATTERNS = ['qwerty', 'asdf', 'zxcv', '1234', '0000', 'password', 'admin', '123', '12345', '123456', '1234567', '12345678', '123456789']
COMMON_PASSWORDS = ['123', '1234', '12345', '123456', 'password', 'admin', 'qwerty', 'letmein', 'welcome', 'monkey', 'dragon', 'master', 'login', 'abc123', '111111', '123123']

def calculate_entropy(password):
    """Calcula a Entropia de Shannon da senha."""
    if not password:
        return 0
    pool_size = 0
    if re.search(r'[a-z]', password): pool_size += 26
    if re.search(r'[A-Z]', password): pool_size += 26
    if re.search(r'[0-9]', password): pool_size += 10
    if re.search(r'[^a-zA-Z0-9]', password): pool_size += 32
    if pool_size == 0: return 0
    entropy = len(password) * math.log2(pool_size)
    return entropy

def has_common_pattern(password):
    """Verifica se contém sequências de teclado ou palavras comuns."""
    pwd_lower = password.lower()
    for pattern in KEYBOARD_PATTERNS:
        if pattern in pwd_lower:
            return 1
    for common in COMMON_PASSWORDS:
        if pwd_lower == common:
            return 1
    return 0

def extract_features(password):
    """Extrai um dicionário de features para o DataFrame."""
    len_pwd = len(password)
    if len_pwd == 0: 
        len_pwd = 1
    
    num_digits = len(re.findall(r'[0-9]', password))
    num_special = len(re.findall(r'[^a-zA-Z0-9]', password))
    
    return {
        'length': len(password),
        'entropy': calculate_entropy(password),
        'has_upper': 1 if re.search(r'[A-Z]', password) else 0,
        'has_digit': 1 if num_digits > 0 else 0,
        'has_special': 1 if num_special > 0 else 0,
        'has_keyboard_pattern': has_common_pattern(password),
        'digit_ratio': num_digits / len_pwd if len_pwd > 0 else 0,
        'only_digits': 1 if password.isdigit() else 0,
        'is_very_short': 1 if len(password) < 6 else 0
    }

def label_password(password):
    """
    Gera o rótulo (Ground Truth) para treinamento.
    Regras MAIS RIGOROSAS de segurança.
    """
    features = extract_features(password)
    
    # Regras CRÍTICAS para senha FRACA
    if features['is_very_short']:
        return 0  # Fraca
    
    if features['only_digits']:
        return 0  # Fraca (só números)
    
    if features['has_keyboard_pattern']:
        return 0  # Fraca (padrão comum)
    
    if len(password) < 8:
        return 0  # Fraca (muito curta)
    
    # Calcular score
    score = 0
    
    # Comprimento
    if features['length'] >= 16:
        score += 3
    elif features['length'] >= 12:
        score += 2
    elif features['length'] >= 8:
        score += 1
    
    # Complexidade
    score += features['has_upper']
    score += features['has_digit']
    score += features['has_special']
    
    # Entropia
    if features['entropy'] >= 60:
        score += 3
    elif features['entropy'] >= 40:
        score += 2
    elif features['entropy'] >= 20:
        score += 1
    
    # Classificação
    if score <= 3:
        return 0  # Fraca
    elif score <= 5:
        return 1  # Média
    else:
        return 2  # Forte