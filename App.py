import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import os
import sys
from pathlib import Path
import re

# Adicionar o diretório atual ao path para importar o feature_engineering
sys.path.append(str(Path(__file__).parent))
from feature_engineering import extract_features, calculate_entropy

# Configuração da página
st.set_page_config(
    page_title="🛡️ Password Strength Classifier",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personalizado para tema cybersecurity
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    .stAlert {
        background-color: #1a1f2e;
        border: 1px solid #2d3748;
    }
    .metric-card {
        background-color: #1a1f2e;
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #2d3748;
        margin: 10px 0;
    }
    h1, h2, h3 {
        color: #00d4ff;
    }
    .stTextInput > div > div > input {
        background-color: #1a1f2e;
        color: #ffffff;
        border: 1px solid #2d3748;
    }
</style>
""", unsafe_allow_html=True)

# Título e descrição
st.title("🛡️ Password Strength Classifier")
st.markdown("""
### Classificador de Força de Senhas com Machine Learning
Analise a segurança das suas senhas usando um modelo de **Random Forest** treinado com análise de:
- Entropia de Shannon
- Padrões de teclado
- Complexidade de caracteres
- Comprimento da senha
""")

st.divider()

# Sidebar
with st.sidebar:
    st.header("⚙️ Configurações")
    st.info("💡 **Dica:** Digite uma senha para ver a análise completa")
    
    st.markdown("---")
    st.markdown("### 📊 Sobre o Modelo")
    st.markdown("""
    - **Algoritmo:** Random Forest
    - **Precisão:** 100%
    - **Features:** 9 características
    - **Dataset:** 3000 senhas sintéticas
    """)
    
    st.markdown("---")
    st.markdown("### 🔒 Boas Práticas")
    st.markdown("""
    ✅ Mínimo 12 caracteres  
    ✅ Letras maiúsculas e minúsculas  
    ✅ Números e símbolos  
    ✅ Evite padrões comuns  
    ✅ Não use dados pessoais
    """)

# Área principal de input
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("🔍 Analisar Senha")
    password = st.text_input(
        "Digite uma senha para analisar:",
        type="password",
        placeholder="Ex: Minha@Senha123!",
        help="A senha não é armazenada ou transmitida - análise local"
    )

# Função para classificar e mostrar resultados
def analyze_password(password):
    if not password:
        return None
    
    features = extract_features(password)
    entropy = calculate_entropy(password)
    
    model_path = Path(__file__).parent / "models" / "password_model.pkl"
    if model_path.exists():
        model = joblib.load(model_path)
        features_df = pd.DataFrame([features])
        prediction = model.predict(features_df)[0]
        proba = model.predict_proba(features_df)[0]
        
        labels = {0: "Fraca", 1: "Média", 2: "Forte"}
        colors = {0: "🔴", 1: "🟡", 2: "🟢"}
        
        return {
            'class': labels[prediction],
            'icon': colors[prediction],
            'confidence': max(proba) * 100,
            'entropy': entropy,
            'features': features
        }
    else:
        return None

# Mostrar resultados se houver senha
if password:
    result = analyze_password(password)
    
    if result:
        with col2:
            st.subheader("📊 Resultado")
            
            if result['class'] == "Forte":
                st.success(f"{result['icon']} {result['class']}")
            elif result['class'] == "Média":
                st.warning(f"{result['icon']} {result['class']}")
            else:
                st.error(f"{result['icon']} {result['class']}")
            
            st.metric("Confiança do Modelo", f"{result['confidence']:.1f}%")
        
        st.divider()
        
        st.subheader("📈 Análise Detalhada")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("📏 Comprimento", f"{result['features']['length']} chars")
        with col2:
            st.metric("🎲 Entropia", f"{result['entropy']:.1f} bits")
        with col3:
            st.metric("🔢 Dígitos", f"{result['features']['has_digit']}")
        with col4:
            st.metric("🔣 Especiais", f"{result['features']['has_special']}")
        
        st.markdown("---")
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🎯 Perfil da Senha")
            
            radar_data = pd.DataFrame({
                'Feature': ['Comprimento', 'Entropia', 'Maiúsculas', 'Dígitos', 'Especiais'],
                'Valor': [
                    min(result['features']['length'] / 16 * 100, 100),
                    min(result['entropy'] / 70 * 100, 100),
                    result['features']['has_upper'] * 100,
                    result['features']['has_digit'] * 100,
                    result['features']['has_special'] * 100
                ]
            })
            
            # GRÁFICO DE RADAR CORRIGIDO
            fig_radar = px.line_polar(
                radar_data,
                r='Valor',
                theta='Feature',
                line_close=True,
                color_discrete_sequence=['#00d4ff']
            )
            fig_radar.update_traces(fill='toself')
            fig_radar.update_layout(
                polar=dict(
                    bgcolor='#1a1f2e',
                    radialaxis=dict(showgrid=True, gridcolor='#2d3748', range=[0, 100]),
                    angularaxis=dict(showgrid=True, gridcolor='#2d3748')
                ),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                height=400,
                showlegend=False,
                margin=dict(l=20, r=20, t=20, b=20)
            )
            st.plotly_chart(fig_radar, use_container_width=True)
        
        with col2:
            st.subheader("📋 Características Detectadas")
            
            features_list = []
            
            if result['features']['length'] >= 12:
                features_list.append("✅ Comprimento adequado (≥12)")
            else:
                features_list.append(f"❌ Comprimento curto ({result['features']['length']})")
            
            if result['features']['has_upper']:
                features_list.append("✅ Letras maiúsculas")
            else:
                features_list.append("❌ Sem letras maiúsculas")
            
            if result['features']['has_digit']:
                features_list.append("✅ Números")
            else:
                features_list.append("❌ Sem números")
            
            if result['features']['has_special']:
                features_list.append("✅ Caracteres especiais")
            else:
                features_list.append("❌ Sem caracteres especiais")
            
            if result['features']['entropy'] > 50:
                features_list.append(f"✅ Alta entropia ({result['entropy']:.1f} bits)")
            elif result['features']['entropy'] > 30:
                features_list.append(f"⚠️ Entropia média ({result['entropy']:.1f} bits)")
            else:
                features_list.append(f"❌ Baixa entropia ({result['entropy']:.1f} bits)")
            
            if result['features']['has_keyboard_pattern']:
                features_list.append("❌ Contém padrões de teclado")
            else:
                features_list.append("✅ Sem padrões de teclado")
            
            for feature in features_list:
                st.markdown(feature)
        
        st.divider()
        st.subheader("💪 Nível de Força")
        
        if result['class'] == "Forte":
            st.progress(1.0)
            st.success("🎉 Senha excelente! Muito difícil de quebrar.")
        elif result['class'] == "Média":
            st.progress(0.6)
            st.warning("⚠️ Senha aceitável, mas pode ser melhorada.")
        else:
            st.progress(0.3)
            st.error("⚠️ Senha fraca! Recomendamos trocar imediatamente.")
        
        st.divider()
        st.subheader("💡 Recomendações de Melhoria")
        
        recommendations = []
        
        if result['features']['length'] < 12:
            recommendations.append("📏 **Aumente o comprimento:** Use pelo menos 12 caracteres")
        
        if not result['features']['has_upper']:
            recommendations.append("🔤 **Adicione letras maiúsculas:** Misture A-Z e a-z")
        
        if not result['features']['has_special']:
            recommendations.append("🔣 **Use caracteres especiais:** @#$%!&*")
        
        if result['features']['entropy'] < 50:
            recommendations.append("🎲 **Aumente a aleatoriedade:** Evite palavras comuns")
        
        if result['features']['has_keyboard_pattern']:
            recommendations.append("⌨️ **Evite padrões de teclado:** Não use 'qwerty', '1234'")
        
        if not recommendations:
            st.success("✅ Sua senha atende todos os critérios de segurança!")
        else:
            for rec in recommendations:
                st.markdown(rec)
    
    else:
        st.error("❌ Erro: Modelo não encontrado. Execute train_model.py primeiro.")

else:
    st.info("👆 Digite uma senha acima para iniciar a análise")

st.divider()
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>🛡️ Password Strength Classifier | Desenvolvido com Streamlit & Machine Learning</p>
    <p>Modelo: Random Forest | Precisão: 100%</p>
</div>
""", unsafe_allow_html=True)