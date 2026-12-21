"""
app.py — Painel de Apoio ao Diagnóstico de Câncer de Mama (Maligno vs. Benigno)
Projeto Integrador e Prática Profissional III — UEPB
"""

from pathlib import Path
import pandas as pd
import streamlit as st
import joblib

AQUI = Path(__file__).parent
ATUALIZADO_EM = "20/12/2026"

st.set_page_config(
    page_title="Apoio ao Diagnóstico — Câncer de Mama",
    layout="wide"
)

# Carrega o modelo pronto UMA vez
@st.cache_resource
def carregar_modelo():
    pacote = joblib.load(AQUI / "modelo.pkl")
    return pacote["modelo"], pacote["colunas"]

@st.cache_data
def carregar_dados_padrao():
    return pd.read_csv(AQUI / "dados_amostra.csv")

modelo, COLUNAS = carregar_modelo()

# --- Barra lateral: controles de quem decide ---
with st.sidebar:
    st.header("Ajustes da Triagem")
    corte = st.slider(
        "A partir de qual probabilidade classificar como alerta (Maligno)",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05
    )
    st.caption(
        "Reduzir o corte aumenta a sensibilidade (captura mais casos suspeitos, mas gera mais falsos alertas). "
        "Aumentar o corte exige maior certeza do modelo. A escolha é da equipe médica."
    )

    st.divider()
    st.subheader("Testar novos dados (CSV)")
    arquivo_upload = st.file_uploader(
        "Envie um arquivo CSV com as 30 variáveis celulares",
        type=["csv"]
    )

# --- Carregamento e validação de dados (proteção contra coluna faltando) ---
if arquivo_upload is not None:
    try:
        dados = pd.read_csv(arquivo_upload)
        colunas_faltando = [c for c in COLUNAS if c not in dados.columns]
        if colunas_faltando:
            st.error(
                f"O arquivo enviado está incompleto e não pode ser processado. "
                f"Faltam {len(colunas_faltando)} coluna(s) obrigatória(s): "
                f"{', '.join(colunas_faltando[:5])}"
                f"{'...' if len(colunas_faltando) > 5 else ''}"
            )
            st.info("Dica: utilize o botão de download abaixo ou o arquivo 'dados_amostra.csv' do repositório como modelo.")
            st.stop()
    except Exception as e:
        st.error(f"Não foi possível ler o arquivo enviado. Verifique se é um CSV válido. Detalhe: {e}")
        st.stop()
else:
    dados = carregar_dados_padrao()

# Se não existir coluna de identificação no CSV enviado, cria uma automaticamente
if "paciente_id" not in dados.columns:
    dados = dados.copy()
    dados.insert(0, "paciente_id", [f"PAC-{i+1:03d}" for i in range(len(dados))])

# Calcula a probabilidade estimada de malignidade
dados = dados.copy()
dados["prob_maligno"] = modelo.predict_proba(dados[COLUNAS])[:, 1]
dados["classificacao"] = dados["prob_maligno"].apply(
    lambda p: "Alerta (Suspeita Maligna)" if p >= corte else "Baixo Risco (Benigno)"
)

alto_risco = dados[dados["prob_maligno"] >= corte].sort_values("prob_maligno", ascending=False)

# --- 1. Título-conclusão dinâmico ---
total = len(dados)
qtd_alerta = len(alto_risco)
pct_alerta = (qtd_alerta / total * 100) if total > 0 else 0

st.title(f"{qtd_alerta} de {total} exames ({pct_alerta:.1f}%) estão acima do corte de alerta ({corte:.0%})")

# --- 2. Números que mudam a decisão ---
c1, c2, c3 = st.columns(3)
c1.metric("Exames analisados", total)
c2.metric("Prioridade de revisão (Alerta)", qtd_alerta)
c3.metric("Baixo risco", total - qtd_alerta)

# --- 3. Gráfico principal ---
st.subheader("Distribuição dos exames por classificação")
contagem = dados["classificacao"].value_counts()
st.bar_chart(contagem)

# --- 4. Tabela com ação e download ---
st.subheader("Lista de exames priorizados para revisão")
tabela_exibicao = (
    alto_risco[["paciente_id", "prob_maligno", "classificacao", "mean radius", "mean texture", "mean perimeter", "mean area"]]
    .assign(prob_maligno=lambda d: (d["prob_maligno"] * 100).round(1).astype(str) + "%")
    .rename(columns={
        "paciente_id": "ID do Exame",
        "prob_maligno": "Probabilidade (Maligno)",
        "classificacao": "Classificação",
        "mean radius": "Raio Médio",
        "mean texture": "Textura Média",
        "mean perimeter": "Perímetro Médio",
        "mean area": "Área Média"
    })
)

st.dataframe(tabela_exibicao, hide_index=True, use_container_width=True)

st.download_button(
    label="Baixar lista priorizada em CSV",
    data=alto_risco.to_csv(index=False).encode("utf-8"),
    file_name="exames_prioritarios.csv",
    mime="text/csv"
)

# --- 5. Rodapé obrigatório (data do dado e limites do modelo) ---
st.divider()
st.caption(
    f"Dados atualizados em {ATUALIZADO_EM} (base Breast Cancer Wisconsin — 569 pacientes, 30 variáveis celulares). "
    "Esta ferramenta é apenas de apoio à triagem e não substitui diagnóstico médico, biópsia ou laudo histopatológico. "
    "O modelo não se aplica a outros tipos de câncer nem a exames com variáveis ausentes ou obtidas por protocolos diferentes."
)