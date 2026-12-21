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
    page_title="Painel de Apoio Diagnóstico — Câncer de Mama",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Estilo visual inspirado em painel executivo dark mode ---
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
        color: #f0f2f6;
    }
    .kicker {
        color: #ff6b6b;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 0.25rem;
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        line-height: 1.2;
        color: #ffffff;
        margin-bottom: 0.35rem;
    }
    .hero-sub {
        color: #b0b8c4;
        font-size: 1rem;
        margin-bottom: 0.4rem;
    }
    .hero-meta {
        color: #7d8590;
        font-size: 0.8rem;
        margin-bottom: 1.4rem;
    }
    .kpi-card {
        background-color: #11161f;
        border: 1px solid #2b3441;
        border-radius: 10px;
        padding: 16px 18px;
        height: 100%;
    }
    .kpi-label {
        color: #9aa4b2;
        font-size: 0.8rem;
        margin-bottom: 6px;
    }
    .kpi-value {
        color: #ffffff;
        font-size: 1.55rem;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def carregar_modelo():
    try:
        pacote = joblib.load(AQUI / "modelo.pkl")
        return pacote["modelo"], pacote["colunas"]
    except Exception:
        from sklearn.datasets import load_breast_cancer
        from sklearn.ensemble import RandomForestClassifier
        base = load_breast_cancer(as_frame=True)
        X, y = base.data, (base.target == 0).astype(int)
        clf = RandomForestClassifier(n_estimators=200, random_state=42)
        clf.fit(X, y)
        return clf, list(X.columns)

@st.cache_data
def carregar_dados_padrao():
    return pd.read_csv(AQUI / "dados_amostra.csv")

modelo, COLUNAS = carregar_modelo()

# --- Barra lateral (filtros e decisão) ---
with st.sidebar:
    st.markdown("### Filtros e Triagem")
    corte = st.slider(
        "Ponto de corte para alerta (Maligno)",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05
    )
    st.caption(
        "Reduzir o corte aumenta a sensibilidade (captura mais casos suspeitos). "
        "Aumentar o corte exige maior certeza do modelo. A decisão é da equipe médica."
    )

    st.divider()
    faixa_exibicao = st.multiselect(
        "Filtrar classificação",
        options=["Alerta (Suspeita Maligna)", "Baixo Risco (Benigno)"],
        default=["Alerta (Suspeita Maligna)", "Baixo Risco (Benigno)"]
    )

    st.divider()
    st.markdown("**Testar novos dados (CSV)**")
    arquivo_upload = st.file_uploader(
        "Envie um CSV com as 30 variáveis celulares",
        type=["csv"]
    )

# --- Validação de dados (proteção contra coluna faltando) ---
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
            st.stop()
    except Exception as e:
        st.error(f"Não foi possível ler o arquivo enviado. Detalhe: {e}")
        st.stop()
else:
    dados = carregar_dados_padrao()

if "paciente_id" not in dados.columns:
    dados = dados.copy()
    dados.insert(0, "paciente_id", [f"PAC-{i+1:03d}" for i in range(len(dados))])

dados = dados.copy()
dados["prob_maligno"] = modelo.predict_proba(dados[COLUNAS])[:, 1]
dados["classificacao"] = dados["prob_maligno"].apply(
    lambda p: "Alerta (Suspeita Maligna)" if p >= corte else "Baixo Risco (Benigno)"
)

dados_filtrados = dados[dados["classificacao"].isin(faixa_exibicao)].copy()
alto_risco = dados_filtrados[dados_filtrados["prob_maligno"] >= corte].sort_values("prob_maligno", ascending=False)

total = len(dados_filtrados)
qtd_alerta = len(alto_risco)
qtd_baixo = total - qtd_alerta
pct_alerta = (qtd_alerta / total * 100) if total > 0 else 0
pct_baixo = 100 - pct_alerta if total > 0 else 0
raio_mediano = alto_risco["mean radius"].median() if qtd_alerta > 0 else 0
prob_media_alerta = (alto_risco["prob_maligno"].mean() * 100) if qtd_alerta > 0 else 0

# --- Cabeçalho estilo painel executivo ---
st.markdown('<div class="kicker">PAINEL DE APOIO DIAGNÓSTICO • SAÚDE DA MULHER</div>', unsafe_allow_html=True)
st.markdown(f'<div class="hero-title">{pct_alerta:.1f}% dos exames superam o corte de alerta ({corte:.0%})</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="hero-sub">Foram identificados {qtd_alerta} exames com prioridade de revisão e {qtd_baixo} de baixo risco no recorte atual.</div>',
    unsafe_allow_html=True
)
st.markdown(
    f'<div class="hero-meta">Fonte: Breast Cancer Wisconsin (Diagnostic) • Base de {len(dados)} pacientes, 30 variáveis celulares • Atualizado em {ATUALIZADO_EM}</div>',
    unsafe_allow_html=True
)

# --- Abas ---
aba1, aba2, aba3 = st.tabs(["Panorama & Distribuição", "Lista Prioritária", "Simulador de Risco"])

with aba1:
    # Cartões de KPI
    k1, k2, k3, k4, k5 = st.columns(5)
    cards = [
        ("Exames Analisados", f"{total}"),
        ("Taxa de Alerta", f"{pct_alerta:.1f}%"),
        ("Prioridade (Alerta)", f"{qtd_alerta}"),
        ("Baixo Risco", f"{qtd_baixo}"),
        ("Raio Médio (Alerta)", f"{raio_mediano:.1f}" if qtd_alerta > 0 else "—"),
    ]
    for col, (label, value) in zip([k1, k2, k3, k4, k5], cards):
        col.markdown(
            f'<div class="kpi-card"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div></div>',
            unsafe_allow_html=True
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Dois gráficos lado a lado (Donut em SVG + Barras de distribuição de risco)
    g1, g2 = st.columns(2)
    with g1:
        st.markdown(f"#### {pct_baixo:.1f}% baixo risco, {pct_alerta:.1f}% em alerta")
        circ = 2 * 3.14159 * 70
        alerta_len = circ * (pct_alerta / 100)
        baixo_len = circ - alerta_len
        st.markdown(f"""
        <div style="display:flex;align-items:center;justify-content:center;gap:28px;padding:18px 0;">
            <svg width="200" height="200" viewBox="0 0 200 200">
                <circle cx="100" cy="100" r="70" fill="none" stroke="#2c7fb8" stroke-width="36"
                        stroke-dasharray="{baixo_len} {circ}" transform="rotate(-90 100 100)"/>
                <circle cx="100" cy="100" r="70" fill="none" stroke="#e35d5b" stroke-width="36"
                        stroke-dasharray="{alerta_len} {circ}" stroke-dashoffset="-{baixo_len}"
                        transform="rotate(-90 100 100)"/>
                <text x="100" y="96" text-anchor="middle" fill="#ffffff" font-size="22" font-weight="700">{pct_alerta:.1f}%</text>
                <text x="100" y="116" text-anchor="middle" fill="#9aa4b2" font-size="11">em alerta</text>
            </svg>
            <div style="font-size:0.9rem;line-height:1.9;">
                <div><span style="display:inline-block;width:12px;height:12px;background:#2c7fb8;margin-right:8px;border-radius:2px;"></span>Baixo Risco ({pct_baixo:.1f}%)</div>
                <div><span style="display:inline-block;width:12px;height:12px;background:#e35d5b;margin-right:8px;border-radius:2px;"></span>Alerta ({pct_alerta:.1f}%)</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with g2:
        st.markdown("#### Distribuição por faixa de probabilidade de risco")
        if total > 0:
            bins = [0, 0.2, 0.4, 0.6, 0.8, 1.01]
            labels_faixa = ["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"]
            dist = pd.cut(dados_filtrados["prob_maligno"], bins=bins, labels=labels_faixa, include_lowest=True)
            contagem_faixa = dist.value_counts().reindex(labels_faixa, fill_value=0)
            st.bar_chart(contagem_faixa, color="#e35d5b")
        else:
            st.info("Selecione ao menos uma classificação na barra lateral.")

with aba2:
    st.markdown("#### Lista de exames priorizados para revisão")
    if len(alto_risco) > 0:
        tabela = (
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
        st.dataframe(tabela, hide_index=True, use_container_width=True)
        st.download_button(
            label="Baixar lista priorizada em CSV",
            data=alto_risco.to_csv(index=False).encode("utf-8"),
            file_name="exames_prioritarios.csv",
            mime="text/csv"
        )
    else:
        st.info("Nenhum exame está acima do corte de alerta selecionado.")

with aba3:
    st.markdown("#### Simular um exame individual")
    st.caption("Ajuste as principais características celulares (as demais usam a mediana da base).")
    c1, c2, c3 = st.columns(3)
    with c1:
        v_raio = st.slider("Raio médio", float(dados["mean radius"].min()), float(dados["mean radius"].max()), float(dados["mean radius"].median()))
    with c2:
        v_text = st.slider("Textura média", float(dados["mean texture"].min()), float(dados["mean texture"].max()), float(dados["mean texture"].median()))
    with c3:
        v_perim = st.slider("Perímetro médio", float(dados["mean perimeter"].min()), float(dados["mean perimeter"].max()), float(dados["mean perimeter"].median()))

    entrada = dados[COLUNAS].median().to_frame().T
    entrada["mean radius"] = v_raio
    entrada["mean texture"] = v_text
    entrada["mean perimeter"] = v_perim
    prob_sim = float(modelo.predict_proba(entrada)[:, 1][0])
    status = "Alerta (Suspeita Maligna)" if prob_sim >= corte else "Baixo Risco (Benigno)"

    st.metric("Probabilidade estimada de malignidade", f"{prob_sim*100:.1f}%", status)

# --- Rodapé obrigatório ---
st.divider()
st.caption(
    f"Dados atualizados em {ATUALIZADO_EM} (Breast Cancer Wisconsin — 569 pacientes, 30 variáveis celulares). "
    "Esta ferramenta é de apoio à triagem e não substitui diagnóstico médico, biópsia ou laudo histopatológico. "
    "O modelo não se aplica a outros tipos de câncer nem a exames com variáveis ausentes."
)

