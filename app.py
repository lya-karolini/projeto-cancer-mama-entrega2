"""
app.py — Painel de Apoio ao Diagnóstico de Câncer de Mama (Maligno vs. Benigno)
Projeto Integrador e Prática Profissional III — UEPB
"""

from pathlib import Path
import numpy as np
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

# --- Paleta própria (Tema Saúde da Mulher: Rosa Magenta, Roxo e Turquesa em Dark Mode) ---
COR_FUNDO = "#0b0f19"
COR_CARD = "#141926"
COR_BORDA = "#283148"
COR_ALERTA = "#ec4899"      # Rosa Magenta (Suspeita Maligna)
COR_ALERTA_SUAVE = "#a855f7" # Roxo (Destaque secundário)
COR_BAIXO = "#14b8a6"       # Turquesa (Baixo Risco)
COR_TEXTO = "#f1f5f9"
COR_SUB = "#94a3b8"

st.markdown(f"""
<style>
    .stApp {{
        background-color: {COR_FUNDO};
        color: {COR_TEXTO};
    }}
    [data-testid="stSidebar"] {{
        background-color: #101522;
        border-right: 1px solid {COR_BORDA};
    }}
    .kicker {{
        color: {COR_ALERTA};
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        margin-bottom: 0.3rem;
    }}
    .hero-title {{
        font-size: 2.15rem;
        font-weight: 800;
        line-height: 1.2;
        color: #ffffff;
        margin-bottom: 0.4rem;
    }}
    .hero-sub {{
        color: #cbd5e1;
        font-size: 1.02rem;
        margin-bottom: 0.35rem;
    }}
    .hero-meta {{
        color: {COR_SUB};
        font-size: 0.8rem;
        margin-bottom: 1.3rem;
    }}
    .kpi-card {{
        background: linear-gradient(145deg, {COR_CARD}, #192033);
        border: 1px solid {COR_BORDA};
        border-top: 3px solid {COR_ALERTA_SUAVE};
        border-radius: 12px;
        padding: 16px 18px;
        height: 100%;
    }}
    .kpi-label {{
        color: {COR_SUB};
        font-size: 0.8rem;
        margin-bottom: 6px;
    }}
    .kpi-value {{
        color: #ffffff;
        font-size: 1.6rem;
        font-weight: 700;
    }}
    .section-card {{
        background-color: {COR_CARD};
        border: 1px solid {COR_BORDA};
        border-radius: 12px;
        padding: 18px 20px;
        margin-top: 10px;
        margin-bottom: 10px;
    }}
    .conclusion-box {{
        background: linear-gradient(135deg, #141926, #1e1633);
        border: 1px solid #3b2d5c;
        border-left: 4px solid {COR_ALERTA};
        border-radius: 10px;
        padding: 20px 24px;
        margin-top: 18px;
    }}
    .caption-small {{
        color: {COR_SUB};
        font-size: 0.78rem;
        margin-top: 6px;
    }}
    /* Deixar abas mais visíveis */
    button[data-baseweb="tab"] {{
        color: #cbd5e1 !important;
        font-weight: 600;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        color: {COR_ALERTA} !important;
        border-bottom-color: {COR_ALERTA} !important;
    }}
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

# --- Barra lateral (filtros e triagem) ---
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
        "Aumentar o corte exige maior certeza do modelo. A decisão final é da equipe médica."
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

# --- Validação de dados ---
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
baixo_risco = dados_filtrados[dados_filtrados["prob_maligno"] < corte]

total = len(dados_filtrados)
qtd_alerta = len(alto_risco)
qtd_baixo = len(baixo_risco)
pct_alerta = (qtd_alerta / total * 100) if total > 0 else 0
pct_baixo = (qtd_baixo / total * 100) if total > 0 else 0
raio_mediano_alerta = alto_risco["mean radius"].median() if qtd_alerta > 0 else 0
raio_mediano_baixo = baixo_risco["mean radius"].median() if qtd_baixo > 0 else 0
textura_media_alerta = alto_risco["mean texture"].mean() if qtd_alerta > 0 else 0

# --- Cabeçalho executivo ---
st.markdown('<div class="kicker">PAINEL DE APOIO DIAGNÓSTICO • SAÚDE DA MULHER</div>', unsafe_allow_html=True)
st.markdown(f'<div class="hero-title">{pct_alerta:.1f}% dos exames superam o corte de alerta ({corte:.0%})</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="hero-sub">Foram identificados {qtd_alerta} exames com prioridade de revisão e {qtd_baixo} de baixo risco no recorte atual.</div>',
    unsafe_allow_html=True
)
st.markdown(
    f'<div class="hero-meta">Fonte: Breast Cancer Wisconsin (Diagnostic) • Base com {len(dados)} pacientes e 30 variáveis celulares • Atualizado em {ATUALIZADO_EM}</div>',
    unsafe_allow_html=True
)

# --- Abas ---
aba1, aba2, aba3 = st.tabs(["Panorama & Análises", "Lista Prioritária", "Simulador de Risco"])

with aba1:
    # Linha 1: 5 KPIs
    k1, k2, k3, k4, k5 = st.columns(5)
    cards = [
        ("Exames Analisados", f"{total}"),
        ("Taxa de Alerta", f"{pct_alerta:.1f}%"),
        ("Prioridade (Alerta)", f"{qtd_alerta}"),
        ("Baixo Risco", f"{qtd_baixo}"),
        ("Raio Mediano (Alerta)", f"{raio_mediano_alerta:.1f}" if qtd_alerta > 0 else "—"),
    ]
    for col, (label, value) in zip([k1, k2, k3, k4, k5], cards):
        col.markdown(
            f'<div class="kpi-card"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div></div>',
            unsafe_allow_html=True
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Linha 2: Donut + Distribuição por faixa de probabilidade
    g1, g2 = st.columns(2)
    with g1:
        st.markdown(f"#### {pct_baixo:.1f}% baixo risco, {pct_alerta:.1f}% em alerta")
        circ = 2 * 3.14159 * 70
        alerta_len = circ * (pct_alerta / 100)
        baixo_len = circ - alerta_len
        st.markdown(f"""
        <div class="section-card" style="display:flex;align-items:center;justify-content:center;gap:30px;min-height:250px;">
            <svg width="200" height="200" viewBox="0 0 200 200">
                <circle cx="100" cy="100" r="70" fill="none" stroke="{COR_BAIXO}" stroke-width="34"
                        stroke-dasharray="{baixo_len} {circ}" transform="rotate(-90 100 100)"/>
                <circle cx="100" cy="100" r="70" fill="none" stroke="{COR_ALERTA}" stroke-width="34"
                        stroke-dasharray="{alerta_len} {circ}" stroke-dashoffset="-{baixo_len}"
                        transform="rotate(-90 100 100)"/>
                <text x="100" y="96" text-anchor="middle" fill="#ffffff" font-size="22" font-weight="700">{pct_alerta:.1f}%</text>
                <text x="100" y="116" text-anchor="middle" fill="{COR_SUB}" font-size="11">em alerta</text>
            </svg>
            <div style="font-size:0.92rem;line-height:2.1;">
                <div><span style="display:inline-block;width:12px;height:12px;background:{COR_BAIXO};margin-right:8px;border-radius:3px;"></span>Baixo Risco ({pct_baixo:.1f}%)</div>
                <div><span style="display:inline-block;width:12px;height:12px;background:{COR_ALERTA};margin-right:8px;border-radius:3px;"></span>Alerta ({pct_alerta:.1f}%)</div>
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
            st.bar_chart(contagem_faixa, color=COR_ALERTA_SUAVE, height=250)
        else:
            st.info("Selecione ao menos uma classificação na barra lateral.")

    st.markdown("<br>", unsafe_allow_html=True)

    # Linha 3: Ranking das 10 variáveis mais importantes + Comparativo Alerta vs Baixo Risco
    r1, r2 = st.columns([1.3, 1])
    with r1:
        st.markdown("#### Top 10 características celulares mais decisivas")
        if hasattr(modelo, "feature_importances_"):
            importancias = pd.Series(modelo.feature_importances_, index=COLUNAS).sort_values(ascending=False).head(10)
            st.bar_chart(importancias * 100, color=COR_ALERTA, height=280)
            st.markdown('<div class="caption-small">Peso percentual de cada variável na decisão do classificador Random Forest.</div>', unsafe_allow_html=True)
        else:
            st.info("Importância de variáveis indisponível para este modelo.")

    with r2:
        st.markdown("#### Comparativo médio: Alerta vs. Baixo Risco")
        comp_cols = ["mean radius", "mean texture", "mean perimeter"]
        comp_labels = ["Raio Médio", "Textura Média", "Perímetro Médio"]
        comp_df = pd.DataFrame({
            "Alerta": [alto_risco[c].mean() if qtd_alerta > 0 else 0 for c in comp_cols],
            "Baixo Risco": [baixo_risco[c].mean() if qtd_baixo > 0 else 0 for c in comp_cols],
        }, index=comp_labels)
        st.bar_chart(comp_df, color=[COR_ALERTA, COR_BAIXO], height=280)
        st.markdown('<div class="caption-small">Tumores classificados em alerta tendem a apresentar dimensões celulares maiores.</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Linha 4: Gráfico de dispersão (Raio Médio x Textura Média) — visualmente análogo ao mapa dos colegas
    st.markdown("#### Dispersão celular — Raio Médio vs. Textura Média")
    if total > 0:
        scatter_df = dados_filtrados[["mean radius", "mean texture", "classificacao"]].rename(
            columns={"mean radius": "Raio Médio", "mean texture": "Textura Média", "classificacao": "Classificação"}
        )
        st.scatter_chart(
            scatter_df,
            x="Raio Médio",
            y="Textura Média",
            color="Classificação",
            height=320
        )
        st.markdown('<div class="caption-small">Cada ponto representa um exame da base Breast Cancer Wisconsin (569 registros reais).</div>', unsafe_allow_html=True)

    # Linha 5: Seção Conclusão dos Dados
    var_top = pd.Series(modelo.feature_importances_, index=COLUNAS).idxmax() if hasattr(modelo, "feature_importances_") else "N/A"
    st.markdown(f"""
    <div class="conclusion-box">
        <h3 style="margin-top:0;color:#ffffff;">Conclusão dos dados</h3>
        <p style="color:#e2e8f0;margin-bottom:8px;">
            A análise considera <b>{total}</b> exames com o ponto de corte ajustado em <b>{corte:.0%}</b>.
            Desse total, <b>{pct_alerta:.1f}% ({qtd_alerta} casos)</b> foram classificados em alerta para revisão prioritária
            e <b>{pct_baixo:.1f}% ({qtd_baixo} casos)</b> em baixo risco.
        </p>
        <p style="color:#e2e8f0;margin-bottom:8px;">
            O raio celular mediano dos casos em alerta foi de <b>{raio_mediano_alerta:.1f}</b> (frente a <b>{raio_mediano_baixo:.1f}</b> no grupo de baixo risco),
            com textura média de <b>{textura_media_alerta:.1f}</b>. A variável mais determinante para o modelo foi <b>{var_top}</b>.
        </p>
        <p style="color:{COR_SUB};font-size:0.85rem;font-style:italic;margin-bottom:0;">
            Nota: os indicadores variam conforme o corte de risco e os filtros selecionados na barra lateral.
            Esta aplicação apoia a triagem inicial e não substitui biópsia, exame de imagem ou laudo médico.
        </p>
    </div>
    """, unsafe_allow_html=True)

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
    st.caption("Ajuste as principais características celulares (as demais utilizam a mediana da base real).")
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
    "Esta ferramenta é de apoio à triagem e não substitui diagnóstico médico, biópsia ou laudo histopatológico."
)
