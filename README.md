# Apoio ao Diagnóstico de Câncer de Mama (Maligno vs. Benigno)

Projeto Integrador e Prática Profissional III — UEPB.  
**Aluna:** Lya Karolini Santana Barão

## O que é o produto
Aplicação web interativa para apoio à triagem diagnóstica de tumores de mama a partir de características celulares de exames de imagem. O público-alvo são equipes médicas e profissionais de apoio diagnóstico que precisam priorizar quais exames devem ser revisados primeiro, ajustando o ponto de corte de risco conforme a capacidade e o critério clínico da equipe.

# Dependências
Todas as bibliotecas necessárias estão listadas no arquivo requirements.txt com versões fixadas (streamlit, scikit-learn, pandas, joblib e numpy).

# Os dados
A aplicação utiliza a base pública Breast Cancer Wisconsin (Diagnostic), contendo 569 pacientes e 30 variáveis numéricas extraídas de imagens de aspiração por agulha fina (FNA). A base é carregada diretamente via scikit-learn (sklearn.datasets.load_breast_cancer), e uma amostra em formato CSV (dados_amostra.csv) também é gerada e disponibilizada no repositório para testes de upload.

# O modelo
Arquivo: modelo.pkl (fora do código do painel app.py).

Algoritmo: Random Forest Classifier (scikit-learn).

Treinamento: gerado em 20/12/2026 pelo script treinar.py.

## Como rodar localmente
```bash
git clone <https://github.com/lya-karolini/projeto-cancer-mama-entrega2.git>
cd <projeto-cancer-mama-entrega2>
pip install -r requirements.txt
python treinar.py
streamlit run app.py
