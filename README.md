# IDS CSV Stream Simulator + Dashboard

Simulador de streaming de tráfego (CSV) com dashboard em Streamlit para testar modelos de detecção de intrusão (IDS).  
O app lê um CSV (formato CSE-CIC-IDS2018), aplica pré-processamento mínimo (timestamp, preenchimento de NaNs, renomeação de colunas) e executa inferência usando um modelo XGBoost / pipeline salvo. Mostra alertas somente quando houver anomalias/ataques e mantém um log `alerts_log.csv`.

## Principais funcionalidades
- Leitura de CSV local ou upload via interface web.
- Loader robusto para modelos (joblib ou XGBoost nativo).
- Preprocessamento compatível com as colunas do dataset CSE-CIC-IDS2018.
- Streaming (linha a linha ou em lotes) com controle de velocidade.
- Painel "Detalhes / Alertas" exibido somente se houver ataques detectados.
- Contador de ataques (apenas conta previsões que representam ataque — quando `prediction == 1` ou texto não-BENIGN).
- Log persistente em `alerts_log.csv`.

## Aviso importante (para quem for testar)
> **ATENÇÃO:** para testar este app você precisa baixar **um dos CSVs do CSE-CIC-IDS2018 (Intrusion CSVs)** no Kaggle e colocar o arquivo CSV na raiz do repositório (ou apontar `CSV_PATH` no topo do arquivo `streamlit_ids_dashboard.py` para o caminho correto).  
> Exemplo de arquivo esperado (comum nos tutoriais): `02-16-2018.csv`.  
> Link no Kaggle: pesquise por **CSE-CIC-IDS2018** no Kaggle e faça download do(s) CSV(s) desejado(s).

> Se preferir, deixe `CSV_PATH = None` no script e faça upload do CSV pela UI (sidebar) ao abrir o app.
