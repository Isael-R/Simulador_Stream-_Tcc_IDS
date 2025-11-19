"""
streamlit_ids_dashboard.py
Versão com loader robusto e ajustes (timestamp, inferência tolerante).
Inclui limpeza de alertas ao trocar CSV e contador de ataques que só conta predições = 1.
Rode: streamlit run "caminho\para\streamlit_ids_dashboard.py"
"""

import streamlit as st
import pandas as pd
import numpy as np
import time
import joblib
import os
from typing import Optional

# IMPORT opcional de xgboost removido (evita erro se não instalado)
# import xgboost

st.set_page_config(page_title="IDS Stream Simulator", layout="wide")

# -------------------- CONFIGURAR AQUI (opcional) --------------------
CSV_PATH = r'C:\Users\ir911\OneDrive\Desktop\Deploy_Tcc\02-16-2018.csv'  # ou None
MODEL_PATH = r'C:\Users\ir911\OneDrive\Desktop\Deploy_Tcc\xgb.joblib'   # ou None
# -------------------------------------------------------------------

# -------------------- Loader robusto --------------------
def _wrap_xgb_booster(booster):
    import xgboost as xgb
    class Wrapper:
        def __init__(self, booster):
            self.booster = booster
        def predict(self, X):
            try:
                dmat = xgb.DMatrix(X)
                preds = self.booster.predict(dmat)
                preds = np.array(preds)
                if preds.ndim == 2:
                    return preds.argmax(axis=1)
                return (preds > 0.5).astype(int)
            except Exception:
                return np.zeros(len(X), dtype=int)
        def predict_proba(self, X):
            try:
                dmat = xgb.DMatrix(X)
                preds = self.booster.predict(dmat)
                preds = np.array(preds)
                if preds.ndim == 2:
                    return preds
                probs = np.vstack([1 - preds, preds]).T
                return probs
            except Exception:
                return np.vstack([np.ones(len(X)), np.zeros(len(X))]).T
    return Wrapper(booster)

def _wrap_lgb_booster(booster):
    class Wrapper:
        def __init__(self, booster):
            self.booster = booster
        def predict(self, X):
            try:
                preds = self.booster.predict(X)
                preds = np.array(preds)
                if preds.ndim == 2:
                    return preds.argmax(axis=1)
                return (preds > 0.5).astype(int)
            except Exception:
                return np.zeros(len(X), dtype=int)
        def predict_proba(self, X):
            try:
                preds = self.booster.predict(X)
                preds = np.array(preds)
                if preds.ndim == 2:
                    return preds
                probs = np.vstack([1 - preds, preds]).T
                return probs
            except Exception:
                return np.vstack([np.ones(len(X)), np.zeros(len(X))]).T
    return Wrapper(booster)

def load_model(path: str):
    """Tenta carregar o modelo com várias estratégias e retorna o objeto carregado (ou None)."""
    if path is None:
        st.sidebar.warning("load_model: PATH não definido")
        return None
    if not os.path.exists(path):
        st.sidebar.error(f"load_model: arquivo não encontrado: {path}")
        return None

    # tentativa 1: joblib
    try:
        obj = joblib.load(path)
        st.sidebar.success(f"Modelo carregado via joblib: {type(obj)}")
        return obj
    except Exception as e_joblib:
        err_joblib = str(e_joblib)

    # tentativa 2: XGBoost Booster (nativo)
    try:
        import xgboost as xgb
        booster = xgb.Booster()
        booster.load_model(path)
        st.sidebar.success("Modelo XGBoost (Booster) carregado - adaptado para predict/predict_proba.")
        return _wrap_xgb_booster(booster)
    except Exception as e_xgb:
        err_xgb = str(e_xgb)

    # tentativa 3: XGBClassifier.load_model
    try:
        import xgboost as xgb
        from xgboost import XGBClassifier
        model = XGBClassifier()
        model.load_model(path)
        st.sidebar.success("Modelo XGBClassifier carregado com XGBClassifier.load_model().")
        return model
    except Exception as e_xgb2:
        err_xgb2 = str(e_xgb2)

    # tentativa 4: LightGBM
    try:
        import lightgbm as lgb
        booster = lgb.Booster(model_file=path)
        st.sidebar.success("Modelo LightGBM carregado (Booster).")
        return _wrap_lgb_booster(booster)
    except Exception as e_lgb:
        err_lgb = str(e_lgb)

    # tentativa 5: CatBoost
    try:
        from catboost import CatBoostClassifier
        model = CatBoostClassifier()
        model.load_model(path)
        st.sidebar.success("Modelo CatBoost carregado.")
        return model
    except Exception as e_cat:
        err_cat = str(e_cat)

    # tudo falhou
    st.sidebar.error("Não foi possível carregar o modelo. Erros:\n"
                     f"joblib: {err_joblib}\n"
                     f"xgboost Booster: {err_xgb}\n"
                     f"xgboost XGBClassifier: {err_xgb2}\n"
                     f"lightgbm: {err_lgb}\n"
                     f"catboost: {err_cat}")
    return None

# -------------------- Helpers de inferência e fallback --------------------
def is_ip_col(col: str):
    names = ["src_ip", "dst_ip", "srcIP", "dstIP", "src_addr", "dst_addr", "src", "dst"]
    return col.lower() in [n.lower() for n in names]

def predict_batch(model, df: pd.DataFrame):
    try:
        if hasattr(model, 'predict_proba'):
            try:
                probs = model.predict_proba(df)
            except Exception:
                probs = model.predict_proba(df.values)
            maxp = probs.max(axis=1)
            labels_idx = probs.argmax(axis=1)
            try:
                classes = model.classes_
                labels = classes[labels_idx]
            except Exception:
                labels = labels_idx
            return labels, maxp
        else:
            try:
                preds = model.predict(df)
            except Exception:
                preds = model.predict(df.values)
            return preds, np.ones(len(preds))
    except Exception as e:
        st.sidebar.warning(f"Erro na inferência: {e}")
        return np.array(["BENIGN"] * len(df)), np.zeros(len(df))

class FallbackModel:
    def predict(self, X):
        labcol = None
        try:
            for c in X.columns:
                if c.lower() == 'label':
                    labcol = c
                    break
        except Exception:
            labcol = None
        if labcol is not None:
            return X[labcol].apply(lambda v: 'ATTACK' if str(v).strip().upper() != 'BENIGN' and str(v).strip() != '' else 'BENIGN').values
        n = len(X)
        arr = np.array(['BENIGN'] * n)
        if n > 0:
            idx = np.random.choice(n, max(1, n//50), replace=False)
            arr[idx] = 'ATTACK'
        return arr
    def predict_proba(self, X):
        preds = self.predict(X)
        probs = []
        for p in preds:
            probs.append([0.05, 0.95] if p == 'ATTACK' else [0.99, 0.01])
        return np.array(probs)

# -------------------- Definir o que é ataque --------------------
def is_attack_pred(pred):
    """Retorna True quando a predição representa ataque.
       Considera: int/float == 1, string '1', ou texto 'ATTACK' ou texto diferente de 'BENIGN'.
    """
    if pd.isna(pred):
        return False
    # números
    if isinstance(pred, (int, np.integer)):
        return int(pred) == 1
    if isinstance(pred, (float, np.floating)):
        try:
            return int(pred) == 1
        except Exception:
            return False
    s = str(pred).strip()
    if s == '':
        return False
    if s.isdigit():
        try:
            return int(s) == 1
        except:
            return False
    # se for texto
    up = s.upper()
    if up == 'ATTACK' or up == 'MALICIOUS':
        return True
    if up == 'BENIGN' or up in ('0', 'FALSE', 'NO'):
        return False
    # por padrão, se for texto diferente de BENIGN, trata como ataque
    return True

# -------------------- Feature list (ordem exata) --------------------
FEATURE_COLS = [
    'tot_fwd_pkts','flow_iat_max','init_fwd_win_byts','timestamp','flow_iat_min','bwd_pkt_len_mean',
    'bwd_seg_size_avg','flow_iat_mean','fwd_pkts_s','flow_iat_std','fwd_iat_std','urg_flag_cnt',
    'fwd_iat_mean','fwd_iat_tot','ack_flag_cnt','dst_port','fwd_pkt_len_max','flow_duration',
    'fwd_pkt_len_min','pkt_size_avg','fwd_seg_size_min','fwd_iat_min','rst_flag_cnt','tot_bwd_pkts',
    'idle_mean','bwd_pkt_len_max','fwd_seg_size_avg','fwd_header_len','pkt_len_mean','ece_flag_cnt',
    'idle_std','flow_pkts_s','fin_flag_cnt','idle_min','fwd_act_data_pkts','bwd_pkt_len_std'
]

# -------------------- UI --------------------
st.title("IDS CSV Stream Simulator + Dashboard")

with st.sidebar:
    st.header("Configurações")
    uploader_csv = st.file_uploader("Escolha um CSV (CSE-CIC-IDS2018) ou arraste aqui", type=['csv'])
    uploader_model = st.file_uploader("(Opcional) Modelo joblib (pipeline) para inferência", type=['pkl', 'joblib'])
    include_ip_cols = st.checkbox("Incluir colunas IP na inferência (se existirem)", value=False)
    autoplay = st.checkbox("Auto-play (streaming)", value=False)
    speed_ms = st.slider("Velocidade (ms por linha)", min_value=0, max_value=5000, value=0, step=10)
    batch_size = st.number_input("Tamanho do lote para inferência", min_value=1, max_value=500, value=1)
    show_only_alerts = st.checkbox("Mostrar somente alertas no painel principal", value=False)
    st.markdown("---")
    st.markdown("Logs: alerts_log.csv será criado/append na pasta local do app.")
    st.markdown("Obs: as FEATURES usadas pelo modelo já estão embutidas no app (37 colunas).")

# -------------------- Carregar CSV --------------------
df = None
if CSV_PATH:
    try:
        df = pd.read_csv(CSV_PATH)
        st.sidebar.info(f"CSV carregado de CSV_PATH ({CSV_PATH})")
    except Exception as e:
        st.sidebar.warning(f"Falha ao ler CSV_PATH: {e}")
        df = None

if df is None:
    if uploader_csv is None:
        st.info("Carregue um CSV para começar (ou defina CSV_PATH no topo do arquivo).")
        st.stop()
    try:
        df = pd.read_csv(uploader_csv)
    except Exception:
        try:
            uploader_csv.seek(0)
            df = pd.read_csv(uploader_csv, encoding='latin1')
        except Exception as e2:
            st.error(f"Falha ao ler CSV: {e2}")
            st.stop()

# -------------------- Pré-processamento igual ao treino (inserido aqui) --------------------
# manter cópia raw para exibição/registro
df_raw = df.copy()

# map das colunas que você usou no treino
colunas_map = {
    'Dst Port': 'dst_port', 'Protocol': 'protocol', 'Timestamp': 'timestamp',
    'Flow Duration': 'flow_duration', 'Tot Fwd Pkts': 'tot_fwd_pkts',
    'Tot Bwd Pkts': 'tot_bwd_pkts', 'TotLen Fwd Pkts': 'totlen_fwd_pkts',
    'TotLen Bwd Pkts': 'totlen_bwd_pkts', 'Fwd Pkt Len Max': 'fwd_pkt_len_max',
    'Fwd Pkt Len Min': 'fwd_pkt_len_min', 'Fwd Pkt Len Mean': 'fwd_pkt_len_mean',
    'Fwd Pkt Len Std': 'fwd_pkt_len_std', 'Bwd Pkt Len Max': 'bwd_pkt_len_max',
    'Bwd Pkt Len Min': 'bwd_pkt_len_min', 'Bwd Pkt Len Mean': 'bwd_pkt_len_mean',
    'Bwd Pkt Len Std': 'bwd_pkt_len_std', 'Flow Byts/s': 'flow_byts_s',
    'Flow Pkts/s': 'flow_pkts_s', 'Flow IAT Mean': 'flow_iat_mean',
    'Flow IAT Std': 'flow_iat_std', 'Flow IAT Max': 'flow_iat_max',
    'Flow IAT Min': 'flow_iat_min', 'Fwd IAT Tot': 'fwd_iat_tot',
    'Fwd IAT Mean': 'fwd_iat_mean', 'Fwd IAT Std': 'fwd_iat_std',
    'Fwd IAT Max': 'fwd_iat_max', 'Fwd IAT Min': 'fwd_iat_min',
    'Bwd IAT Tot': 'bwd_iat_tot', 'Bwd IAT Mean': 'bwd_iat_mean',
    'Bwd IAT Std': 'bwd_iat_std', 'Bwd IAT Max': 'bwd_iat_max',
    'Bwd IAT Min': 'bwd_iat_min', 'Fwd PSH Flags': 'fwd_psh_flags',
    'Bwd PSH Flags': 'bwd_psh_flags', 'Fwd URG Flags': 'fwd_urg_flags',
    'Bwd URG Flags': 'bwd_urg_flags', 'Fwd Header Len': 'fwd_header_len',
    'Bwd Header Len': 'bwd_header_len', 'Fwd Pkts/s': 'fwd_pkts_s',
    'Bwd Pkts/s': 'bwd_pkts_s', 'Pkt Len Min': 'pkt_len_min',
    'Pkt Len Max': 'pkt_len_max', 'Pkt Len Mean': 'pkt_len_mean',
    'Pkt Len Std': 'pkt_len_std', 'Pkt Len Var': 'pkt_len_var',
    'FIN Flag Cnt': 'fin_flag_cnt', 'SYN Flag Cnt': 'syn_flag_cnt',
    'RST Flag Cnt': 'rst_flag_cnt', 'PSH Flag Cnt': 'psh_flag_cnt',
    'ACK Flag Cnt': 'ack_flag_cnt', 'URG Flag Cnt': 'urg_flag_cnt',
    'CWE Flag Count': 'cwe_flag_count', 'ECE Flag Cnt': 'ece_flag_cnt',
    'Down/Up Ratio': 'down_up_ratio', 'Pkt Size Avg': 'pkt_size_avg',
    'Fwd Seg Size Avg': 'fwd_seg_size_avg', 'Bwd Seg Size Avg': 'bwd_seg_size_avg',
    'Fwd Byts/b Avg': 'fwd_byts_b_avg', 'Fwd Pkts/b Avg': 'fwd_pkts_b_avg',
    'Fwd Blk Rate Avg': 'fwd_blk_rate_avg', 'Bwd Byts/b Avg': 'bwd_byts_b_avg',
    'Bwd Pkts/b Avg': 'bwd_pkts_b_avg', 'Bwd Blk Rate Avg': 'bwd_blk_rate_avg',
    'Subflow Fwd Pkts': 'subflow_fwd_pkts', 'Subflow Fwd Byts': 'subflow_fwd_byts',
    'Subflow Bwd Pkts': 'subflow_bwd_pkts', 'Subflow Bwd Byts': 'subflow_bwd_byts',
    'Init Fwd Win Byts': 'init_fwd_win_byts', 'Init Bwd Win Byts': 'init_bwd_win_byts',
    'Fwd Act Data Pkts': 'fwd_act_data_pkts', 'Fwd Seg Size Min': 'fwd_seg_size_min',
    'Active Mean': 'active_mean', 'Active Std': 'active_std',
    'Active Max': 'active_max', 'Active Min': 'active_min',
    'Idle Mean': 'idle_mean', 'Idle Std': 'idle_std',
    'Idle Max': 'idle_max', 'Idle Min': 'idle_min',
    'Src Port': 'src_port', 'Label': 'label'
}

# renomear (se ainda não renomeado)
df.rename(columns=colunas_map, inplace=True)

# substituir inf por NaN e depois preencher (não dropar linhas no stream)
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# converter timestamp para unix seconds (int). se falhar, tenta forçar numérico
if 'timestamp' in df.columns:
    try:
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce').astype('int64') // 10**9
    except Exception:
        try:
            df['timestamp'] = pd.to_numeric(df['timestamp'], errors='coerce').fillna(0).astype(int)
        except Exception:
            df['timestamp'] = df['timestamp'].fillna(0)

# preencher NaNs com 0 para manter linhas na simulação
df.fillna(0, inplace=True)

# manter df_proc (usado para inferência) e df_raw para exibição/cruzamento
df_proc = df.copy()
df = df_proc
# ------------------------------------------------------------------------------------

st.sidebar.write(f"Linhas no CSV: {len(df)}")

# -------------------- Detectar mudança de CSV e limpar logs --------------------
try:
    if CSV_PATH:
        current_csv_id = f"PATH::{CSV_PATH}"
    else:
        current_csv_id = f"UPLOADER::{uploader_csv.name}::{uploader_csv.size}"
except Exception:
    current_csv_id = f"UNKNOWN::{len(df)}"

if st.session_state.get('current_csv_id') != current_csv_id:
    st.session_state['current_csv_id'] = current_csv_id
    # reset index do stream e pausar
    st.session_state['stream_idx'] = 0
    st.session_state['running'] = False
    # limpar último alert guardado
    if 'last_alert' in st.session_state:
        del st.session_state['last_alert']
    # reset contador de ataques e flag de exibição de detalhes
    st.session_state['attack_count'] = 0
    st.session_state['details_shown'] = False
    # sinaliza que limpamos os alerts (usado mais adiante para limpar placeholders)
    st.session_state['alerts_cleared'] = True
    # remover arquivo de log de disco para forçar carregamento vazio
    try:
        alerts_log_file = 'alerts_log.csv'
        if os.path.exists(alerts_log_file):
            os.remove(alerts_log_file)
    except Exception as e:
        st.sidebar.warning(f"Não foi possível remover {alerts_log_file}: {e}")
    st.sidebar.info("Mudança de CSV detectada — alertas e histórico foram limpos.")

# -------------------- Preparar colunas IP --------------------
ip_cols = [c for c in df.columns if is_ip_col(c)]
cols_to_drop = [] if include_ip_cols else ip_cols

# -------------------- Carregar modelo --------------------
model = None
if MODEL_PATH:
    model = load_model(MODEL_PATH)
    if model is None:
        st.sidebar.warning("MODEL_PATH definido, mas não foi possível carregar (ver mensagens).")

if model is None and uploader_model is not None:
    try:
        tmp_model_path = os.path.join('.', 'uploaded_model.joblib')
        with open(tmp_model_path, 'wb') as f:
            f.write(uploader_model.getbuffer())
        model = load_model(tmp_model_path)
    except Exception as e:
        st.sidebar.warning(f"Erro ao salvar/carregar modelo enviado: {e}")

if model is None:
    st.sidebar.info("Usando modelo de fallback (dummy).")
    model = FallbackModel()

# -------------------- Preparação do batch (respeitando ordem) --------------------
def prepare_batch_for_model(rows: pd.DataFrame, feature_cols: Optional[list], cols_to_drop: list):
    df_local = rows.copy()
    df_local = df_local.drop(columns=[c for c in cols_to_drop if c in df_local.columns], errors='ignore')
    if feature_cols:
        for c in feature_cols:
            if c not in df_local.columns:
                df_local[c] = np.nan
        df_for_model = df_local[feature_cols].copy()
    else:
        df_for_model = df_local.copy()

    # Tratar timestamp: se existir e for não-numérico, transformamos para unix; se falhar vira NaN
    if 'timestamp' in df_for_model.columns:
        try:
            df_for_model['timestamp'] = pd.to_datetime(df_for_model['timestamp'], errors='coerce').astype('int64') / 1e9
        except Exception:
            df_for_model['timestamp'] = np.nan

    df_for_model = df_for_model.fillna(0)

    # tentar converter para float quando fizer sentido
    try:
        df_for_model = df_for_model.astype(float)
    except Exception:
        pass
    return df_for_model

# -------------------- UI containers --------------------
col_left, col_right = st.columns((2,1))
with col_left:
    st.subheader("Tráfego (stream)")
    table_placeholder = st.empty()
with col_right:
    # Aqui apenas criamos placeholders — conteúdo será exibido somente se houver ataque(s)
    alert_title_placeholder = st.empty()
    alert_container = st.empty()
    alert_log_placeholder = st.empty()

# -------------------- Limpar visual dos placeholders se necessário --------------------
if st.session_state.get('alerts_cleared'):
    try:
        alert_title_placeholder.empty()
        alert_container.empty()
        alert_log_placeholder.empty()
    except Exception:
        pass
    alerts_df = pd.DataFrame(columns=['timestamp','row_index','prediction','score','raw_row'])
    try:
        del st.session_state['alerts_cleared']
    except Exception:
        pass

# Controls
start_btn = st.button("Start / Restart stream")
stop_btn = st.button("Stop stream")

if 'stream_idx' not in st.session_state:
    st.session_state.stream_idx = 0
    st.session_state.running = False
if 'attack_count' not in st.session_state:
    st.session_state.attack_count = 0

if start_btn:
    st.session_state.stream_idx = 0
    st.session_state.running = True
if stop_btn:
    st.session_state.running = False
if autoplay:
    st.session_state.running = True

# Load alerts log
alerts_log_path = 'alerts_log.csv'
if os.path.exists(alerts_log_path):
    try:
        alerts_df = pd.read_csv(alerts_log_path)
    except Exception:
        alerts_df = pd.DataFrame(columns=['timestamp','row_index','prediction','score','raw_row'])
else:
    try:
        alerts_df
    except NameError:
        alerts_df = pd.DataFrame(columns=['timestamp','row_index','prediction','score','raw_row'])

# show initial empty alerts (if any)
# alert_log_placeholder.dataframe(alerts_df.head(50))  # we'll show only when attacks exist

# -------------------- Streaming loop --------------------
n = len(df)
max_iter = n

def log_alert(row_idx, pred, score, raw_row_str):
    global alerts_df
    ts = pd.Timestamp.now()
    new = {'timestamp': ts, 'row_index': row_idx, 'prediction': pred, 'score': float(score), 'raw_row': raw_row_str}
    alerts_df = pd.concat([pd.DataFrame([new]), alerts_df], ignore_index=True)
    try:
        if not os.path.exists(alerts_log_path):
            alerts_df.to_csv(alerts_log_path, index=False)
        else:
            pd.DataFrame([new]).to_csv(alerts_log_path, mode='a', header=not os.path.exists(alerts_log_path), index=False)
    except Exception as e:
        st.sidebar.warning(f"Falha ao gravar alert log: {e}")

start_index = st.session_state.stream_idx

for i in range(start_index, max_iter):
    if not st.session_state.running:
        st.session_state.stream_idx = i
        break

    batch_indices = list(range(i, min(i + batch_size, n)))
    rows = df.iloc[batch_indices]

    rows_for_model = prepare_batch_for_model(rows, FEATURE_COLS, cols_to_drop)

    preds, scores = predict_batch(model, rows_for_model)

    display_df = rows.copy()
    display_df['prediction'] = preds
    display_df['score'] = scores

    if show_only_alerts:
        mask_alert = display_df['prediction'].astype(str).str.upper() != 'BENIGN'
        to_show = display_df[mask_alert]
    else:
        to_show = display_df

    table_placeholder.dataframe(to_show)

    for idx_local, row_idx in enumerate(batch_indices):
        pred = preds[idx_local]
        score = scores[idx_local]

        # incrementa contador e registra apenas quando é ataque segundo is_attack_pred
        if is_attack_pred(pred):
            raw_row = df.iloc[row_idx].to_dict()
            raw_row_str = str(raw_row)
            # incrementa contador de ataques
            st.session_state['attack_count'] = st.session_state.get('attack_count', 0) + 1
            # marca que detalhes devem ser mostrados
            st.session_state['details_shown'] = True
            # mostra aviso imediato no placeholder (warning)
            alert_container.warning(f"ALERTA: linha {row_idx} detectada como {pred} (score {score:.3f})")
            st.session_state.last_alert = {'row': row_idx, 'pred': str(pred), 'score': float(score), 'raw': raw_row}
            log_alert(row_idx, pred, score, raw_row_str)

    # atualizar exibição do painel de alertas somente se houver ataques
    if st.session_state.get('attack_count', 0) > 0:
        # título + contador estilizado (negrito vermelho)
        count = st.session_state.get('attack_count', 0)
        alert_title_placeholder.markdown("### Detalhes / Alertas")
        alert_title_placeholder.markdown(
            f"**Ataques detectados neste CSV:** <span style='color:red; font-weight:bold; font-size:1.1em'>{count}</span>",
            unsafe_allow_html=True
        )
        try:
            alert_log_placeholder.dataframe(alerts_df.head(200))
        except Exception:
            alert_log_placeholder.write(alerts_df.head(200))
    else:
        # se não há ataques, limpamos placeholders para não mostrar nada
        try:
            alert_title_placeholder.empty()
            alert_container.empty()
            alert_log_placeholder.empty()
        except Exception:
            pass

    st.session_state.stream_idx = batch_indices[-1] + 1

    # sleep between batches (ms -> s) — se speed_ms == 0 não espera
    if speed_ms > 0:
        time.sleep(speed_ms / 1000.0)

# After loop
if st.session_state.running:
    st.success("Stream finalizado (chegou ao fim do CSV)")
    st.session_state.running = False
else:
    st.info(f"Stream pausado na linha {st.session_state.stream_idx}")

st.markdown('---')
# Exibir lista de últimos alertas (se houver)
if st.session_state.get('attack_count', 0) > 0:
    st.subheader('Últimos alertas (arquivo alerts_log.csv)')
    try:
        st.dataframe(alerts_df.head(200))
    except Exception:
        st.write(alerts_df.head(200))
else:
    st.write("Nenhum ataque detectado até agora.")

st.markdown('---')
st.write('Dicas:')
st.write('- Se seu modelo inclui pré-processamento (scikit-learn Pipeline), envie o arquivo joblib para o uploader.')
st.write('- Se o loader não conseguiu carregar xgb.joblib, cole aqui a mensagem de erro que aparecerá no sidebar e eu te digo como carregar corretamente.')
