import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from collections import defaultdict
import csv, os, io

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Deforestation Predictor",
    page_icon="🌳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Theme ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=DM+Sans:wght@300;400;500&display=swap');

/* Root palette */
:root {
    --crimson:     #C0392B;
    --rose:        #E74C3C;
    --blush:       #FADBD8;
    --soft-red:    #F9EBEA;
    --deep-red:    #922B21;
    --charcoal:    #2C2C2C;
    --muted:       #7F8C8D;
    --white:       #FFFFFF;
    --offwhite:    #FDF9F9;
    --border:      #F1A9A0;
}

/* Global */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--offwhite) !important;
    color: var(--charcoal) !important;
}
.stApp { background-color: var(--offwhite) !important; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #922B21 0%, #C0392B 60%, #E74C3C 100%) !important;
}
section[data-testid="stSidebar"] * {
    color: #fff !important;
}
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stSlider label,
section[data-testid="stSidebar"] .stNumberInput label {
    color: #FADBD8 !important;
    font-weight: 500;
}
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #fff !important;
}

/* Header */
.main-header {
    background: linear-gradient(135deg, #922B21 0%, #C0392B 50%, #E74C3C 100%);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
    box-shadow: 0 8px 32px rgba(192,57,43,0.25);
}
.main-header h1 {
    font-family: 'Playfair Display', serif;
    color: #fff !important;
    font-size: 2.4rem;
    margin: 0 0 0.3rem 0;
    letter-spacing: -0.5px;
}
.main-header p {
    color: #FADBD8 !important;
    font-size: 1rem;
    margin: 0;
    font-weight: 300;
}

/* Metric cards */
.metric-card {
    background: var(--white);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.4rem 1.6rem;
    box-shadow: 0 2px 12px rgba(192,57,43,0.08);
    transition: box-shadow 0.2s;
    margin-bottom: 0.5rem;
}
.metric-card:hover { box-shadow: 0 6px 24px rgba(192,57,43,0.15); }
.metric-label {
    font-size: 0.78rem;
    font-weight: 500;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
.metric-value {
    font-family: 'Playfair Display', serif;
    font-size: 2.2rem;
    font-weight: 700;
    color: var(--crimson);
    line-height: 1.1;
    margin: 0.3rem 0 0 0;
}
.metric-sub {
    font-size: 0.78rem;
    color: var(--muted);
    margin-top: 0.2rem;
}

/* Section headers */
.section-title {
    font-family: 'Playfair Display', serif;
    font-size: 1.4rem;
    color: var(--deep-red);
    border-left: 4px solid var(--rose);
    padding-left: 0.8rem;
    margin: 2rem 0 1rem 0;
}

/* Prediction result */
.prediction-box {
    background: linear-gradient(135deg, #922B21, #E74C3C);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    box-shadow: 0 8px 32px rgba(192,57,43,0.3);
}
.prediction-box .pred-label {
    color: #FADBD8;
    font-size: 0.9rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.1em;
}
.prediction-box .pred-value {
    font-family: 'Playfair Display', serif;
    font-size: 3.5rem;
    color: #fff;
    font-weight: 700;
    line-height: 1.1;
}
.prediction-box .pred-unit {
    color: #FADBD8;
    font-size: 0.9rem;
}

/* Tables */
.stDataFrame { border-radius: 12px; overflow: hidden; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #C0392B, #E74C3C) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.6rem 1.8rem !important;
    font-weight: 500 !important;
    font-size: 0.95rem !important;
    transition: all 0.2s !important;
    box-shadow: 0 4px 16px rgba(192,57,43,0.3) !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 24px rgba(192,57,43,0.4) !important;
}

/* Info / success boxes */
.stAlert { border-radius: 12px !important; border-left: 4px solid var(--rose) !important; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] {
    border-radius: 8px 8px 0 0 !important;
    background: var(--blush) !important;
    color: var(--deep-red) !important;
    font-weight: 500 !important;
}
.stTabs [aria-selected="true"] {
    background: var(--crimson) !important;
    color: white !important;
}

/* Slider accent */
.stSlider [data-baseweb="slider"] div[role="slider"] {
    background: var(--crimson) !important;
}

div[data-testid="stMetricValue"] { color: var(--crimson) !important; font-family: 'Playfair Display', serif !important; }
</style>
""", unsafe_allow_html=True)


# ── Data Loading & Engineering ────────────────────────────────────────────────
@st.cache_data
def load_and_engineer():
    base = os.path.dirname(__file__)

    def try_paths(filename):
        candidates = [
            os.path.join(base, filename),
            os.path.join("/mnt/user-data/uploads", filename),
            filename,
        ]
        for p in candidates:
            if os.path.exists(p):
                return p
        return None

    data_path    = try_paths("data.csv")
    county_path  = try_paths("Counties.csv")
    state_path   = try_paths("states.csv")

    if not data_path:
        return None, "data.csv not found. Place it next to app.py."

    with open(data_path) as f:
        rows = list(csv.DictReader(f))

    # Drop rows with missing target
    clean = [r for r in rows if r['incremento'].strip() != '']

    county_map, state_map = {}, {}
    if county_path:
        with open(county_path, encoding='utf-8-sig') as f:
            for r in csv.DictReader(f, delimiter=';'):
                keys = list(r.keys())
                county_map[r[keys[1]].strip()] = r[keys[0]].strip()

    if state_path:
        with open(state_path, encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                state_map[r['estados_id'].strip()] = r['Estados'].strip()

    enriched = []
    for r in clean:
        mid = r['id_municipio'].strip()
        enriched.append({
            'ano': int(r['ano']),
            'id_municipio': int(mid),
            'microrregiao': county_map.get(mid, 'Unknown'),
            'estado': state_map.get(mid[:2], 'Unknown'),
            'area': float(r['area']),
            'desmatado': float(r['desmatado']),
            'incremento': float(r['incremento']),
            'floresta': float(r['floresta']),
            'nuvem': float(r['nuvem']),
            'nao_observado': float(r['nao_observado']),
            'nao_floresta': float(r['nao_floresta']),
            'hidrografia': float(r['hidrografia']),
        })

    enriched.sort(key=lambda x: (x['id_municipio'], x['ano']))
    muni_history = defaultdict(list)
    final = []
    for r in enriched:
        mid = r['id_municipio']
        hist = muni_history[mid]
        r['forest_ratio']      = r['floresta'] / r['area'] if r['area'] else 0
        r['deforested_ratio']  = r['desmatado'] / r['area'] if r['area'] else 0
        r['cloud_ratio']       = r['nuvem'] / r['area'] if r['area'] else 0
        r['lag1_incremento']   = hist[-1]['incremento'] if len(hist) >= 1 else np.nan
        r['lag2_incremento']   = hist[-2]['incremento'] if len(hist) >= 2 else np.nan
        r['rolling3_mean']     = sum(h['incremento'] for h in hist[-3:]) / min(len(hist), 3) if hist else np.nan
        r['yoy_forest_change'] = r['floresta'] - hist[-1]['floresta'] if hist else np.nan
        hist.append(r)
        final.append(r)

    df = pd.DataFrame(final)
    return df, None


@st.cache_resource
def train_model(df):
    features = [
        'area', 'desmatado', 'floresta', 'nuvem', 'nao_floresta', 'hidrografia',
        'forest_ratio', 'deforested_ratio', 'cloud_ratio',
        'lag1_incremento', 'lag2_incremento', 'rolling3_mean', 'yoy_forest_change'
    ]
    df_m = df.dropna(subset=features)
    X = df_m[features]
    y = df_m['incremento']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = {
        'r2':   round(r2_score(y_test, y_pred), 4),
        'mae':  round(mean_absolute_error(y_test, y_pred), 4),
        'rmse': round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4),
        'train_size': len(X_train),
        'test_size':  len(X_test),
    }
    return model, features, metrics, X_test, y_test, y_pred


# ── Load Data ─────────────────────────────────────────────────────────────────
df, err = load_and_engineer()

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🌳 Deforestation Increment Predictor</h1>
    <p>Amazon Basin · PRODES Dataset · SDG 15 – Life on Land · ML Mini Project by Ajay V Mamledeshpande</p>
</div>
""", unsafe_allow_html=True)

if err or df is None:
    st.error(f"⚠️ {err or 'Could not load data.'}")
    st.info("Make sure `data.csv`, `Counties.csv`, and `states.csv` are in the same folder as `app.py`.")
    st.stop()

model, features, metrics, X_test, y_test, y_pred = train_model(df)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 Predict Deforestation")
    st.markdown("---")

    states = sorted(df['estado'].unique())
    sel_state = st.selectbox("State", states)

    munis_in_state = sorted(df[df['estado'] == sel_state]['microrregiao'].unique())
    sel_muni = st.selectbox("Micro-region", munis_in_state)

    muni_df = df[df['microrregiao'] == sel_muni]
    last_row = muni_df.sort_values('ano').iloc[-1]

    st.markdown("### Input Features")
    area       = st.number_input("Total Area (km²)",     value=float(last_row['area']),      min_value=0.0, format="%.1f")
    desmatado  = st.number_input("Deforested Area (km²)", value=float(last_row['desmatado']),  min_value=0.0, format="%.1f")
    floresta   = st.number_input("Forest Area (km²)",     value=float(last_row['floresta']),   min_value=0.0, format="%.1f")
    nuvem      = st.number_input("Cloud Cover (km²)",     value=float(last_row['nuvem']),      min_value=0.0, format="%.1f")
    nao_flo    = st.number_input("Non-Forest (km²)",       value=float(last_row['nao_floresta']),min_value=0.0, format="%.1f")
    hidro      = st.number_input("Water Bodies (km²)",    value=float(last_row['hidrografia']),min_value=0.0, format="%.1f")

    st.markdown("### Temporal Features")
    lag1 = st.number_input("Lag-1 Increment (km²)", value=float(last_row.get('lag1_incremento') or 0), format="%.2f")
    lag2 = st.number_input("Lag-2 Increment (km²)", value=float(last_row.get('lag2_incremento') or 0), format="%.2f")
    roll = st.number_input("3-Year Rolling Mean",   value=float(last_row.get('rolling3_mean') or 0),    format="%.2f")
    yoy  = st.number_input("YoY Forest Change (km²)", value=float(last_row.get('yoy_forest_change') or 0), format="%.2f")

    predict_btn = st.button("🔮 Predict Now", use_container_width=True)


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🤖 Model Performance", "🔮 Prediction", "📋 Dataset"])

# ────────────────────────────────────────────────────
# TAB 1 — Overview
# ────────────────────────────────────────────────────
with tab1:
    st.markdown('<p class="section-title">Dataset Summary</p>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-label">Total Records</div>
            <div class="metric-value">{len(df):,}</div>
            <div class="metric-sub">After cleaning</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-label">Municipalities</div>
            <div class="metric-value">{df['id_municipio'].nunique()}</div>
            <div class="metric-sub">Unique regions</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-label">Year Range</div>
            <div class="metric-value">{df['ano'].min()}–{df['ano'].max()}</div>
            <div class="metric-sub">{df['ano'].nunique()} years</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-label">Avg Increment</div>
            <div class="metric-value">{df['incremento'].mean():.1f}</div>
            <div class="metric-sub">km² / year</div>
        </div>""", unsafe_allow_html=True)

    st.markdown('<p class="section-title">Annual Deforestation Trend (Amazon-wide)</p>', unsafe_allow_html=True)
    annual = df.groupby('ano')['incremento'].sum().reset_index()
    annual.columns = ['Year', 'Total Increment (km²)']
    st.line_chart(annual.set_index('Year'), color="#C0392B")

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown('<p class="section-title">By State</p>', unsafe_allow_html=True)
        state_agg = df.groupby('estado')['incremento'].sum().sort_values(ascending=False).reset_index()
        state_agg.columns = ['State', 'Total Increment (km²)']
        st.bar_chart(state_agg.set_index('State'), color="#E74C3C")
    with col_r:
        st.markdown('<p class="section-title">Engineered Features Preview</p>', unsafe_allow_html=True)
        eng_cols = ['ano','estado','microrregiao','incremento','forest_ratio','deforested_ratio','lag1_incremento','rolling3_mean']
        st.dataframe(df[eng_cols].dropna().tail(10).reset_index(drop=True), use_container_width=True)

# ────────────────────────────────────────────────────
# TAB 2 — Model Performance
# ────────────────────────────────────────────────────
with tab2:
    st.markdown('<p class="section-title">Linear Regression · Model Metrics</p>', unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-label">R² Score</div>
            <div class="metric-value">{metrics['r2']}</div>
            <div class="metric-sub">Variance explained</div>
        </div>""", unsafe_allow_html=True)
    with m2:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-label">MAE</div>
            <div class="metric-value">{metrics['mae']}</div>
            <div class="metric-sub">km² average error</div>
        </div>""", unsafe_allow_html=True)
    with m3:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-label">RMSE</div>
            <div class="metric-value">{metrics['rmse']}</div>
            <div class="metric-sub">Root mean squared error</div>
        </div>""", unsafe_allow_html=True)

    st.markdown('<p class="section-title">Actual vs Predicted (Test Set Sample)</p>', unsafe_allow_html=True)
    sample_n = min(200, len(y_test))
    idx = np.random.default_rng(0).choice(len(y_test), sample_n, replace=False)
    compare_df = pd.DataFrame({
        'Actual':    np.array(y_test)[idx],
        'Predicted': y_pred[idx],
    }).reset_index(drop=True)
    st.line_chart(compare_df, color=["#C0392B", "#922B21"])

    st.markdown('<p class="section-title">Feature Coefficients</p>', unsafe_allow_html=True)
    coef_df = pd.DataFrame({'Feature': features, 'Coefficient': model.coef_})
    coef_df = coef_df.reindex(coef_df['Coefficient'].abs().sort_values(ascending=False).index)
    st.dataframe(coef_df.style.background_gradient(subset=['Coefficient'], cmap='RdYlGn'), use_container_width=True)

    st.markdown('<p class="section-title">Residual Distribution</p>', unsafe_allow_html=True)
    residuals = np.array(y_test) - y_pred
    res_df = pd.DataFrame({'Residuals (Actual − Predicted)': residuals})
    st.bar_chart(res_df['Residuals (Actual − Predicted)'].value_counts(bins=40).sort_index(), color="#E74C3C")

# ────────────────────────────────────────────────────
# TAB 3 — Prediction
# ────────────────────────────────────────────────────
with tab3:
    st.markdown('<p class="section-title">Make a Prediction</p>', unsafe_allow_html=True)

    fr  = floresta / area if area else 0
    dr  = desmatado / area if area else 0
    cr  = nuvem / area if area else 0

    input_data = pd.DataFrame([{
        'area': area, 'desmatado': desmatado, 'floresta': floresta,
        'nuvem': nuvem, 'nao_floresta': nao_flo, 'hidrografia': hidro,
        'forest_ratio': fr, 'deforested_ratio': dr, 'cloud_ratio': cr,
        'lag1_incremento': lag1, 'lag2_incremento': lag2,
        'rolling3_mean': roll, 'yoy_forest_change': yoy,
    }])

    if predict_btn:
        prediction = model.predict(input_data)[0]
        prediction = max(0, prediction)

        st.markdown(f"""
        <div class="prediction-box">
            <div class="pred-label">Predicted Deforestation Increment</div>
            <div class="pred-value">{prediction:.2f}</div>
            <div class="pred-unit">km² · {sel_muni} · {sel_state}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("")
        col_a, col_b = st.columns(2)
        with col_a:
            severity = "🟢 Low" if prediction < 10 else ("🟡 Moderate" if prediction < 50 else "🔴 High")
            st.info(f"**Severity Level:** {severity}")
        with col_b:
            hist_avg = df[df['microrregiao'] == sel_muni]['incremento'].mean()
            delta = prediction - hist_avg
            sign = "+" if delta >= 0 else ""
            st.info(f"**vs Historical Avg:** {sign}{delta:.2f} km² (avg: {hist_avg:.2f})")

        st.markdown('<p class="section-title">Historical Trend for Selected Region</p>', unsafe_allow_html=True)
        hist_trend = muni_df[['ano', 'incremento']].sort_values('ano').set_index('ano')
        hist_trend.columns = ['Deforestation Increment (km²)']
        st.line_chart(hist_trend, color="#C0392B")

    else:
        st.info("👈 Configure inputs in the sidebar and click **Predict Now** to see results.")
        st.markdown('<p class="section-title">Historical Trend for Selected Region</p>', unsafe_allow_html=True)
        hist_trend = muni_df[['ano', 'incremento']].sort_values('ano').set_index('ano')
        hist_trend.columns = ['Deforestation Increment (km²)']
        st.line_chart(hist_trend, color="#C0392B")

# ────────────────────────────────────────────────────
# TAB 4 — Dataset
# ────────────────────────────────────────────────────
with tab4:
    st.markdown('<p class="section-title">Engineered Dataset</p>', unsafe_allow_html=True)

    col_f, col_s = st.columns([2, 1])
    with col_f:
        search = st.text_input("🔎 Filter by state or micro-region", "")
    with col_s:
        year_filter = st.selectbox("Filter by Year", ["All"] + sorted(df['ano'].unique().tolist(), reverse=True))

    display_df = df.copy()
    if search:
        mask = (display_df['estado'].str.contains(search, case=False, na=False) |
                display_df['microrregiao'].str.contains(search, case=False, na=False))
        display_df = display_df[mask]
    if year_filter != "All":
        display_df = display_df[display_df['ano'] == int(year_filter)]

    st.markdown(f"Showing **{len(display_df):,}** rows")
    show_cols = ['ano','estado','microrregiao','area','desmatado','floresta','incremento',
                 'forest_ratio','deforested_ratio','lag1_incremento','rolling3_mean','yoy_forest_change']
    st.dataframe(display_df[show_cols].reset_index(drop=True), use_container_width=True, height=450)

    csv_bytes = display_df.to_csv(index=False).encode('utf-8')
    st.download_button("⬇️ Download Filtered Dataset", csv_bytes, "deforestation_engineered.csv", "text/csv")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#C0392B; font-size:0.82rem;'>"
    "🌿 Deforestation Increment Predictor · PES1PG25CA014 · Ajay V Mamledeshpande · SDG 15 – Life on Land"
    "</p>",
    unsafe_allow_html=True
)
