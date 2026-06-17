"""
Deforestation Increment Predictor
Streamlit UI for the Logistic Regression model built in Deforestation_Prediction.ipynb
SRN: PES1PG25CA014 | Name: Ajay V Mamledeshpande | Domain: Agriculture | SDG 15 - Life on Land
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ──────────────────────────────────────────────────────────────────────────
# PAGE CONFIG & STYLE
# ──────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Deforestation Increment Predictor",
    page_icon="🌳",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp { background-color: #f6f8f4; }
        .main-header {
            font-size: 2.1rem; font-weight: 800; color: #1b4332;
            margin-bottom: 0.1rem;
        }
        .sub-header { color: #52796f; font-size: 1.0rem; margin-bottom: 1.4rem; }
        .metric-card {
            background: #ffffff; border-radius: 14px; padding: 1.1rem 1.3rem;
            border: 1px solid #d8e2dc; box-shadow: 0 1px 3px rgba(0,0,0,0.04);
        }
        .result-high {
            background: linear-gradient(135deg,#7f1d1d,#b91c1c); color:white;
            border-radius:16px; padding:1.6rem; text-align:center;
        }
        .result-high h2, .result-high h3, .result-high p { color: white !important; }
        .result-low {
            background: linear-gradient(135deg,#1b4332,#2d6a4f); color:white;
            border-radius:16px; padding:1.6rem; text-align:center;
        }
        .result-low h2, .result-low h3, .result-low p { color: white !important; }

        /* Sidebar */
        section[data-testid="stSidebar"] { background-color: #eef3ea; }
        section[data-testid="stSidebar"] * { color: #1b4332 !important; }
        section[data-testid="stSidebar"] .stRadio label { color: #2d4a3e !important; }
        section[data-testid="stSidebar"] [data-testid="stMetricValue"] { color: #1b4332 !important; }
        section[data-testid="stSidebar"] [data-testid="stMetricLabel"] { color: #52796f !important; }
        section[data-testid="stSidebar"] .stCaption, section[data-testid="stSidebar"] small { color: #52796f !important; }

        /* Main content */
        div[data-testid="stMetricValue"] { color: #1b4332; }
        div[data-testid="stMetricLabel"] { color: #52796f; }
        h1, h2, h3 { color: #1b4332; }
        p, label, .stMarkdown { color: #2d3b34; }
    </style>
    """,
    unsafe_allow_html=True,
)

FEATURES = [
    "area", "desmatado", "floresta", "nuvem", "nao_floresta", "hidrografia",
    "deforested_ratio", "forest_ratio", "cloud_ratio", "non_forest_ratio",
]
RAW_COLS = ["area", "desmatado", "floresta", "nuvem", "nao_floresta", "hidrografia"]


# ──────────────────────────────────────────────────────────────────────────
# DATA LOADING & PREPROCESSING (mirrors notebook Cells 2-7)
# ──────────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("data.csv")
    counties = pd.read_csv("Counties.csv", sep=";", encoding="utf-8-sig")
    counties.columns = ["microrregiao", "id_municipio"]
    states = pd.read_csv("states.csv")

    df["estados_id"] = df["id_municipio"].astype(str).str[:2].astype(int)
    df = df.merge(counties, on="id_municipio", how="left")
    df = df.merge(states, on="estados_id", how="left")

    df.dropna(subset=["incremento"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    df["deforested_ratio"] = df["desmatado"] / df["area"]
    df["forest_ratio"] = df["floresta"] / df["area"]
    df["cloud_ratio"] = df["nuvem"] / df["area"]
    df["non_forest_ratio"] = df["nao_floresta"] / df["area"]

    median_inc = df["incremento"].median()
    df["target"] = (df["incremento"] > median_inc).astype(int)
    return df, median_inc


@st.cache_resource
def train_model(df):
    X = df[FEATURES]
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, target_names=["Low", "High"], output_dict=True
    )
    cm = confusion_matrix(y_test, y_pred)
    return model, scaler, acc, report, cm


def build_feature_row(area, desmatado, floresta, nuvem, nao_floresta, hidrografia):
    area_safe = area if area > 0 else 1e-6
    row = {
        "area": area,
        "desmatado": desmatado,
        "floresta": floresta,
        "nuvem": nuvem,
        "nao_floresta": nao_floresta,
        "hidrografia": hidrografia,
        "deforested_ratio": desmatado / area_safe,
        "forest_ratio": floresta / area_safe,
        "cloud_ratio": nuvem / area_safe,
        "non_forest_ratio": nao_floresta / area_safe,
    }
    return pd.DataFrame([row])[FEATURES]


df, median_inc = load_data()
model, scaler, acc, report, cm = train_model(df)
stats = df[RAW_COLS].describe()

# ──────────────────────────────────────────────────────────────────────────
# SIDEBAR NAVIGATION
# ──────────────────────────────────────────────────────────────────────────
st.sidebar.markdown("## 🌳 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["🔮 Predict", "📊 Model Performance", "🔍 Data Explorer", "ℹ️ About"],
    label_visibility="collapsed",
)

st.sidebar.divider()
st.sidebar.markdown("### Dataset snapshot")
st.sidebar.metric("Municipality-years", f"{len(df):,}")
st.sidebar.metric("Years covered", f"{int(df['ano'].min())}–{int(df['ano'].max())}")
st.sidebar.metric("States", f"{df['Estados'].nunique()}")
st.sidebar.caption(
    f"Target split at the median annual increment: **{median_inc:.2f} km²**. "
    "Above → High, at or below → Low."
)

st.markdown(
    '<div class="main-header">🌳 Deforestation Increment Predictor</div>'
    '<div class="sub-header">Logistic Regression classifier · Brazilian municipalities · SDG 15 — Life on Land</div>',
    unsafe_allow_html=True,
)

# ──────────────────────────────────────────────────────────────────────────
# PAGE: PREDICT
# ──────────────────────────────────────────────────────────────────────────
if page == "🔮 Predict":
    left, right = st.columns([1.15, 1], gap="large")

    with left:
        st.subheader("Input land-cover measurements")

        mode = st.radio(
            "Fill values from",
            ["Manual entry", "An existing municipality"],
            horizontal=True,
        )

        defaults = {c: float(stats.loc["50%", c]) for c in RAW_COLS}

        if mode == "An existing municipality":
            state_choice = st.selectbox(
                "State", sorted(df["Estados"].dropna().unique())
            )
            sub = df[df["Estados"] == state_choice]
            muni_choice = st.selectbox(
                "Municipality (micro-region) / year",
                sub.apply(
                    lambda r: f"{r['microrregiao']} — {int(r['id_municipio'])} ({int(r['ano'])})",
                    axis=1,
                ),
            )
            row = sub.iloc[
                sub.apply(
                    lambda r: f"{r['microrregiao']} — {int(r['id_municipio'])} ({int(r['ano'])})",
                    axis=1,
                ).tolist().index(muni_choice)
            ]
            defaults = {c: float(row[c]) for c in RAW_COLS}
            st.caption(
                f"Actual recorded increment for this record: **{row['incremento']:.2f} km²** "
                f"→ historically **{'High' if row['target'] == 1 else 'Low'}**."
            )

        c1, c2 = st.columns(2)
        with c1:
            area = st.number_input(
                "Total area (km²)", min_value=1.0, value=max(defaults["area"], 1.0),
                step=10.0,
            )
            desmatado = st.number_input(
                "Already deforested area — desmatado (km²)",
                min_value=0.0, value=defaults["desmatado"], step=5.0,
            )
            floresta = st.number_input(
                "Remaining forest — floresta (km²)",
                min_value=0.0, value=defaults["floresta"], step=5.0,
            )
        with c2:
            nuvem = st.number_input(
                "Cloud-covered area — nuvem (km²)",
                min_value=0.0, value=defaults["nuvem"], step=1.0,
            )
            nao_floresta = st.number_input(
                "Non-forest land — nao_floresta (km²)",
                min_value=0.0, value=defaults["nao_floresta"], step=5.0,
            )
            hidrografia = st.number_input(
                "Water bodies — hidrografia (km²)",
                min_value=0.0, value=defaults["hidrografia"], step=1.0,
            )

        component_sum = desmatado + floresta + nuvem + nao_floresta
        if component_sum > area:
            st.warning(
                f"The components add up to {component_sum:,.1f} km², which exceeds the "
                f"total area of {area:,.1f} km². Predictions will still run, but consider "
                "adjusting the values for a realistic scenario."
            )

        predict_clicked = st.button("Predict deforestation increment class", type="primary")

    with right:
        st.subheader("Prediction")
        if predict_clicked:
            sample = build_feature_row(area, desmatado, floresta, nuvem, nao_floresta, hidrografia)
            sample_scaled = scaler.transform(sample)
            pred = model.predict(sample_scaled)[0]
            proba = model.predict_proba(sample_scaled)[0]
            high_prob = proba[1]

            if pred == 1:
                st.markdown(
                    f'<div class="result-high"><h2>⚠️ HIGH</h2>'
                    f'<p>Predicted to exceed the median annual increment '
                    f'({median_inc:.2f} km²)</p>'
                    f'<h3>{high_prob*100:.1f}% confidence</h3></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="result-low"><h2>✅ LOW</h2>'
                    f'<p>Predicted at or below the median annual increment '
                    f'({median_inc:.2f} km²)</p>'
                    f'<h3>{(1-high_prob)*100:.1f}% confidence</h3></div>',
                    unsafe_allow_html=True,
                )

            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=high_prob * 100,
                    number={"suffix": "%"},
                    title={"text": "Probability of HIGH deforestation increment"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#b91c1c" if pred == 1 else "#2d6a4f"},
                        "steps": [
                            {"range": [0, 50], "color": "#d8f3dc"},
                            {"range": [50, 100], "color": "#fde2e1"},
                        ],
                        "threshold": {
                            "line": {"color": "black", "width": 3},
                            "thickness": 0.8,
                            "value": 50,
                        },
                    },
                )
            )
            fig.update_layout(height=300, margin=dict(t=60, b=10, l=20, r=20))
            st.plotly_chart(fig, use_container_width=True)

            with st.expander("See engineered features sent to the model"):
                st.dataframe(sample.style.format("{:.4f}"), use_container_width=True)
        else:
            st.info("Enter the land-cover measurements on the left, then click **Predict**.")

# ──────────────────────────────────────────────────────────────────────────
# PAGE: MODEL PERFORMANCE
# ──────────────────────────────────────────────────────────────────────────
elif page == "📊 Model Performance":
    st.subheader("Held-out test set performance (20% split, random_state=42)")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{acc*100:.2f}%")
    m2.metric("Precision (High)", f"{report['High']['precision']*100:.1f}%")
    m3.metric("Recall (High)", f"{report['High']['recall']*100:.1f}%")
    m4.metric("F1-score (High)", f"{report['High']['f1-score']*100:.1f}%")

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("##### Confusion matrix")
        cm_fig = px.imshow(
            cm, text_auto=True, color_continuous_scale="Greens",
            x=["Pred: Low", "Pred: High"], y=["Actual: Low", "Actual: High"],
        )
        cm_fig.update_layout(height=380, coloraxis_showscale=False)
        st.plotly_chart(cm_fig, use_container_width=True)

    with col2:
        st.markdown("##### Classification report")
        rep_df = pd.DataFrame(report).T.drop(index=["accuracy"], errors="ignore")
        st.dataframe(
            rep_df.style.format({"precision": "{:.3f}", "recall": "{:.3f}",
                                   "f1-score": "{:.3f}", "support": "{:.0f}"}),
            use_container_width=True, height=220,
        )
        st.caption(
            "Class **Low** = increment at or below the dataset median; "
            "**High** = above the median."
        )

    st.markdown("##### Feature coefficients (standardized)")
    coeff_df = pd.DataFrame(
        {"Feature": FEATURES, "Coefficient": model.coef_[0]}
    ).sort_values("Coefficient", key=abs, ascending=True)
    coeff_fig = px.bar(
        coeff_df, x="Coefficient", y="Feature", orientation="h",
        color="Coefficient", color_continuous_scale="RdYlGn_r",
    )
    coeff_fig.update_layout(height=420, coloraxis_showscale=False)
    st.plotly_chart(coeff_fig, use_container_width=True)
    st.caption(
        "Coefficients act on standardized (z-scored) features, so magnitude reflects "
        "relative influence on the log-odds of a **High** prediction; sign shows direction."
    )

# ──────────────────────────────────────────────────────────────────────────
# PAGE: DATA EXPLORER
# ──────────────────────────────────────────────────────────────────────────
elif page == "🔍 Data Explorer":
    st.subheader("Explore the underlying dataset")

    f1, f2 = st.columns([2, 1])
    with f1:
        states_sel = st.multiselect(
            "Filter by state", sorted(df["Estados"].dropna().unique())
        )
    with f2:
        year_range = st.slider(
            "Year range", int(df["ano"].min()), int(df["ano"].max()),
            (int(df["ano"].min()), int(df["ano"].max())),
        )

    filtered = df[(df["ano"] >= year_range[0]) & (df["ano"] <= year_range[1])]
    if states_sel:
        filtered = filtered[filtered["Estados"].isin(states_sel)]

    st.caption(f"Showing {len(filtered):,} of {len(df):,} records")
    st.dataframe(
        filtered[["ano", "Estados", "microrregiao", "area", "desmatado",
                  "floresta", "incremento", "target"]].head(500),
        use_container_width=True, height=260,
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("##### Average annual increment by year")
        trend = filtered.groupby("ano")["incremento"].mean().reset_index()
        trend_fig = px.line(trend, x="ano", y="incremento", markers=True)
        trend_fig.update_layout(height=360, yaxis_title="Mean incremento (km²)")
        st.plotly_chart(trend_fig, use_container_width=True)

    with c2:
        st.markdown("##### Top states by mean annual increment")
        top_states = (
            filtered.groupby("Estados")["incremento"].mean()
            .sort_values(ascending=False).head(10).reset_index()
        )
        bar_fig = px.bar(top_states, x="incremento", y="Estados", orientation="h",
                          color="incremento", color_continuous_scale="Greens")
        bar_fig.update_layout(height=360, coloraxis_showscale=False,
                               yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(bar_fig, use_container_width=True)

    st.markdown("##### Distribution of annual increment")
    hist_fig = px.histogram(filtered, x="incremento", nbins=60, color="target",
                              color_discrete_map={0: "#2d6a4f", 1: "#b91c1c"},
                              labels={"target": "Class"})
    hist_fig.update_layout(height=320, bargap=0.02)
    st.plotly_chart(hist_fig, use_container_width=True)

# ──────────────────────────────────────────────────────────────────────────
# PAGE: ABOUT
# ──────────────────────────────────────────────────────────────────────────
else:
    st.subheader("About this project")
    st.markdown(
        """
**SRN:** PES1PG25CA014
**Name:** Ajay V Mamledeshpande
**Domain:** Agriculture | SDG 15 – Life on Land

This app wraps the Logistic Regression model from `Deforestation_Prediction.ipynb`
in an interactive interface. The model classifies a municipality-year record as
having a **High** or **Low** annual deforestation increment relative to the dataset
median, using six original satellite-derived land-cover measurements (area,
already-deforested area, remaining forest, cloud cover, non-forest land, and
water bodies) plus four engineered ratio features.

**Pipeline**
1. Merge the main dataset with micro-region and state lookup tables.
2. Drop records with a missing target (`incremento`).
3. Engineer ratio features (deforested, forest, cloud, non-forest ÷ total area).
4. Binarize the target at the dataset median.
5. Split 80/20, standardize features, and fit a Logistic Regression
   (`max_iter=1000`, `random_state=42`).

Use the sidebar to switch between making a prediction, inspecting model
performance on the held-out test set, or exploring the raw data.
        """
    )
