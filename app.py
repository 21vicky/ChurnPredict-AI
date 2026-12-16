import os
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# =========================================
# PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="ChurnPredict AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
DATA_PATH = BASE_DIR / "data" / "cleaned_churn.csv"
COMPARISON_PATH = BASE_DIR / "outputs" / "model_comparison.csv"

# =========================================
# THEME (light / dark)
# =========================================

LIGHT = dict(
    bg="#F5F7FB", surface="#FFFFFF", surface2="#F1F5F9", border="#E2E8F0",
    text="#0F172A", muted="#64748B", input="#FFFFFF",
    accent="#4F46E5", accent_soft="#EEF2FF", on_accent="#FFFFFF",
    red="#E11D48", red_soft="#FFE4E6",
    teal="#0D9488", teal_soft="#CCFBF1",
    amber="#B45309", amber_soft="#FEF3C7",
    grid="#E2E8F0",
    shadow="0 1px 2px rgba(15,23,42,.05), 0 6px 16px rgba(15,23,42,.05)",
)

DARK = dict(
    bg="#0B1020", surface="#121A2F", surface2="#1A2542", border="#25304F",
    text="#E8ECF6", muted="#97A3BC", input="#0D1426",
    accent="#818CF8", accent_soft="#1E2550", on_accent="#0B1020",
    red="#FB7185", red_soft="rgba(251,113,133,.14)",
    teal="#2DD4BF", teal_soft="rgba(45,212,191,.14)",
    amber="#FBBF24", amber_soft="rgba(251,191,36,.14)",
    grid="#25304F",
    shadow="0 1px 2px rgba(0,0,0,.35)",
)


def detect_native_theme():
    """Return 'light' / 'dark' for Streamlit's own theme, or None if unknown."""
    try:
        return st.context.theme.type
    except Exception:
        return None


NATIVE = detect_native_theme()

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = NATIVE == "dark"

DARK_MODE = bool(st.session_state.dark_mode)
P = DARK if DARK_MODE else LIGHT
CHURN_COLORS = {"Yes": P["red"], "No": P["teal"]}

ROOT_VARS = ":root{" + "".join(
    f"--{k.replace('_', '-')}:{v};" for k, v in P.items()
) + "}"

# Streamlit draws dataframes on a canvas, so CSS colours can't reach them.
# If Streamlit's own theme differs from the one chosen here, invert the table.
DATAFRAME_FIX = ""
if NATIVE and NATIVE != ("dark" if DARK_MODE else "light"):
    DATAFRAME_FIX = '[data-testid="stDataFrame"]{filter:invert(1) hue-rotate(180deg);}'

STATIC_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"], [data-testid="stAppViewContainer"], button, input {
    font-family: 'Inter', sans-serif;
}

/* ---------- App shell ---------- */
[data-testid="stAppViewContainer"] { background: var(--bg); color: var(--text); }
[data-testid="stHeader"] { background: transparent; }
/* Do not hide stToolbar: Streamlit may place the collapsed-sidebar
   reopen control inside the header/toolbar. Hide only nonessential menus. */
[data-testid="stToolbar"] {
    visibility: visible !important;
    opacity: 1 !important;
    pointer-events: auto !important;
}
.stAppDeployButton, [data-testid="stDeployButton"], #MainMenu, footer {
    visibility: hidden !important;
}
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px; }

/* ---------- Text colours (the fix for unreadable labels) ---------- */
[data-testid="stAppViewContainer"] :is(h1,h2,h3,h4,h5,h6,p,li,label) { color: var(--text); }
[data-testid="stWidgetLabel"] p { color: var(--text); font-weight: 500; font-size: .88rem; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--muted); }
hr { border-color: var(--border) !important; }
h5 { font-weight: 600; letter-spacing: -0.01em; margin-top: .25rem; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] { background: var(--surface); border-right: 1px solid var(--border); }

/* Keep Streamlit's native sidebar controls visible and clickable.
   These selectors cover current and recent Streamlit DOM variants. */
[data-testid="stHeader"] {
    visibility: visible !important;
    z-index: 1000 !important;
}
[data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarExpandButton"],
button[data-testid="stSidebarCollapseButton"],
[data-testid="stToolbar"] [data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebar"] button[kind="header"] {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    pointer-events: auto !important;
}
[data-testid="stSidebarCollapsedControl"] {
    display: flex !important;
    position: fixed !important;
    top: 0.65rem !important;
    left: 0.65rem !important;
    z-index: 10001 !important;
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 0.6rem !important;
    box-shadow: var(--shadow) !important;
}
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="stSidebar"] button[kind="header"],
button[data-testid="stSidebarCollapseButton"] {
    visibility: visible !important;
    opacity: 1 !important;
    color: var(--text) !important;
}
[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="stSidebar"] button[kind="header"] svg,
button[data-testid="stSidebarCollapseButton"] svg {
    fill: var(--text) !important;
    color: var(--text) !important;
}
[data-testid="stSidebar"] :is(p,span,label) { color: var(--text); }
[data-testid="stSidebar"] [role="radiogroup"] { gap: .25rem; }
[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: .55rem .75rem; border-radius: 10px; width: 100%;
    transition: background .15s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: var(--surface2); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: var(--accent-soft);
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
    color: var(--accent); font-weight: 600;
}
.brand { font-size: 1.3rem; font-weight: 700; letter-spacing: -0.02em; color: var(--text); }
[data-testid="stAppViewContainer"] .brand-sub, [data-testid="stSidebar"] .brand-sub {
    font-size: .8rem; color: var(--muted); margin: .1rem 0 1rem 0;
}

/* ---------- Page header ---------- */
.page-title { font-size: 1.85rem; font-weight: 700; letter-spacing: -0.025em; color: var(--text); margin: 0; }
[data-testid="stAppViewContainer"] .page-subtitle { font-size: .96rem; color: var(--muted); margin: .3rem 0 1.5rem 0; }

/* ---------- Cards ---------- */
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stForm"] {
    background: var(--surface); border: 1px solid var(--border) !important;
    border-radius: 14px; box-shadow: var(--shadow);
}
[data-testid="stForm"] { padding: 1.4rem 1.5rem; }

[data-testid="stMetric"] {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 14px; padding: 18px 20px; box-shadow: var(--shadow);
}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p { color: var(--muted); font-weight: 500; font-size: .85rem; }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div { color: var(--text); font-weight: 700; font-size: 1.7rem; }

/* ---------- Inputs ---------- */
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"] {
    background-color: var(--input) !important; border-color: var(--border) !important; border-radius: 10px;
}
[data-baseweb="select"] :is(div,span), [data-baseweb="input"] input, [data-baseweb="base-input"] input {
    color: var(--text) !important; -webkit-text-fill-color: var(--text);
}
[data-baseweb="select"] svg, [data-testid="stNumberInput"] svg { fill: var(--muted); color: var(--muted); }
[data-testid="stNumberInput"] button { background: var(--input); color: var(--text); border-color: var(--border); }
[data-testid="stSlider"] [data-testid="stThumbValue"] { color: var(--accent); font-weight: 600; }
[data-testid="stSlider"] [data-testid="stTickBarMin"], [data-testid="stSlider"] [data-testid="stTickBarMax"] { color: var(--muted); }

/* dropdown menus */
[data-baseweb="popover"] > div, [data-baseweb="popover"] ul, [data-baseweb="menu"] {
    background: var(--surface) !important; border: 1px solid var(--border); border-radius: 10px;
}
[data-baseweb="popover"] li, [data-baseweb="popover"] li * { color: var(--text) !important; background: transparent; }
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] li[aria-selected="true"] { background: var(--surface2) !important; }

/* toggle */
[data-testid="stToggle"] p { color: var(--text); font-weight: 500; }

/* ---------- Buttons ---------- */
[data-testid="stFormSubmitButton"] button {
    background: var(--accent); border: none; border-radius: 10px; padding: .65rem 1rem; font-weight: 600;
}
[data-testid="stFormSubmitButton"] button p { color: var(--on-accent); }
[data-testid="stFormSubmitButton"] button:hover { filter: brightness(1.08); }
.stDownloadButton button {
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px; font-weight: 600;
}
.stDownloadButton button p { color: var(--text); }
.stDownloadButton button:hover { border-color: var(--accent); }

/* ---------- Tabs ---------- */
[data-baseweb="tab-list"] { gap: .25rem; border-bottom: 1px solid var(--border); }
[data-baseweb="tab"] p { color: var(--muted); font-weight: 500; }
[data-baseweb="tab"][aria-selected="true"] p { color: var(--accent); font-weight: 600; }
[data-baseweb="tab-highlight"] { background-color: var(--accent) !important; }

/* ---------- Images ---------- */
[data-testid="stImage"] img { background: #FFFFFF; border-radius: 10px; }

/* ---------- Badges and callouts ---------- */
.badge { display: inline-block; padding: .35rem .9rem; border-radius: 999px; font-weight: 600; font-size: .88rem; }
.badge-high { background: var(--red-soft); color: var(--red); }
.badge-medium { background: var(--amber-soft); color: var(--amber); }
.badge-low { background: var(--teal-soft); color: var(--teal); }

.callout {
    padding: .85rem 1.05rem; border-radius: 10px; margin: .4rem 0 .8rem 0;
    border: 1px solid var(--border); border-left-width: 4px; color: var(--text);
    font-size: .93rem; line-height: 1.5;
}
.callout-error { background: var(--red-soft); border-left-color: var(--red); }
.callout-success { background: var(--teal-soft); border-left-color: var(--teal); }
.callout-warning { background: var(--amber-soft); border-left-color: var(--amber); }
.callout-info { background: var(--accent-soft); border-left-color: var(--accent); }

.footer-note { color: var(--muted); font-size: .8rem; margin-top: 2.5rem; text-align: center; }
"""

st.markdown(f"<style>{ROOT_VARS}{STATIC_CSS}{DATAFRAME_FIX}</style>", unsafe_allow_html=True)

# =========================================
# HELPERS
# =========================================


def callout(text: str, kind: str = "info") -> None:
    st.markdown(f'<div class="callout callout-{kind}">{text}</div>', unsafe_allow_html=True)


def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<p class="page-title">{title}</p><p class="page-subtitle">{subtitle}</p>',
        unsafe_allow_html=True,
    )


def style_fig(fig, height: int = 360):
    """One consistent, theme-aware look for every Plotly chart."""
    fig.update_layout(
        height=height,
        font=dict(family="Inter, sans-serif", size=13, color=P["text"]),
        title=dict(font=dict(size=15, color=P["text"]), x=0, xanchor="left"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
            font=dict(color=P["text"]),
        ),
    )
    fig.update_xaxes(showgrid=False, linecolor=P["border"], tickfont=dict(color=P["muted"]),
                     title_font=dict(color=P["muted"]))
    fig.update_yaxes(gridcolor=P["grid"], zeroline=False, tickfont=dict(color=P["muted"]),
                     title_font=dict(color=P["muted"]))
    return fig


def show_chart(fig) -> None:
    with st.container(border=True):
        try:
            st.plotly_chart(fig, width="stretch")
        except TypeError:  # older Streamlit
            st.plotly_chart(fig, use_container_width=True)


def show_table(data: pd.DataFrame, **kwargs) -> None:
    try:
        st.dataframe(data, width="stretch", **kwargs)
    except TypeError:
        st.dataframe(data, use_container_width=True, **kwargs)


def show_image(path) -> None:
    try:
        st.image(str(path), width="stretch")
    except TypeError:
        st.image(str(path), use_container_width=True)


def churn_rate_by(data: pd.DataFrame, column: str) -> pd.DataFrame:
    return (
        data.groupby(column, observed=True)["Churn"]
        .apply(lambda s: (s == "Yes").mean() * 100)
        .reset_index(name="Churn rate (%)")
    )


def rate_bar(data: pd.DataFrame, column: str, title: str):
    summary = churn_rate_by(data, column)
    fig = px.bar(
        summary,
        x=column,
        y="Churn rate (%)",
        title=title,
        text=summary["Churn rate (%)"].map(lambda v: f"{v:.1f}%"),
    )
    fig.update_traces(
        marker_color=P["accent"], textposition="outside", cliponaxis=False,
        textfont=dict(color=P["text"]),
    )
    fig.update_yaxes(ticksuffix="%")
    return style_fig(fig)


def model_name(m) -> str:
    try:
        if hasattr(m, "steps"):
            return type(m.steps[-1][1]).__name__
        return type(m).__name__
    except Exception:
        return "the trained model"


def is_positive(label) -> bool:
    return str(label).strip().lower() in ("1", "yes", "true")


# =========================================
# LOAD DATA AND MODEL
# =========================================


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    data["Churn"] = data["Churn"].map(lambda v: "Yes" if is_positive(v) else "No")
    return data


if not MODEL_PATH.exists() or not DATA_PATH.exists():
    callout(
        "Required files are missing. Make sure these exist next to <b>app.py</b>: "
        f"<code>{MODEL_PATH.relative_to(BASE_DIR)}</code> and "
        f"<code>{DATA_PATH.relative_to(BASE_DIR)}</code>.",
        "error",
    )
    st.stop()

try:
    model = load_model()
    df = load_data()
except Exception as exc:  # noqa: BLE001
    callout(f"Could not load the model or dataset: {exc}", "error")
    st.stop()

REQUIRED_COLUMNS = {"Churn", "Contract", "InternetService", "MonthlyCharges"}
missing_cols = REQUIRED_COLUMNS - set(df.columns)
if missing_cols:
    callout(f"The dataset is missing required columns: {', '.join(sorted(missing_cols))}", "error")
    st.stop()

# The model was trained with these 19 input columns.
MODEL_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]
NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

# =========================================
# SIDEBAR
# =========================================

st.sidebar.markdown('<div class="brand">📊 ChurnPredict AI</div>', unsafe_allow_html=True)
st.sidebar.markdown('<div class="brand-sub">Customer retention intelligence</div>', unsafe_allow_html=True)

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard Overview", "Customer Analytics", "Churn Prediction", "Batch Prediction", "Model Performance"],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.toggle("🌙 Dark mode", key="dark_mode")
st.sidebar.caption(f"Model: {model_name(model)}")
st.sidebar.caption(f"Dataset: {len(df):,} customers")

# =========================================
# DASHBOARD OVERVIEW
# =========================================

if page == "Dashboard Overview":

    page_header("Customer churn overview", "Track retention and see which customer groups are leaving.")

    total_customers = len(df)
    churned = int((df["Churn"] == "Yes").sum())
    retained = int((df["Churn"] == "No").sum())
    churn_rate = churned / total_customers * 100 if total_customers else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total customers", f"{total_customers:,}")
    c2.metric("Churned customers", f"{churned:,}")
    c3.metric("Retained customers", f"{retained:,}")
    c4.metric("Churn rate", f"{churn_rate:.2f}%")

    st.write("")

    left, right = st.columns(2)

    with left:
        churn_data = df["Churn"].value_counts().reset_index()
        churn_data.columns = ["Status", "Customers"]
        fig = px.pie(
            churn_data, names="Status", values="Customers", title="Churn distribution",
            hole=0.58, color="Status", color_discrete_map=CHURN_COLORS,
        )
        fig.update_traces(textinfo="percent+label", textfont_size=13,
                          marker=dict(line=dict(color=P["surface"], width=3)))
        fig.update_layout(showlegend=False)
        show_chart(style_fig(fig))

    with right:
        show_chart(rate_bar(df, "Contract", "Churn rate by contract type"))

    left, right = st.columns(2)

    with left:
        if "tenure" in df.columns:
            tenure_df = df.copy()
            tenure_df["Tenure group"] = pd.cut(
                tenure_df["tenure"], bins=[-1, 12, 24, 48, 72],
                labels=["0–12 mo", "13–24 mo", "25–48 mo", "49–72 mo"],
            )
            show_chart(rate_bar(tenure_df, "Tenure group", "Churn rate by customer tenure"))

    with right:
        if "PaymentMethod" in df.columns:
            show_chart(rate_bar(df, "PaymentMethod", "Churn rate by payment method"))

    fig = px.histogram(
        df, x="MonthlyCharges", color="Churn", nbins=30, barmode="overlay", opacity=0.75,
        title="Monthly charges by churn status", color_discrete_map=CHURN_COLORS,
    )
    show_chart(style_fig(fig, height=340))

# =========================================
# CUSTOMER ANALYTICS
# =========================================

elif page == "Customer Analytics":

    page_header("Customer analytics", "Filter the customer base and compare churn across segments.")

    col1, col2, col3 = st.columns(3)

    with col1:
        contract_filter = st.selectbox("Contract", ["All"] + sorted(df["Contract"].dropna().unique().tolist()))

    with col2:
        internet_filter = st.selectbox(
            "Internet service", ["All"] + sorted(df["InternetService"].dropna().unique().tolist())
        )

    with col3:
        if "tenure" in df.columns:
            t_min, t_max = int(df["tenure"].min()), int(df["tenure"].max())
            tenure_range = st.slider("Tenure (months)", t_min, t_max, (t_min, t_max))
        else:
            tenure_range = None

    filtered = df.copy()

    if contract_filter != "All":
        filtered = filtered[filtered["Contract"] == contract_filter]

    if internet_filter != "All":
        filtered = filtered[filtered["InternetService"] == internet_filter]

    if tenure_range is not None:
        filtered = filtered[filtered["tenure"].between(*tenure_range)]

    st.write("")

    if filtered.empty:
        callout("No customers match these filters. Widen the filters to see results.", "warning")
    else:
        f_rate = (filtered["Churn"] == "Yes").mean() * 100

        m1, m2, m3 = st.columns(3)
        m1.metric("Customers in view", f"{len(filtered):,}")
        m2.metric("Churn rate", f"{f_rate:.2f}%")
        m3.metric("Avg. monthly charges", f"${filtered['MonthlyCharges'].mean():,.2f}")

        st.write("")

        left, right = st.columns(2)

        with left:
            summary = filtered.groupby("Churn").size().reset_index(name="Customers")
            fig = px.bar(
                summary, x="Churn", y="Customers", color="Churn",
                title="Customers by churn status", color_discrete_map=CHURN_COLORS,
            )
            fig.update_layout(showlegend=False)
            show_chart(style_fig(fig))

        with right:
            fig = px.box(
                filtered, x="Churn", y="MonthlyCharges", color="Churn",
                title="Monthly charges by churn status", color_discrete_map=CHURN_COLORS,
            )
            fig.update_layout(showlegend=False)
            show_chart(style_fig(fig))

        st.markdown("##### Customer records")
        st.caption("Showing the first 100 matching customers.")
        show_table(filtered.head(100), hide_index=True)

        st.download_button(
            "Download filtered data (CSV)",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="filtered_customers.csv",
            mime="text/csv",
        )

# =========================================
# INDIVIDUAL CHURN PREDICTION
# =========================================

elif page == "Churn Prediction":

    page_header("Churn prediction", "Enter a customer's details to estimate how likely they are to leave.")

    with st.form("prediction_form"):

        st.markdown("##### Customer profile")
        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda v: "Yes" if v else "No")
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (months)", 1, 72, 12)

        with col2:
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless billing", ["Yes", "No"])
            payment = st.selectbox(
                "Payment method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            )
            monthly = st.number_input("Monthly charges ($)", min_value=0.0, max_value=200.0, value=70.0)
            total_override = st.number_input(
                "Total charges ($) — leave at 0 to estimate from tenure", min_value=0.0, value=0.0
            )

        st.markdown("##### Services")
        col3, col4 = st.columns(2)

        with col3:
            phone = st.selectbox("Phone service", ["Yes", "No"])
            multiple = st.selectbox("Multiple lines", ["Yes", "No", "No phone service"])
            internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
            security = st.selectbox("Online security", ["Yes", "No", "No internet service"])
            backup = st.selectbox("Online backup", ["Yes", "No", "No internet service"])

        with col4:
            device = st.selectbox("Device protection", ["Yes", "No", "No internet service"])
            tech = st.selectbox("Tech support", ["Yes", "No", "No internet service"])
            tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
            movies = st.selectbox("Streaming movies", ["Yes", "No", "No internet service"])

        try:
            submitted = st.form_submit_button("Predict churn risk", width="stretch")
        except TypeError:
            submitted = st.form_submit_button("Predict churn risk", use_container_width=True)

    if submitted:

        # Keep dependent fields consistent so the model never sees impossible combinations
        if phone == "No":
            multiple = "No phone service"
        if internet == "No":
            security = backup = device = tech = tv = movies = "No internet service"

        total = total_override if total_override > 0 else monthly * tenure

        customer = pd.DataFrame([{
            "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
            "tenure": tenure, "PhoneService": phone, "MultipleLines": multiple,
            "InternetService": internet, "OnlineSecurity": security, "OnlineBackup": backup,
            "DeviceProtection": device, "TechSupport": tech, "StreamingTV": tv,
            "StreamingMovies": movies, "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total,
        }])

        try:
            classes = list(getattr(model, "classes_", [0, 1]))
            positive = next((c for c in classes if is_positive(c)), classes[-1])
            probability = float(model.predict_proba(customer)[0][classes.index(positive)])
            prediction = model.predict(customer)[0]
        except Exception as exc:  # noqa: BLE001
            callout(
                "The model could not score this customer. The input columns may not match the ones "
                f"it was trained on.<br><br>Details: {exc}",
                "error",
            )
            st.stop()

        will_churn = is_positive(prediction)

        if probability >= 0.6:
            risk, badge = "High risk", "badge-high"
        elif probability >= 0.35:
            risk, badge = "Medium risk", "badge-medium"
        else:
            risk, badge = "Low risk", "badge-low"

        st.write("")
        st.markdown("##### Prediction result")

        res_left, res_right = st.columns(2)

        with res_left:
            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=probability * 100,
                number={"suffix": "%", "font": {"size": 44, "color": P["text"]}},
                title={"text": "Churn probability", "font": {"size": 15, "color": P["muted"]}},
                gauge={
                    "axis": {"range": [0, 100], "ticksuffix": "%",
                             "tickfont": {"color": P["muted"]}, "tickcolor": P["border"]},
                    "bar": {"color": P["accent"], "thickness": 0.28},
                    "bgcolor": "rgba(0,0,0,0)",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, 35], "color": P["teal_soft"]},
                        {"range": [35, 60], "color": P["amber_soft"]},
                        {"range": [60, 100], "color": P["red_soft"]},
                    ],
                },
            ))
            show_chart(style_fig(gauge, height=300))

        with res_right:
            with st.container(border=True):
                st.markdown(f'<span class="badge {badge}">{risk}</span>', unsafe_allow_html=True)
                st.write("")
                st.metric("Model decision", "Likely to churn" if will_churn else "Likely to stay")
                if will_churn:
                    callout("This customer is classified as <b>likely to churn</b>.", "error")
                else:
                    callout("This customer is classified as <b>likely to stay</b>.", "success")

        actions = []
        if contract == "Month-to-month":
            actions.append("Offer a discount for moving to a one- or two-year contract.")
        if payment == "Electronic check":
            actions.append("Encourage automatic payment (card or bank transfer).")
        if internet != "No" and tech == "No":
            actions.append("Offer a tech support add-on or a free trial.")
        if internet != "No" and security == "No":
            actions.append("Offer online security as part of a bundle.")
        if tenure < 12:
            actions.append("Add a check-in call or onboarding email during the first year.")

        if actions and probability >= 0.35:
            st.markdown("##### Suggested retention actions")
            callout("<br>".join(f"• {a}" for a in actions), "info")

        st.caption(
            f"Prediction from {model_name(model)} using the model's default classification threshold. "
            "Risk bands: low below 35%, medium 35–60%, high above 60%."
        )

# =========================================
# MODEL PERFORMANCE
# =========================================

elif page == "Model Performance":

    page_header("Model performance", "Compare candidate models and review evaluation charts.")

    if COMPARISON_PATH.exists():

        results = pd.read_csv(COMPARISON_PATH)
        numeric_cols = results.select_dtypes("number").columns.tolist()
        name_col = "Model" if "Model" in results.columns else results.columns[0]

        if numeric_cols:
            metric = "F1 Score" if "F1 Score" in numeric_cols else numeric_cols[0]
            best = results.loc[results[metric].idxmax()]

            k1, k2 = st.columns(2)
            k1.metric("Best model", str(best[name_col]))
            k2.metric(f"Best {metric}", f"{best[metric]:.3f}")

            st.write("")

            left, right = st.columns(2)

            with left:
                st.markdown("##### Model comparison")
                show_table(results, hide_index=True)

            with right:
                if len(numeric_cols) > 1:
                    metric = st.selectbox("Metric", numeric_cols, index=numeric_cols.index(metric))
                fig = px.bar(
                    results, x=name_col, y=metric, title=f"{metric} by model",
                    text=results[metric].map(lambda v: f"{v:.3f}"),
                )
                fig.update_traces(marker_color=P["accent"], textposition="outside",
                                  cliponaxis=False, textfont=dict(color=P["text"]))
                show_chart(style_fig(fig))
        else:
            show_table(results, hide_index=True)
    else:
        callout(
            f"Model comparison file not found at <code>{COMPARISON_PATH.relative_to(BASE_DIR)}</code>.",
            "warning",
        )

    st.write("")
    st.markdown("##### Evaluation charts")

    chart_files = {
        "Confusion matrix": BASE_DIR / "outputs" / "confusion_matrix.png",
        "ROC curve": BASE_DIR / "outputs" / "roc_curve.png",
        "Precision-recall curve": BASE_DIR / "outputs" / "precision_recall_curve.png",
        "Feature importance": BASE_DIR / "outputs" / "feature_importance.png",
    }

    tabs = st.tabs(list(chart_files.keys()))

    for tab, (title, path) in zip(tabs, chart_files.items()):
        with tab:
            if os.path.exists(path):
                show_image(path)
            else:
                callout(f"{title} isn't available yet. Run the training script to generate it.", "info")

# =========================================
# BATCH CHURN PREDICTION
# =========================================

elif page == "Batch Prediction":

    page_header(
        "Batch churn prediction",
        "Upload a CSV of customer details to score multiple customers in one run.",
    )

    callout(
        "Upload a CSV containing all 19 model input columns. You may include "
        "<b>customerID</b>; it will be ignored. Do not include the target column "
        "<b>Churn</b>.",
        "info",
    )

    uploaded_file = st.file_uploader("Upload customer CSV", type=["csv"], key="batch_csv")

    if uploaded_file is not None:
        try:
            batch_input = pd.read_csv(uploaded_file)
        except Exception as exc:  # noqa: BLE001
            callout(f"Could not read this CSV file: {exc}", "error")
            st.stop()

        if batch_input.empty:
            callout("The uploaded CSV has no customer rows.", "warning")
            st.stop()

        if "Churn" in batch_input.columns:
            callout(
                "Remove the <b>Churn</b> column before uploading. It is the actual outcome, "
                "not an input feature.",
                "error",
            )
            st.stop()

        if "customerID" in batch_input.columns:
            batch_input = batch_input.drop(columns=["customerID"])

        missing_features = [c for c in MODEL_FEATURES if c not in batch_input.columns]
        extra_features = [c for c in batch_input.columns if c not in MODEL_FEATURES]

        if missing_features or extra_features:
            if missing_features:
                callout("Missing required columns: " + ", ".join(missing_features), "error")
            if extra_features:
                callout("Unexpected columns: " + ", ".join(extra_features), "error")
            st.stop()

        # Keep the exact feature order used during model training and validate numeric fields.
        batch_input = batch_input[MODEL_FEATURES].copy()
        numeric_error = False
        for column in NUMERIC_FEATURES:
            batch_input[column] = pd.to_numeric(batch_input[column], errors="coerce")
            if batch_input[column].isna().any():
                callout(f"Column <b>{column}</b> contains blank or non-numeric values.", "error")
                numeric_error = True
        if numeric_error:
            st.stop()

        if batch_input.isna().any().any():
            bad_columns = batch_input.columns[batch_input.isna().any()].tolist()
            callout("Missing values found in: " + ", ".join(bad_columns), "error")
            st.stop()

        st.markdown("##### Upload preview")
        st.caption(f"{len(batch_input):,} customer records · {len(MODEL_FEATURES)} model features")
        show_table(batch_input.head(10), hide_index=True)

        if st.button("Run batch prediction", type="primary", width="stretch"):
            try:
                probabilities_all = model.predict_proba(batch_input)
                model_classes = list(getattr(model, "classes_", [0, 1]))
                positive_class = next((c for c in model_classes if is_positive(c)), None)
                if positive_class is None:
                    raise ValueError(f"Could not identify the churn class in model classes: {model_classes}")
                probabilities = probabilities_all[:, model_classes.index(positive_class)]
                predictions = model.predict(batch_input)

                results = batch_input.copy()
                results.insert(0, "Churn_Probability (%)", (probabilities * 100).round(2))
                results.insert(1, "Churn_Prediction", ["Yes" if is_positive(v) else "No" for v in predictions])
                results.insert(
                    2,
                    "Risk_Level",
                    pd.cut(
                        probabilities,
                        bins=[-0.001, 0.35, 0.60, 1.001],
                        labels=["Low", "Medium", "High"],
                        include_lowest=True,
                    ).astype(str),
                )

                st.session_state["batch_prediction_results"] = results
                st.session_state["batch_prediction_filename"] = uploaded_file.name
            except Exception as exc:  # noqa: BLE001
                callout(f"Batch prediction failed: {exc}", "error")

        results = st.session_state.get("batch_prediction_results")
        if results is not None and st.session_state.get("batch_prediction_filename") == uploaded_file.name:
            st.markdown("##### Prediction results")
            total_count = len(results)
            high_count = int((results["Risk_Level"] == "High").sum())
            churn_count = int((results["Churn_Prediction"] == "Yes").sum())
            average_risk = results["Churn_Probability (%)"].mean()

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Customers scored", f"{total_count:,}")
            m2.metric("Predicted to churn", f"{churn_count:,}")
            m3.metric("High-risk customers", f"{high_count:,}")
            m4.metric("Average churn probability", f"{average_risk:.2f}%")

            show_table(results, hide_index=True)
            st.download_button(
                "Download prediction results (CSV)",
                data=results.to_csv(index=False).encode("utf-8"),
                file_name="churn_predictions.csv",
                mime="text/csv",
            )

st.markdown(
    '<p class="footer-note">ChurnPredict AI · Machine learning for customer retention</p>',
    unsafe_allow_html=True,
)