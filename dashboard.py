
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

HERE = Path(__file__).resolve().parent

st.set_page_config(page_title="Lead Intelligence", page_icon="◈", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
html,body,[class*="css"]{font-family:Inter,Arial,sans-serif}
.stApp,[data-testid="stAppViewContainer"]{background:#292D42;color:#F4F6FF}
[data-testid="stHeader"]{background:transparent}
[data-testid="stToolbar"]{right:2rem}
.block-container{max-width:1600px;padding:2rem 2.5rem 2rem}
[data-testid="stSidebar"]{background:#111525;border-right:1px solid #242A40}
[data-testid="stSidebar"]>div:first-child{padding-top:2rem}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3{color:#F4F6FF}
[data-testid="stSidebar"] label,[data-testid="stSidebar"] p{color:#AAB2D0}
[data-testid="stSidebar"] [data-testid="stMultiSelect"] [data-baseweb="select"],
[data-testid="stSidebar"] [data-testid="stMultiSelect"] [data-baseweb="select"]>div,
[data-testid="stSidebar"] [data-testid="stMultiSelect"] input{background:#171D30!important;background-color:#171D30!important;border-color:#303750!important;color:#F5F6FF!important;border-radius:10px!important}
[data-testid="stSidebar"] [data-testid="stMultiSelect"] [data-baseweb="tag"],
[data-testid="stSidebar"] [data-testid="stMultiSelect"] [data-baseweb="tag"] *,
[data-testid="stSidebar"] [data-baseweb="tag"],
[data-testid="stSidebar"] [data-baseweb="tag"] *{
background:#49346B!important;background-color:#49346B!important;color:#F5F6FF!important;border-color:#7455DB!important;box-shadow:none!important}
[data-testid="stSidebar"] [data-baseweb="tag"]{border:1px solid #7455DB!important;border-radius:8px!important}
[data-testid="stSidebar"] [data-baseweb="tag"] svg{fill:#F5F6FF!important;color:#F5F6FF!important}
[data-testid="stSidebar"] [data-baseweb="tag"] button{background:transparent!important;color:#F5F6FF!important}
[data-baseweb="popover"],[data-baseweb="popover"] [role="listbox"],[data-baseweb="popover"] [role="option"]{background:#171D30!important;color:#AAB2D0!important}
[data-baseweb="popover"] [role="option"]:hover{background:#49346B!important;color:#FFFFFF!important}
[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"]{background:#C65CFF!important;border-color:#C65CFF!important}
[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"]>div>div{background:#C65CFF!important}
[data-testid="stSlider"]{padding-top:8px}
h1,h2,h3{color:#F4F6FF!important}
[data-testid="stMetric"]{background:#171D30;border:1px solid #252D47;border-radius:16px;padding:18px 20px}
[data-testid="stMetricLabel"]{color:#AAB2D0!important;font-size:13px}
[data-testid="stMetricValue"]{color:#F5F6FF!important;font-size:28px;font-weight:700}
[data-testid="stTabs"]{background:transparent}
.stTabs [data-baseweb="tab-list"]{gap:12px;border-bottom:1px solid #343A54}
.stTabs [data-baseweb="tab"]{background:#171D30;border-radius:9px 9px 0 0;padding:12px 22px;color:#AAB2D0}
.stTabs [aria-selected="true"]{background:#49346B!important;color:#FFFFFF!important;border-bottom:2px solid #C65CFF}
[data-testid="stDataFrame"],[data-testid="stTable"]{background:#171D30;border-radius:12px}
.stButton button,.stDownloadButton button{background:#8B4DDF!important;color:white!important;border:0!important;border-radius:9px!important;font-weight:600}
.stButton button:hover,.stDownloadButton button:hover{background:#A45AFF!important;color:white!important}
hr{border-color:#303750}
.dashboard-title{font-size:30px;font-weight:750;color:#F6F7FF;margin-bottom:4px}
.dashboard-subtitle{font-size:13px;color:#929BBE;margin-bottom:25px}
.eyebrow{font-size:11px;letter-spacing:2px;color:#C66CFF;font-weight:700;margin-bottom:8px}
.panel{background:#171D30;border:1px solid #242B45;border-radius:16px;padding:20px 22px;margin-bottom:18px}
.panel-title{font-size:15px;font-weight:700;color:#F5F6FF;margin-bottom:4px}
.panel-subtitle{font-size:11px;color:#8F99BB;margin-bottom:15px}
.kpi{border-radius:16px;padding:19px 22px;height:120px;position:relative;overflow:hidden;margin-bottom:18px}
.kpi-label{font-size:12px;color:#FFFFFFDD;font-weight:500}
.kpi-value{font-size:31px;font-weight:750;color:white;margin-top:13px}
.kpi-note{font-size:10px;color:#FFFFFFCC;margin-top:3px}
.kpi-purple{background:linear-gradient(120deg,#C64DEB,#8059F5)}
.kpi-cyan{background:linear-gradient(120deg,#06D8D2,#398BEA)}
.kpi-blue{background:linear-gradient(120deg,#477CF5,#7455DB)}
.kpi-pink{background:linear-gradient(120deg,#F04CCB,#9551E9)}
.small-label{font-size:11px;color:#919BBC}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    return (
        pd.read_csv(HERE / "source_performance.csv"),
        pd.read_csv(HERE / "prioritized_leads.csv")
    )

try:
    sources, leads = load_data()
except FileNotFoundError:
    st.error("Data files not found. Run ai_powered_sales_lead.py first.")
    st.stop()

sources = sources.copy()
leads = leads.copy()

sources["Lead Source"] = sources["Lead Source"].fillna("Unknown")
leads["Lead Source"] = leads["Lead Source"].fillna("Unknown")
leads["priority"] = leads["priority"].fillna("Low")
leads["score"] = pd.to_numeric(leads["score"], errors="coerce")
leads = leads.dropna(subset=["score"])
leads["score"] = leads["score"].clip(0, 1)

sources["conversion_pct"] = sources["conversion_rate"] * 100
sources["customer_share_pct"] = sources["share_of_all_customers"] * 100

overall_rate = (
    sources["customers"].sum() / sources["leads"].sum() * 100
    if sources["leads"].sum() else 0
)

CHART_BG = "#171D30"
GRID = "#303750"
TEXT = "#AAB2D0"
CYAN = "#13D9D2"
PURPLE = "#C65CFF"
BLUE = "#398BEA"

def chart_layout(fig, height=320):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=CHART_BG,
        plot_bgcolor=CHART_BG,
        height=height,
        margin=dict(l=15, r=15, t=35, b=15),
        font=dict(family="Arial", color=TEXT, size=11),
        title_font=dict(color="#F5F6FF", size=15),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(color=TEXT, size=10)
        )
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, color=TEXT)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, color=TEXT)
    return fig

def panel_title(title, subtitle=""):
    st.markdown(
        f'<div class="panel-title">{title}</div><div class="panel-subtitle">{subtitle}</div>',
        unsafe_allow_html=True
    )

st.sidebar.markdown("""
<div style="font-size:19px;font-weight:800;color:#F5F6FF;margin-bottom:6px">◈ LEAD INTELLIGENCE</div>
<div style="font-size:10px;color:#7F89AC;letter-spacing:1px;margin-bottom:28px">SALES ANALYTICS PLATFORM</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("### Dashboard Filters")

all_sources = sorted(leads["Lead Source"].unique().tolist())
all_priorities = ["High", "Medium", "Low"]

chosen_sources = st.sidebar.multiselect(
    "Lead Source",
    all_sources,
    default=all_sources,
    key="dark_sources"
)

chosen_priority = st.sidebar.multiselect(
    "Priority",
    all_priorities,
    default=all_priorities,
    key="dark_priority"
)

min_score = st.sidebar.slider(
    "Minimum Score",
    0.0,
    1.0,
    0.0,
    0.05,
    key="dark_score"
)

if st.sidebar.button("Reset Filters", use_container_width=True):
    st.session_state["dark_sources"] = all_sources
    st.session_state["dark_priority"] = all_priorities
    st.session_state["dark_score"] = 0.0
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("### Score Categories")
st.sidebar.markdown("""
<span style="color:#13D9D2">● High</span><br>
<span style="color:#F5B942">● Medium</span><br>
<span style="color:#8490B5">● Low</span>
""", unsafe_allow_html=True)

view = leads[
    leads["Lead Source"].isin(chosen_sources)
    & leads["priority"].isin(chosen_priority)
    & (leads["score"] >= min_score)
].copy()

st.markdown('<div class="eyebrow">BUSINESS DEVELOPMENT ANALYTICS</div>', unsafe_allow_html=True)
st.markdown('<div class="dashboard-title">Lead Scoring Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="dashboard-subtitle">Identify high-potential leads, evaluate acquisition channels, and optimize sales outreach.</div>', unsafe_allow_html=True)

total_leads = len(leads)
filtered_count = len(view)
average_score = view["score"].mean() * 100 if filtered_count else 0
high_count = (view["priority"] == "High").sum()
high_pct = high_count / filtered_count * 100 if filtered_count else 0

k1, k2, k3, k4 = st.columns(4)

with k1:
    st.markdown(f'<div class="kpi kpi-purple"><div class="kpi-label">Total Leads</div><div class="kpi-value">{total_leads:,}</div><div class="kpi-note">Historical lead volume</div></div>', unsafe_allow_html=True)

with k2:
    st.markdown(f'<div class="kpi kpi-cyan"><div class="kpi-label">Overall Conversion</div><div class="kpi-value">{overall_rate:.1f}%</div><div class="kpi-note">Historical conversion rate</div></div>', unsafe_allow_html=True)

with k3:
    st.markdown(f'<div class="kpi kpi-blue"><div class="kpi-label">Filtered Leads</div><div class="kpi-value">{filtered_count:,}</div><div class="kpi-note">Leads matching your filters</div></div>', unsafe_allow_html=True)

with k4:
    st.markdown(f'<div class="kpi kpi-pink"><div class="kpi-label">Average Lead Score</div><div class="kpi-value">{average_score:.1f}%</div><div class="kpi-note">Average predicted score</div></div>', unsafe_allow_html=True)

tabs = st.tabs(["Overview", "Lead Scores", "Call List"])

with tabs[0]:
    left, right = st.columns([1.55, 1])

    with left:
        panel_title("Conversion by Lead Source", "Historical conversion rate across acquisition channels")
        source_view = sources[sources["Lead Source"].isin(chosen_sources)]
        fig = px.bar(
            source_view.sort_values("conversion_pct"),
            x="conversion_pct",
            y="Lead Source",
            orientation="h",
            color_discrete_sequence=[CYAN],
            labels={"conversion_pct": "Conversion (%)", "Lead Source": ""}
        )
        fig.add_vline(x=overall_rate, line_dash="dot", line_color=PURPLE)
        fig = chart_layout(fig, 350)
        st.plotly_chart(fig, use_container_width=True)

    with right:
        panel_title("Customer Contribution", "Share of customers by acquisition source")
        fig2 = px.pie(
            source_view,
            names="Lead Source",
            values="customers",
            hole=0.68,
            color_discrete_sequence=[CYAN, PURPLE, BLUE, "#F05BD5", "#7C83FF", "#F5B942", "#536080"]
        )
        fig2.update_traces(textinfo="percent", textposition="inside")
        fig2 = chart_layout(fig2, 350)
        st.plotly_chart(fig2, use_container_width=True)

    left2, right2 = st.columns([1.1, 1])

    with left2:
        panel_title("Lead Source Performance", "Lead volume and customer outcomes")
        st.dataframe(
            source_view[["Lead Source", "leads", "customers", "conversion_pct"]]
            .rename(columns={
                "leads": "Leads",
                "customers": "Customers",
                "conversion_pct": "Conversion %"
            })
            .round(1),
            use_container_width=True,
            hide_index=True
        )

    with right2:
        panel_title("Business Highlights", "Quick insights from current data")
        best = source_view.sort_values("conversion_pct", ascending=False).head(1)
        biggest = source_view.sort_values("leads", ascending=False).head(1)

        if not best.empty:
            st.markdown(f'<p style="color:#13D9D2;font-size:13px">● Best conversion source</p><h3>{best.iloc[0]["Lead Source"]}</h3><p class="small-label">{best.iloc[0]["conversion_pct"]:.1f}% conversion</p>', unsafe_allow_html=True)

        if not biggest.empty:
            st.markdown(f'<p style="color:#C65CFF;font-size:13px;margin-top:20px">● Largest lead channel</p><h3>{biggest.iloc[0]["Lead Source"]}</h3><p class="small-label">{int(biggest.iloc[0]["leads"]):,} leads generated</p>', unsafe_allow_html=True)


with tabs[1]:
    left, right = st.columns(2)

    with left:
        panel_title("Priority Distribution", "Filtered leads by model priority")
        priority_counts = view["priority"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0)
        fig3 = px.bar(
            x=priority_counts.index,
            y=priority_counts.values,
            color=priority_counts.index,
            color_discrete_map={"High": CYAN, "Medium": "#F5B942", "Low": "#8490B5"},
            labels={"x": "Priority", "y": "Lead Count"}
        )
        fig3 = chart_layout(fig3, 330)
        st.plotly_chart(fig3, use_container_width=True)

    with right:
        panel_title("Average Score by Source", "Average predicted score across channels")
        score_by_source = view.groupby("Lead Source")["score"].mean().mul(100).sort_values().reset_index()
        score_by_source.columns = ["Lead Source", "Average Score"]
        fig4 = px.bar(
            score_by_source,
            x="Average Score",
            y="Lead Source",
            orientation="h",
            color_discrete_sequence=[PURPLE]
        )
        fig4 = chart_layout(fig4, 330)
        st.plotly_chart(fig4, use_container_width=True)

    panel_title("Lead Score Distribution", "Distribution of predicted conversion scores")
    fig5 = px.histogram(
        view,
        x="score",
        nbins=30,
        color_discrete_sequence=[CYAN],
        labels={"score": "Predicted Score", "count": "Lead Count"}
    )
    fig5 = chart_layout(fig5, 300)
    st.plotly_chart(fig5, use_container_width=True)

    lift_image = HERE / "chart_lift.png"
    if lift_image.exists():
        panel_title("Model Lift Analysis", "Sales prioritization performance")
        st.image(str(lift_image), use_container_width=True)

with tabs[2]:
    panel_title("Priority Call List", "Leads ranked by predicted score")

    top_n = st.slider("Number of leads", 10, 200, 25, 5)
    call_list = view.sort_values("score", ascending=False).head(top_n).copy()
    call_list["score"] = (call_list["score"] * 100).round(1)
    call_list = call_list.rename(columns={
        "score": "Predicted Score (%)",
        "priority": "Priority"
    })

    st.dataframe(call_list, use_container_width=True, hide_index=True)

    st.download_button(
        "Download Call List",
        view.sort_values("score", ascending=False).to_csv(index=False),
        file_name="sales_call_list.csv",
        mime="text/csv"
    )

st.markdown("""
<div style="text-align:center;color:#6F7899;font-size:10px;padding:25px 0">
LEAD INTELLIGENCE · SALES ANALYTICS · MODEL SCORES ARE PREDICTIVE, NOT GUARANTEED OUTCOMES
</div>
""", unsafe_allow_html=True)
