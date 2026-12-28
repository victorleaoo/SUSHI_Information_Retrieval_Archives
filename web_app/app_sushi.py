import streamlit as st
import pandas as pd
import altair as alt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import utils_experiments_viz as u1
import utils_topics_viz as u2
import utils_retrieval as u3
import utils_ecf_inspector as u4
import utils_runs as ur
import utils_stats as us
import utils_llm as ul
import llm_registry as reg
import run_picker as rp
try:
    from streamlit_scroll_to_top import scroll_to_here
except ImportError:
    scroll_to_here = None

st.set_page_config(layout="wide", page_title="SUSHI BAR")

# ============================================================
# DYNAMIC THEME & CSS SYSTEM
# ============================================================

# ============================================================
# SHARED CSS (ALWAYS LIGHT MODE)
# ============================================================
st.markdown("""
<style>
    /* App Shell & Background */
    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #F8FAFC !important;
        border-right: 1px solid #E2E8F0 !important;
    }
    section[data-testid="stSidebar"] * {
        color: #000000 !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] > label:last-child {
        border-top: 1px solid #E2E8F0 !important;
        margin-top: 12px;
        padding-top: 12px;
    }

    /* Typography */
    h1, h2, h3, h4, h5, h6,
    [data-testid="stMarkdownContainer"] h1,
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3 {
        color: #0F172A !important;
    }
    p, span, label, li, div[data-testid="stMarkdownContainer"] p, .stMarkdown {
        color: #000000 !important;
    }
    /* Captions, help text and blockquotes: black too, not Streamlit's light gray */
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *,
    [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] *,
    [data-testid="stMarkdownContainer"] blockquote, [data-testid="stMarkdownContainer"] blockquote * {
        color: #000000 !important;
    }

    /* Metric Cards */
    div[data-testid="stMetric"] {
        background-color: #F8FAFC !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 12px !important;
        padding: 14px 16px !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05) !important;
    }
    div[data-testid="stMetric"] label {
        color: #000000 !important;
        font-size: 0.85rem !important;
        white-space: normal !important;
        word-break: break-word !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #0F172A !important;
        font-weight: 700 !important;
        font-size: 1.35rem !important;
        word-break: break-word !important;
    }
    /* Hide Streamlit metric delta arrows */
    div[data-testid="stMetricDelta"] svg {
        display: none !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #F1F5F9 !important;
        border-radius: 8px !important;
        border: 1px solid #E2E8F0 !important;
        color: #000000 !important;
        padding: 8px 20px !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #1E40AF, #1D4ED8) !important;
        color: #FFFFFF !important;
        border: none !important;
    }
    .stTabs [aria-selected="true"] span, .stTabs [aria-selected="true"] p {
        color: #FFFFFF !important;
    }

    /* Expanders */
    div[data-testid="stExpander"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 8px !important;
    }

    /* Custom Boxes & Cards */
    .info-box {
        background-color: #EFF6FF !important;
        border: 1px solid #BFDBFE !important;
        border-radius: 12px !important;
        padding: 16px 20px !important;
        margin: 8px 0 !important;
        color: #1E40AF !important;
    }
    .info-box strong { color: #1E3A8A !important; }

    .folder-card {
        background-color: #FFFFFF !important;
        border-radius: 8px !important;
        padding: 14px !important;
        margin-bottom: 10px !important;
        border: 1px solid #E2E8F0 !important;
        box-shadow: 0 1px 2px rgba(0,0,0,0.04) !important;
    }
    .folder-card.rel3 { border-left: 4px solid #16A34A !important; }
    .folder-card.rel1 { border-left: 4px solid #D97706 !important; }
    .folder-card.rel0 { border-left: 4px solid #94A3B8 !important; }

    .metric-box {
        background-color: #F8FAFC !important;
        border-radius: 8px !important;
        padding: 12px !important;
        text-align: center !important;
        border: 1px solid #E2E8F0 !important;
    }
    .kpi-lg { font-size: 24px; font-weight: bold; }
    .kpi-md { font-size: 20px; font-weight: bold; }
    .kpi-sm { font-size: 14px; font-weight: bold; }
    .kpi-label { color: #000000 !important; font-size: 13px; margin-top: 4px; }
    .kpi-xs { font-size: 11px; color: #000000 !important; }
    .kpi-good { color: #16A34A !important; }
    .kpi-bad { color: #DC2626 !important; }
    .kpi-mid { color: #D97706 !important; }
    .kpi-accent { color: #1D4ED8 !important; }
    .grade-3 { color: #16A34A !important; font-size: 22px; font-weight: bold; }
    .grade-1 { color: #D97706 !important; font-size: 22px; font-weight: bold; }
    .grade-0 { color: #94A3B8 !important; font-size: 22px; font-weight: bold; }

    .tag { display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 12px; margin: 2px; }
    .tag-top5 { background-color: #DBEAFE !important; color: #1E40AF !important; }
    .tag-top15 { background-color: #F1F5F9 !important; color: #000000 !important; }
    .tag-movable { background-color: #DCFCE7 !important; color: #15803D !important; }
</style>
""", unsafe_allow_html=True)


def _apply_light_theme(fig, height=500):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", color="#0F172A"),
        height=height,
        margin=dict(l=40, r=40, t=50, b=40),
    )
    fig.update_xaxes(gridcolor="#E2E8F0", title_font=dict(color="#0F172A"), tickfont=dict(color="#0F172A"))
    fig.update_yaxes(gridcolor="#E2E8F0", title_font=dict(color="#0F172A"), tickfont=dict(color="#0F172A"))
    return fig


# ============================================================
# DATA OVERVIEW HELPERS
# ============================================================
_BASE_DIR_DA = Path(__file__).resolve().parent.parent
_FOLDERS_PATH_DA = _BASE_DIR_DA / "data" / "folders_metadata" / "FoldersV1.3.json"
_ITEMS_PATH_DA = _BASE_DIR_DA / "data" / "items_metadata" / "itemsV1.2.json"

_DA_COLORS = {
    "primary": "#1D4ED8",     # Cobalt Blue
    "secondary": "#EA580C",   # Dark Orange / Rust
    "accent": "#047857",      # Forest / Emerald Green
    "success": "#15803D",     # Deep Green
    "warning": "#D97706",     # Dark Amber
    "danger": "#DC2626",      # Red
    "info": "#2563EB",        # Cobalt Blue
    "rich": "#047857",        # Emerald Green
    "moderate": "#EA580C",    # Dark Orange
    "poor": "#DC2626",        # Red
}

_STOP_WORDS = {
    "the","a","an","and","or","but","in","on","at","to","for","of","with","by","from",
    "as","is","was","are","were","be","been","being","have","has","had","do","does",
    "did","will","would","could","should","may","might","shall","can","this","that",
    "these","those","it","its","he","she","they","them","his","her","their","we","our",
    "my","your","not","no","nor","also","than","other","which","who","whom","what",
    "when","where","how","all","each","every","both","few","more","most","some","any",
    "such","only","own","same","so","very","just","about","up","out","into","over",
    "after","before","between","under","above","below","during","through","while",
    "against","documents","document","including","new","united","states","government",
    "brazil","brazilian","u.s.","u.s","state","department","embassy","president",
    "regarding","report","according","one","two","three","four","five","among","well",
    "however","several","various","includes","related","discussed","described",
    "reported","mentioned","involved","provided","based","within",
    "1964","1965","1966","1967","1968","1969","1970","1971","1972","1973","1974",
}


def _apply_light_theme(fig, height=500):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", color="#0F172A"),
        height=height,
        margin=dict(l=40, r=40, t=50, b=40),
    )
    fig.update_xaxes(gridcolor="#E2E8F0", title_font=dict(color="#0F172A"), tickfont=dict(color="#0F172A"))
    fig.update_yaxes(gridcolor="#E2E8F0", title_font=dict(color="#0F172A"), tickfont=dict(color="#0F172A"))
    return fig


def _extract_keywords(texts, top_n=25):
    wc = Counter()
    for text in texts:
        if not text or not isinstance(text, str): continue
        words = re.findall(r'\b[a-zA-ZÀ-ÿ]{3,}\b', text.lower())
        wc.update(w for w in words if w not in _STOP_WORDS)
    return wc.most_common(top_n)


@st.cache_data(show_spinner="Loading folder metadata…")
def _load_folders_df():
    with open(_FOLDERS_PATH_DA, "r", encoding="utf-8") as f:
        data = json.load(f)
    rows = [{"folder_id": fid, **meta} for fid, meta in data.items()]
    df = pd.DataFrame(rows)
    df["start_date"] = pd.to_datetime(df["date"], format="%m/%d/%Y", errors="coerce")
    df["end_date"] = pd.to_datetime(df["endDate"], format="%m/%d/%Y", errors="coerce")
    df["snc_clean"] = df["snc"].fillna("").astype(str).str.strip()
    df["snc_primary"] = df["snc_clean"].apply(lambda x: x.split()[0] if x else "")
    def _snc2(s):
        parts = s.split()
        if len(parts) < 2: return s
        return f"{parts[0]} {parts[1].split('-')[0]}"
    df["snc_2level"] = df["snc_clean"].apply(_snc2)
    df["snc_3level"] = df["snc_clean"]
    df["has_scope"] = df["raw_scope"].fillna("").str.strip().apply(lambda x: bool(x) and x.lower() != "nan")
    df["scope_text"] = df["raw_scope"].fillna("").str.strip()
    df["start_year"] = df["start_date"].dt.year
    return df


@st.cache_data(show_spinner="Loading document metadata…")
def _load_items_df():
    with open(_ITEMS_PATH_DA, "r", encoding="utf-8") as f:
        data = json.load(f)
    rows = []
    for doc_id, meta in data.items():
        ocr_pages = meta.get("ocr", [])
        ocr_text = " ".join(ocr_pages) if isinstance(ocr_pages, list) else ""
        rows.append({
            "doc_id": doc_id,
            "box": meta.get("Sushi Box", ""),
            "folder_id": meta.get("Sushi Folder", ""),
            "title": meta.get("title", "") or meta.get("Brown Title", ""),
            "date": meta.get("date", ""),
            "summary": meta.get("summary", ""),
            "ocr_pages": len(ocr_pages) if isinstance(ocr_pages, list) else 0,
            "ocr_length": len(ocr_text),
            "has_summary": bool(meta.get("summary", "")),
            "has_title": bool(meta.get("title", "") or meta.get("Brown Title", "")),
        })
    return pd.DataFrame(rows)


@st.cache_data(show_spinner="Building folder-document index…")
def _build_folder_doc_index(_items_df):
    folder_docs = _items_df.groupby("folder_id")["doc_id"].apply(list).to_dict()
    folder_doc_counts = _items_df.groupby("folder_id")["doc_id"].count().to_dict()
    return folder_docs, folder_doc_counts


# ============================================================
# EXPERIMENT ANALYZER UI COMPONENTS
# ============================================================

def _get_sorted_topic_labels(df_chart, sort_mode="topic_order"):
    """Return sorted topic labels based on the chosen mode."""
    title_map = u1.get_topic_title_map()
    if sort_mode == "ndcg_desc":
        # Sort by mean nDCG descending
        topic_means = df_chart.groupby('Topic')['nDCG'].mean().sort_values(ascending=False)
        return [title_map.get(t, t) for t in topic_means.index]
    else:
        # Default: topic order T1, T2, ...
        return [title_map.get(f'T{i}', f'T{i}') for i in range(1, 46)]


def render_charts(df_chart: pd.DataFrame, topics_to_display: list, sort_mode: str = "topic_order",
                  value_col: str = "nDCG", x_title: str = "Mean nDCG@5 with 95% CI"):
    if df_chart.empty or not topics_to_display: return
    title_map = u1.get_topic_title_map()

    if sort_mode == "ndcg_desc":
        topic_means = df_chart.groupby('Topic')[value_col].mean().sort_values(ascending=False)
        sorted_topics = [t for t in topic_means.index if t in topics_to_display]
        topic_labels = [title_map.get(t, t) for t in sorted_topics]
    else:
        topic_labels = [title_map.get(t, t) for t in topics_to_display]

    chart_data = df_chart[df_chart['Topic'].isin(topics_to_display)].copy()
    if 'Topic Label' not in chart_data.columns:
        chart_data['Topic Label'] = chart_data['Topic'].map(lambda x: title_map.get(x, x))
    present_types = list(chart_data['Type'].unique())
    domain = [t for t in present_types if t in u1.COLOR_MAP] + [t for t in present_types if t not in u1.COLOR_MAP]
    range_colors = [u1.get_model_color(t, i) for i, t in enumerate(domain)]
    color_scale = alt.Color('Type', scale=alt.Scale(domain=domain, range=range_colors),
                            legend=alt.Legend(title="Model Type", orient="top", columns=3, labelLimit=2000, titleLimit=2000))
    base = alt.Chart(chart_data).encode(
        y=alt.Y('Topic Label:N', title="Topics", sort=topic_labels, axis=alt.Axis(labelLimit=1000))
    )
    rule_bg = base.mark_line(color='lightgray', strokeDash=[2,2], opacity=0.3).encode(
        x=f'min({value_col})', x2=f'max({value_col})', detail='Topic Label'
    )
    ci_rule = base.mark_rule(opacity=0.6, thickness=2).encode(x='min_ci', x2='max_ci', color=color_scale)
    tick_min = base.mark_tick(thickness=2, height=12).encode(x='min_ci', color=color_scale)
    tick_max = base.mark_tick(thickness=2, height=12).encode(x='max_ci', color=color_scale)
    points = base.mark_circle(size=120, opacity=1).encode(
        x=alt.X(value_col, title=x_title),
        color=color_scale,
        tooltip=['Topic Label', 'Type', value_col, 'min_ci', 'max_ci']
    )
    final_chart = (rule_bg + ci_rule + tick_min + tick_max + points).properties(height=len(topics_to_display) * 65)
    st.altair_chart(final_chart, width="stretch")


def render_two_run_comparison_chart(df_run_a, df_run_b, run_a_name, run_b_name, sort_mode="topic_order",
                                    value_col="nDCG", x_title="Mean nDCG@5 with 95% CI"):
    if df_run_a.empty and df_run_b.empty:
        st.warning("No metric data available to render comparison chart.")
        return
    title_map = u1.get_topic_title_map()

    df_a = df_run_a.copy(); df_b = df_run_b.copy()
    label_a = f"Run A: {run_a_name}"; label_b = f"Run B: {run_b_name}"
    df_a['Run'] = label_a; df_b['Run'] = label_b
    df_combined = pd.concat([df_a, df_b], ignore_index=True)
    if 'Topic Label' not in df_combined.columns:
        df_combined['Topic Label'] = df_combined['Topic'].map(lambda x: title_map.get(x, x))

    if sort_mode == "ndcg_desc":
        topic_means = df_combined.groupby('Topic')[value_col].mean().sort_values(ascending=False)
        sorted_labels = [title_map.get(t, t) for t in topic_means.index]
    else:   # topic order, only the topics with a value (AP^u leaves out topics with no unseen relevant folder)
        present = set(df_combined['Topic'])
        sorted_labels = [title_map.get(f'T{i}', f'T{i}') for i in range(1, 46) if f'T{i}' in present]

    color_scale = alt.Color('Run:N',
        scale=alt.Scale(domain=[label_a, label_b], range=['#1D4ED8', '#EA580C']),
        legend=alt.Legend(title="Experiment Run", orient="top"))
    base = alt.Chart(df_combined).encode(
        y=alt.Y('Topic Label:N', title="Topics & Titles", sort=sorted_labels, axis=alt.Axis(labelLimit=1000))
    )
    rule_bg = base.mark_line(color='lightgray', strokeDash=[2,2], opacity=0.3).encode(
        x='min_ci:Q', x2='max_ci:Q', detail='Topic Label:N'
    )
    ci_rule = base.mark_rule(opacity=0.7, thickness=2.5).encode(x='min_ci:Q', x2='max_ci:Q', color=color_scale)
    tick_min = base.mark_tick(thickness=2, height=10).encode(x='min_ci:Q', color=color_scale)
    tick_max = base.mark_tick(thickness=2, height=10).encode(x='max_ci:Q', color=color_scale)
    tooltip = ['Topic Label', 'Run', alt.Tooltip(f'{value_col}:Q', format='.4f'), alt.Tooltip('min_ci:Q', format='.4f'),
               alt.Tooltip('max_ci:Q', format='.4f')] + (['Relevance'] if 'Relevance' in df_combined else [])
    points = base.mark_circle(size=120, opacity=0.85).encode(
        x=alt.X(f'{value_col}:Q', title=x_title, scale=alt.Scale(domain=[0, 1])),
        color=color_scale,
        tooltip=tooltip
    )
    chart = (rule_bg + ci_rule + tick_min + tick_max + points).properties(
        title=f"Topic Performance Comparison: {run_a_name} (Blue) vs {run_b_name} (Orange)",
        height=len(sorted_labels) * 28
    )
    st.altair_chart(chart, width="stretch")


def render_seed_variance_chart(var_df: pd.DataFrame, x_title: str = "nDCG@5"):
    """Render a horizontal box plot showing per-topic distributions of a metric across seeds."""
    if var_df.empty:
        return
    import plotly.graph_objects as go

    x_vals = []
    y_vals = []
    for _, row in var_df.iloc[::-1].iterrows():
        title = row["Topic Title"]
        for val in row["Values"]:
            x_vals.append(val)
            y_vals.append(title)

    fig = go.Figure()
    fig.add_trace(go.Box(
        x=x_vals,
        y=y_vals,
        orientation="h",
        name="",
        marker_color="#1D4ED8",
        boxpoints=False,
        fillcolor="rgba(29, 78, 216, 0.2)",
        line=dict(color="#1E40AF", width=1.5),
        hoveron="boxes",
        xhoverformat=".3f",
        hovertemplate=(
            "<b>Median:</b> %{median:.3f}<br>"
            "<b>Q1:</b> %{q1:.3f} &nbsp; <b>Q3:</b> %{q3:.3f}<br>"
            "<b>Min:</b> %{min:.3f} &nbsp; <b>Max:</b> %{max:.3f}"
            "<extra></extra>"
        ),
    ))

    fig = _apply_light_theme(fig, max(500, len(var_df) * 36))

    fig.update_layout(
        showlegend=False,
        xaxis=dict(title=x_title, range=[-0.02, 1.05], hoverformat=".3f"),
        yaxis=dict(title="", automargin=True),
        margin=dict(l=10, r=20, t=10, b=30),
    )
    st.plotly_chart(fig, width="stretch")


def render_retrieval_analysis(run_name: str, run_dir: str, all_topics: dict, folders_meta: dict, top_n: int = 15):
    """Render the Retrieval Analysis section: top-N retrieved folders per topic."""
    if not run_dir or not os.path.exists(run_dir):
        return

    run_txt_path = os.path.join(run_dir, "run.txt")
    if not os.path.isfile(run_txt_path):
        return

    folder_qrels = u3.load_folder_qrels()
    layer23 = u3.load_layer23_for_run(run_dir)

    # Summary table for all topics
    st.subheader("📋 All Topics Summary")
    summary_df = u3.compute_all_topics_summary(run_dir, folder_qrels, top_n_values=[5, 10, 15, 20])
    if not summary_df.empty:
        st.dataframe(summary_df, width="stretch", hide_index=True, height=400)
    else:
        st.info("No ranking data found for this run.")
        return

    # Per-topic detail
    st.subheader(f"📊 Top-{top_n} Retrieved Folders")
    topic_rankings = u3.load_run_rankings(run_dir, top_n=top_n)

    topic_ids_sorted = sorted(all_topics.keys())
    topic_options = [f"{tid} — {all_topics[tid].get('TITLE', '')}" for tid in topic_ids_sorted]

    sel_topic_str = st.selectbox(
        "Select Topic for Retrieval Analysis:",
        options=topic_options,
        key="retrieval_topic_select"
    )
    sel_topic_id = sel_topic_str.split(" — ")[0]
    topic_data = all_topics[sel_topic_id]
    topic_qrels = folder_qrels.get(sel_topic_id, {})
    ranking = topic_rankings.get(sel_topic_id, [])

    # Topic summary metrics
    ndcg5 = u3.ndcg_at_k(ranking, topic_qrels, k=5)
    n_rel_top5 = sum(1 for _, fid in ranking[:5] if topic_qrels.get(fid, 0) > 0)
    n_rel_topn = sum(1 for _, fid in ranking[:top_n] if topic_qrels.get(fid, 0) > 0)
    outside_top5 = [fid for _, fid in ranking[5:top_n] if topic_qrels.get(fid, 0) > 0]
    has_potential = len(outside_top5) > 0

    col_t1, col_t2, col_t3, col_t4 = st.columns([3, 1, 1, 1])
    with col_t1:
        st.markdown(f"**{sel_topic_id}: {topic_data.get('TITLE', '')}**")
        st.caption(topic_data.get('DESCRIPTION', ''))
    with col_t2:
        ndcg_cls = "kpi-good" if ndcg5 > 0.4 else "kpi-bad" if ndcg5 < 0.2 else "kpi-mid"
        st.markdown(f'<div class="metric-box"><div class="kpi-lg {ndcg_cls}">{ndcg5:.4f}</div><div class="kpi-label">nDCG@5</div></div>', unsafe_allow_html=True)
    with col_t3:
        st.markdown(f'<div class="metric-box"><div class="kpi-md kpi-accent">{n_rel_top5}/5</div><div class="kpi-label">Rel in Top-5</div></div>', unsafe_allow_html=True)
    with col_t4:
        p_cls = "kpi-good" if has_potential else "kpi-bad"
        p_label = "✅ Rerank Potential" if has_potential else "❌ No Potential"
        st.markdown(f'<div class="metric-box"><div class="kpi-sm {p_cls}">{p_label}</div><div class="kpi-xs">{len(outside_top5)} rel at rank 6-{top_n}</div></div>', unsafe_allow_html=True)

    if not ranking:
        st.info("No ranking data for this topic in the selected run.")
        return

    for rank, folder_id in ranking:
        grade = topic_qrels.get(folder_id, 0)
        folder_data = folders_meta.get(folder_id, {})
        aug_data = layer23.get(folder_id, {})

        in_top5 = rank <= 5
        is_movable = (not in_top5) and grade > 0

        rank_emoji = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else f"#{rank}"
        top_tag = '<span class="tag tag-top5">TOP-5</span>' if in_top5 else f'<span class="tag tag-top15">rank 6-{top_n}</span>'
        # Use star-based grade display for consistency with Topic Viewer
        grade_label = u3.grade_stars(grade)
        movable_tag = '<span class="tag tag-movable">🎯 MOVABLE</span>' if is_movable else ''

        label = folder_data.get('label', 'N/A')
        snc = folder_data.get('snc', 'N/A')
        parent_exp = folder_data.get('label_parent_expanded', '')

        with st.expander(f"{rank_emoji} Rank {rank} — {folder_id} — {label} — {grade_label}", expanded=False):
            col_f1, col_f2 = st.columns([3, 1])
            with col_f1:
                st.markdown(f"**SNC:** `{snc}` | **Box:** `{folder_data.get('box', 'N/A')}` | **Date:** `{folder_data.get('date', 'N/A')}`")
                if parent_exp:
                    st.markdown(f"**Parent Classification:** {parent_exp}")
                if folder_data.get('raw_scope'):
                    st.markdown(f"**Scope Note:** {str(folder_data['raw_scope'])[:300]}…")
                st.markdown(top_tag + movable_tag, unsafe_allow_html=True)
            with col_f2:
                grade_cls_map = {3: "grade-3", 1: "grade-1", 0: "grade-0"}
                g_cls = grade_cls_map.get(grade, "grade-0")
                st.markdown(f'<div class="metric-box"><div class="{g_cls}">Grade {grade}</div></div>', unsafe_allow_html=True)
            if aug_data:
                with st.expander("🤖 LLM Augmentation"):
                    if aug_data.get('CORE_THEMES'): st.markdown(f"**CORE_THEMES:** {aug_data['CORE_THEMES']}")
                    if aug_data.get('RELATED_CONCEPTS'): st.markdown(f"**RELATED_CONCEPTS:** {aug_data['RELATED_CONCEPTS']}")



METRIC_DEFINITION = {
    "map": ("**AP@20**: average precision of the 20 folders saved per topic, with binary relevance (qrel grade > 0), "
            "over all of the topic's relevant folders. **MAP@20** is its mean over the topics."),
    "mapu": ("**AP^u**: AP@20 over the topic's *unseen* relevant folders, those with no document in the seed's sample "
             "(U5: uniform sample, K5: uneven sample). The seen relevant folders are removed from the ranking; every "
             "other folder keeps its place. Undefined for a seed whose sample covers every relevant folder of the "
             "topic. **MAP^u** is its mean over the topics, each averaged over the seeds where it is defined. "
             "It shows whether a run reaches relevant folders that have no digitized document."),
}
MARGIN_HELP = ("95% interval of this run's mean over the topics (each topic averaged over its seeds). "
               "Overlapping intervals do not mean two runs are equal: compare runs with the significance test.")
TEST_HELP = (f"Paired, two-sided randomization test over the topics, {us.N_SHUFFLES:,} random sign flips "
             f"(fixed random seed). p = share of flips whose mean difference is at least as large in absolute value "
             f"as the observed one.")
TEST_CAPTION = (f"Two-sided randomization (permutation) test, paired by topic, run separately on each metric. A topic's "
                f"score is its mean over the seeds both runs share; a seed-independent run uses its single value. "
                f"nDCG@5: a topic with nothing retrieved scores 0. MAP^u: only the (topic, seed) pairs defined in both "
                f"runs count, and a topic with none drops out. The signs of the per-topic differences (A − B) are "
                f"flipped at random {us.N_SHUFFLES:,} times, and p is the share of flips whose mean difference is at "
                f"least as large in absolute value as the observed one; significant when p < {us.ALPHA}. The seed "
                f"counts only show how stable the result is across digitized samples and are not part of the test.")


def seed_bar_help(metric):
    label = ur.METRICS[metric][1]
    return (f"Each point is the topic's mean {label} over the seeds; its bar is the 95% interval over the seeds, "
            "i.e. how much that topic depends on which documents were digitized (no bar for a seed-independent "
            "run). The bars are not a significance test.")


def _missing_topics_caption(missing, metric, only=None):
    """missing: topics with no value (in neither run); only: {"A": topics shown for run A only, "B": ...}."""
    why = (" The sample covers every relevant folder of these topics in all of the run's seeds, so AP^u is "
           "undefined." if metric == "mapu" else "")
    if missing:
        st.caption(f"Not shown: {', '.join(missing)}.{why}")
    for run, topics in (only or {}).items():
        if topics:
            st.caption(f"Shown for run {run} only: {', '.join(topics)} (no value in the other run's samples; "
                       f"left out of the test).")


def _fmt_overall(o):
    return "n/a" if "na" in o else f"{o['mean']:.4f} ± {o['margin']:.3f}"


def _render_seed_variance(run_name, metric):
    label = ur.METRICS[metric][1]
    var_df = u1.compute_seed_variance_df(run_name, metric=metric)
    info = ur.run_info(run_name)
    if var_df.empty:
        st.info(f"No multi-seed {label} data available for this run.")
    elif metric == "ndcg" and var_df["N_Seeds"].max() <= 1:
        st.caption(f"Only 1 seed available for `{run_name}` — no cross-seed variance to display.")
    elif (info and info.seed_independent if metric == "ndcg"
          else all(len(set(v)) == 1 for v in var_df["Values"])):
        st.caption(f"Seed-independent for {label}: `{run_name}` ranks the same folders for every sample, so there "
                   f"is no cross-seed variance.")
    else:
        n_seeds = int(var_df["N_Seeds"].max())
        extra = " (each topic over the seeds where it is defined)" if metric == "mapu" else ""
        st.caption(f"Distribution of {label} across **{n_seeds} seeds** for `{run_name}`{extra}.")
        render_seed_variance_chart(var_df, x_title=label)


def run_single_experiment_ui():
    """Screen 1: Single Experiment Analysis & Retrieval Analysis"""
    st.title("🔬 Single Experiment Viewer")
    st.caption("Select an experiment folder to see its nDCG@5, MAP@20 and MAP^u, per-topic results with seed "
               "variance for each metric, and detailed retrieval rankings.")

    selected_run = rp.run_picker("single", default="U5.TD---.W.TOFS.s--2.fc")
    rp.render_run_card(selected_run)

    if selected_run:
        overall = {m: u1.metric_overall(selected_run, m) for m in ur.METRICS}
        st.subheader("Scoreboard")
        rows = []
        for m, (name, _) in ur.METRICS.items():
            o = overall[m]
            rows.append({"Metric": name, "Mean ± 95%": _fmt_overall(o),
                         "Topics": None if "na" in o else o["n_topics"],
                         "Seeds": None if "na" in o else o["n_seeds"],
                         "Note": o.get("na", "")})
        board = pd.DataFrame(rows).astype({"Topics": "Int64", "Seeds": "Int64"})
        st.dataframe(board, hide_index=True, width="stretch",
                     column_config={"Mean ± 95%": st.column_config.TextColumn(help=MARGIN_HELP),
                                    "Topics": st.column_config.NumberColumn(help="Topics with a value (MAP^u: "
                                                                            "topics defined in at least one seed)"),
                                    "Seeds": st.column_config.NumberColumn(help="Per-seed results (1 = seed-"
                                                                           "independent for this metric)")})

        df_chart, _, all_topics, _ = u1.process_experiment_data([selected_run], {selected_run: [selected_run]})
        run_type = df_chart["Type"].iloc[0] if not df_chart.empty else selected_run
        tabs = st.tabs([label for _, label in ur.METRICS.values()])
        for tab, m in zip(tabs, ur.METRICS):
            name, label = ur.METRICS[m]
            with tab:
                if "na" in overall[m]:
                    st.info(f"{name} n/a: {overall[m]['na']}.")
                    continue
                if m in METRIC_DEFINITION:
                    st.caption(METRIC_DEFINITION[m])
                if m == "ndcg":
                    chart_df, topics, value_col = df_chart, all_topics, "nDCG"
                else:
                    chart_df = u1.metric_topic_df(selected_run, m).assign(Type=run_type)
                    topics, value_col = list(chart_df["Topic"]), "Value"
                with st.expander(f"📈 Topic Performance Chart ({label})", expanded=True):
                    if topics:
                        st.caption(seed_bar_help(m))
                        render_charts(chart_df, topics, sort_mode="topic_order", value_col=value_col,
                                      x_title=f"Mean {label} with 95% CI")
                        _missing_topics_caption(overall[m]["missing_topics"], m)
                    else:
                        st.warning("No topic data found for this experiment.")
                with st.expander(f"📊 Seed Variance per Topic ({label})", expanded=True):
                    _render_seed_variance(selected_run, m)

    # ── Retrieval Analysis ──
    if selected_run:
        r_dir = u1.resolve_run_folder_path(selected_run) or ""
        if r_dir and os.path.isfile(os.path.join(r_dir, "run.txt")):
            st.markdown("---")
            st.header("🔬 Retrieval Analysis")
            st.caption("Inspect the retrieved folders per topic alongside qrels grades for the selected run.")

            top_n_sel = st.selectbox("Top-N retrieved folders to show:", [5, 10, 15, 20], index=2, key="ret_top_n")

            folders_meta, _ = u2.load_metadata()
            ecf_data = u2.load_ecf_data()
            all_ecf_topics = {}
            if "ExperimentSets" in ecf_data:
                for es in ecf_data["ExperimentSets"]:
                    if "Topics" in es: all_ecf_topics.update(es["Topics"])

            if all_ecf_topics:
                render_retrieval_analysis(selected_run, r_dir, all_ecf_topics, folders_meta, top_n=top_n_sel)


def _render_two_run_scoreboard(sel_run_a, sel_run_b):
    rows, notes = [], []
    for m, (name, _) in ur.METRICS.items():
        oa, ob = u1.metric_overall(sel_run_a, m), u1.metric_overall(sel_run_b, m)
        row = {"Metric": name, "🟦 A (mean ± 95%)": _fmt_overall(oa), "🟧 B (mean ± 95%)": _fmt_overall(ob)}
        sig = u1.run_significance_test(sel_run_a, sel_run_b, m)
        if "error" in sig:
            row.update({"Δ (A − B)": "", "Relative to B": "", "p-value": "", "Verdict": "n/a",
                        "Topics A / = / B": "", "Seeds A / B better": ""})
            notes.append(f"{name}: {sig['error']}")
        else:
            if sig["n_seeds"]:
                seeds = f"{sig['seeds_a_better']} / {sig['seeds_b_better']} of {sig['n_seeds']}"
            else:
                seeds = "— (both seed-independent)"
            row.update({
                "Δ (A − B)": f"{sig['diff']:+.4f}",
                "Relative to B": "" if sig["rel_diff"] is None else f"{sig['rel_diff'] * 100:+.1f}%",
                "p-value": sig["p_text"],
                "Verdict": ("✅ " if sig["significant"] else "➖ ") + sig["verdict"],
                "Topics A / = / B": f"{sig['topics_a_better']} / {sig['topics_equal']} / {sig['topics_b_better']} "
                                    f"(of {sig['n_topics']})",
                "Seeds A / B better": seeds,
            })
            if sig.get("warning"):
                notes.append(f"{name}: {sig['warning']}")
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "🟦 A (mean ± 95%)": st.column_config.TextColumn(help=MARGIN_HELP),
        "🟧 B (mean ± 95%)": st.column_config.TextColumn(help=MARGIN_HELP),
        "Δ (A − B)": st.column_config.TextColumn(help="Difference of the means over the topics (and seeds) the "
                                                       "test pairs."),
        "p-value": st.column_config.TextColumn(help=TEST_HELP),
        "Topics A / = / B": st.column_config.TextColumn(
            help=f"Topics where A is better / equal / B is better. Equal: the two topic values differ by at most "
                 f"{us.EQUAL_TOL}."),
        "Seeds A / B better": st.column_config.TextColumn(help=ur.SEED_INDEPENDENCE_RULE),
    })
    for n in notes:
        st.caption(f"⚠️ {n}")
    st.caption(TEST_CAPTION)


def _render_topic_separation(df_run_a, df_run_b, value_col, label):
    st.caption("Topics grouped by the size of the relative difference: **A better by at least 10%**, "
               "**within ±10%**, and **A worse by at least 10%**. These counts differ from the significance "
               "test's topic counts above, which count any difference.")
    categories = u1.categorize_topics_comparison(df_run_a, df_run_b, value_col=value_col)
    df_better = categories['better']; df_equal = categories['equal']; df_worse = categories['worse']
    total_topics = len(df_better) + len(df_equal) + len(df_worse)
    col_b, col_e, col_w = st.columns(3)
    with col_b:
        pct_b = (len(df_better) / total_topics * 100) if total_topics else 0.0
        st.metric("🟢 A better than B by at least 10%", f"{len(df_better)} topics ({pct_b:.1f}%)")
    with col_e:
        pct_e = (len(df_equal) / total_topics * 100) if total_topics else 0.0
        st.metric("🟡 A and B within ±10%", f"{len(df_equal)} topics ({pct_e:.1f}%)")
    with col_w:
        pct_w = (len(df_worse) / total_topics * 100) if total_topics else 0.0
        st.metric("🔴 A worse than B by at least 10%", f"{len(df_worse)} topics ({pct_w:.1f}%)")

    tab_better, tab_equal, tab_worse = st.tabs([
        f"🟢 A better by ≥ 10% ({len(df_better)})",
        f"🟡 Within ±10% ({len(df_equal)})",
        f"🔴 A worse by ≥ 10% ({len(df_worse)})"
    ])

    def _fmt_sep(df_cat):
        if df_cat.empty: return pd.DataFrame()
        res = df_cat.copy()
        res[f'Experiment A {label}'] = res['nDCG_A'].apply(lambda x: f"{x:.4f}")
        res[f'Experiment B {label}'] = res['nDCG_B'].apply(lambda x: f"{x:.4f}")
        res['Delta (A - B)'] = res['Diff'].apply(lambda x: f"{x:+.4f}")
        res['% Difference'] = res['Pct_Diff'].apply(lambda x: f"{x * 100:+.2f}%")
        return res[['Topic Label', f'Experiment A {label}', f'Experiment B {label}', 'Delta (A - B)', '% Difference']]

    with tab_better:
        if not df_better.empty: st.dataframe(_fmt_sep(df_better), width="stretch", hide_index=True)
        else: st.info("No topics where Run A is at least 10% better than Run B.")
    with tab_equal:
        if not df_equal.empty: st.dataframe(_fmt_sep(df_equal), width="stretch", hide_index=True)
        else: st.info("No topics where Run A is within ±10% of Run B.")
    with tab_worse:
        if not df_worse.empty: st.dataframe(_fmt_sep(df_worse), width="stretch", hide_index=True)
        else: st.info("No topics where Run A is at least 10% worse than Run B.")


def run_two_experiment_ui():
    """Screen 2: Direct Two-Experiment Overlay Comparison"""
    st.title("⚔️ Two-Experiment Viewer")
    st.caption("Directly compare two experiments on nDCG@5, MAP@20 and MAP^u, with a significance test per metric "
               "and topic separation analysis.")

    st.subheader("🟦 Experiment A Selection")
    sel_run_a = rp.run_picker("cmp_a", default="U5.TD---.W.TOGS.s--2.gc")
    rp.render_run_card(sel_run_a)

    st.subheader("🟧 Experiment B Selection")
    sel_run_b = rp.run_picker("cmp_b", default="U5.TD---.W.TOFS.s--2.fc")
    rp.render_run_card(sel_run_b)

    if sel_run_a and sel_run_b:
        st.subheader("Scoreboard")
        _render_two_run_scoreboard(sel_run_a, sel_run_b)

        tabs = st.tabs([label for _, label in ur.METRICS.values()])
        for tab, m in zip(tabs, ur.METRICS):
            name, label = ur.METRICS[m]
            with tab:
                na = [(w, ur.metric_na_reason(r, m)) for w, r in (("A", sel_run_a), ("B", sel_run_b))]
                na = [(w, why) for w, why in na if why]
                if na:
                    for w, why in na:
                        st.info(f"{name} n/a for run {w}: {why}.")
                    continue
                if m in METRIC_DEFINITION:
                    st.caption(METRIC_DEFINITION[m])
                if m == "ndcg":
                    df_run_a = u1.get_single_run_topic_chart_dataset(sel_run_a)
                    df_run_b = u1.get_single_run_topic_chart_dataset(sel_run_b)
                    value_col = "nDCG"
                else:
                    df_run_a, df_run_b = u1.metric_topic_df(sel_run_a, m), u1.metric_topic_df(sel_run_b, m)
                    value_col = "Value"

                with st.expander(f"📊 Topic Performance Overlay Chart ({label})", expanded=True):
                    st.caption(seed_bar_help(m))
                    render_two_run_comparison_chart(df_run_a, df_run_b, sel_run_a, sel_run_b, sort_mode="topic_order",
                                                    value_col=value_col, x_title=f"Mean {label} with 95% CI")
                    ta, tb = set(df_run_a["Topic"]), set(df_run_b["Topic"])
                    order = lambda ts: [t for t in ur.TOPIC_KEYS if t in ts]
                    _missing_topics_caption(order(set(ur.TOPIC_KEYS) - ta - tb), m,
                                            {"A": order(ta - tb), "B": order(tb - ta)})

                with st.expander(f"🎯 Topic Separation Analysis ({label}, Experiment A vs Experiment B)",
                                 expanded=True):
                    _render_topic_separation(df_run_a, df_run_b, value_col, label)


# ============================================================
# LLM EXPERIMENTS PAGE (reports/web_app_llm_plan.md, Phase 4)
# ============================================================

@st.cache_data(show_spinner="Indexing documents…")
def _items_lookup():
    """{doc id: (title, summary, folder id)} from the app's items loader."""
    df = _load_items_df()
    return {r.doc_id: (r.title, r.summary, r.folder_id) for r in df[["doc_id", "title", "summary", "folder_id"]].itertuples()}


def _doc_text(doc_id):
    """'title - summary', the evidence / rerank document text."""
    title, summary, _ = _items_lookup().get(doc_id, ("", "", ""))
    parts = [p.strip() for p in (title, summary) if isinstance(p, str) and p.strip() and p.strip().lower() != "nan"]
    return " - ".join(parts)


def _blockquote(text):
    return "\n".join("> " + line if line.strip() else ">" for line in text.splitlines())


def _render_signature(sig, name):
    st.markdown(_blockquote(sig["instructions"]))
    rows = [{"Field": f, "Role": "input", "Description": d or "—"} for f, d in sig["inputs"]]
    rows += [{"Field": f, "Role": "output", "Description": d or "—"} for f, d in sig["outputs"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if name == "PredictFiling":
        codes = ul.code_list()
        with st.expander(f"code_list input: {len(codes)} codes"):
            st.code("\n".join(codes), language=None)
    elif name == "PredictFilingHandbook":
        lines = ul.handbook_code_list()
        n_entry = sum("]: " in l for l in lines)
        with st.expander(f"code_list input: {len(lines)} lines, {n_entry} with a handbook entry"):
            st.code("\n".join(lines), language=None, wrap_lines=True)


def _render_prompt_spec(spec):
    kind, _, arg = spec.partition(":")
    if kind == "sig":
        _render_signature(ul.load_signature(arg), arg)
    elif kind == "d2q" or spec == "d2q":
        n = ul.load_luna_json("d2q/folder_label_augmentation/2_folder_context/folders.json").get("n_topics")
        st.caption(f"`search_topics` asks for exactly N = {n} topics (`d2q/…/folders.json` → `n_topics`).")
        _render_signature(ul.load_signature("Doc2QueryFolder", n), "Doc2QueryFolder")
    elif kind == "program":
        arm, _, split = arg.rpartition("_")
        st.markdown(_blockquote(ul.load_program_instruction(arm, split)))
        sig = ul.PROGRAM_SIGNATURE.get(arm, "")
        if split == "hw":
            st.caption(f"`programs/{arg}.txt`: the hand-written instruction (the docstring of `{sig}`).")
        else:
            st.caption(f"`programs/{arg}.txt`. Input and output fields are those of `{sig}`.")
    elif kind == "web":
        st.code(ul.web_prompt(arg), language=None, wrap_lines=True)
        st.caption(f"`generation/web_notes.py` → `{arg}`; `{{ctx}}` is the collection context.")


def _render_prompt_groups(groups):
    if not groups:
        st.info("No LLM call.")
        return
    for title, items in groups:
        st.markdown(f"**{title}**")
        if len(items) == 1:
            st.caption(items[0][0])
            _render_prompt_spec(items[0][1])
        else:
            cols = st.columns(len(items))
            for col, (col_title, spec) in zip(cols, items):
                with col:
                    st.markdown(f"*{col_title}*")
                    _render_prompt_spec(spec)


def _render_parsed_folder(parsed):
    if not parsed:
        st.write("—")
        return
    if parsed.get("core_themes"):
        st.markdown(f"**core_themes:** {parsed['core_themes']}")
    if parsed.get("related_concepts"):
        st.markdown(f"**related_concepts:** {', '.join(parsed['related_concepts'])}")


def _invalid_warning(entry, what="label"):
    if entry is not None and not entry.get("valid"):
        st.warning(f"Invalid generation: the runner used the plain {what} for this item.")


def _render_folder_fields(fields):
    if not fields:
        return
    rows = [{"Field": k, "Value": "None" if v is None else str(v)} for k, v in fields.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def _folder_options():
    meta = ul.load_folders_meta()
    return sorted(meta), meta


@st.cache_data
def _relevant_folders():
    return {f for grades in u3.load_folder_qrels().values() for f, g in grades.items() if g >= 1}


def _default_folders(seed_file):
    """(own-evidence folder, borrowed-evidence folder), both with a qrel ≥ 1, from a FLEV seed file."""
    folders = ul.load_luna_json(seed_file).get("folders", {})
    rel = _relevant_folders()
    own = [f for f, e in sorted(folders.items()) if f in rel and e.get("evidence_source") == "own"]
    borrowed = [f for f, e in sorted(folders.items()) if f in rel and e.get("evidence_source") not in (None, "own")]
    return (own[0] if own else None), (borrowed[0] if borrowed else None)


def _folder_picker(key):
    ids, meta = _folder_options()
    k = f"llm_folder_{key}"
    if k not in st.session_state:
        own, _ = _default_folders("hw/folder_label_augmentation_with_evidence/2_folder_context/seed_42.json")
        st.session_state[k] = own or ids[0]
    return st.selectbox("Folder", ids, key=k, format_func=lambda f: f"{f} — {meta.get(f, {}).get('label', '')}")


def _topic_picker(key, qt_default="TD-"):
    topics = ul.load_topics()
    ids = list(topics)
    c1, c2 = st.columns([4, 2])
    with c1:
        tid = st.selectbox("Topic", ids, key=f"llm_topic_{key}",
                           format_func=lambda t: f"T{int(t[-5:])}: {topics[t].get('TITLE', '')}")
    with c2:
        qf = st.radio("QF", list(ul.QT_FILE), index=list(ul.QT_FILE).index(qt_default), horizontal=True,
                      key=f"llm_qf_{key}")
    return tid, ul.QT_FILE[qf]


def _seed_picker(key, data):
    """(seed, sampling, file) for a per-seed strategy. Only seeds whose description file is present are offered
    (a copy of the repo may ship some seeds only). seed is None when no file is present."""
    c1, c2 = st.columns([2, 2])
    sampling = "uniform"
    if "template_uneven" in data:
        with c2:
            sampling = st.radio("Sampling", ["uniform", "uneven"], horizontal=True, key=f"llm_sampling_{key}",
                                help="uneven = evidence drawn from the uneven sample (2_folder_context_uneven/)")
    tmpl = data["template_uneven"] if sampling == "uneven" else data["template"]
    seeds = [s for s in ul.SEEDS if ul.luna_exists(tmpl.format(seed=s))]
    if not seeds:
        st.info(f"No {sampling}-sample description files in this copy (`data/llm_calls_luna/{tmpl.format(seed='<s>')}`). "
                "See README_DATA.md to download them.")
        return None, sampling, None
    with c1:
        seed = st.selectbox(f"Seed ({len(seeds)} of {len(ul.SEEDS)} available)", seeds,
                            index=seeds.index(42) if 42 in seeds else 0, key=f"llm_seed_{key}_{sampling}")
    return seed, sampling, tmpl.format(seed=seed)


def _render_web_notes(notes_file, key):
    notes = ul.load_luna_json(notes_file).get(key) if key else None
    with st.expander("Web notes given to the model", expanded=False):
        if not notes:
            st.write("No notes for this item.")
            return
        st.write(notes.get("notes") or "—")
        st.caption(f"status: {notes.get('status')}" + (f", dropped: {notes.get('drop_reason')}" if notes.get("drop_reason") else ""))
        if notes.get("sources"):
            st.caption("Sources: " + " · ".join(notes["sources"][:8]))


def _render_folder_example(strat, key):
    if strat.example == "none":
        st.info("No LLM call: the folder-label field keeps the catalogue text.")
        return
    fid = _folder_picker(key)
    data = strat.data

    if strat.example == "folder":
        entry = ul.load_luna_json(data["path"]).get("folders", {}).get(fid)
        _folder_io(entry, fid)
        if data.get("notes") and entry:
            _render_web_notes(data["notes"], entry.get("web_label") or (entry.get("fields") or {}).get("folder_label"))
    elif strat.example == "folder_seed":
        seed, sampling, path = _seed_picker(key, data)
        if seed is None:
            return
        entry = ul.load_luna_json(path).get("folders", {}).get(fid)
        if entry and entry.get("evidence_source"):
            src = entry["evidence_source"]
            st.markdown(f"**Evidence:** `{src}`" + ("" if src == "own" else " — borrowed: these documents are NOT in this folder"))
            docs = entry.get("evidence_docnos") or []
            if docs:
                with st.expander(f"Evidence documents ({len(docs)})", expanded=True):
                    for d in docs:
                        st.markdown(f"- `{d}` {_doc_text(d)}")
        if entry and entry.get("own_only_source"):
            st.markdown(f"**Text taken from:** `{entry['own_only_source']}`")
        _folder_io(entry, fid)
        if data.get("notes") and entry:
            _render_web_notes(data["notes"], entry.get("web_label") or (entry.get("fields") or {}).get("folder_label"))
        st.caption(f"File: `data/llm_calls_luna/{path}`")
    elif strat.example == "folder_cv":
        cols = st.columns(2)
        splits = ul.folds().get("splits", {})
        for col, (split, path) in zip(cols, data["templates"].items()):
            with col:
                apply_to = splits.get(split, {}).get("apply_to", [])
                st.markdown(f"**Program {split}** — searched by {len(apply_to)} topics: "
                            + ", ".join(f"T{int(t[-5:])}" for t in apply_to))
                entry = ul.load_luna_json(path).get("folders", {}).get(fid)
                _folder_io(entry, fid, show_input=(split == "A"))
    elif strat.example == "d2q":
        raw = ul.load_luna_json(data["raw"]).get("folders", {}).get(fid)
        if raw is None:
            st.info("No Doc2Query answer for this folder.")
            return
        _invalid_warning(raw)
        st.markdown("**Input**")
        _render_folder_fields(raw.get("fields"))
        st.markdown("**LLM output**")
        d2q = raw.get("d2q") or {}
        facets, topics, tf = d2q.get("facets", []), d2q.get("search_topics", []), d2q.get("topic_facets", [])
        for i, facet in enumerate(facets, 1):
            under = [t for t, f in zip(topics, tf) if f == i]
            st.markdown(f"**{i}. {facet}** — " + "; ".join(under))
        st.markdown(f"**keywords:** {', '.join(d2q.get('keywords', []))}")


def _folder_io(entry, fid, show_input=True):
    if entry is None:
        st.info("No description for this folder.")
        return
    _invalid_warning(entry)
    if show_input:
        st.markdown("**Input**")
        _render_folder_fields(entry.get("fields"))
    st.markdown("**LLM output**")
    _render_parsed_folder(entry.get("parsed"))


def _render_query_arm_output(entry, column):
    hip_docs = (entry.get("documents") or {}) if entry else {}
    hip_fl = (entry.get("folder_label") or {}) if entry else {}
    ct = (entry.get("core_themes") or {}) if entry else {}
    if column in ("DOC", "DOCFL"):
        st.markdown("**HypotheticalDocuments →** " + (f"`{hip_docs.get('program')}`" if hip_docs.get("program") else ""))
        _invalid_warning(hip_docs, "query")
        p = hip_docs.get("parsed") or {}
        for i in (1, 2, 3):
            if p.get(f"doc_{i}"):
                st.markdown(f"{i}. {p[f'doc_{i}']}")
    if column in ("FL", "DOCFL"):
        st.markdown("**PredictFiling →** " + (f"`{hip_fl.get('program')}`" if hip_fl.get("program") else ""))
        _invalid_warning(hip_fl, "query")
        p = hip_fl.get("parsed") or {}
        for code, label in zip(p.get("snc_codes", []), p.get("label_text", [])):
            st.markdown(f"- `{code}` → {label}")
        st.markdown(f"**subject_terms:** {', '.join(p.get('subject_terms', []))}")
    if column == "CT":
        st.markdown("**CoreThemes →** " + (f"`{ct.get('program')}`" if ct.get("program") else ""))
        _invalid_warning(ct, "query")
        _render_parsed_folder(ct.get("parsed"))


def _program_note(program):
    if not program or "_" not in program:
        return ""
    split = program.rsplit("_", 1)[1]
    if split in ("A", "B"):
        return f"written by `{program}`, trained on fold {split} topics (this topic is in the other fold)"
    if split == "ALL":
        return f"written by `{program}`, trained on all 45 topics"
    return f"written by `{program}`"


def _render_query_example(strat, key):
    tid, qt = _topic_picker(key)
    topic = ul.load_topics()[tid]
    data = strat.data
    if strat.slot == "column":
        column, qset = strat.code, "hw"
    else:
        qset = data["set"]
        cols = {"web": ["CT"], "handbook": ["FL", "DOCFL"]}.get(qset, ["DOC", "FL", "DOCFL", "CT"])
        used = reg.used_values("column", ur.scan_runs())
        cols = [c for c in cols if c in used] or cols
        column = st.radio("Query text", cols, horizontal=True, key=f"llm_col_{key}",
                          index=len(cols) - 1, format_func=lambda c: f"{reg.COLUMN[c]} ({reg.name_code('column', c)})")
    hip_file, ct_file = ul.query_files(qset, qt)
    hip = ul.load_luna_json(hip_file).get("topics", {}).get(tid) if column in ("DOC", "FL", "DOCFL") else None
    ct = ul.load_luna_json(ct_file).get("topics", {}).get(tid) if column == "CT" else None

    st.markdown("**Input** (information_need, one topic field per line)")
    st.code("\n".join(topic.get(f, "") for f in ul.QUERY_TYPE_FIELDS[qt] if topic.get(f)), language=None, wrap_lines=True)
    if column != "BASE":
        st.markdown("**LLM output**")
        entry = hip if column in ("DOC", "FL", "DOCFL") else ct
        if entry is None:
            st.info(f"No `{qset}` entry for this topic.")
        else:
            if strat.example == "query_cv":
                arm = entry.get("core_themes") if column == "CT" else entry.get("documents") or entry.get("folder_label")
                note = _program_note((arm or {}).get("program"))
                if note:
                    st.caption(note + f"; folds.json applies program {ul.fold_of_topic(tid)} to this topic.")
            _render_query_arm_output(entry, column)
            if qset == "handbook" and column in ("FL", "DOCFL"):
                _render_handbook_lines(entry, tid, qt)
        if data.get("notes"):
            _render_web_notes(data["notes"], f"{tid}|{qt}")


def _render_handbook_lines(entry, tid, qt):
    """QHB: the code lines the model read for the codes it chose, and what hw's FL chose for the same topic."""
    chosen = ((entry.get("folder_label") or {}).get("parsed") or {}).get("snc_codes", [])
    lines = {l.split(" | ")[0]: l for l in ul.handbook_code_list()}
    with st.expander("Handbook lines of the chosen codes", expanded=True):
        for code in chosen:
            st.markdown(f"- {lines.get(code, code)}")
    hw_file, _ = ul.query_files("hw", qt)
    hw = (((ul.load_luna_json(hw_file).get("topics", {}).get(tid) or {}).get("folder_label") or {})
          .get("parsed") or {}).get("snc_codes", [])
    if hw:
        same = set(hw) & set(chosen)
        st.caption(f"FL (hw, catalogue meanings only) chose {', '.join(f'`{c}`' for c in hw)}: "
                   f"{len(same)} of them in common.")


def _render_rerank_example(key):
    runs = ur.scan_runs()
    rrn = sorted((n for n, i in runs.items() if i.slots.get("reranker") == "RRN"), key=lambda n: (
        ur.load_info_json(n).get("pick", 99), n))
    c1, c2 = st.columns([4, 1])
    with c1:
        name = st.selectbox("Reranked run", rrn, key=f"llm_rrn_{key}",
                            format_func=lambda n: f"pick {ur.load_info_json(n).get('pick')} — {n}")
    info = ur.load_info_json(name)
    first = info.get("first_stage")
    first_path = ur.run_path(first) if first else None
    st.caption(f"First stage: `{first}` · prompt: `{info.get('signature')}` · documents per candidate: "
               f"{info.get('documents_per_candidate')} · reasoning: {info.get('reasoning_effort')}")
    if not first_path:
        st.warning("First-stage run not found.")
        return
    # Per-seed rankings present for both stages (a copy of the repo may ship some seeds only). A seed-independent
    # run (ALLFL first stage) has a single AllFolderLabel ranking instead.
    rr_runs = os.path.join(ur.run_path(name), "runs")
    if os.path.isfile(os.path.join(rr_runs, "AllFolderLabel.tsv")):
        stems = ["AllFolderLabel"]
    else:
        stems = [f"Random{s}" for s in ul.SEEDS
                 if os.path.isfile(os.path.join(first_path, "runs", f"Random{s}.tsv"))
                 and os.path.isfile(os.path.join(rr_runs, f"Random{s}.tsv"))]
    if not stems:
        st.info("No per-seed rankings (`runs/Random<s>.tsv`) for this run in this copy. See README_DATA.md to "
                "download them.")
        return
    with c2:
        stem = st.selectbox(f"Seed ({len(stems)}/{len(ul.SEEDS)})" if stems[0] != "AllFolderLabel" else "Seed",
                            stems, index=stems.index("Random42") if "Random42" in stems else 0,
                            key=f"llm_rrn_seed_{key}",
                            format_func=lambda x: "seed-independent (ALLFL)" if x == "AllFolderLabel" else x[6:])
    seed = int(stem[6:]) if stem.startswith("Random") else None
    topics = ul.load_topics()
    tid = st.selectbox("Topic", list(topics), key=f"llm_rrn_topic_{key}",
                       format_func=lambda t: f"T{int(t[-5:])}: {topics[t].get('TITLE', '')}")
    first_file = os.path.join(first_path, "runs", f"{stem}.tsv")
    if not os.path.isfile(first_file):                       # seed-independent first stage
        first_file = os.path.join(first_path, "runs", "AllFolderLabel.tsv")
    before = ul.read_ranking_tsv(first_file, tid)
    after = ul.read_ranking_tsv(os.path.join(rr_runs, f"{stem}.tsv"), tid)
    raw = ul.load_luna_json(f"rerank/{name}/{stem}.json").get(tid, {})
    qrels = u3.load_folder_qrels().get(tid, {})
    meta = ul.load_folders_meta()
    first_rank = {f: r for r, f, _ in before}

    def table(rows, with_change):
        out = []
        for r, f, _ in rows:
            row = {"Rank": r, "Folder": f, "Label": meta.get(f, {}).get("label", ""),
                   "Grade": u3.grade_badge(qrels.get(f, 0))}
            if with_change:
                old = first_rank.get(f)
                row["Change"] = "new" if old is None else ("=" if old == r else (f"↑{old - r}" if old > r else f"↓{r - old}"))
            out.append(row)
        return pd.DataFrame(out)

    ca, cb = st.columns(2)
    with ca:
        st.markdown("**First stage (top 20)**")
        st.dataframe(table(before, False), hide_index=True, width="stretch")
    with cb:
        st.markdown("**After LLM rerank**")
        st.dataframe(table(after, True), hide_index=True, width="stretch")
    if raw:
        st.caption(f"Model answer (candidate numbers, best first): {raw.get('order')} · valid: {raw.get('valid')} · "
                   f"repaired: {raw.get('repaired')}")
        if raw.get("repaired"):
            st.warning("The model's order was not a permutation; it was repaired (repeats dropped, missing "
                       "candidates appended in first-stage order).")

    docs_by_folder = None
    if info.get("documents_per_candidate") and seed is not None:
        docs_by_folder = {}
        lookup = _items_lookup()
        for d in ul.sampled_doc_ids(seed):
            text = _doc_text(d)
            fid = lookup.get(d, ("", "", ""))[2]
            if text and fid:
                docs_by_folder.setdefault(fid, []).append(text)
    lines = [ul.rerank_candidate_line(n, f, None if docs_by_folder is None else docs_by_folder.get(f, []),
                                      docs_per_candidate=info.get("documents_per_candidate") or 3)
             for n, (_, f, _) in enumerate(before, 1)]
    st.markdown("**What the model saw**")
    st.code("information_need:\n" + "\n".join(topics[tid].get(f, "") for f in
            ul.QUERY_TYPE_FIELDS[ul.QT_FILE[first.split('.')[1][:3]]] if topics[tid].get(f)), language=None, wrap_lines=True)
    if lines:
        shown = [f"{f}  {line}" for (_, f, _), line in zip(before, lines)]
        st.code(shown[0], language=None, wrap_lines=True)
        with st.expander(f"All {len(shown)} candidates"):
            st.code("\n".join(shown), language=None, wrap_lines=True)
        st.caption("The folder id on the left matches the tables above; the model saw only the text after it.")


@st.fragment
def _render_strategy(strat, expanded):
    with st.expander(f"**`{reg.name_code(strat.slot, strat.code) or strat.code}`** — {strat.name}", expanded=expanded):
        st.markdown("**How it works:**\n" + "\n".join(f"- {h}" for h in strat.how))
        for note in strat.notes:
            st.caption(note)
        st.markdown("#### Prompt")
        _render_prompt_groups(strat.prompt)
        st.markdown("#### Real example")
        key = f"{strat.slot}_{strat.code}"
        try:
            if strat.example in ("folder", "folder_seed", "folder_cv", "d2q") or (strat.example == "none" and strat.slot == "table"):
                _render_folder_example(strat, key)
            elif strat.example in ("query", "query_cv"):
                _render_query_example(strat, key)
            elif strat.example == "rerank":
                _render_rerank_example(key)
            else:
                st.info("No example: see the notes above.")
        except Exception as exc:                                  # an example must never break the page
            st.error(f"Could not render the example: {exc}")


def run_llm_experiments_ui():
    st.title("🤖 LLM Experiments")
    st.markdown(
        "Every LLM experiment adds LLM text in one of two places. The **folder text** is added to the folder label, "
        "in the sampled documents and in the folder label search (ALLFL). The **query text** is added to the query "
        "sent to the rankers. In the **reranked** runs, the LLM also reorders the first stage's top 20 folders.\n\n"
        "All text was written by GPT-6-luna through DSPy and is stored in `data/llm_calls_luna/`. The prompts "
        "and examples below are read from the code and those files when the page loads. A run name encodes "
        "which texts it used:")
    st.code(reg.RUN_NAME_EXAMPLE, language=None)
    st.markdown(reg.RUN_NAME_GUIDE)
    with st.expander("Collection context (an input of every prompt)"):
        st.code(ul.collection_context(), language=None, wrap_lines=True)

    missing = reg.check_registry(ur.scan_runs())
    if missing:
        st.error(f"Slot values with no registry entry (llm_registry.py): {', '.join(missing)}")

    # Query text: what is added (4th character of element 2) and who wrote the prompt (5th).
    runs = ur.scan_runs()
    tab_sections = [
        ("📁 Folder texts", [(None, "table")]),
        ("🔎 Query texts", [("What the LLM adds to the query", "column"),
                            ("Who wrote the query text (prompts)", "query_set")]),
    ]
    if reg.strategies_for("reranker", runs):
        tab_sections.append(("🔁 Reranking", [(None, "reranker")]))
    tabs = st.tabs([title for title, _ in tab_sections])
    for tab, (_, sections) in zip(tabs, tab_sections):
        with tab:
            for j, (heading, slot) in enumerate(sections):
                if heading:
                    st.markdown(f"### {heading}")
                for i, strat in enumerate(reg.strategies_for(slot, runs)):
                    _render_strategy(strat, expanded=(i == 0 and j == 0))


# ============================================================
# DATA OVERVIEW UI
# ============================================================

def run_data_overview_ui():
    st.title("📦 Collection Viewer — SUSHI Collection")

    folders_df = _load_folders_df()
    items_df = _load_items_df()
    _, folder_doc_counts = _build_folder_doc_index(items_df)
    folders_df["doc_count"] = folders_df["folder_id"].map(folder_doc_counts).fillna(0).astype(int)

    # ── SECTION 1: Overview Metrics ──────────────────────────────────
    st.markdown("## 📊 Collection Statistics")
    n_folders = len(folders_df); n_docs = len(items_df)
    n_boxes = folders_df["box"].nunique(); n_snc_distinct = folders_df["snc_3level"].nunique()
    n_snc_primary = folders_df["snc_primary"].nunique()

    c3, c1, c2 = st.columns(3)
    c3.metric("📦 Total Boxes", f"{n_boxes:,}"); c1.metric("📁 Total Folders", f"{n_folders:,}"); c2.metric("📄 Total Documents", f"{n_docs:,}")
    c4, c5 = st.columns(2)
    c4.metric("🏷️ Distinct 3-level SNCs", f"{n_snc_distinct}"); c5.metric("🏷️ 1-Level SNC Codes", f"{n_snc_primary}")

    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### Documents per Folder")
        fig = px.histogram(folders_df, x="doc_count", nbins=50, color_discrete_sequence=[_DA_COLORS["primary"]],
            labels={"doc_count": "Documents", "count": "Folders"})
        st.plotly_chart(_apply_light_theme(fig, 350), width="stretch")
    with col_b:
        st.markdown("### Folders per Box")
        fpb = folders_df.groupby("box").size().reset_index(name="folder_count")
        fig = px.histogram(fpb, x="folder_count", nbins=30, color_discrete_sequence=[_DA_COLORS["primary"]],
            labels={"folder_count": "Folders", "count": "Boxes"})
        st.plotly_chart(_apply_light_theme(fig, 350), width="stretch")

    st.markdown("### 1-Level SNC Code — Folder & Document Counts")
    primary_stats = folders_df.groupby("snc_primary").agg(
        folder_count=("folder_id","count"), total_docs=("doc_count","sum")
    ).reset_index().sort_values("folder_count", ascending=False)
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Folders per 1-Level SNC","Documents per 1-Level SNC"), shared_yaxes=True)
    fig.add_trace(go.Bar(y=primary_stats["snc_primary"], x=primary_stats["folder_count"], orientation="h",
        marker_color=_DA_COLORS["primary"], name="Folders"), row=1, col=1)
    fig.add_trace(go.Bar(y=primary_stats["snc_primary"], x=primary_stats["total_docs"], orientation="h",
        marker_color="#2563EB", name="Documents"), row=1, col=2)
    fig = _apply_light_theme(fig, max(400, len(primary_stats) * 22))
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, width="stretch")

    # ── SECTION 2: SNC Distribution ──────────────────────────────────
    st.markdown("---")
    st.markdown("## 🏷️ SNC Distribution")

    # Build count maps used across tabs
    snc3_count_map = folders_df.groupby("snc_3level").size().to_dict()
    snc2_count_map = folders_df.groupby("snc_2level").size().to_dict()
    snc1_count_map = folders_df.groupby("snc_primary").size().to_dict()

    tab_3l, tab_2l, tab_1l, tab_deepdive = st.tabs([
        "3-Level SNC", "2-Level SNC", "1-Level SNC", "🔎 SNC Deep Dive"
    ])

    with tab_3l:
        snc3 = folders_df.groupby("snc_3level").agg(
            folder_count=("folder_id","count"), total_docs=("doc_count","sum")
        ).reset_index().sort_values("folder_count", ascending=False)
        st.metric("Distinct 3-Level SNCs", len(snc3))
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Top-10 by Folder Count")
            top10 = snc3.head(10).copy()
            st.dataframe(top10[["snc_3level","folder_count","total_docs"]].rename(
                columns={"snc_3level":"SNC","folder_count":"Folders","total_docs":"Documents"}),
                width="stretch", hide_index=True)
        with c2:
            st.markdown("#### Bottom-10 by Folder Count")
            bot10 = snc3.tail(10).copy()
            st.dataframe(bot10[["snc_3level","folder_count","total_docs"]].rename(
                columns={"snc_3level":"SNC","folder_count":"Folders","total_docs":"Documents"}),
                width="stretch", hide_index=True)
        fig = px.histogram(snc3, x="folder_count", nbins=40, color_discrete_sequence=[_DA_COLORS["primary"]],
            labels={"folder_count":"Folders","count":"SNCs"}, title="Histogram: Folders per SNC (3-Level)")
        st.plotly_chart(_apply_light_theme(fig), width="stretch")
        st.markdown("#### Top 40 SNCs (3-Level) by Folder Count")
        fig_top40 = px.bar(snc3.head(40), x="snc_3level", y="folder_count",
            color_discrete_sequence=[_DA_COLORS["primary"]],
            labels={"snc_3level":"SNC (3-Level)","folder_count":"Folders"},
            title="Top 40 SNCs (3-Level)")
        fig_top40.update_xaxes(tickangle=45)
        st.plotly_chart(_apply_light_theme(fig_top40, 450), width="stretch")
        with st.expander("All SNCs — Complete Table"):
            st.dataframe(snc3.rename(columns={"snc_3level":"SNC","folder_count":"Folders","total_docs":"Documents"}),
                width="stretch", hide_index=True, height=400)

    with tab_2l:
        snc2 = folders_df.groupby("snc_2level").agg(
            folder_count=("folder_id","count"), total_docs=("doc_count","sum")
        ).reset_index().sort_values("folder_count", ascending=False)
        st.metric("Distinct 2-Level SNCs", len(snc2))
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Top-10 by Folder Count")
            st.dataframe(snc2.head(10).rename(columns={"snc_2level":"SNC","folder_count":"Folders","total_docs":"Documents"}),
                width="stretch", hide_index=True)
        with c2:
            st.markdown("#### Bottom-10 by Folder Count")
            st.dataframe(snc2.tail(10).rename(columns={"snc_2level":"SNC","folder_count":"Folders","total_docs":"Documents"}),
                width="stretch", hide_index=True)
        fig = px.histogram(snc2, x="folder_count", nbins=30, color_discrete_sequence=[_DA_COLORS["primary"]],
            labels={"folder_count":"Folders","count":"SNCs"}, title="Histogram: Folders per SNC (2-Level)")
        st.plotly_chart(_apply_light_theme(fig), width="stretch")
        fig_top40 = px.bar(snc2.head(40), x="snc_2level", y="folder_count",
            color_discrete_sequence=[_DA_COLORS["primary"]],
            labels={"snc_2level":"SNC (2-Level)","folder_count":"Folders"},
            title="Top 40 SNCs (2-Level)")
        fig_top40.update_xaxes(tickangle=45)
        st.plotly_chart(_apply_light_theme(fig_top40, 450), width="stretch")
        with st.expander("All SNCs — Complete Table"):
            st.dataframe(snc2.rename(columns={"snc_2level":"SNC","folder_count":"Folders","total_docs":"Documents"}),
                width="stretch", hide_index=True, height=400)

    with tab_1l:
        snc1 = folders_df.groupby("snc_primary").agg(
            folder_count=("folder_id","count"), total_docs=("doc_count","sum")
        ).reset_index().sort_values("folder_count", ascending=False)
        st.metric("Distinct 1-Level SNC Codes", len(snc1))
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Top-10 by Folder Count")
            st.dataframe(snc1.head(10).rename(columns={"snc_primary":"SNC","folder_count":"Folders","total_docs":"Documents"}),
                width="stretch", hide_index=True)
        with c2:
            st.markdown("#### Bottom-10 by Folder Count")
            st.dataframe(snc1.tail(10).rename(columns={"snc_primary":"SNC","folder_count":"Folders","total_docs":"Documents"}),
                width="stretch", hide_index=True)
        fig = px.histogram(snc1, x="folder_count", nbins=20, color_discrete_sequence=[_DA_COLORS["primary"]],
            labels={"folder_count":"Folders","count":"SNCs"}, title="Histogram: Folders per 1-Level SNC")
        st.plotly_chart(_apply_light_theme(fig), width="stretch")
        fig_top40 = px.bar(snc1, x="snc_primary", y="folder_count",
            color_discrete_sequence=[_DA_COLORS["primary"]],
            labels={"snc_primary":"1-Level SNC","folder_count":"Folders"},
            title="Folders per 1-Level SNC Code (All)")
        fig_top40.update_xaxes(tickangle=45)
        st.plotly_chart(_apply_light_theme(fig_top40, 450), width="stretch")
        with st.expander("All SNCs — Complete Table"):
            st.dataframe(snc1.rename(columns={"snc_primary":"SNC","folder_count":"Folders","total_docs":"Documents"}),
                width="stretch", hide_index=True, height=400)

    with tab_deepdive:
        snc_options = sorted(folders_df["snc_3level"].unique().tolist())
        snc_labels_map = folders_df.groupby("snc_3level")["label"].first().to_dict()
        # Dropdown: SNC — Label — Count of folders: N
        snc_display = [
            f"{s} — {snc_labels_map.get(s,'')} — Count of folders: {snc3_count_map.get(s,0)}"
            for s in snc_options
        ]
        sel_idx = st.selectbox("Select SNC Code (SNC - Folder Label - Number of folders with this SNC)", range(len(snc_options)), format_func=lambda i: snc_display[i],
            key="deepdive_snc_select")
        selected_snc = snc_options[sel_idx]

        snc_folders = folders_df[folders_df["snc_3level"] == selected_snc].copy()
        snc_folder_ids = set(snc_folders["folder_id"].tolist())
        snc_docs = items_df[items_df["folder_id"].isin(snc_folder_ids)]

        expanded = snc_folders["label_parent_expanded"].iloc[0] if len(snc_folders) > 0 else "N/A"
        st.markdown(f"## {selected_snc} — {expanded}")

        cc1, cc2, cc3, cc4 = st.columns(4)
        cc1.metric("📁 Folders", len(snc_folders)); cc2.metric("📄 Documents", len(snc_docs))
        cc3.metric("📦 Boxes", snc_folders["box"].nunique())
        cc4.metric("Avg Docs/Folder", f"{snc_folders['doc_count'].mean():.1f}" if len(snc_folders) > 0 else "0")

        dd_tab1, dd_tab2 = st.tabs(["📁 Folders & Docs", "📊 Keywords & Themes"])
        with dd_tab1:
            folder_display = snc_folders[["folder_id","box","label","date","endDate","doc_count"]].copy()
            folder_display = folder_display.sort_values("doc_count", ascending=False)
            st.dataframe(folder_display.rename(columns={"folder_id":"Folder ID","box":"Box","label":"Label","date":"Start","endDate":"End","doc_count":"Docs"}),
                width="stretch", hide_index=True, height=350)
            st.markdown("### Browse Folder Documents")
            folder_ids = snc_folders["folder_id"].tolist()
            folder_labels_map = snc_folders.set_index("folder_id")["label"].to_dict()
            sel_folder = st.selectbox("Select Folder (Folder ID - SNC - Folder Label)", folder_ids, format_func=lambda x: f"{x} — {folder_labels_map.get(x,'')}", key="deepdive_folder_select")
            if sel_folder:
                folder_docs_df = snc_docs[snc_docs["folder_id"] == sel_folder]
                st.markdown(f"**{len(folder_docs_df)} documents in this folder:**")
                for _, doc in folder_docs_df.iterrows():
                    with st.expander(f"📄 {doc['doc_id']} — {doc['title']}"):
                        if doc["has_summary"]: st.markdown(f"**Summary:** {doc['summary']}")
                        st.caption(f"Date: {doc['date']} | OCR Pages: {doc['ocr_pages']}")
        with dd_tab2:
            st.markdown("### Top Keywords from Documents Titles")
            title_kw = _extract_keywords(snc_docs["title"].dropna().tolist(), top_n=25)
            if title_kw:
                kw_df = pd.DataFrame(title_kw, columns=["Word","Count"])
                fig = px.bar(kw_df, x="Count", y="Word", orientation="h",
                    color_discrete_sequence=[_DA_COLORS["primary"]])
                fig.update_yaxes(autorange="reversed")
                st.plotly_chart(_apply_light_theme(fig, 500), width="stretch")
            st.markdown("### Top Keywords from Summaries")
            sum_kw = _extract_keywords(snc_docs["summary"].dropna().tolist(), top_n=25)
            if sum_kw:
                kw_df2 = pd.DataFrame(sum_kw, columns=["Word","Count"])
                fig2 = px.bar(kw_df2, x="Count", y="Word", orientation="h",
                    color_discrete_sequence=[_DA_COLORS["primary"]])
                fig2.update_yaxes(autorange="reversed")
                st.plotly_chart(_apply_light_theme(fig2, 500), width="stretch")

    # ── SECTION 3: Document Analysis ─────────────────────────────────
    st.markdown("---")
    st.markdown("## 📄 Document Analysis")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Documents", f"{len(items_df):,}"); col2.metric("With Titles", f"{items_df['has_title'].sum():,}")
    col3.metric("With Summaries", f"{items_df['has_summary'].sum():,}"); col4.metric("Avg OCR Pages", f"{items_df['ocr_pages'].mean():.1f}")

    doc_tab1, doc_tab2, doc_tab3 = st.tabs(["📊 Statistics", "🔍 Browse by SNC", "🗂️ Browse by Folder"])

    with doc_tab1:
        ca, cb = st.columns(2)
        with ca:
            fig = px.histogram(items_df, x="ocr_pages", nbins=50, color_discrete_sequence=[_DA_COLORS["primary"]],
                labels={"ocr_pages":"OCR Pages","count":"Documents"}, title="OCR Pages per Document")
            st.plotly_chart(_apply_light_theme(fig), width="stretch")
        with cb:
            dpf = items_df.groupby("folder_id").size().reset_index(name="doc_count")
            fig = px.histogram(dpf, x="doc_count", nbins=50, color_discrete_sequence=[_DA_COLORS["primary"]],
                labels={"doc_count":"Documents per Folder","count":"Folders"}, title="Documents per Folder")
            st.plotly_chart(_apply_light_theme(fig), width="stretch")
        st.markdown("### Most Common Words in Document Titles")
        title_kws = _extract_keywords(items_df["title"].dropna().tolist(), top_n=30)
        if title_kws:
            kw_df = pd.DataFrame(title_kws, columns=["Word","Count"])
            fig = px.bar(kw_df, x="Count", y="Word", orientation="h",
                color_discrete_sequence=[_DA_COLORS["primary"]],
                title="Top 30 Words in Document Titles")
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(_apply_light_theme(fig, 600), width="stretch")

    with doc_tab2:
        # Build dropdown: SNC — Label — Count of folders: N
        snc_opts = sorted(folders_df["snc_3level"].unique().tolist())
        snc_labels_map_da = folders_df.groupby("snc_3level")["label"].first().to_dict()
        snc_display_da = [
            f"{s} — {snc_labels_map_da.get(s,'')} — Count of folders: {snc3_count_map.get(s,0)}"
            for s in snc_opts
        ]
        sel_snc_idx = st.selectbox("Select SNC Code (SNC - Folder Label - Number of folders with this SNC)", range(len(snc_opts)), format_func=lambda i: snc_display_da[i],
            index=0, key="doc_browse_snc")
        sel_snc = snc_opts[sel_snc_idx]
        snc_flds = folders_df[folders_df["snc_3level"] == sel_snc]
        snc_fld_ids = set(snc_flds["folder_id"].tolist())
        snc_docs2 = items_df[items_df["folder_id"].isin(snc_fld_ids)]
        cb1, cb2, cb3 = st.columns(3)
        cb1.metric("Folders in SNC", len(snc_flds))
        cb2.metric("Documents in SNC", len(snc_docs2))
        with cb3:
            expanded_txt = snc_flds["label_parent_expanded"].iloc[0] if len(snc_flds) > 0 else "N/A"
            st.markdown(
                f'<div style="background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 12px; padding: 12px 16px; min-height: 82px;">'
                f'<div style="color:#000000; font-size: 0.85rem;">Expanded Label</div>'
                f'<div style="color: #0F172A; font-size: 0.88rem; font-weight: 600; margin-top: 4px; line-height: 1.3;">{expanded_txt}</div>'
                f'</div>',
                unsafe_allow_html=True
            )
        snc_texts = snc_docs2["title"].dropna().tolist() + snc_docs2["summary"].dropna().tolist()
        snc_kws = _extract_keywords(snc_texts, top_n=20)
        if snc_kws:
            kw_df3 = pd.DataFrame(snc_kws, columns=["Word","Count"])
            fig = px.bar(kw_df3, x="Count", y="Word", orientation="h",
                color_discrete_sequence=[_DA_COLORS["secondary"]])
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(_apply_light_theme(fig, 450), width="stretch")
        st.markdown("### Folders")
        for _, folder_row in snc_flds.iterrows():
            fid = folder_row["folder_id"]; n_docs2 = folder_row["doc_count"]
            with st.expander(f"📁 {folder_row['label']} ({n_docs2} docs) — ID: {fid}"):
                fitems = snc_docs2[snc_docs2["folder_id"] == fid]
                for _, doc_row in fitems.head(20).iterrows():
                    st.markdown(f"**📄 {doc_row['doc_id']}** — {doc_row['title']}")
                    if doc_row["has_summary"]:
                        s = str(doc_row.get("summary",""))
                        st.caption(s[:300] + "…" if len(s) > 300 else s)
                    st.markdown("---")
                if len(fitems) > 20: st.info(f"Showing first 20 of {len(fitems)} documents.")

    with doc_tab3:
        # Browse By Folder — all folders, dropdown: FOLDER_ID — SNC — Label
        all_folder_ids = sorted(folders_df["folder_id"].tolist())
        folder_snc_map = folders_df.set_index("folder_id")["snc_clean"].to_dict()
        folder_label_map = folders_df.set_index("folder_id")["label"].to_dict()
        folder_doc_count_map = folders_df.set_index("folder_id")["doc_count"].to_dict()
        folder_box_map = folders_df.set_index("folder_id")["box"].to_dict()
        folder_date_map = folders_df.set_index("folder_id")["date"].to_dict()
        folder_expanded_map = folders_df.set_index("folder_id")["label_parent_expanded"].to_dict()

        folder_display_labels = [
            f"{fid} — {folder_snc_map.get(fid,'')} — {folder_label_map.get(fid,'')}"
            for fid in all_folder_ids
        ]
        sel_folder_idx = st.selectbox(
            "Select Folder (Folder ID - SNC - Folder Label)",
            range(len(all_folder_ids)),
            format_func=lambda i: folder_display_labels[i],
            key="da_browse_folder_select"
        )
        sel_folder_id = all_folder_ids[sel_folder_idx]
        sel_folder_docs = items_df[items_df["folder_id"] == sel_folder_id]

        # Folder metadata summary
        fb1, fb2, fb3, fb4 = st.columns(4)
        fb1.metric("📦 Box", folder_box_map.get(sel_folder_id, "N/A"))
        fb2.metric("🏷️ SNC", folder_snc_map.get(sel_folder_id, "N/A"))
        fb3.metric("📄 Documents", folder_doc_count_map.get(sel_folder_id, 0))
        fb4.metric("📅 Date", folder_date_map.get(sel_folder_id, "N/A"))

        parent_exp = folder_expanded_map.get(sel_folder_id, "")
        if parent_exp:
            st.markdown(f"**Classification:** {parent_exp}")

        st.markdown(f"### Documents in Folder `{sel_folder_id}`")
        if sel_folder_docs.empty:
            st.caption("No documents indexed for this folder.")
        else:
            for _, doc in sel_folder_docs.iterrows():
                with st.expander(f"📄 {doc['doc_id']} — {doc['title']}"):
                    if doc["has_summary"]: st.markdown(f"**Summary:** {doc['summary']}")
                    st.caption(f"Date: {doc['date']} | OCR Pages: {doc['ocr_pages']}")







# ============================================================
# TOPIC VIEWER UI (Enhanced — Hierarchical)
# ============================================================

def run_topic_viewer_ui():
    folders_meta, items_meta = u2.load_metadata()
    ecf_data = u2.load_ecf_data()
    q_docs = u2.load_qrels_data(u2.PATH_QRELS_DOCS)
    q_folders = u2.load_qrels_data(u2.PATH_QRELS_FOLDERS)
    q_boxes = u2.load_qrels_data(u2.PATH_QRELS_BOXES)

    st.title("🔍 Task Viewer")
    st.caption("⭐ **Relevance Legend:** ⭐⭐⭐ = Highly Relevant (Grade 3) | ⭐ = Relevant (Grade 1)")

    all_topics = {}
    if "ExperimentSets" in ecf_data:
        for es in ecf_data["ExperimentSets"]:
            if "Topics" in es: all_topics.update(es["Topics"])

    topic_ids = sorted(all_topics.keys())
    # Topic selector in main page (not sidebar), showing number + title
    topic_display = []
    for tid in topic_ids:
        match = re.search(r'\d+$', tid)
        num = int(match.group()) if match else tid
        title = all_topics[tid].get('TITLE', '')
        topic_display.append(f"{num} — {title}")

    sel_idx = st.selectbox("Select Topic:", range(len(topic_ids)), format_func=lambda i: topic_display[i])
    sel_topic = topic_ids[sel_idx]

    if not sel_topic: return

    t_data = all_topics[sel_topic]
    match = re.search(r'\d+$', sel_topic)
    topic_num = int(match.group()) if match else sel_topic

    with st.expander("Topic Details", expanded=True):
        st.subheader(f"Topic {topic_num}")
        st.caption(f"ID: `{sel_topic}`")
        st.info(f"**Title:** {t_data.get('TITLE','')}")
        c1, c2 = st.columns([1, 1])
        c1.info(f"**Description:**\n{t_data.get('DESCRIPTION','')}")
        c2.warning(f"**Narrative:**\n{t_data.get('NARRATIVE','')}")

    st.divider()

    # Collect all relevant items by grade
    rd = q_docs.get(sel_topic, [])
    rf = q_folders.get(sel_topic, [])
    rb = q_boxes.get(sel_topic, [])

    # Build hierarchical structure: Box → Folder → Document
    # Maps
    doc_grades = {did: sc for did, sc in rd}
    folder_grades = {fid: sc for fid, sc in rf}
    box_grades = {bid: sc for bid, sc in rb}

    # Group folders by box
    box_to_folders = defaultdict(set)
    for fid, _ in rf:
        f_meta = folders_meta.get(fid, {})
        box_id = f_meta.get("box", "Unknown")
        box_to_folders[box_id].add(fid)

    # Group documents by folder
    folder_to_docs = defaultdict(set)
    for did, _ in rd:
        d_meta = items_meta.get(did, {})
        fid = d_meta.get("Sushi Folder", "Unknown")
        folder_to_docs[fid].add(did)
        # Also ensure the folder's box is captured
        f_meta = folders_meta.get(fid, {})
        box_id = f_meta.get("box", "Unknown")
        box_to_folders[box_id].add(fid)

    # Also add boxes from qrels that might not have folders
    for bid, _ in rb:
        if bid not in box_to_folders:
            box_to_folders[bid] = set()

    # Summary metrics
    st.markdown(f"**Relevant Items:** {len(rb)} boxes, {len(rf)} folders, {len(rd)} documents")

    # Render hierarchical tree
    for box_id in sorted(box_to_folders.keys()):
        b_grade = box_grades.get(box_id, 0)
        b_stars = u3.grade_stars(b_grade) if b_grade > 0 else ""
        folder_ids_in_box = box_to_folders[box_id]

        with st.expander(f"📦 Box {box_id} {b_stars}", expanded=True):
            if not folder_ids_in_box:
                st.caption("No relevant folders in this box.")
                continue

            for fid in sorted(folder_ids_in_box):
                f_grade = folder_grades.get(fid, 0)
                f_stars = u3.grade_stars(f_grade)
                f_meta = folders_meta.get(fid, {})
                label = f_meta.get("label", "N/A")
                snc = f_meta.get("snc", "N/A")
                parent_exp = f_meta.get("label_parent_expanded", "")

                with st.expander(f"📂 {fid} — {label} {f_stars}", expanded=False):
                    st.markdown(f"**SNC:** `{snc}` | **Label:** {label}")
                    if parent_exp:
                        st.markdown(f"**Parent Classification:** {parent_exp}")
                    scope = f_meta.get("raw_scope", "")
                    if scope and str(scope) != 'nan':
                        st.markdown(f"**Scope Note:** {str(scope)[:500]}")
                    st.caption(f"Box: {f_meta.get('box','N/A')} | Date: {f_meta.get('date','N/A')}")

                    # Documents in this folder
                    docs_in_folder = folder_to_docs.get(fid, set())
                    if docs_in_folder:
                        st.markdown(f"**{len(docs_in_folder)} relevant document(s):**")
                        for did in sorted(docs_in_folder):
                            d_grade = doc_grades.get(did, 0)
                            d_stars = u3.grade_stars(d_grade)
                            d_meta = items_meta.get(did, {})
                            title = u2.get_smart_title(d_meta, did)

                            with st.expander(f"📄 {did} — {title} {d_stars}", expanded=False):
                                summary = d_meta.get("summary", "")
                                if summary and str(summary) != 'nan':
                                    st.info(f"**Summary:** {summary}")
                                else:
                                    st.caption("No summary available.")

                                ocr_pages = d_meta.get("ocr", [])
                                if isinstance(ocr_pages, list) and len(ocr_pages) > 0:
                                    first_page = ocr_pages[0]
                                    if first_page and str(first_page) != 'nan':
                                        with st.expander("📃 First Page OCR Text", expanded=False):
                                            st.text(str(first_page)[:2000])
                                else:
                                    st.caption("No OCR text available.")
                    else:
                        st.caption("No relevant documents in this folder.")


# ============================================================
# HOW-TO GUIDE
# ============================================================

def run_howto_ui():
    st.title("📖 How-To Guide — SUSHI BAR")

    st.markdown("""
## What is the SUSHI Task?

The **SUSHI (Searching Unseen Sources for Historical Information)** task focuses on
**folder-level ranking** in sparsely digitized archives. The collection consists of U.S. State Department records
on Brazil from the 1960s–1970s, organized in a physical hierarchy: **Boxes → Folders → Documents**.

The challenge: only **~5 documents per box** have been digitized (with metadata like title, summary, OCR text).
Most folders have **no digitized documents** at all. The task is to rank folders by relevance to a research topic,
despite this severe data sparsity.

---

## Key Concepts

### 📦 Box / 📂 Folder / 📄 Document Hierarchy

| Level | Count | Description |
|-------|-------|-------------|
| **Box** | ~126 | Physical boxes storing folders. Each box contains 5–20+ folders. |
| **Folder** | 1,336 | The unit of retrieval. Has a label, SNC code, dates, and optionally a scope note. |
| **Document** | 31,681 | Individual records (cables, memos, reports). Only ~630 per Training Set are "digitized." |

### 🏷️ SNC (Subject-Numeric Code)

The U.S. State Department's subject classification system used to organize diplomatic records. Each folder in the collection can have an SNC code attached to it.

In the **Collection Viewer**, SNC codes can be explored across **three levels of granularity**:

- **1-Level SNC**:
  The top-level subject area represented by a 3-letter alphabetic prefix (e.g., `POL` for Political Affairs, `AGR` for Agriculture, `DEF` for Defense Affairs, `LAB` for Labor & Manpower, `SCI` for Science & Technology).
  - *Broadest aggregation*: Groups all folders under primary domains (`POL` alone covers 561 folders across many sub-topics).

- **2-Level SNC**:
  The primary category combined with the major numeric topic code (e.g., `POL 15` for Government/Elections, `AGR 12` for Agricultural Production).
  - *Intermediate grouping*: Clusters closely related thematic sub-topics together.

- **3-Level SNC**:
  The complete, fine-grained classification code including numeric extensions and qualifiers (e.g., `POL 15-1` for Specific Election Reports).
  - *Finest granularity*: Provides exact subject specificity across distinct individual codes in the collection.

### 🧪 Training Sets

Defines which documents are "digitized" (available as training data) for an experiment.
- **Uniform Training Sets**: 5 documents randomly sampled per box (~630 total).
- **Skewed Training Sets**: Uneven sampling across boxes.
- **All Docs**: All 31,681 documents available (upper bound only).

Different seeds produce different random samples, so experiments are run across multiple seeds and averaged.

### 📊 nDCG@5 (Normalized Discounted Cumulative Gain at 5)

The primary evaluation metric used across all experiments. It measures how effectively an IR model ranks folders that contain one or more relevant documents within the top-5 positions.

- **How nDCG@5 is calculated:**
  - **Relevance Gain:** Higher relevance grades (e.g. Grade 3 for Highly Relevant vs Grade 1 for Relevant) yield higher gain values for folders containing relevant documents.
  - **Position Discount:** Gain is logarithmically discounted based on rank position, placing greater value on placing folders that contain one or more relevant documents at ranks 1–2 than ranks 4–5.
  - **Normalization:** The resulting Discounted Cumulative Gain (DCG@5) is divided by the Ideal DCG (IDCG@5)—the maximum possible score achievable if folders that contain one or more relevant documents were placed in optimal order at the top.
- **Score Interpretation:**
  - **1.0** = Perfect ranking (the top-5 positions contain folders with relevant documents in optimal order).
  - **0.0** = No folders with relevant documents appear within the top-5 retrieved positions.

### 📐 MAP@20 and MAP^u

Two further metrics, computed from the 20 first folders of each ranking:

- **AP@20 / MAP@20:** average precision of the 20 folders, binary relevance (grade > 0), over all of the topic's
  relevant folders. Unlike nDCG@5 it also credits relevant folders moved to ranks 6–20.
- **AP^u / MAP^u:** AP@20 over the topic's *unseen* relevant folders, those with no document in the seed's sample.
  The seen relevant folders are removed from the ranking; every other folder keeps its place. It is undefined for a
  seed whose sample covers every relevant folder of the topic (in U5, 2 topics are never defined, so MAP^u covers
  43). It asks whether a run reaches relevant folders that have no digitized document. Sample-blind ALLFL runs
  (`f`, `g`, `i`, …) have one ranking, scored against each seed's sample. Only the `A-` runs have no MAP^u:
  every document is in their sample.

Each run's values come from `seed_ap20.json`, written by `web_app/build_seed_summaries.py` from the saved rankings
(`runs/*.tsv`). Legacy runs did not save theirs, so `src/legacy_ap20.py` writes the file: AP@20 is exact, recovered
from the stored nDCG values at 5, 10, 15 and 20; for AP^u, which relevant folder is at each rank comes from
rebuilt rankings, which can differ slightly from the original ones in runs with ColBERT.

### ⭐ Relevance Grades

| Grade | Meaning | Description | Display |
|-------|---------|-------------|---------| 
| **3** | Highly Relevant | Folder contains highly relevant documents for the topic | ⭐⭐⭐ |
| **1** | Relevant | Folder contains relevant documents for the topic | ⭐ |
| **0** | Not Relevant | Folder contains no relevant documents for the topic | — |

---

## App Pages


### 📦 Collection Viewer
Explore the SUSHI collection structure:
- **SNC Distribution tabs** (3-Level / 2-Level / 1-Level): For each SNC granularity, see the count of distinct codes, top-10 / bottom-10 by folder count, a histogram, a top-40 bar chart, and a complete table.
- **SNC Deep Dive**: Pick an SNC code from the dropdown (shows `SNC — Label — Count of folders: N`) to explore all its folders, browse documents, and view keyword clouds.
- **Document Analysis → Browse by SNC**: Filter documents by SNC code to see keyword summaries and folder listings.
- **Document Analysis → Browse by Folder**: Pick any of the 1,336 folders by `FOLDER_ID — SNC — Label` to see its metadata and all its documents.

### 🔍 Task Viewer
Browse the 45 evaluation topics (T1–T45). Select a topic to see its description and narrative, then explore the hierarchical tree of relevant **Boxes → Folders → Documents** with star-based relevance grades.

### 🧪 Training Set Viewer
Analyze what the Training Set includes:
- **Overview**: Histogram of documents per covered folder.
- **By SNC**: Coverage table by SNC code with KPIs for SNCs with/without docs.
- **By Box**: Coverage table sorted by coverage %.
- **By Folder**: Browse only the folders covered by this Training Set (dropdown: `FOLDER_ID — SNC — Label`).
- **Relevance Coverage**: Cross-reference Training Set coverage with the 45-topic qrels, including % coverage for Grade 3 and Grade 1 relevant folders.
- **Compare Training Sets**: Overlay two Training Sets to compare their coverage distributions.

### 🔬 Single Experiment Viewer
Pick a run with the slot filters (see *Run Names* below); a card under the filters decodes its name:
- **Scoreboard**: one row per metric (nDCG@5, MAP@20, MAP^u): mean ± 95% interval, topics and seeds it covers, or
  why the metric is n/a for this run.
- **Tabs nDCG@5 / AP@20 / AP^u**, each with:
  - **Topic Performance Chart**: per-topic mean and its 95% interval over the seeds.
  - **Seed Variance**: horizontal box plot of the metric's distribution across seeds per topic.
- **Retrieval Analysis**: the retrieved folders per topic with their qrels grades (the same under every metric).

### ⚔️ Two-Experiment Viewer
Direct side-by-side comparison of any two experiment runs across any sets of experiments:
- **Scoreboard**: one row per metric (nDCG@5, MAP@20, MAP^u): A and B mean ± 95% interval, difference (A − B),
  p-value and verdict of a paired randomization test, topic counts and a descriptive seed count (see *Significance
  Test* below).
- **Tabs nDCG@5 / AP@20 / AP^u**, each with:
  - **Overlay Comparison Chart**: per-topic means with their intervals, Run A (Blue) vs Run B (Orange).
  - **Topic Separation Analysis**: topics where A is better by ≥ 10%, within ±10%, or worse by ≥ 10%.

### 🤖 LLM Experiments
One section per LLM strategy (folder texts, query texts, prompts): how it works, the exact prompt (read from the code, with the GEPA-optimized instructions side by side), and a real example (the model's input and its output).

---

## Data Dictionary

### Folder Metadata (`FoldersV1.3.json`)

| Field | Type | Fill Rate | Description |
|-------|------|-----------|-------------|
| `box` | string | 100% | Physical box identifier |
| `snc` | string | 95% | Subject-Numeric Code (68 folders = "Unknown") |
| `label` | string | 100% | Original folder label |
| `date` / `endDate` | string | 100% / 25% | Date range (75% have Unknown end date) |
| `main_title` | string | 100% | Human-readable SNC meaning |
| `label_parent_expanded` | string | 86% | Full hierarchical semantic path |
| `raw_scope` | string | 38% | Scope note text |

### Document Metadata (`itemsV1.2.json`)

| Field | Type | Description |
|-------|------|-------------|
| `Sushi Box` / `Sushi Folder` | string | Parent box and folder IDs |
| `title` | string | Document title |
| `date` | string | Document date |
| `summary` | string | GPT-4o generated summary |
| `ocr` | list[string] | OCR text per page |

---

### 🧪 Run Names

Every run folder has the six-element name of the paper, separated by dots and in the order of processing. Every element
has a fixed number of characters, and `-` marks an option that is not used:

```
<Sample>.<Query>.<Doc scoring>.<Doc fields>.<Propagation>.<All-labels scoring>
   U5   . TD-GP .      W      .    TOVS    .    s--2     .        vc
```

| Element | Position | Values |
|---|---|---|
| **1 Training sample** | 1 | `A` all documents (`A-`, an oracle with no sampling) · `U` uniform · `K` skewed |
| | 2 | documents per box: `1`–`5` (`K5`: 5 on average, 630 docs in all) |
| **2 Query** | 1–3 | `T` title · `D` description · `N` narrative |
| | 4 | LLM text added to the query: `F` Filing · `G` topic gist · `I` gist using internet notes |
| | 5 | who wrote the prompt: `-` hand-written · `P` held-out GEPA · `A` GEPA on all topics |
| **3 Training doc scoring** | 1 | `B` / `L` BM25F, unweighted / learned weights · `C` ColBERT · `E` embeddings (`all-mpnet-base-v2`) |
| | | RRF: `X` B+C · `Y` B+E · `Z` B+C+E · `V` L+C · `W` L+C+E · `-` sampled documents not searched |
| **4 Training doc fields** | 1, 2, 4 | `T` title · `O` OCR text · `S` GPT-4o summary |
| | 3 | folder text, uppercase: `F` plain folder label, or an LLM text (next table) |
| **5 Score propagation** | 1 | `m` exact SNC match · `s` similar SNC |
| | 2, 3 | `x` same box · `d` close date |
| | 4 | highest rank a propagated folder can take: `1` / `2` / `3` |
| **6 All-labels scoring** | 1 | folder text, lowercase: `f` plain folder label, or an LLM text (next table) |
| | 2 | ranker over every folder's text (ALLFL): `b` BM25 · `c` ColBERT · `e` embeddings · `x` b+c · `y` b+e · `z` b+c+e |

The same letter names the same **folder text** in element 4 (uppercase) and element 6 (lowercase); every one except the
first is the folder label followed by an LLM text:

| Letter | Folder text |
|---|---|
| `F` / `f` | Folder label only |
| `G` / `g` | Gist |
| `V` / `v` | Gist using docs (eVidence): own sampled documents, else borrowed ones |
| `D` / `d` | Gist using own Docs only |
| `I` / `i` | Gist using Internet notes |
| `J` / `j` | Gist using docs and notes (Joint) |
| `P` / `p` · `A` / `a` | Gist from a held-out GEPA prompt · from a GEPA prompt on all topics |
| `H` / `h` · `K` / `k` | Doc2Query headings · headings and keywords |
| `L` / `l` · `Q` / `q` | Headings and facet list · headings, keywords and facets |

**Fusion weights** are not in the name. In element 3, BM25F weighs 1.0 and ColBERT and embeddings 0.65, in every run. In
element 6 of the LLM runs every list weighs 1.0, with one exception: `c` fused with the document rankers weighs 0.65. In
the baselines `x`, `y`, `z` weigh BM25 1.0 and the others 0.65, and a list fused with the document rankers weighs 0.65. The
retrieval config filter shows the weights of element 6.

The **baselines (no LLM)** use the names of the earlier paper, which are shorter in two places: element 2 has only the
three topic-field characters and element 6 only the ranker (`U5.TD-.W.TOFS.s--2.c`). An `.OfficialECF` ending marks the
official NTCIR-18 protocol. The **🤖 LLM Experiments** page explains each LLM text and shows its prompt and a real
example. `RUN_NAME_MAPPING_SIX.tsv` maps the former names (`….s---2.c.gv.--G-P.-`) to these.

### 🗂️ Run Families and Folders

| Family | Folder | What it holds |
|---|---|---|
| Baselines (no LLM) | `all_runs/` | The NTCIR-18 replication runs: six elements without LLM text, plus `*.OfficialECF` (the official 3-set protocol) |
| LLM experiments | `all_runs_luna/` | The DSPy / GPT-6-luna study: six-element names |
| LLM experiments | `all_runs_luna_rerank/` | The 18 reranked runs: the first stage's name plus `.R` |

Runs left out of the study (hypothetical documents, handbook, ColBERT + embeddings over the folder labels) are not shown.

**Picking a run:** both viewers use the same two rows of filters, in the order of the name: **Family → Sample → Query →
Query text → Retrieval config → Folder text** (baselines: **Family → Sample → Query → Retrieval config → Protocol**). LLM runs end with a **Reranker** filter.
The retrieval config is listed with the plain folder label (`F`, `f`); the Folder text filter sets its letter. Each filter
only offers values that exist given the filters before it, so the last one always leaves exactly one run; its full
name is shown under the filters. The **🔄 Reload runs** button in the sidebar rescans the folders.

Legacy and luna runs with ColBERT or Embeddings differ in implementation: legacy ColBERT used the PLAID index and
luna uses exact MaxSim, so the same configuration does not give the same numbers. When the question is the LLM's
effect, compare luna runs with luna runs (e.g. `U5.TD---.W.TOGS.s--2.gc` vs `U5.TD---.W.TOFS.s--2.fc`).

### 📐 Significance Test (Two-Experiment Viewer)

A paired, two-sided **randomization (permutation) test over the topics** (`utils_stats.py`), as recommended
by Smucker, Allan & Carterette (CIKM 2007); Wilcoxon is no longer used (Urbano, SIGIR 2026).

The test runs separately on each metric of the scoreboard (nDCG@5, MAP@20, MAP^u).

1. One value per topic and run: a run that varies by seed gives the topic's value averaged over the seeds both runs
   share; a seed-independent run gives its single value. nDCG@5: a topic with nothing retrieved counts as 0, as in
   the official means. MAP^u: only the (topic, seed) pairs defined in both runs count, and a topic with none drops
   out (43 topics for U5).
2. The statistic is the mean over topics of A − B.
3. If A and B were the same system, the A/B labels of each topic would be arbitrary: the signs of the per-topic differences
   are flipped at random 100,000 times (fixed random seed), and p is the share of flips whose mean difference is at
   least as large in absolute value as the observed one (two-sided). Significant when p < 0.05.

The test is always paired by topic, whatever the runs: every seed holds the same 45 topics, so pairing by seed would
hide the topic-to-topic variation and make almost any difference significant. The seed count ("A better in k of 30
seeds") only describes how stable the result is across digitized samples. A run is **seed-independent** when it has
fewer than 2 seed results or all of them give identical per-topic values. When two runs share only some seeds, the
scoreboard says how many were used.
""")


# ============================================================
# ECF INSPECTOR
# ============================================================

def run_ecf_inspector_ui():
    st.title("🧪 Training Set Viewer")
    st.caption("Analyze Training Set coverage: which folders, SNCs, and boxes have digitized documents.")

    folders_meta = u4._load_folders_meta()
    all_ecfs = u4.list_available_ecfs()

    if not all_ecfs:
        st.error("No Training Set files found.")
        return

    # Type filter + Training Set selection
    ecf_types = sorted(set(e["type"] for e in all_ecfs))
    col_type, col_ecf_a, col_ecf_b = st.columns([1, 2, 2])

    with col_type:
        sel_type = st.selectbox("Training Set Sampling Type:", ["All"] + ecf_types)

    filtered_ecfs = [e for e in all_ecfs if sel_type == "All" or e["type"] == sel_type]

    with col_ecf_a:
        ecf_a_labels = [e["label"] for e in filtered_ecfs]
        sel_ecf_a_idx = st.selectbox("Select Training Set:", range(len(filtered_ecfs)),
            format_func=lambda i: ecf_a_labels[i], key="ecf_a")
        ecf_a = filtered_ecfs[sel_ecf_a_idx]

    with col_ecf_b:
        compare_ecfs = [e for e in filtered_ecfs if e["path"] != ecf_a["path"]]
        ecf_b_options = ["(None — no comparison)"] + [e["label"] for e in compare_ecfs]
        sel_ecf_b_idx = st.selectbox("Compare against:", range(len(ecf_b_options)),
            format_func=lambda i: ecf_b_options[i], key="ecf_b")
        ecf_b = compare_ecfs[sel_ecf_b_idx - 1] if sel_ecf_b_idx > 0 else None

    # Load ECF A
    docs_a = u4.load_ecf_training_docs(ecf_a["path"])
    parsed_a = u4.parse_ecf_docs(docs_a)
    metrics_a = u4.compute_headline_metrics(parsed_a, folders_meta)

    # Headline metrics — clean non-truncating format with percentage text right below count (no ? tooltips)
    st.markdown("---")
    mc1, mc2, mc3, mc4 = st.columns(4)
    with mc1:
        st.markdown(
            f'<div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:12px; padding:14px 16px; margin-bottom:20px;">'
            f'<div style="color:#000000; font-size:0.85rem; font-weight:600;">📄 Documents Included</div>'
            f'<div style="color:#0F172A; font-weight:700; font-size:1.25rem; margin-top:2px;">{metrics_a["docs_included"]:,} / {metrics_a["docs_total"]:,}</div>'
            f'<div style="color:#000000; font-size:0.85rem; margin-top:2px;">{metrics_a["docs_pct"]}% of total</div>'
            f'</div>',
            unsafe_allow_html=True
        )
    with mc2:
        st.markdown(
            f'<div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:12px; padding:14px 16px; margin-bottom:20px;">'
            f'<div style="color:#000000; font-size:0.85rem; font-weight:600;">📂 Folders with ≥1 Doc</div>'
            f'<div style="color:#0F172A; font-weight:700; font-size:1.25rem; margin-top:2px;">{metrics_a["folders_covered"]:,} / {metrics_a["folders_total"]:,}</div>'
            f'<div style="color:#000000; font-size:0.85rem; margin-top:2px;">{metrics_a["folders_pct"]}% covered</div>'
            f'</div>',
            unsafe_allow_html=True
        )
    with mc3:
        st.markdown(
            f'<div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:12px; padding:14px 16px; margin-bottom:20px;">'
            f'<div style="color:#000000; font-size:0.85rem; font-weight:600;">📦 Boxes Represented</div>'
            f'<div style="color:#0F172A; font-weight:700; font-size:1.25rem; margin-top:2px;">{metrics_a["boxes_covered"]:,} / {metrics_a["boxes_total"]:,}</div>'
            f'<div style="color:#000000; font-size:0.85rem; margin-top:2px;">{metrics_a["boxes_pct"]}% covered</div>'
            f'</div>',
            unsafe_allow_html=True
        )
    with mc4:
        st.markdown(
            f'<div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:12px; padding:14px 16px; margin-bottom:20px;">'
            f'<div style="color:#000000; font-size:0.85rem; font-weight:600;">📊 Avg Docs/Covered Folder</div>'
            f'<div style="color:#0F172A; font-weight:700; font-size:1.25rem; margin-top:2px;">{metrics_a["avg_docs_per_folder"]:.2f}</div>'
            f'<div style="color:#000000; font-size:0.85rem; margin-top:2px;">&nbsp;</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    # Tabs — added "📂 By Folder" between Box and Relevance Coverage
    tab_names = ["📊 Overview", "🏷️ By SNC", "📂 By Folder", "📦 By Box", "🎯 Relevance Coverage"]
    if ecf_b:
        tab_names.append("⚖️ Compare Training Sets")

    tabs = st.tabs(tab_names)

    # Tab 1: Overview
    with tabs[0]:
        st.subheader("Documents per Covered Folder")
        fdc = parsed_a.get("folder_doc_counts", {})
        if fdc:
            fdc_df = pd.DataFrame(list(fdc.items()), columns=["Folder", "Doc Count"])
            fig = px.histogram(fdc_df, x="Doc Count", nbins=30, color_discrete_sequence=[_DA_COLORS["primary"]],
                labels={"Doc Count": "Documents per Folder", "count": "Folders"})
            st.plotly_chart(_apply_light_theme(fig, 400), width="stretch")

    # Tab 2: By SNC — removed stacked bar, added "SNCs with No Docs" KPI
    with tabs[1]:
        snc_level = st.radio("SNC Granularity:", ["1-Level SNC", "3-Level SNC"], horizontal=True)
        if snc_level == "1-Level SNC":
            snc_df = u4.compute_snc_coverage(parsed_a, folders_meta)
        else:
            snc_df = u4.compute_snc_3level_coverage(parsed_a, folders_meta)

        snc_without_docs = int((snc_df["Covered Folders"] == 0).sum())
        snc_with_docs = int((snc_df["Covered Folders"] > 0).sum())
        kpi1, kpi2 = st.columns(2)
        kpi1.metric("✅ SNCs with ≥1 Doc", snc_with_docs)
        kpi2.metric("🚫 SNCs with No Docs", snc_without_docs)

        st.subheader("SNC Coverage — Table")
        st.dataframe(snc_df.sort_values("Coverage %", ascending=True), width="stretch", hide_index=True, height=400)

    # Tab 4: By Folder — only training set-covered folders, dropdown: FOLDER_ID — SNC — Label
    with tabs[2]:
        folder_detail_df = u4.compute_folder_detail(parsed_a, folders_meta)
        if folder_detail_df.empty:
            st.info("No folders covered by this Training Set.")
        else:
            st.caption(f"**{len(folder_detail_df)}** folders covered by this Training Set (have ≥1 training document).")
            folder_dropdown_labels = folder_detail_df["Dropdown Label"].tolist()
            sel_folder_ecf_idx = st.selectbox(
                "Select Folder (Folder ID - SNC - Folder Label)",
                range(len(folder_detail_df)),
                format_func=lambda i: folder_dropdown_labels[i],
                key="ecf_folder_select"
            )
            row = folder_detail_df.iloc[sel_folder_ecf_idx]

            if row["Label Parent Expanded"]:
                st.markdown(f"**Classification:** {row['Label Parent Expanded']}")
            if row["Scope Note"]:
                st.info(f"**Scope Note:** {row['Scope Note']}")

            ef1, ef2, ef3 = st.columns(3)
            ef1.metric("📦 Box", row["Box"])
            ef2.metric("🏷️ SNC", row["SNC"])
            docs_col_name = "Docs in Training Set" if "Docs in Training Set" in row else "Docs in ECF"
            ef3.metric("📄 Docs in Training Set", int(row[docs_col_name]))

            # List documents in folder with title and summary
            sel_folder_id = row["Folder ID"]
            folder_doc_ids = parsed_a.get("folder_doc_ids", {}).get(sel_folder_id, [])
            items_meta = u4._load_items_meta()

            st.markdown("---")
            st.subheader(f"📄 Documents in Training Set for Folder `{sel_folder_id}` ({len(folder_doc_ids)})")
            if not folder_doc_ids:
                st.caption("No document details available for this folder in this Training Set.")
            else:
                for doc_id in folder_doc_ids:
                    item = items_meta.get(doc_id, {})
                    title = item.get("title") or item.get("Brown Title") or item.get("NARA Title") or doc_id
                    summary = item.get("summary", "")
                    doc_date = item.get("date", "N/A")

                    with st.expander(f"📄 {doc_id} — {title}", expanded=False):
                        if summary and str(summary) not in ("", "nan"):
                            st.markdown(f"**Summary:** {summary}")
                        else:
                            st.caption("No summary available for this document.")
                        st.caption(f"**Date:** `{doc_date}` | **Box:** `{item.get('Sushi Box', 'N/A')}`")

    # Tab 3: By Box
    with tabs[3]:
        box_df = u4.compute_box_coverage(parsed_a, folders_meta)
        st.subheader("Box Coverage — Sorted by Coverage % (ascending)")
        st.dataframe(box_df, width="stretch", hide_index=True, height=500)

    # Tab 5: Relevance Coverage — with % for Grade 3 and Grade 1
    with tabs[4]:
        rel_cov = u4.compute_relevance_coverage(parsed_a)
        s = rel_cov["summary"]

        st.markdown(f"""
Across all 45 topics, there are **{s['total_pairs']}** (topic, relevant-folder) pairs.
In this Training Set, **{s['covered_pairs']}** ({s['covered_pairs']/s['total_pairs']*100:.1f}%) have a training document available;
the remaining **{s['uncovered_pairs']}** ({s['uncovered_pairs']/s['total_pairs']*100:.1f}%) can only be found via label match or box/SNC expansion.
        """)

        rc1, rc2 = st.columns(2)
        pct_g3 = round(s['covered_grade3'] / s['total_grade3'] * 100, 1) if s['total_grade3'] > 0 else 0.0
        pct_g1 = round(s['covered_grade1'] / s['total_grade1'] * 100, 1) if s['total_grade1'] > 0 else 0.0
        rc1.metric(
            "⭐⭐⭐ Highly Relevant (Grade 3)",
            f"{s['covered_grade3']} / {s['total_grade3']} ({pct_g3}%)"
        )
        rc2.metric(
            "⭐ Relevant (Grade 1)",
            f"{s['covered_grade1']} / {s['total_grade1']} ({pct_g1}%)"
        )

        st.subheader("Per-Topic Relevance Coverage")
        per_topic = rel_cov["per_topic"]
        st.dataframe(per_topic.sort_values("Coverage %", ascending=True), width="stretch", hide_index=True, height=500)

    # Tab 6: Compare ECFs (if selected)
    if ecf_b and len(tabs) > 5:
        with tabs[5]:
            docs_b = u4.load_ecf_training_docs(ecf_b["path"])
            parsed_b = u4.parse_ecf_docs(docs_b)
            metrics_b = u4.compute_headline_metrics(parsed_b, folders_meta)

            st.subheader(f"Comparison: {ecf_a['label']} vs {ecf_b['label']}")

            # Side-by-side metrics
            comp_col_a, comp_col_b = st.columns(2)
            with comp_col_a:
                st.markdown(f"### {ecf_a['label']}")
                st.metric("Documents", f"{metrics_a['docs_included']:,}", help=f"{metrics_a['docs_pct']}% of total")
                st.metric("Folders Covered", f"{metrics_a['folders_covered']:,}", help=f"{metrics_a['folders_pct']}% covered")
                st.metric("Avg Docs/Folder", f"{metrics_a['avg_docs_per_folder']:.2f}")
            with comp_col_b:
                st.markdown(f"### {ecf_b['label']}")
                st.metric("Documents", f"{metrics_b['docs_included']:,}", help=f"{metrics_b['docs_pct']}% of total")
                st.metric("Folders Covered", f"{metrics_b['folders_covered']:,}", help=f"{metrics_b['folders_pct']}% covered")
                st.metric("Avg Docs/Folder", f"{metrics_b['avg_docs_per_folder']:.2f}")

            lbl_a = ecf_a["label"]
            lbl_b = ecf_b["label"]

            # SNC Coverage Comparison Table
            st.subheader("SNC Coverage Comparison Table")
            snc_a = u4.compute_snc_coverage(parsed_a, folders_meta)
            snc_b = u4.compute_snc_coverage(parsed_b, folders_meta)

            merged_snc = snc_a[["SNC", "Total Folders", "Covered Folders", "Coverage %"]].rename(
                columns={
                    "Covered Folders": f"Covered ({lbl_a})",
                    "Coverage %": f"Coverage % ({lbl_a})",
                }
            )
            merged_snc_b = snc_b[["SNC", "Covered Folders", "Coverage %"]].rename(
                columns={
                    "Covered Folders": f"Covered ({lbl_b})",
                    "Coverage %": f"Coverage % ({lbl_b})",
                }
            )

            comp_df = merged_snc.merge(merged_snc_b, on="SNC", how="outer").fillna(0)
            comp_df["Covered Diff"] = comp_df[f"Covered ({lbl_a})"] - comp_df[f"Covered ({lbl_b})"]

            st.dataframe(
                comp_df.sort_values(f"Coverage % ({lbl_a})", ascending=True),
                width="stretch",
                hide_index=True,
                height=450,
            )

            # Per-Topic Relevance Coverage Comparison Table
            st.subheader("Per-Topic Relevance Coverage Comparison Table")
            rel_cov_a = u4.compute_relevance_coverage(parsed_a)
            rel_cov_b = u4.compute_relevance_coverage(parsed_b)

            df_rel_a = rel_cov_a["per_topic"][["Topic", "Relevant Folders", "Covered", "Coverage %"]].rename(
                columns={"Covered": f"Covered ({lbl_a})", "Coverage %": f"Coverage % ({lbl_a})"}
            )
            df_rel_b = rel_cov_b["per_topic"][["Topic", "Covered", "Coverage %"]].rename(
                columns={"Covered": f"Covered ({lbl_b})", "Coverage %": f"Coverage % ({lbl_b})"}
            )

            topic_comp_df = df_rel_a.merge(df_rel_b, on="Topic", how="outer").fillna(0)
            topic_comp_df["Coverage Diff %"] = (
                topic_comp_df[f"Coverage % ({lbl_a})"] - topic_comp_df[f"Coverage % ({lbl_b})"]
            ).round(1)

            st.dataframe(
                topic_comp_df.sort_values("Coverage Diff %", ascending=False),
                width="stretch",
                hide_index=True,
                height=450,
            )


# ============================================================
def scroll_to_top():
    """Inject fallback JS snippet to scroll the main Streamlit container to the top."""
    st.components.v1.html(
        """
        <script>
            function performScroll() {
                try {
                    const doc = window.parent.document;
                    const targets = [
                        doc.querySelector('section.main'),
                        doc.querySelector('[data-testid="stAppViewContainer"]'),
                        doc.querySelector('.main'),
                        doc.documentElement,
                        doc.body
                    ];
                    targets.forEach(function(el) {
                        if (el) {
                            el.scrollTop = 0;
                            if (typeof el.scrollTo === 'function') {
                                el.scrollTo({top: 0, left: 0, behavior: 'instant'});
                            }
                        }
                    });
                    window.parent.scrollTo({top: 0, left: 0, behavior: 'instant'});
                } catch (e) {
                    console.error('Scroll error:', e);
                }
            }
            performScroll();
            setTimeout(performScroll, 50);
            setTimeout(performScroll, 150);
        </script>
        """,
        height=0,
        width=0,
    )


def main():
    st.sidebar.title("SUSHI BAR")
    app_mode = st.sidebar.radio(
        "Choose Application:",
        [
            "📦 Collection Viewer",
            "🔍 Task Viewer",
            "🧪 Training Set Viewer",
            "🔬 Single Experiment Viewer",
            "⚔️ Two-Experiment Viewer",
            "🤖 LLM Experiments",
            "📖 How-To Guide"
        ]
    )
    if st.sidebar.button("🔄 Reload runs", help="Rescan all_runs/, all_runs_luna/ and all_runs_luna_rerank/."):
        st.cache_data.clear()
        st.rerun()

    if st.session_state.get("_last_app_mode") != app_mode:
        st.session_state["_last_app_mode"] = app_mode
        if scroll_to_here is not None:
            scroll_to_here(delay=0)
        else:
            scroll_to_top()

    if app_mode == "📦 Collection Viewer":
        run_data_overview_ui()
    elif app_mode == "🔍 Task Viewer":
        run_topic_viewer_ui()
    elif app_mode == "🧪 Training Set Viewer":
        run_ecf_inspector_ui()
    elif app_mode == "🔬 Single Experiment Viewer":
        run_single_experiment_ui()
    elif app_mode == "⚔️ Two-Experiment Viewer":
        run_two_experiment_ui()
    elif app_mode == "🤖 LLM Experiments":
        run_llm_experiments_ui()
    elif app_mode == "📖 How-To Guide":
        run_howto_ui()


if __name__ == "__main__":
    main()


