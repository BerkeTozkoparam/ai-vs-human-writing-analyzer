"""
app.py - AI vs Human Writing Style Analyzer
Streamlit visual comparison interface
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from analyzer import analyze_dataset, vocabulary_richness, readability_metrics

# ── Page config ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI vs Human Writing Analyzer",
    page_icon="🤖",
    layout="wide"
)

# ── Custom CSS ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Background gradient */
.stApp {
    background: linear-gradient(160deg, #0d1117 0%, #0f172a 40%, #1a0a2e 70%, #0d1117 100%);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1117 0%, #0f172a 100%);
    border-right: 1px solid rgba(59, 130, 246, 0.2);
}
section[data-testid="stSidebar"] * { color: #cbd5e1 !important; }
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 { color: #e2e8f0 !important; }

/* Metric cards - glow effect */
[data-testid="stMetric"] {
    background: rgba(59, 130, 246, 0.07);
    border: 1px solid rgba(59, 130, 246, 0.2);
    border-radius: 14px;
    padding: 18px !important;
    transition: all 0.3s ease;
    box-shadow: 0 0 15px rgba(59, 130, 246, 0.05);
}
[data-testid="stMetric"]:hover {
    border-color: rgba(59, 130, 246, 0.45);
    box-shadow: 0 0 25px rgba(59, 130, 246, 0.12);
    transform: translateY(-2px);
}
[data-testid="stMetricLabel"] > div { color: #94a3b8 !important; font-size: 0.82rem; }
[data-testid="stMetricValue"] > div { color: #f1f5f9 !important; font-weight: 700; }

/* Primary button */
button[kind="primary"] {
    background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%) !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    letter-spacing: 0.4px;
    padding: 0.55rem 2.5rem !important;
    box-shadow: 0 4px 20px rgba(37, 99, 235, 0.35) !important;
    transition: all 0.25s ease !important;
}
button[kind="primary"]:hover {
    box-shadow: 0 6px 28px rgba(37, 99, 235, 0.55) !important;
    transform: translateY(-2px) !important;
}

/* Secondary buttons */
.stButton button {
    border-radius: 8px !important;
    border-color: rgba(59,130,246,0.3) !important;
    transition: all 0.2s !important;
}
.stButton button:hover {
    border-color: rgba(59,130,246,0.7) !important;
    background: rgba(59,130,246,0.08) !important;
}

/* Tab bar */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.03);
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
    border: 1px solid rgba(255,255,255,0.06);
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    border-radius: 8px;
    color: #94a3b8 !important;
    font-weight: 500;
    padding: 8px 18px;
}
[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] {
    background: rgba(59, 130, 246, 0.18) !important;
    color: #60a5fa !important;
    border-bottom: none !important;
}

/* Slider */
[data-testid="stSlider"] [role="slider"] {
    background: #3b82f6 !important;
    box-shadow: 0 0 8px rgba(59,130,246,0.6) !important;
}

/* Alert boxes */
[data-testid="stAlert"][kind="info"] {
    background: rgba(59, 130, 246, 0.08) !important;
    border-color: rgba(59, 130, 246, 0.3) !important;
    border-radius: 12px !important;
}
[data-testid="stAlert"][kind="success"] {
    background: rgba(34, 197, 94, 0.08) !important;
    border-color: rgba(34, 197, 94, 0.3) !important;
    border-radius: 12px !important;
}
[data-testid="stAlert"][kind="error"] {
    background: rgba(239, 68, 68, 0.08) !important;
    border-color: rgba(239, 68, 68, 0.3) !important;
    border-radius: 12px !important;
}
[data-testid="stAlert"][kind="warning"] {
    background: rgba(245, 158, 11, 0.08) !important;
    border-color: rgba(245, 158, 11, 0.3) !important;
    border-radius: 12px !important;
}

/* DataFrame */
[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid rgba(255,255,255,0.07) !important;
}

/* Divider */
hr {
    border: none !important;
    height: 1px !important;
    background: linear-gradient(90deg, transparent, rgba(59,130,246,0.35), transparent) !important;
    margin: 1.5rem 0 !important;
}

/* Progress bar */
[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, #2563eb, #7c3aed) !important;
    border-radius: 8px !important;
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0d1117; }
::-webkit-scrollbar-thumb { background: rgba(59,130,246,0.3); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: rgba(59,130,246,0.55); }
</style>
""", unsafe_allow_html=True)

# Color palette
HUMAN_COLOR = "#3b82f6"   # blue
AI_COLOR    = "#ef4444"   # red
COLORS = [HUMAN_COLOR, AI_COLOR]

# ── Data loading (cached) ───────────────────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv("Training_Essay_Data.csv")

@st.cache_data
def get_analysis(sample_size):
    df = load_data()
    return analyze_dataset(df, sample_size)

# ── Header ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="
    background: linear-gradient(135deg,
        rgba(37,99,235,0.14) 0%,
        rgba(124,58,237,0.10) 50%,
        rgba(239,68,68,0.14) 100%);
    border: 1px solid rgba(59,130,246,0.25);
    border-radius: 20px;
    padding: 44px 48px 36px;
    margin-bottom: 28px;
    text-align: center;
    box-shadow: 0 8px 40px rgba(37,99,235,0.10), inset 0 1px 0 rgba(255,255,255,0.05);
">
    <div style="font-size:2.8rem; margin-bottom:14px; filter:drop-shadow(0 0 16px rgba(59,130,246,0.5));">🤖</div>
    <h1 style="
        background: linear-gradient(135deg, #60a5fa 0%, #a78bfa 50%, #f87171 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 2.5rem;
        font-weight: 800;
        margin: 0 0 14px 0;
        letter-spacing: -0.5px;
        line-height: 1.2;
    ">AI vs Human Writing Style Analyzer</h1>
    <p style="color:#94a3b8; font-size:1.05rem; margin:0; line-height:1.6;">
        Explore the differences between AI-generated and human writing through
        <span style="color:#60a5fa; font-weight:600;">vocabulary</span>,
        <span style="color:#a78bfa; font-weight:600;">n-gram</span> and
        <span style="color:#f87171; font-weight:600;">readability</span>
        analysis.
    </p>
    <div style="
        display:flex; justify-content:center; gap:24px; margin-top:20px; flex-wrap:wrap;
    ">
        <span style="background:rgba(96,165,250,0.12); border:1px solid rgba(96,165,250,0.25);
            padding:4px 14px; border-radius:20px; font-size:0.82rem; color:#60a5fa;">
            📊 Vocabulary Richness
        </span>
        <span style="background:rgba(167,139,250,0.12); border:1px solid rgba(167,139,250,0.25);
            padding:4px 14px; border-radius:20px; font-size:0.82rem; color:#a78bfa;">
            🔤 N-gram Patterns
        </span>
        <span style="background:rgba(248,113,113,0.12); border:1px solid rgba(248,113,113,0.25);
            padding:4px 14px; border-radius:20px; font-size:0.82rem; color:#f87171;">
            📖 Readability Scores
        </span>
        <span style="background:rgba(52,211,153,0.12); border:1px solid rgba(52,211,153,0.25);
            padding:4px 14px; border-radius:20px; font-size:0.82rem; color:#34d399;">
            🔍 Text Analysis
        </span>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    sample_size = st.slider(
        "Sample size (per class)",
        min_value=100, max_value=1000, value=300, step=100,
        help="More samples = more accurate but slower"
    )

    df_full = load_data()
    n_human = len(df_full[df_full['generated'] == 0])
    n_ai    = len(df_full[df_full['generated'] == 1])

    st.markdown("---")
    st.markdown("**📂 Dataset Info**")
    st.markdown(f"- Total: **{len(df_full):,}** essays")
    st.markdown(f"- 🔵 Human: **{n_human:,}**")
    st.markdown(f"- 🔴 AI: **{n_ai:,}**")
    st.markdown("---")
    st.markdown("**🎯 Metrics Analyzed**")
    st.markdown("1. Vocabulary Richness\n2. N-gram Patterns\n3. Readability Scores")

# ── Run analysis ────────────────────────────────────────────────────────────────
with st.spinner("Running analysis, please wait..."):
    results = get_analysis(sample_size)

hv = results['human_vocab']
av = results['ai_vocab']
hr = results['human_read']
ar = results['ai_read']

# ── Tabs ────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "📚 Vocabulary Richness",
    "🔤 N-gram Patterns",
    "📖 Readability Scores",
    "🔍 Analyze Text"
])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 - Overview
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.header("📊 Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Essays", f"{len(df_full):,}")
    c2.metric("🔵 Human", f"{n_human:,}")
    c3.metric("🔴 AI Generated", f"{n_ai:,}")
    c4.metric("Analyzed", f"{sample_size * 2:,}")

    st.markdown("---")

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Class Distribution")
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.pie(
            [n_human, n_ai],
            labels=["Human", "AI"],
            colors=COLORS,
            autopct="%1.1f%%",
            startangle=90,
            wedgeprops={"edgecolor": "white", "linewidth": 2}
        )
        ax.set_title("Human vs AI Essay Ratio", fontsize=13, fontweight="bold")
        st.pyplot(fig)
        plt.close()

    with col_right:
        st.subheader("Average Word Count Comparison")
        fig, ax = plt.subplots(figsize=(5, 4))
        means = [hv['word_count'].mean(), av['word_count'].mean()]
        stds  = [hv['word_count'].std(),  av['word_count'].std()]
        bars = ax.bar(
            ["Human", "AI"], means, yerr=stds,
            color=COLORS, capsize=6,
            edgecolor="white", linewidth=1.5
        )
        ax.set_ylabel("Average Word Count")
        ax.set_title("Average Words per Essay", fontsize=12, fontweight="bold")
        for bar, val in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                    f"{val:.0f}", ha="center", fontweight="bold")
        ax.set_ylim(0, max(means) * 1.3)
        ax.grid(axis="y", alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)
        st.pyplot(fig)
        plt.close()

    st.subheader("📋 Summary Statistics")
    summary = pd.DataFrame({
        "Metric": ["Word Count (avg)", "Unique Words (avg)", "TTR (avg)", "Avg Word Length"],
        "🔵 Human": [
            f"{hv['word_count'].mean():.1f}",
            f"{hv['unique_words'].mean():.1f}",
            f"{hv['ttr'].mean():.4f}",
            f"{hv['avg_word_length'].mean():.2f} chars"
        ],
        "🔴 AI": [
            f"{av['word_count'].mean():.1f}",
            f"{av['unique_words'].mean():.1f}",
            f"{av['ttr'].mean():.4f}",
            f"{av['avg_word_length'].mean():.2f} chars"
        ]
    })
    st.dataframe(summary, width='stretch', hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 - Vocabulary Richness
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.header("📚 Vocabulary Richness")
    st.markdown(
        "**TTR (Type-Token Ratio)**: Unique words / Total words. "
        "Higher TTR = richer and more diverse vocabulary."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("TTR Distribution (Boxplot)")
        fig, ax = plt.subplots(figsize=(6, 4))
        data_ttr = [hv['ttr'].dropna().values, av['ttr'].dropna().values]
        bp = ax.boxplot(
            data_ttr, tick_labels=["Human", "AI"],
            patch_artist=True, notch=False,
            medianprops={"color": "white", "linewidth": 2.5}
        )
        for patch, color in zip(bp['boxes'], COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)
        ax.set_ylabel("TTR Value")
        ax.set_title("Type-Token Ratio Comparison", fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)
        st.pyplot(fig)
        plt.close()

        human_ttr = hv['ttr'].mean()
        ai_ttr = av['ttr'].mean()
        diff = abs(human_ttr - ai_ttr)
        winner = "🔵 Human" if human_ttr > ai_ttr else "🔴 AI"
        st.info(f"**Human TTR avg:** {human_ttr:.4f}  |  **AI TTR avg:** {ai_ttr:.4f}\n\n"
                f"{winner} has a richer vocabulary (difference: {diff:.4f})")

    with col2:
        st.subheader("Average Word Length (Histogram)")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(hv['avg_word_length'].dropna(), bins=30, color=HUMAN_COLOR,
                alpha=0.7, label="Human", density=True)
        ax.hist(av['avg_word_length'].dropna(), bins=30, color=AI_COLOR,
                alpha=0.7, label="AI", density=True)
        ax.axvline(hv['avg_word_length'].mean(), color=HUMAN_COLOR,
                   linestyle='--', linewidth=2, label=f"Human avg: {hv['avg_word_length'].mean():.2f}")
        ax.axvline(av['avg_word_length'].mean(), color=AI_COLOR,
                   linestyle='--', linewidth=2, label=f"AI avg: {av['avg_word_length'].mean():.2f}")
        ax.set_xlabel("Average Word Length (chars)")
        ax.set_ylabel("Density")
        ax.set_title("Word Length Distribution", fontweight="bold")
        ax.legend()
        ax.grid(alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)
        st.pyplot(fig)
        plt.close()

    st.markdown("---")

    st.subheader("Unique & Total Word Count Distribution (Violin Plot)")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for i, (metric, label) in enumerate([('unique_words', 'Unique Word Count'),
                                          ('word_count', 'Total Word Count')]):
        data = pd.DataFrame({
            'Value': list(hv[metric].dropna()) + list(av[metric].dropna()),
            'Class': ['Human'] * len(hv[metric].dropna()) + ['AI'] * len(av[metric].dropna())
        })
        sns.violinplot(x='Class', y='Value', hue='Class', data=data,
                       palette={'Human': HUMAN_COLOR, 'AI': AI_COLOR},
                       ax=axes[i], inner='quartile', legend=False)
        axes[i].set_title(label, fontweight="bold")
        axes[i].grid(axis="y", alpha=0.3)
        axes[i].spines[['top', 'right']].set_visible(False)

    st.pyplot(fig)
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 - N-gram Patterns
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.header("🔤 N-gram Patterns")
    st.markdown(
        "Most frequent word combinations. Stop words are filtered — "
        "only meaningful content words are shown."
    )

    col_ctrl1, col_ctrl2 = st.columns([2, 1])
    with col_ctrl1:
        ngram_type = st.radio("N-gram type:", ["Bigram (2 words)", "Trigram (3 words)"], horizontal=True)
    with col_ctrl2:
        top_k = st.slider("How many n-grams to show?", min_value=5, max_value=15, value=10)

    if ngram_type == "Bigram (2 words)":
        human_ng = results['human_bigrams'][:top_k]
        ai_ng    = results['ai_bigrams'][:top_k]
        title_prefix = "Bigram"
    else:
        human_ng = results['human_trigrams'][:top_k]
        ai_ng    = results['ai_trigrams'][:top_k]
        title_prefix = "Trigram"

    col1, col2 = st.columns(2)

    def plot_ngrams(ngrams, color, title, ax):
        labels = [ng[0] for ng in ngrams][::-1]
        counts = [ng[1] for ng in ngrams][::-1]
        bars = ax.barh(labels, counts, color=color, alpha=0.85, edgecolor='white')
        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.set_xlabel("Frequency")
        for bar, count in zip(bars, counts):
            ax.text(bar.get_width() + max(counts)*0.01, bar.get_y() + bar.get_height()/2,
                    str(count), va='center', fontsize=8)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='x', alpha=0.3)

    with col1:
        st.subheader(f"🔵 Human — Top {top_k} {title_prefix}s")
        fig, ax = plt.subplots(figsize=(7, 7))
        plot_ngrams(human_ng, HUMAN_COLOR, f"Most Frequent {title_prefix}s in Human Writing", ax)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.subheader(f"🔴 AI — Top {top_k} {title_prefix}s")
        fig, ax = plt.subplots(figsize=(7, 7))
        plot_ngrams(ai_ng, AI_COLOR, f"Most Frequent {title_prefix}s in AI Writing", ax)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("---")
    st.subheader(f"🔍 Shared {title_prefix}s (Appearing in Both)")
    human_set = {ng[0] for ng in human_ng}
    ai_set    = {ng[0] for ng in ai_ng}
    common    = human_set & ai_set

    if common:
        st.write(f"**{len(common)} shared {title_prefix.lower()}(s)** found:")
        cols = st.columns(min(len(common), 4))
        for i, ng in enumerate(sorted(common)):
            cols[i % 4].success(ng)
    else:
        st.write(f"No shared {title_prefix.lower()}s found — AI and human use very different word combinations!")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 - Readability Scores
# ═══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.header("📖 Readability Scores")

    st.markdown("""
    | Metric | Description |
    |--------|-------------|
    | **Flesch Reading Ease** | 0–100 scale. Higher = easier to read (90+ very easy, 30− very hard) |
    | **Flesch-Kincaid Grade** | US school grade level. 12 = high school senior, 16+ = college |
    | **Words per Sentence** | Average sentence length |
    """)

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Flesch Reading Ease")
        fig, ax = plt.subplots(figsize=(6, 4))
        data_fre = [hr['flesch_reading_ease'].dropna().values,
                    ar['flesch_reading_ease'].dropna().values]
        bp = ax.boxplot(
            data_fre, tick_labels=["Human", "AI"],
            patch_artist=True, notch=False,
            medianprops={"color": "white", "linewidth": 2.5}
        )
        for patch, color in zip(bp['boxes'], COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)
        ax.set_ylabel("Flesch Reading Ease Score")
        ax.set_title("Readability Comparison", fontweight="bold")
        ax.axhline(60, color='gray', linestyle=':', alpha=0.7, label="Easy threshold (60)")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)
        st.pyplot(fig)
        plt.close()

        h_fre = hr['flesch_reading_ease'].mean()
        a_fre = ar['flesch_reading_ease'].mean()
        easier = "🔵 Human" if h_fre > a_fre else "🔴 AI"
        st.info(f"**Human avg:** {h_fre:.1f}  |  **AI avg:** {a_fre:.1f}\n\n"
                f"{easier} writing is easier to read")

    with col2:
        st.subheader("Flesch-Kincaid Grade Level")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(hr['flesch_kincaid_grade'].dropna(), bins=30,
                color=HUMAN_COLOR, alpha=0.7, label="Human", density=True)
        ax.hist(ar['flesch_kincaid_grade'].dropna(), bins=30,
                color=AI_COLOR, alpha=0.7, label="AI", density=True)
        ax.axvline(hr['flesch_kincaid_grade'].mean(), color=HUMAN_COLOR,
                   linestyle='--', linewidth=2,
                   label=f"Human avg: {hr['flesch_kincaid_grade'].mean():.1f}")
        ax.axvline(ar['flesch_kincaid_grade'].mean(), color=AI_COLOR,
                   linestyle='--', linewidth=2,
                   label=f"AI avg: {ar['flesch_kincaid_grade'].mean():.1f}")
        ax.set_xlabel("Grade Level")
        ax.set_ylabel("Density")
        ax.set_title("Reading Grade Level Distribution", fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)
        st.pyplot(fig)
        plt.close()

    st.markdown("---")
    st.subheader("Average Words per Sentence")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(hr['avg_sentence_length'].dropna(), bins=40,
            color=HUMAN_COLOR, alpha=0.7, label="Human", density=True)
    ax.hist(ar['avg_sentence_length'].dropna(), bins=40,
            color=AI_COLOR, alpha=0.7, label="AI", density=True)
    ax.axvline(hr['avg_sentence_length'].mean(), color=HUMAN_COLOR,
               linestyle='--', linewidth=2.5,
               label=f"Human avg: {hr['avg_sentence_length'].mean():.1f} words")
    ax.axvline(ar['avg_sentence_length'].mean(), color=AI_COLOR,
               linestyle='--', linewidth=2.5,
               label=f"AI avg: {ar['avg_sentence_length'].mean():.1f} words")
    ax.set_xlabel("Words per Sentence")
    ax.set_ylabel("Density")
    ax.set_title("Sentence Length Distribution", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)
    st.pyplot(fig)
    plt.close()

    st.markdown("---")
    st.subheader("📋 Readability Summary Table")
    read_summary = pd.DataFrame({
        "Metric": [
            "Flesch Reading Ease (avg)",
            "Flesch-Kincaid Grade (avg)",
            "Words per Sentence (avg)",
            "Sentence Count (avg)"
        ],
        "🔵 Human": [
            f"{hr['flesch_reading_ease'].mean():.2f}",
            f"{hr['flesch_kincaid_grade'].mean():.2f}",
            f"{hr['avg_sentence_length'].mean():.1f}",
            f"{hr['sentence_count'].mean():.1f}"
        ],
        "🔴 AI": [
            f"{ar['flesch_reading_ease'].mean():.2f}",
            f"{ar['flesch_kincaid_grade'].mean():.2f}",
            f"{ar['avg_sentence_length'].mean():.1f}",
            f"{ar['sentence_count'].mean():.1f}"
        ],
        "Note": [
            "Higher = easier",
            "Higher = harder",
            "Higher = longer sentences",
            "Total sentences"
        ]
    })
    st.dataframe(read_summary, width='stretch', hide_index=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 - Interactive Text Analysis
# ═══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.header("🔍 Analyze Your Own Text")
    st.markdown(
        "Paste any text — we'll predict whether it reads more like **AI or human** writing "
        "by comparing its metrics against dataset averages."
    )

    col_btn1, col_btn2, _ = st.columns([1, 1, 3])
    if col_btn1.button("📄 Random Human Sample"):
        sample = load_data()[load_data()['generated'] == 0].sample(1, random_state=None)
        st.session_state['user_text'] = sample['text'].values[0][:1500]
    if col_btn2.button("🤖 Random AI Sample"):
        sample = load_data()[load_data()['generated'] == 1].sample(1, random_state=None)
        st.session_state['user_text'] = sample['text'].values[0][:1500]

    default_text = st.session_state.get('user_text', '')
    user_text = st.text_area(
        "Paste your text here (min. 50 words):",
        value=default_text,
        height=220,
        placeholder="Paste or type the text you want to analyze..."
    )

    analyze_btn = st.button("🔎 Analyze", type="primary", use_container_width=False)

    if analyze_btn and user_text and len(user_text.split()) >= 50:
        vocab = vocabulary_richness(user_text)
        read  = readability_metrics(user_text)

        if vocab and read:
            st.markdown("---")
            st.subheader("📊 Metric Results")

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("TTR", f"{vocab['ttr']:.4f}",
                      help="Type-Token Ratio: unique / total words")
            m2.metric("Avg Word Length", f"{vocab['avg_word_length']:.2f}",
                      help="Average number of characters per word")
            m3.metric("Flesch Reading Ease", f"{read['flesch_reading_ease']:.1f}",
                      help="100 = very easy, 0 = very hard")
            m4.metric("FK Grade", f"{read['flesch_kincaid_grade']:.1f}",
                      help="US school grade level")
            m5.metric("Avg Sentence Length", f"{read['avg_sentence_length']:.1f}",
                      help="Words per sentence")

            st.markdown("---")

            st.subheader("📈 Comparison with Dataset Averages")

            metrics_info = [
                ("TTR",              vocab['ttr'],                    hv['ttr'].mean(),                    av['ttr'].mean()),
                ("Avg Word Len.",    vocab['avg_word_length'],         hv['avg_word_length'].mean(),         av['avg_word_length'].mean()),
                ("Flesch Ease /10", read['flesch_reading_ease'] / 10, hr['flesch_reading_ease'].mean() / 10, ar['flesch_reading_ease'].mean() / 10),
                ("FK Grade",        read['flesch_kincaid_grade'],      hr['flesch_kincaid_grade'].mean(),     ar['flesch_kincaid_grade'].mean()),
                ("Sent. Length",    read['avg_sentence_length'],       hr['avg_sentence_length'].mean(),      ar['avg_sentence_length'].mean()),
            ]

            labels     = [m[0] for m in metrics_info]
            user_vals  = [m[1] for m in metrics_info]
            human_vals = [m[2] for m in metrics_info]
            ai_vals    = [m[3] for m in metrics_info]

            x = np.arange(len(labels))
            width = 0.25

            fig, ax = plt.subplots(figsize=(11, 4))
            ax.bar(x - width, human_vals, width, label="Human Avg.", color=HUMAN_COLOR, alpha=0.75)
            ax.bar(x,         ai_vals,    width, label="AI Avg.",    color=AI_COLOR,    alpha=0.75)
            ax.bar(x + width, user_vals,  width, label="Your Text",  color="#22c55e",   alpha=0.9, edgecolor='white', linewidth=1.5)

            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=10)
            ax.set_title("Your Text vs Human vs AI Averages", fontweight="bold")
            ax.legend()
            ax.grid(axis="y", alpha=0.3)
            ax.spines[['top', 'right']].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            st.markdown("---")
            st.subheader("🎯 Prediction")

            feature_names = ["TTR", "Avg Word Length", "Flesch Reading Ease",
                             "FK Grade", "Avg Sentence Length"]

            user_f  = np.array([vocab['ttr'], vocab['avg_word_length'],
                                 read['flesch_reading_ease'], read['flesch_kincaid_grade'],
                                 read['avg_sentence_length']], dtype=float)

            human_f = np.array([hv['ttr'].mean(), hv['avg_word_length'].mean(),
                                 hr['flesch_reading_ease'].mean(), hr['flesch_kincaid_grade'].mean(),
                                 hr['avg_sentence_length'].mean()], dtype=float)

            ai_f    = np.array([av['ttr'].mean(), av['avg_word_length'].mean(),
                                 ar['flesch_reading_ease'].mean(), ar['flesch_kincaid_grade'].mean(),
                                 ar['avg_sentence_length'].mean()], dtype=float)

            feature_range = np.abs(human_f - ai_f) + 1e-9
            d_human = np.sqrt(np.sum(((user_f - human_f) / feature_range) ** 2))
            d_ai    = np.sqrt(np.sum(((user_f - ai_f)    / feature_range) ** 2))

            total       = d_human + d_ai
            human_score = (1 - d_human / total) * 100
            ai_score    = (1 - d_ai    / total) * 100

            col_v1, col_v2 = st.columns(2)

            with col_v1:
                if human_score >= ai_score:
                    st.success(f"### 👤 Looks like Human Writing\n**{human_score:.0f}%** human, {ai_score:.0f}% AI")
                else:
                    st.error(f"### 🤖 Looks like AI Writing\n**{ai_score:.0f}%** AI, {human_score:.0f}% human")

                st.progress(int(human_score), text=f"Human likeness: {human_score:.0f}%")

            with col_v2:
                per_feature_diff = np.abs(user_f - human_f) / feature_range - np.abs(user_f - ai_f) / feature_range
                st.markdown("**Which metrics drive this prediction?**")
                for name, diff in zip(feature_names, per_feature_diff):
                    if diff > 0:
                        st.markdown(f"- **{name}**: closer to AI ↗")
                    else:
                        st.markdown(f"- **{name}**: closer to Human ↙")

            st.caption(
                "⚠️ This is a simple metric-based estimate, not an ML model. "
                "It measures normalized Euclidean distance to dataset averages across 5 statistical features."
            )

    elif analyze_btn and user_text and len(user_text.split()) < 50:
        st.warning(f"Text is too short ({len(user_text.split())} words). Please enter at least 50 words.")
    elif not analyze_btn:
        st.info("👆 Paste your text above, then click **Analyze**.")


# ── Footer ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="
    margin-top: 40px;
    padding: 20px 32px;
    background: rgba(255,255,255,0.02);
    border-top: 1px solid rgba(59,130,246,0.15);
    border-radius: 0 0 12px 12px;
    text-align: center;
">
    <p style="color:#475569; font-size:0.82rem; margin:0; letter-spacing:0.3px;">
        🤖 <strong style="color:#60a5fa;">AI vs Human Writing Style Analyzer</strong>
        &nbsp;·&nbsp; Dataset: Training_Essay_Data.csv
        &nbsp;·&nbsp; Techniques: TTR · N-gram · Flesch Readability
    </p>
</div>
""", unsafe_allow_html=True)
