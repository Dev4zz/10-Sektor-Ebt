"""
Dashboard Analisis Sentimen & Topic/Aspect - 10 Sektor EBT Indonesia
Dijalankan dengan: streamlit run app.py
Sumber data: master_sentiment_3.csv (+ folder precomputed/)
"""

import os
import hashlib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

APP_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(
    page_title="Dashboard Sentimen EBT Indonesia",
    layout="wide",
    initial_sidebar_state="expanded",
)

SENTIMENT_COLORS = {"Positif": "#2E7D32", "Netral": "#9E9E9E", "Negatif": "#C62828"}
SENTIMENT_ORDER = ["Positif", "Netral", "Negatif"]

# ---------------------------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------------------------
@st.cache_data
def load_master():
    df = pd.read_csv(os.path.join(APP_DIR, "master_sentiment_3.csv"))
    df["tanggal"] = pd.to_datetime(df["tanggal"], errors="coerce")
    df["sentiment"] = pd.Categorical(df["sentiment"], categories=SENTIMENT_ORDER, ordered=True)
    return df


@st.cache_data
def load_precomputed():
    d = {}
    files = {
        "topics": "precomputed/topics_summary.csv",
        "aspects_long": "precomputed/aspects_long.csv",
        "aspects_summary": "precomputed/aspects_summary.csv",
        "uni": "precomputed/keywords_unigram.csv",
        "bi": "precomputed/keywords_bigram.csv",
        "tri": "precomputed/keywords_trigram.csv",
        "tfidf": "precomputed/tfidf_keywords.csv",
        "tfidf_sent": "precomputed/tfidf_keywords_by_sentiment.csv",
    }
    for k, path in files.items():
        try:
            d[k] = pd.read_csv(os.path.join(APP_DIR, path))
        except FileNotFoundError:
            d[k] = pd.DataFrame()
    if not d["aspects_long"].empty:
        d["aspects_long"]["tanggal"] = pd.to_datetime(d["aspects_long"]["tanggal"], errors="coerce")
    return d


@st.cache_data
def mask_usernames(series: pd.Series) -> pd.Series:
    """Samarkan identitas akun/sumber -> User#XXXX (hash pendek, konsisten)."""
    def _mask(v):
        if pd.isna(v) or str(v).strip() == "":
            return "Tidak diketahui"
        if str(v) == "@Anonim":
            return "Anonim"
        h = hashlib.sha256(str(v).encode("utf-8")).hexdigest()[:6].upper()
        return f"User#{h}"
    return series.apply(_mask)


df_full = load_master()
pre = load_precomputed()

with st.sidebar:
    st.title("EBT Sentiment Dashboard")
    st.caption("Sumber: master_sentiment_3.csv (sudah dibersihkan & dilabeli sentimen)")
    st.markdown("---")
    sektor_opt = ["Semua Sektor"] + sorted(df_full["sektor"].dropna().unique().tolist())
    sel_sektor = st.multiselect("Sektor EBT", sektor_opt[1:], default=sektor_opt[1:])
    platform_opt = sorted(df_full["platform"].dropna().unique().tolist())
    sel_platform = st.multiselect("Platform", platform_opt, default=platform_opt)
    sent_opt = SENTIMENT_ORDER
    sel_sentiment = st.multiselect("Sentimen", sent_opt, default=sent_opt)

    min_date = df_full["tanggal"].min()
    max_date = df_full["tanggal"].max()
    if pd.isna(min_date) or pd.isna(max_date):
        date_range = None
    else:
        date_range = st.date_input(
            "Rentang Tanggal", value=(min_date.date(), max_date.date()),
            min_value=min_date.date(), max_value=max_date.date(),
        )
    st.markdown("---")
    st.caption(
        "Filter di sidebar ini berlaku untuk seluruh tab kecuali dinyatakan lain. "
        "Data pribadi (username/akun) telah disamarkan."
    )

# apply global filters
mask = (
    df_full["sektor"].isin(sel_sektor if sel_sektor else sektor_opt[1:])
    & df_full["platform"].isin(sel_platform if sel_platform else platform_opt)
    & df_full["sentiment"].astype(str).isin(sel_sentiment if sel_sentiment else sent_opt)
)
if date_range and isinstance(date_range, tuple) and len(date_range) == 2:
    start_d, end_d = date_range
    mask &= (df_full["tanggal"].dt.date >= start_d) & (df_full["tanggal"].dt.date <= end_d)

df = df_full[mask].copy()

if df.empty:
    st.warning("Tidak ada data yang cocok dengan filter yang dipilih. Silakan ubah filter di sidebar.")
    st.stop()


def pct(n, d):
    return round(100 * n / d, 2) if d else 0.0


def sentiment_counts(frame):
    c = frame["sentiment"].value_counts()
    return {s: int(c.get(s, 0)) for s in SENTIMENT_ORDER}


tabs = st.tabs([
    "1. Executive Overview",
    "2. Sector & Sentiment",
    "3. Topic Analysis",
    "4. Aspect Analysis",
    "5. Keyword Analysis",
    "6. Platform Analysis",
    "7. Time Analysis",
    "8. Data Explorer",
])

# ===========================================================================
# TAB 1 - EXECUTIVE OVERVIEW
# ===========================================================================
with tabs[0]:
    st.header("Executive Overview")
    st.caption("Ringkasan tingkat tinggi berdasarkan data & filter yang sedang aktif.")

    sc = sentiment_counts(df)
    total = len(df)
    n_sektor = df["sektor"].nunique()
    n_platform = df["platform"].nunique()
    n_topik = df["topic_id"].nunique()
    date_min = df["tanggal"].min()
    date_max = df["tanggal"].max()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Data (Komentar)", f"{total:,}")
    c2.metric("Sektor EBT Tercakup", n_sektor)
    c3.metric("Platform Tercakup", n_platform)
    c4.metric("Total Topik Terdeteksi", n_topik)

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("% Positif", f"{pct(sc['Positif'], total)}%")
    c6.metric("% Netral", f"{pct(sc['Netral'], total)}%")
    c7.metric("% Negatif", f"{pct(sc['Negatif'], total)}%")
    if pd.notna(date_min) and pd.notna(date_max):
        c8.metric("Rentang Tanggal", f"{date_min.date()} s.d. {date_max.date()}")
    else:
        c8.metric("Rentang Tanggal", "N/A")

    st.markdown("### Ringkasan Otomatis (Executive Summary)")

    vol_by_sektor = df["sektor"].value_counts()
    top_volume_sektor = vol_by_sektor.idxmax() if len(vol_by_sektor) else "N/A"

    neg_rate_sektor = df.groupby("sektor")["sentiment"].apply(
        lambda s: pct((s == "Negatif").sum(), len(s))
    ).sort_values(ascending=False)
    pos_rate_sektor = df.groupby("sektor")["sentiment"].apply(
        lambda s: pct((s == "Positif").sum(), len(s))
    ).sort_values(ascending=False)
    top_neg_sektor = neg_rate_sektor.index[0] if len(neg_rate_sektor) else "N/A"
    top_pos_sektor = pos_rate_sektor.index[0] if len(pos_rate_sektor) else "N/A"

    dominant_sent = max(sc, key=sc.get)

    asp = pre["aspects_summary"]
    if not asp.empty:
        asp_f = asp[asp["mention_count"] >= 20]
        top_concern = asp_f.sort_values("negativity_rate", ascending=False).iloc[0] if len(asp_f) else None
        top_benefit = asp_f.sort_values("positive_pct", ascending=False).iloc[0] if len(asp_f) else None
    else:
        top_concern = top_benefit = None

    weekly = df.dropna(subset=["minggu"]).groupby("minggu").size().sort_index()
    trend_note = ""
    if len(weekly) >= 2:
        last_val, prev_val = weekly.iloc[-1], weekly.iloc[-2]
        if last_val > prev_val * 1.2:
            trend_note = "meningkat dibanding periode mingguan sebelumnya"
        elif last_val < prev_val * 0.8:
            trend_note = "menurun dibanding periode mingguan sebelumnya"
        else:
            trend_note = "relatif stabil dibanding periode mingguan sebelumnya"

    summary_lines = [
        f"- **Sentimen dominan** pada percakapan EBT (sesuai filter aktif) adalah **{dominant_sent}** "
        f"({sc[dominant_sent]:,} dari {total:,} komentar, {pct(sc[dominant_sent], total)}%).",
        f"- **Sektor dengan volume percakapan tertinggi**: **{top_volume_sektor}** "
        f"({vol_by_sektor.iloc[0]:,} komentar, {pct(vol_by_sektor.iloc[0], total)}% dari total data yang difilter).",
        f"- **Sektor dengan tingkat negativitas (negativity rate) tertinggi**: **{top_neg_sektor}** "
        f"({round(neg_rate_sektor.iloc[0],2)}% komentarnya berlabel Negatif). "
        f"Catatan: rate ini dihitung terhadap volume sektor itu sendiri, bukan volume absolut.",
        f"- **Sektor dengan tingkat positivitas tertinggi**: **{top_pos_sektor}** "
        f"({round(pos_rate_sektor.iloc[0],2)}% komentarnya berlabel Positif).",
    ]
    if top_concern is not None:
        summary_lines.append(
            f"- **Kekhawatiran utama masyarakat** (aspek dengan negativity rate tertinggi, minimal 20 mention): "
            f"**{top_concern['aspect'].replace('_',' ')}** ({top_concern['negativity_rate']}% negatif dari "
            f"{int(top_concern['mention_count'])} mention)."
        )
    if top_benefit is not None:
        summary_lines.append(
            f"- **Manfaat EBT yang paling diapresiasi** (aspek dengan positivity rate tertinggi, minimal 20 mention): "
            f"**{top_benefit['aspect'].replace('_',' ')}** ({top_benefit['positive_pct']}% positif dari "
            f"{int(top_benefit['mention_count'])} mention)."
        )
    if trend_note:
        summary_lines.append(f"- **Tren volume mingguan terbaru**: {trend_note} (lihat detail di tab Time Analysis).")

    st.markdown("\n".join(summary_lines))
    st.info(
        "Catatan interpretasi: pernyataan di atas bersifat **deskriptif/faktual** berdasarkan agregasi data "
        "yang tersedia. Ini **bukan** klaim sebab-akibat (kausal) dan tidak menggambarkan opini publik Indonesia "
        "secara keseluruhan, karena data berasal dari komentar media sosial/portal berita yang tidak representatif "
        "secara statistik terhadap populasi. Lihat tab Data Explorer & README untuk keterbatasan lengkap."
    )

# ===========================================================================
# TAB 2 - SECTOR & SENTIMENT ANALYSIS
# ===========================================================================
with tabs[1]:
    st.header("Sector & Sentiment Analysis")

    colA, colB = st.columns([1, 1])
    with colA:
        st.subheader("Distribusi Sentimen Keseluruhan")
        sc = sentiment_counts(df)
        donut_df = pd.DataFrame({"sentiment": list(sc.keys()), "count": list(sc.values())})
        fig = px.pie(
            donut_df, names="sentiment", values="count", hole=0.55,
            color="sentiment", color_discrete_map=SENTIMENT_COLORS,
        )
        fig.update_traces(textinfo="label+percent+value")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(
            donut_df.assign(percentage=lambda d: (100 * d["count"] / d["count"].sum()).round(2)),
            hide_index=True, use_container_width=True,
        )

    with colB:
        st.subheader("Volume Komentar per Sektor")
        vol = df["sektor"].value_counts().reset_index()
        vol.columns = ["sektor", "count"]
        fig2 = px.bar(vol.sort_values("count"), x="count", y="sektor", orientation="h",
                      text="count", color_discrete_sequence=["#1565C0"])
        fig2.update_layout(yaxis_title="", xaxis_title="Jumlah Komentar")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Komposisi Sentimen per Sektor (100% Stacked)")
    ct = pd.crosstab(df["sektor"], df["sentiment"], normalize="index").reindex(columns=SENTIMENT_ORDER, fill_value=0) * 100
    ct_abs = pd.crosstab(df["sektor"], df["sentiment"]).reindex(columns=SENTIMENT_ORDER, fill_value=0)
    ct = ct.round(2).reset_index().melt(id_vars="sektor", var_name="sentiment", value_name="percentage")
    fig3 = px.bar(
        ct, x="percentage", y="sektor", color="sentiment", orientation="h",
        color_discrete_map=SENTIMENT_COLORS, barmode="stack",
        category_orders={"sentiment": SENTIMENT_ORDER},
    )
    fig3.update_layout(xaxis_title="% Komentar", yaxis_title="")
    st.plotly_chart(fig3, use_container_width=True)
    with st.expander("Lihat jumlah absolut per sektor per sentimen"):
        st.dataframe(ct_abs, use_container_width=True)

    st.subheader("Negativity Rate per Sektor")
    neg_rate = (ct_abs["Negatif"] / ct_abs.sum(axis=1) * 100).round(2).sort_values(ascending=False)
    neg_rate.name = "negativity_rate"
    fig4 = px.bar(
        neg_rate.reset_index(), x="sektor", y="negativity_rate",
        color_discrete_sequence=["#C62828"], text="negativity_rate",
    )
    fig4.update_layout(yaxis_title="Negativity Rate (%)", xaxis_title="")
    st.plotly_chart(fig4, use_container_width=True)
    st.caption(
        "Negativity rate = proporsi komentar Negatif **di dalam sektor itu sendiri**. Sektor bervolume kecil "
        "dapat memiliki rate tinggi/rendah yang lebih fluktuatif -- perhatikan jumlah absolut sebelum menarik kesimpulan."
    )

    st.subheader("Tren Sentimen dari Waktu ke Waktu")
    weekly_sent = df.dropna(subset=["minggu"]).groupby(["minggu", "sentiment"]).size().reset_index(name="count")
    weekly_sent = weekly_sent.sort_values("minggu")
    fig5 = px.line(
        weekly_sent, x="minggu", y="count", color="sentiment", markers=True,
        color_discrete_map=SENTIMENT_COLORS, category_orders={"sentiment": SENTIMENT_ORDER},
    )
    fig5.update_layout(xaxis_title="Minggu", yaxis_title="Jumlah Komentar", xaxis_tickangle=-45)
    st.plotly_chart(fig5, use_container_width=True)

    st.subheader("Sampel Komentar Representatif per Sektor")
    pick_sektor = st.selectbox("Pilih sektor", sorted(df["sektor"].unique()), key="sample_sektor")
    sample_df = df[df["sektor"] == pick_sektor].copy()
    sample_df["sumber"] = mask_usernames(sample_df["sumber"])
    for sent in SENTIMENT_ORDER:
        subset = sample_df[sample_df["sentiment"] == sent]
        if len(subset):
            st.markdown(f"**Contoh komentar {sent}** ({len(subset)} tersedia)")
            for _, r in subset.sample(min(2, len(subset)), random_state=1).iterrows():
                st.markdown(f"> {str(r['text_content'])[:280]}  \n*({r['platform']}, {r['sumber']})*")

# ===========================================================================
# TAB 3 - TOPIC ANALYSIS
# ===========================================================================
with tabs[2]:
    st.header("Topic Analysis")
    st.caption(
        "Metode: NMF (Non-negative Matrix Factorization) di atas TF-IDF, dijalankan per sektor. "
        "Jumlah topik mengikuti heuristik skala data (bukan angka tetap)."
    )

    topics_df = pre["topics"]
    if topics_df.empty:
        st.warning("File topics_summary.csv tidak ditemukan.")
    else:
        topics_view = topics_df[topics_df["sektor"].isin(df["sektor"].unique())]

        st.subheader("Topik Terbesar per Sektor")
        top_per_sektor = (
            topics_view.sort_values("mention_count", ascending=False)
            .groupby("sektor").head(1)
            .sort_values("mention_count", ascending=False)
        )
        fig = px.bar(
            top_per_sektor, x="mention_count", y="sektor", orientation="h",
            color="dominant_sentiment", color_discrete_map=SENTIMENT_COLORS,
            hover_data=["topic_name", "mention_percentage", "negative_rate"],
        )
        fig.update_layout(yaxis_title="", xaxis_title="Jumlah Mention (Topik Terbesar)")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Eksplorasi Topik per Sektor")
        pick_sektor_t = st.selectbox("Pilih sektor", sorted(topics_view["sektor"].unique()), key="topic_sektor")
        tv = topics_view[topics_view["sektor"] == pick_sektor_t].sort_values("mention_count", ascending=False)
        st.dataframe(
            tv[["topic_name", "topic_keywords", "mention_count", "mention_percentage",
                "dominant_sentiment", "negative_rate", "topic_confidence"]],
            hide_index=True, use_container_width=True,
        )

        fig_t = px.bar(
            tv, x="mention_count", y="topic_name", orientation="h",
            color="negative_rate", color_continuous_scale="Reds",
            hover_data=["topic_keywords", "dominant_sentiment"],
        )
        fig_t.update_layout(yaxis_title="", xaxis_title="Jumlah Mention", coloraxis_colorbar_title="Neg. Rate (%)")
        st.plotly_chart(fig_t, use_container_width=True)

        pick_topic = st.selectbox("Lihat representative comments untuk topik:", tv["topic_name"].tolist(), key="topic_pick")
        row = tv[tv["topic_name"] == pick_topic].iloc[0]
        st.markdown(f"**Keywords:** {row['topic_keywords']}")
        st.markdown(f"**Confidence rata-rata:** {row['topic_confidence']}")
        for c in str(row["representative_comments"]).split(" || "):
            if c.strip():
                st.markdown(f"> {c}")

        st.subheader("Tren Topik dari Waktu ke Waktu (Top 6 Topik Terbesar - Keseluruhan Filter)")
        top6 = topics_view.sort_values("mention_count", ascending=False).head(6)["topic_id"].tolist()
        trend_src = df[df["topic_id"].isin(top6)].dropna(subset=["minggu"])
        if len(trend_src):
            trend = trend_src.groupby(["minggu", "topic_name"]).size().reset_index(name="count").sort_values("minggu")
            fig_trend = px.line(trend, x="minggu", y="count", color="topic_name", markers=True)
            fig_trend.update_layout(xaxis_tickangle=-45, xaxis_title="Minggu", yaxis_title="Jumlah Mention")
            st.plotly_chart(fig_trend, use_container_width=True)
        else:
            st.info("Tidak ada data tren untuk topik-topik ini pada filter yang aktif.")

# ===========================================================================
# TAB 4 - ASPECT ANALYSIS
# ===========================================================================
with tabs[3]:
    st.header("Aspect Analysis")
    st.caption(
        "Metode: pendekatan lexicon Bahasa Indonesia + pemecahan klausa (clause-splitting), bukan model ML. "
        "Satu komentar dapat memiliki lebih dari satu aspek dengan sentimen berbeda-beda. "
        "Lihat README untuk keterbatasan metodologi ini."
    )

    al = pre["aspects_long"]
    if al.empty:
        st.warning("File aspects_long.csv tidak ditemukan.")
    else:
        al_f = al[
            al["sektor"].isin(df["sektor"].unique())
            & al["platform"].isin(df["platform"].unique())
        ].copy()
        if date_range and isinstance(date_range, tuple) and len(date_range) == 2:
            al_f = al_f[(al_f["tanggal"].dt.date >= start_d) & (al_f["tanggal"].dt.date <= end_d)]

        if al_f.empty:
            st.info("Tidak ada mention aspek pada filter yang aktif.")
        else:
            agg = al_f.groupby("aspect").agg(mention_count=("id_unik", "count")).reset_index()
            sent_pivot = (
                al_f.groupby(["aspect", "aspect_sentiment"]).size().unstack(fill_value=0)
                .reindex(columns=SENTIMENT_ORDER, fill_value=0).reset_index()
            )
            asum = agg.merge(sent_pivot, on="aspect", how="left")
            for s in SENTIMENT_ORDER:
                asum[f"{s.lower()}_pct"] = (100 * asum[s] / asum["mention_count"]).round(2)
            asum["negativity_rate"] = asum["negatif_pct"]
            asum = asum.sort_values("mention_count", ascending=False)
            asum["aspect_label"] = asum["aspect"].str.replace("_", " ")

            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Aspek Paling Banyak Dibahas")
                fig = px.bar(asum, x="mention_count", y="aspect_label", orientation="h",
                             color_discrete_sequence=["#1565C0"])
                fig.update_layout(yaxis_title="", xaxis_title="Jumlah Mention",
                                   yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(fig, use_container_width=True)
            with c2:
                st.subheader("Sentimen per Aspek (100% Stacked)")
                melt = asum.melt(id_vars="aspect_label", value_vars=SENTIMENT_ORDER, var_name="sentiment", value_name="count")
                fig2 = px.bar(melt, x="count", y="aspect_label", color="sentiment", orientation="h",
                              barmode="stack", color_discrete_map=SENTIMENT_COLORS,
                              category_orders={"sentiment": SENTIMENT_ORDER})
                fig2.update_layout(yaxis_title="", xaxis_title="Jumlah Mention")
                st.plotly_chart(fig2, use_container_width=True)

            c3, c4 = st.columns(2)
            with c3:
                st.metric(
                    "Aspek Paling Negatif",
                    asum.sort_values("negativity_rate", ascending=False).iloc[0]["aspect_label"],
                    f"{asum.sort_values('negativity_rate', ascending=False).iloc[0]['negativity_rate']}% negatif",
                )
            with c4:
                st.metric(
                    "Aspek Paling Positif",
                    asum.sort_values("positif_pct", ascending=False).iloc[0]["aspect_label"],
                    f"{asum.sort_values('positif_pct', ascending=False).iloc[0]['positif_pct']}% positif",
                )

            st.subheader("Heatmap Aspek vs Sentimen (%)")
            heat = asum.set_index("aspect_label")[["positif_pct", "netral_pct", "negatif_pct"]]
            heat.columns = ["Positif (%)", "Netral (%)", "Negatif (%)"]
            fig_heat = px.imshow(
                heat, text_auto=True, aspect="auto", color_continuous_scale="RdYlGn_r",
                labels=dict(color="%"),
            )
            st.plotly_chart(fig_heat, use_container_width=True)

            st.subheader("Contoh Komentar per Aspek")
            pick_aspect = st.selectbox("Pilih aspek", asum["aspect"].tolist(), key="aspect_pick")
            ids = al_f[al_f["aspect"] == pick_aspect]["id_unik"].unique()
            examples = df[df["id_unik"].isin(ids)].copy()
            examples["sumber"] = mask_usernames(examples["sumber"])
            for sent in SENTIMENT_ORDER:
                sub = examples[examples["sentiment"] == sent]
                if len(sub):
                    st.markdown(f"**{sent}** ({len(sub)})")
                    for _, r in sub.sample(min(2, len(sub)), random_state=2).iterrows():
                        st.markdown(f"> {str(r['text_content'])[:280]}  \n*({r['sektor']}, {r['platform']})*")

# ===========================================================================
# TAB 5 - KEYWORD ANALYSIS
# ===========================================================================
with tabs[4]:
    st.header("Keyword Analysis")

    sektor_filter_kw = st.selectbox(
        "Filter sektor untuk n-gram & TF-IDF", ["SEMUA SEKTOR"] + sorted(df["sektor"].unique().tolist()),
        key="kw_sektor",
    )

    def show_ngram(name, ngram_df, n_display=15):
        sub = ngram_df[ngram_df["sektor"] == sektor_filter_kw].head(n_display)
        if sub.empty:
            st.info(f"Tidak ada data {name} untuk sektor ini.")
            return
        fig = px.bar(sub.sort_values("count"), x="count", y="ngram", orientation="h",
                     color_discrete_sequence=["#1565C0"])
        fig.update_layout(yaxis_title="", xaxis_title="Frekuensi", height=420)
        st.plotly_chart(fig, use_container_width=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Top Unigram")
        show_ngram("unigram", pre["uni"])
    with c2:
        st.subheader("Top Bigram")
        show_ngram("bigram", pre["bi"])
    with c3:
        st.subheader("Top Trigram")
        show_ngram("trigram", pre["tri"])

    st.subheader(f"TF-IDF Keywords — {sektor_filter_kw}")
    tfidf_sub = pre["tfidf"][pre["tfidf"]["sektor"] == sektor_filter_kw] if sektor_filter_kw != "SEMUA SEKTOR" else pre["tfidf"]
    if not tfidf_sub.empty:
        fig_tfidf = px.bar(
            tfidf_sub.sort_values("tfidf_score").tail(20), x="tfidf_score", y="keyword", orientation="h",
            color_discrete_sequence=["#6A1B9A"],
        )
        fig_tfidf.update_layout(yaxis_title="", xaxis_title="Skor TF-IDF rata-rata")
        st.plotly_chart(fig_tfidf, use_container_width=True)
    else:
        st.info("Pilih satu sektor untuk melihat TF-IDF keywords.")

    st.subheader("Keyword Dominan: Komentar Positif vs Negatif (Keseluruhan Dataset Terfilter Sentimen)")
    tfs = pre["tfidf_sent"]
    c4, c5 = st.columns(2)
    with c4:
        st.markdown("**Keyword Positif**")
        sub = tfs[tfs["sentiment"] == "Positif"].sort_values("tfidf_score").tail(15)
        if len(sub):
            fig = px.bar(sub, x="tfidf_score", y="keyword", orientation="h", color_discrete_sequence=["#2E7D32"])
            fig.update_layout(yaxis_title="", xaxis_title="Skor TF-IDF")
            st.plotly_chart(fig, use_container_width=True)
    with c5:
        st.markdown("**Keyword Negatif**")
        sub = tfs[tfs["sentiment"] == "Negatif"].sort_values("tfidf_score").tail(15)
        if len(sub):
            fig = px.bar(sub, x="tfidf_score", y="keyword", orientation="h", color_discrete_sequence=["#C62828"])
            fig.update_layout(yaxis_title="", xaxis_title="Skor TF-IDF")
            st.plotly_chart(fig, use_container_width=True)

    with st.expander("Word Cloud (visual tambahan)"):
        try:
            from wordcloud import WordCloud
            import matplotlib.pyplot as plt

            uni_sub = pre["uni"][pre["uni"]["sektor"] == sektor_filter_kw]
            freq = dict(zip(uni_sub["ngram"], uni_sub["count"]))
            if freq:
                wc = WordCloud(width=900, height=380, background_color="white", colormap="viridis").generate_from_frequencies(freq)
                fig_wc, ax = plt.subplots(figsize=(9, 4))
                ax.imshow(wc, interpolation="bilinear")
                ax.axis("off")
                st.pyplot(fig_wc)
            else:
                st.info("Tidak cukup data untuk word cloud.")
        except ImportError:
            st.info("Package wordcloud tidak terpasang.")

# ===========================================================================
# TAB 6 - PLATFORM ANALYSIS
# ===========================================================================
with tabs[5]:
    st.header("Platform Analysis")

    vol_p = df["platform"].value_counts().reset_index()
    vol_p.columns = ["platform", "count"]
    vol_p["percentage"] = (100 * vol_p["count"] / vol_p["count"].sum()).round(2)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Volume per Platform")
        fig = px.bar(vol_p.sort_values("count"), x="count", y="platform", orientation="h",
                     text="count", color_discrete_sequence=["#1565C0"])
        fig.update_layout(yaxis_title="", xaxis_title="Jumlah Komentar")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.subheader("Persentase Volume per Platform")
        fig2 = px.pie(vol_p, names="platform", values="count", hole=0.4)
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Sentimen per Platform (100% Stacked)")
    ctp = pd.crosstab(df["platform"], df["sentiment"], normalize="index").reindex(columns=SENTIMENT_ORDER, fill_value=0) * 100
    ctp_abs = pd.crosstab(df["platform"], df["sentiment"]).reindex(columns=SENTIMENT_ORDER, fill_value=0)
    ctp_m = ctp.round(2).reset_index().melt(id_vars="platform", var_name="sentiment", value_name="percentage")
    fig3 = px.bar(ctp_m, x="percentage", y="platform", color="sentiment", orientation="h",
                  color_discrete_map=SENTIMENT_COLORS, barmode="stack",
                  category_orders={"sentiment": SENTIMENT_ORDER})
    fig3.update_layout(xaxis_title="% Komentar", yaxis_title="")
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Negativity Rate per Platform")
    neg_rate_p = (ctp_abs["Negatif"] / ctp_abs.sum(axis=1) * 100).round(2).sort_values(ascending=False)
    neg_rate_p.name = "negativity_rate"
    fig4 = px.bar(neg_rate_p.reset_index(), x="platform", y="negativity_rate", text="negativity_rate",
                  color_discrete_sequence=["#C62828"])
    fig4.update_layout(yaxis_title="Negativity Rate (%)", xaxis_title="")
    st.plotly_chart(fig4, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Topik Utama per Platform")
        pick_platform = st.selectbox("Pilih platform", sorted(df["platform"].unique()), key="platform_topic")
        top_topics_p = (
            df[df["platform"] == pick_platform]["topic_name"].value_counts().head(8).reset_index()
        )
        top_topics_p.columns = ["topic_name", "count"]
        fig5 = px.bar(top_topics_p.sort_values("count"), x="count", y="topic_name", orientation="h",
                      color_discrete_sequence=["#00838F"])
        fig5.update_layout(yaxis_title="", xaxis_title="Jumlah Mention")
        st.plotly_chart(fig5, use_container_width=True)
    with c4:
        st.subheader("Aspek Utama per Platform")
        if not al.empty:
            al_p = al[al["platform"] == pick_platform]
            top_aspects_p = al_p["aspect"].value_counts().head(8).reset_index()
            top_aspects_p.columns = ["aspect", "count"]
            top_aspects_p["aspect"] = top_aspects_p["aspect"].str.replace("_", " ")
            if len(top_aspects_p):
                fig6 = px.bar(top_aspects_p.sort_values("count"), x="count", y="aspect", orientation="h",
                              color_discrete_sequence=["#EF6C00"])
                fig6.update_layout(yaxis_title="", xaxis_title="Jumlah Mention")
                st.plotly_chart(fig6, use_container_width=True)
            else:
                st.info("Tidak ada mention aspek untuk platform ini.")

# ===========================================================================
# TAB 7 - TIME ANALYSIS
# ===========================================================================
with tabs[6]:
    st.header("Time Analysis")

    weekly_all = df.dropna(subset=["minggu"]).groupby("minggu").agg(
        volume=("id_unik", "count"),
        negatif=("sentiment", lambda s: (s == "Negatif").sum()),
        positif=("sentiment", lambda s: (s == "Positif").sum()),
    ).reset_index().sort_values("minggu")
    weekly_all["negativity_rate"] = (100 * weekly_all["negatif"] / weekly_all["volume"]).round(2)

    st.subheader("Tren Volume Mingguan")
    fig = px.line(weekly_all, x="minggu", y="volume", markers=True, color_discrete_sequence=["#1565C0"])
    fig.update_layout(xaxis_tickangle=-45, xaxis_title="Minggu", yaxis_title="Jumlah Komentar")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Tren Sentimen Mingguan")
    weekly_sent2 = df.dropna(subset=["minggu"]).groupby(["minggu", "sentiment"]).size().reset_index(name="count").sort_values("minggu")
    fig2 = px.area(weekly_sent2, x="minggu", y="count", color="sentiment", color_discrete_map=SENTIMENT_COLORS,
                   category_orders={"sentiment": SENTIMENT_ORDER})
    fig2.update_layout(xaxis_tickangle=-45, xaxis_title="Minggu", yaxis_title="Jumlah Komentar")
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Deteksi Periode Lonjakan Percakapan")
    if len(weekly_all) >= 4:
        mean_v, std_v = weekly_all["volume"].mean(), weekly_all["volume"].std()
        weekly_all["z_score"] = ((weekly_all["volume"] - mean_v) / std_v).round(2) if std_v > 0 else 0
        spikes = weekly_all[weekly_all["z_score"] >= 1.5]
        if len(spikes):
            st.warning(
                f"Terdeteksi {len(spikes)} minggu dengan volume jauh di atas rata-rata "
                f"(z-score >= 1.5, ambang statistik sederhana -- bukan bukti definitif adanya 'lonjakan' dalam arti berita/peristiwa)."
            )
            for _, spk in spikes.iterrows():
                week_df = df[df["minggu"] == spk["minggu"]]
                top_topic = week_df["topic_name"].value_counts().head(1)
                top_sektor_spike = week_df["sektor"].value_counts().head(1)
                st.markdown(
                    f"- **Minggu {spk['minggu']}**: volume {int(spk['volume'])} "
                    f"(z-score {spk['z_score']}), sektor terbanyak: **{top_sektor_spike.index[0] if len(top_sektor_spike) else 'N/A'}**, "
                    f"topik terbanyak: **{top_topic.index[0] if len(top_topic) else 'N/A'}**."
                )
        else:
            st.info("Tidak terdeteksi lonjakan volume signifikan (z-score < 1.5) pada rentang & filter yang aktif.")
    else:
        st.info("Data mingguan terlalu sedikit untuk deteksi lonjakan yang bermakna.")

    st.subheader("Indikasi Komentar Berulang / Berpotensi Terkoordinasi")
    dup = (
        df.groupby(["sektor", "text_clean"]).size().reset_index(name="jumlah_pengulangan")
        .query("jumlah_pengulangan >= 5")
        .sort_values("jumlah_pengulangan", ascending=False)
    )
    if len(dup):
        st.dataframe(dup.head(20), hide_index=True, use_container_width=True)
        st.caption(
            "Baris di atas menunjukkan teks (setelah dibersihkan) yang muncul berulang kali >= 5x pada sektor yang sama. "
            "Ini **indikasi awal** saja (misal: bisa jadi meme viral, template komentar, atau memang kampanye terkoordinasi) -- "
            "bukan kesimpulan pasti tanpa investigasi akun lebih lanjut."
        )
    else:
        st.info("Tidak ditemukan teks yang berulang >= 5x pada filter yang aktif -- tidak ada indikasi kuat kampanye terkoordinasi dari sisi duplikasi teks.")

# ===========================================================================
# TAB 8 - DATA EXPLORER
# ===========================================================================
with tabs[7]:
    st.header("Data Explorer")
    st.caption("Filter tambahan spesifik untuk tab ini (independen dari sidebar, di atas filter sidebar).")

    c1, c2, c3 = st.columns(3)
    with c1:
        topic_opt = ["Semua Topik"] + sorted(df["topic_name"].dropna().unique().tolist())
        pick_topic_de = st.selectbox("Topik", topic_opt, key="de_topic")
    with c2:
        aspect_opt = ["Semua Aspek"] + sorted({a.split(":")[0] for s in df["aspects"].dropna() for a in s.split("|") if a})
        pick_aspect_de = st.selectbox("Aspek", aspect_opt, key="de_aspect")
    with c3:
        search_text = st.text_input("Cari teks (mengandung kata)", key="de_search")

    explorer_df = df.copy()
    if pick_topic_de != "Semua Topik":
        explorer_df = explorer_df[explorer_df["topic_name"] == pick_topic_de]
    if pick_aspect_de != "Semua Aspek":
        explorer_df = explorer_df[explorer_df["aspects"].fillna("").str.contains(pick_aspect_de)]
    if search_text.strip():
        explorer_df = explorer_df[explorer_df["text_clean"].str.contains(search_text.strip().lower(), case=False, na=False)]

    st.markdown(f"**{len(explorer_df):,} komentar cocok dengan filter aktif.**")

    display_df = explorer_df[[
        "id_unik", "sektor", "platform", "sumber", "tanggal", "sentiment",
        "sentiment_score", "topic_name", "aspects", "text_content",
    ]].copy()
    display_df["sumber"] = mask_usernames(display_df["sumber"])
    st.dataframe(display_df, hide_index=True, use_container_width=True, height=450)

    csv_bytes = display_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Download hasil filter (CSV)", data=csv_bytes,
        file_name="ebt_filtered_export.csv", mime="text/csv",
    )
