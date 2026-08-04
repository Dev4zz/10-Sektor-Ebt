"""
Pipeline analisis Topic & Aspect untuk dataset sentimen 10 Sektor EBT.

INPUT : ../master_sentiment.csv (kolom sudah bersih & sudah dilabeli sentimen)
OUTPUT:
  - master_sentiment_3.csv        (dataset asli + kolom topic_id/topic_name/aspects)
  - precomputed/topics_summary.csv
  - precomputed/aspects_long.csv
  - precomputed/aspects_summary.csv
  - precomputed/keywords_unigram.csv
  - precomputed/keywords_bigram.csv
  - precomputed/keywords_trigram.csv
  - precomputed/tfidf_keywords.csv

Metode topic modelling: NMF (Non-negative Matrix Factorization) di atas TF-IDF,
dijalankan TERPISAH per sektor (bukan across-sector) sesuai instruksi analisis
per sektor. NMF dipilih (bukan BERTopic/sentence-transformers) karena teks
sangat pendek (median 12 kata/komentar, banyak slang media sosial) sehingga
embedding kalimat penuh tidak banyak menambah sinyal, sementara NMF+TF-IDF
ringan, deterministik, dan mudah diaudit kata kuncinya. Jumlah topik TIDAK
di-fix manual, melainkan mengikuti heuristik skala data (lihat n_topics_for()).

Aspect-based sentiment: pendekatan lexicon + clause-splitting (bukan model ML),
karena tidak ada model ABSA Bahasa Indonesia siap pakai secara offline yang
andal untuk domain ini. Metodologi & keterbatasannya didokumentasikan di README.
"""

import re
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import NMF

warnings.filterwarnings("ignore")

RNG_SEED = 42
np.random.seed(RNG_SEED)

BASE_DIR = "."
INPUT_CSV = "../master_sentiment.csv"
OUT_CSV = "master_sentiment_3.csv"
PRECOMP_DIR = "precomputed"

# ---------------------------------------------------------------------------
# 1. STOPWORDS
# ---------------------------------------------------------------------------
try:
    from nltk.corpus import stopwords
    ID_STOPWORDS = set(stopwords.words("indonesian"))
except LookupError:
    import nltk
    nltk.download("stopwords", quiet=True)
    from nltk.corpus import stopwords
    ID_STOPWORDS = set(stopwords.words("indonesian"))

SOCMED_NOISE = {
    "yg", "ga", "gak", "gk", "nya", "dong", "deh", "sih", "banget", "bgt",
    "dll", "nih", "kok", "aja", "klo", "kalo", "dgn", "utk", "dr", "dpt",
    "tdk", "jd", "sdh", "krn", "dsb", "wkwk", "wkwkwk", "haha", "hehe",
    "min", "kak", "bang", "gan", "cuy", "woy", "woi", "loh", "lah", "tuh",
    "nder", "sob", "bro", "sis", "fyp", "fypage", "fyi", "cmiiw", "btw",
    "yah", "ye", "ea", "ea2", "eaa", "wkwkw", "anjay", "anjir", "njir",
    "mah", "toh", "kah", "pun", "amp", "quot", "the", "and", "for",
    "gua", "gue", "gw", "lu", "elu", "km", "kmu", "sy", "sya", "org",
    "yaa", "yaaa", "iyaa", "iya", "gt", "gitu", "gini", "emg", "emang",
    "udh", "udah", "blm", "belom", "bs", "bisa2", "gpp", "gapapa",
}
STOPWORDS = ID_STOPWORDS | SOCMED_NOISE

TOKEN_RE = re.compile(r"[a-zA-Z]{2,}")


def tokenize(text):
    return TOKEN_RE.findall(str(text).lower())


def clean_for_vectorizer(text):
    toks = [t for t in tokenize(text) if t not in STOPWORDS]
    return " ".join(toks)


# ---------------------------------------------------------------------------
# 2. LOAD DATA
# ---------------------------------------------------------------------------
print("Loading dataset...")
df = pd.read_csv(INPUT_CSV, encoding="utf-8")
df["tanggal"] = pd.to_datetime(df["tanggal"], errors="coerce")
df["text_clean"] = df["text_clean"].fillna("").astype(str)
df["vec_text"] = df["text_clean"].apply(clean_for_vectorizer)
df["id_unik"] = df["id_unik"].astype(str)

SEKTORS = sorted(df["sektor"].dropna().unique().tolist())
print(f"Total rows: {len(df)} | Sektors: {SEKTORS}")

# ---------------------------------------------------------------------------
# 3. N-GRAM FREQUENCIES (overall + per sektor)
# ---------------------------------------------------------------------------
def top_ngrams(texts, n=1, top_k=20, min_df=2):
    texts = [t for t in texts if t.strip()]
    if len(texts) < 5:
        return pd.DataFrame(columns=["ngram", "count"])
    cv = CountVectorizer(ngram_range=(n, n), min_df=min_df, token_pattern=r"(?u)\b\w+\b")
    try:
        X = cv.fit_transform(texts)
    except ValueError:
        return pd.DataFrame(columns=["ngram", "count"])
    counts = np.asarray(X.sum(axis=0)).ravel()
    vocab = cv.get_feature_names_out()
    out = pd.DataFrame({"ngram": vocab, "count": counts}).sort_values("count", ascending=False)
    return out.head(top_k).reset_index(drop=True)


ngram_rows = {1: [], 2: [], 3: []}
for n in (1, 2, 3):
    overall = top_ngrams(df["vec_text"].tolist(), n=n, top_k=25, min_df=3)
    overall.insert(0, "sektor", "SEMUA SEKTOR")
    ngram_rows[n].append(overall)
    for sektor in SEKTORS:
        sub_texts = df.loc[df["sektor"] == sektor, "vec_text"].tolist()
        g = top_ngrams(sub_texts, n=n, top_k=20, min_df=2)
        g.insert(0, "sektor", sektor)
        ngram_rows[n].append(g)

pd.concat(ngram_rows[1], ignore_index=True).to_csv(f"{PRECOMP_DIR}/keywords_unigram.csv", index=False)
pd.concat(ngram_rows[2], ignore_index=True).to_csv(f"{PRECOMP_DIR}/keywords_bigram.csv", index=False)
pd.concat(ngram_rows[3], ignore_index=True).to_csv(f"{PRECOMP_DIR}/keywords_trigram.csv", index=False)
print("N-gram keyword files saved.")

# ---------------------------------------------------------------------------
# 4. TF-IDF KEYWORDS PER SEKTOR (+ positif/negatif keyword overall)
# ---------------------------------------------------------------------------
tfidf_rows = []
for sektor in SEKTORS:
    sub = df[df["sektor"] == sektor]
    texts = sub["vec_text"].tolist()
    texts_nonempty = [t for t in texts if t.strip()]
    if len(texts_nonempty) < 5:
        continue
    tfidf = TfidfVectorizer(min_df=2, max_df=0.9, ngram_range=(1, 2))
    X = tfidf.fit_transform(texts_nonempty)
    scores = np.asarray(X.mean(axis=0)).ravel()
    vocab = tfidf.get_feature_names_out()
    top_idx = np.argsort(scores)[::-1][:20]
    for rank, idx in enumerate(top_idx, start=1):
        tfidf_rows.append({"sektor": sektor, "rank": rank, "keyword": vocab[idx], "tfidf_score": round(float(scores[idx]), 5)})
tfidf_df = pd.DataFrame(tfidf_rows)
tfidf_df.to_csv(f"{PRECOMP_DIR}/tfidf_keywords.csv", index=False)
print("TF-IDF keyword file saved.")

# keyword dominan komentar positif vs negatif (overall, TF-IDF berbasis subset sentimen)
pos_neg_rows = []
for label in ["Positif", "Negatif"]:
    texts = [t for t in df.loc[df["sentiment"] == label, "vec_text"].tolist() if t.strip()]
    if len(texts) < 5:
        continue
    tfidf = TfidfVectorizer(min_df=3, max_df=0.9, ngram_range=(1, 2))
    X = tfidf.fit_transform(texts)
    scores = np.asarray(X.mean(axis=0)).ravel()
    vocab = tfidf.get_feature_names_out()
    top_idx = np.argsort(scores)[::-1][:25]
    for rank, idx in enumerate(top_idx, start=1):
        pos_neg_rows.append({"sentiment": label, "rank": rank, "keyword": vocab[idx], "tfidf_score": round(float(scores[idx]), 5)})
pd.DataFrame(pos_neg_rows).to_csv(f"{PRECOMP_DIR}/tfidf_keywords_by_sentiment.csv", index=False)
print("Sentiment-keyword file saved.")

# ---------------------------------------------------------------------------
# 5. TOPIC MODELLING (NMF) PER SEKTOR
# ---------------------------------------------------------------------------
def n_topics_for(n_docs):
    """Heuristik adaptif -- BUKAN angka topik yang dipaksakan.
    Skala linear terhadap jumlah dokumen (1 topik per ~120 komentar),
    dibatasi ke rentang wajar [4, 12] agar tetap interpretable."""
    k = int(round(n_docs / 120))
    return max(4, min(12, k))


df["topic_id"] = ""
df["topic_name"] = ""
df["topic_keywords"] = ""
df["topic_weight"] = 0.0

topic_summary_rows = []
topic_counter_global = 0

for sektor in SEKTORS:
    mask = df["sektor"] == sektor
    sub = df.loc[mask]
    texts = sub["vec_text"].tolist()
    valid_idx = [i for i, t in enumerate(texts) if t.strip()]
    if len(valid_idx) < 20:
        # sektor terlalu kecil/kosong utk topic modelling -> tandai sebagai 1 topik umum
        df.loc[mask, "topic_id"] = f"{sektor}_T0"
        df.loc[mask, "topic_name"] = "Diskusi Umum (data terbatas)"
        df.loc[mask, "topic_keywords"] = ""
        continue

    valid_texts = [texts[i] for i in valid_idx]
    n_docs = len(valid_texts)
    k = n_topics_for(n_docs)

    tfidf = TfidfVectorizer(min_df=2, max_df=0.85, ngram_range=(1, 2), max_features=3000)
    X = tfidf.fit_transform(valid_texts)
    vocab = np.array(tfidf.get_feature_names_out())

    # jaga2 kalau vocab lebih kecil dari k topik
    k = max(2, min(k, X.shape[1] - 1)) if X.shape[1] > 2 else 1
    if k < 2:
        df.loc[mask, "topic_id"] = f"{sektor}_T0"
        df.loc[mask, "topic_name"] = "Diskusi Umum (vocab terbatas)"
        continue

    nmf = NMF(n_components=k, init="nndsvda", random_state=RNG_SEED, max_iter=400)
    W = nmf.fit_transform(X)   # docs x topics
    H = nmf.components_        # topics x terms

    dominant_topic = np.argmax(W, axis=1)
    dominant_weight = np.max(W, axis=1)
    row_sum = W.sum(axis=1)
    row_sum[row_sum == 0] = 1e-9
    dominant_share = dominant_weight / row_sum  # proporsi topik dominan thd total aktivasi doc

    # keywords per topik
    topic_keywords = {}
    for t in range(k):
        top_terms_idx = np.argsort(H[t])[::-1][:10]
        topic_keywords[t] = vocab[top_terms_idx].tolist()

    # tulis balik ke dataframe utama
    for local_i, global_i in enumerate(valid_idx):
        real_index = sub.index[global_i]
        t = dominant_topic[local_i]
        conf = dominant_share[local_i]
        # ambang minimal keyakinan; di bawah ini dianggap topik tidak jelas
        if conf < 0.30:
            df.loc[real_index, "topic_id"] = f"{sektor}_T_misc"
            df.loc[real_index, "topic_name"] = "Campuran / Tidak Terklasifikasi Jelas"
            df.loc[real_index, "topic_keywords"] = ""
            df.loc[real_index, "topic_weight"] = round(float(conf), 4)
        else:
            df.loc[real_index, "topic_id"] = f"{sektor}_T{t}"
            kw = topic_keywords[t]
            df.loc[real_index, "topic_name"] = " / ".join(kw[:3]).title()
            df.loc[real_index, "topic_keywords"] = ", ".join(kw)
            df.loc[real_index, "topic_weight"] = round(float(conf), 4)

    # baris yg tidak valid (teks kosong setelah cleaning)
    empty_idx = sub.index.difference(sub.index[valid_idx])
    df.loc[empty_idx, "topic_id"] = f"{sektor}_T_empty"
    df.loc[empty_idx, "topic_name"] = "Teks Terlalu Pendek/Kosong"
    df.loc[empty_idx, "topic_keywords"] = ""

    # summary per topik (termasuk kelompok misc & empty sbg baris tersendiri)
    sektor_total = mask.sum()
    for t in range(k):
        topic_id_str = f"{sektor}_T{t}"
        topic_rows = df[(df["sektor"] == sektor) & (df["topic_id"] == topic_id_str)]
        n_mention = len(topic_rows)
        if n_mention == 0:
            continue
        sent_counts = topic_rows["sentiment"].value_counts()
        dom_sent = sent_counts.idxmax() if len(sent_counts) else "N/A"
        neg_rate = round(100 * (sent_counts.get("Negatif", 0) / n_mention), 2)
        reps = (
            topic_rows.sort_values("topic_weight", ascending=False)
            .head(3)["text_content"].astype(str).str.slice(0, 220).tolist()
        )
        topic_summary_rows.append({
            "topic_id": topic_id_str,
            "sektor": sektor,
            "topic_name": " / ".join(topic_keywords[t][:3]).title(),
            "topic_keywords": ", ".join(topic_keywords[t]),
            "topic_confidence": round(float(np.mean(topic_rows["topic_weight"])), 4),
            "mention_count": int(n_mention),
            "mention_percentage": round(100 * n_mention / sektor_total, 2),
            "dominant_sentiment": dom_sent,
            "negative_rate": neg_rate,
            "positive_count": int(sent_counts.get("Positif", 0)),
            "neutral_count": int(sent_counts.get("Netral", 0)),
            "negative_count": int(sent_counts.get("Negatif", 0)),
            "representative_comments": " || ".join(reps),
        })

    # baris misc utk sektor ini
    misc_rows = df[(df["sektor"] == sektor) & (df["topic_id"] == f"{sektor}_T_misc")]
    if len(misc_rows):
        sent_counts = misc_rows["sentiment"].value_counts()
        dom_sent = sent_counts.idxmax() if len(sent_counts) else "N/A"
        neg_rate = round(100 * (sent_counts.get("Negatif", 0) / len(misc_rows)), 2)
        reps = misc_rows["text_content"].astype(str).str.slice(0, 220).head(3).tolist()
        topic_summary_rows.append({
            "topic_id": f"{sektor}_T_misc",
            "sektor": sektor,
            "topic_name": "Campuran / Tidak Terklasifikasi Jelas",
            "topic_keywords": "",
            "topic_confidence": round(float(np.mean(misc_rows["topic_weight"])), 4),
            "mention_count": int(len(misc_rows)),
            "mention_percentage": round(100 * len(misc_rows) / sektor_total, 2),
            "dominant_sentiment": dom_sent,
            "negative_rate": neg_rate,
            "positive_count": int(sent_counts.get("Positif", 0)),
            "neutral_count": int(sent_counts.get("Netral", 0)),
            "negative_count": int(sent_counts.get("Negatif", 0)),
            "representative_comments": " || ".join(reps),
        })
    print(f"  Sektor {sektor}: {n_docs} docs -> {k} topik")

topics_summary_df = pd.DataFrame(topic_summary_rows)
topics_summary_df.to_csv(f"{PRECOMP_DIR}/topics_summary.csv", index=False)
print("Topic modelling selesai & summary disimpan.")

# ---------------------------------------------------------------------------
# 6. ASPECT-BASED SENTIMENT (lexicon + clause-splitting)
# ---------------------------------------------------------------------------
ASPECTS = {
    "transisi_energi": [
        "transisi energi", "energi terbarukan", "energi bersih", "energi hijau",
        "net zero", "masa depan energi", "energi masa depan", "ebt", "beralih energi",
        "diversifikasi energi", "bauran energi",
    ],
    "manfaat_lingkungan_emisi": [
        "ramah lingkungan", "kurangi emisi", "mengurangi emisi", "rendah karbon",
        "hijau", "hemat energi", "lestari", "alam", "bumi lebih baik", "polusi berkurang",
        "udara bersih", "hijau bersih",
    ],
    "keandalan_listrik": [
        "byar pet", "listrik padam", "mati lampu", "pemadaman", "listrik mati",
        "pasokan listrik", "ketersediaan listrik", "listrik stabil", "listrik tidak stabil",
        "gangguan listrik", "blackout",
    ],
    "biaya_investasi_tarif": [
        "tarif listrik", "biaya investasi", "mahal", "murah", "hemat biaya",
        "tagihan listrik", "subsidi", "harga listrik", "modal besar", "investasi mahal",
        "kwh", "token listrik", "biaya mahal",
    ],
    "pembebasan_lahan": [
        "pembebasan lahan", "ganti rugi lahan", "sengketa lahan", "tanah warga",
        "lahan warga", "gusur", "penggusuran", "lahan pertanian", "alih fungsi lahan",
    ],
    "konflik_penolakan_warga": [
        "tolak", "menolak", "penolakan", "protes", "demo warga", "konflik warga",
        "unjuk rasa", "warga menolak", "resistensi warga", "keberatan warga",
    ],
    "pencemaran_kerusakan_lingkungan": [
        "cemar", "pencemaran", "limbah", "rusak lingkungan", "kerusakan lingkungan",
        "kawah", "longsor", "banjir", "gempa", "amdal", "ekosistem rusak", "hutan gundul",
        "deforestasi",
    ],
    "teknologi_pembangkit": [
        "plts", "pltp", "plta", "pltb", "pltbayu", "pltn", "pltu", "turbin",
        "panel surya", "kincir angin", "reaktor nuklir", "geothermal", "teknologi pembangkit",
        "pembangkit listrik", "sel surya", "baterai",
    ],
    "efektivitas_operasional": [
        "efektif", "efisien", "kapasitas", "produksi listrik", "kinerja pembangkit",
        "operasional", "kapasitas terpasang", "output listrik", "performa pembangkit",
    ],
    "kebijakan_regulasi": [
        "kebijakan pemerintah", "regulasi", "undang undang", "peraturan", "izin",
        "perpres", "permen", "subsidi pemerintah", "program pemerintah", "kementerian esdm",
        "pln", "proyek pemerintah", "pak prabowo", "presiden", "gubernur", "bupati",
    ],
    "transparansi": [
        "transparansi", "korupsi", "tidak transparan", "bohong", "manipulasi data",
        "akuntabilitas", "audit", "penyelewengan", "kongkalikong",
    ],
    "sosialisasi_edukasi": [
        "sosialisasi", "edukasi", "penyuluhan", "kurang informasi", "belum tahu",
        "informasi minim", "kampanye edukasi", "pelatihan warga", "kurang sosialisasi",
    ],
    "penerimaan_warga": [
        "warga mendukung", "masyarakat setuju", "diterima warga", "dukungan warga",
        "warga senang", "warga terbantu", "manfaat warga", "masyarakat menyambut",
    ],
}

POS_LEXICON = {
    "bagus", "keren", "mantap", "hebat", "manfaat", "bermanfaat", "untung",
    "hemat", "murah", "berkah", "maju", "sukses", "canggih", "inovatif",
    "efisien", "efektif", "aman", "nyaman", "mendukung", "dukung", "setuju",
    "terbantu", "bangga", "semangat", "inspiratif", "menginspirasi", "lestari",
    "bersih", "hijau", "solusi", "membantu", "positif", "cerdas", "brilian",
    "terobosan", "alhamdulillah", "syukur", "senang", "gembira", "puas",
}
NEG_LEXICON = {
    "buruk", "jelek", "rugi", "kerugian", "tolak", "menolak", "protes",
    "mahal", "korupsi", "bohong", "curang", "rusak", "cemar", "tercemar",
    "limbah", "gagal", "kecewa", "marah", "kesal", "parah", "bahaya",
    "berbahaya", "ancaman", "krisis", "padam", "mati", "bangkrut", "hancur",
    "sengketa", "konflik", "gusur", "digusur", "dirugikan", "kacau",
    "korban", "bencana", "longsor", "banjir", "menderita", "susah",
    "sulit", "was was", "khawatir", "resah", "takut", "tidak percaya",
}

CLAUSE_SPLIT_RE = re.compile(
    r"[.,;]|(?:\btetapi\b)|(?:\bnamun\b)|(?:\btapi\b)|(?:\bsedangkan\b)|(?:\bkarena\b)|(?:\bpadahal\b)",
    flags=re.IGNORECASE,
)


def clause_split(text):
    parts = CLAUSE_SPLIT_RE.split(str(text).lower())
    return [p.strip() for p in parts if p and p.strip()]


def detect_aspects_with_sentiment(text, fallback_sentiment):
    """Kembalikan list of (aspect, sentiment_label) untuk satu komentar."""
    lower_full = str(text).lower()
    clauses = clause_split(text)
    if not clauses:
        clauses = [lower_full]

    results = []
    matched_aspects = set()
    for clause in clauses:
        pos_hits = sum(1 for w in POS_LEXICON if w in clause)
        neg_hits = sum(1 for w in NEG_LEXICON if w in clause)
        if pos_hits > neg_hits:
            clause_sent = "Positif"
        elif neg_hits > pos_hits:
            clause_sent = "Negatif"
        else:
            clause_sent = None  # tidak ada sinyal lokal -> fallback nanti

        for aspect, keywords in ASPECTS.items():
            if any(kw in clause for kw in keywords):
                sent = clause_sent if clause_sent is not None else fallback_sentiment
                results.append((aspect, sent))
                matched_aspects.add(aspect)

    # jika aspek yang sama muncul di >1 klausa dgn sentimen berbeda, ambil yg paling sering muncul
    if not results:
        return []
    dedup = {}
    for aspect, sent in results:
        dedup.setdefault(aspect, []).append(sent)
    final = []
    for aspect, sents in dedup.items():
        # mayoritas; tie -> ambil yang pertama
        vals, counts = np.unique(sents, return_counts=True)
        final_sent = vals[np.argmax(counts)]
        final.append((aspect, final_sent))
    return final


print("Menjalankan aspect-based sentiment (lexicon + clause split)...")
aspect_long_rows = []
row_aspect_strings = []
for _, row in df.iterrows():
    detected = detect_aspects_with_sentiment(row["text_clean"], row["sentiment"])
    if detected:
        row_aspect_strings.append("|".join(f"{a}:{s}" for a, s in detected))
        for aspect, sent in detected:
            aspect_long_rows.append({
                "id_unik": row["id_unik"],
                "sektor": row["sektor"],
                "platform": row["platform"],
                "tanggal": row["tanggal"],
                "aspect": aspect,
                "aspect_sentiment": sent,
                "overall_sentiment": row["sentiment"],
            })
    else:
        row_aspect_strings.append("")

df["aspects"] = row_aspect_strings

aspects_long_df = pd.DataFrame(aspect_long_rows)
aspects_long_df.to_csv(f"{PRECOMP_DIR}/aspects_long.csv", index=False)
print(f"Aspect mentions terdeteksi: {len(aspects_long_df)} baris (dari {len(df)} komentar)")

if len(aspects_long_df):
    agg = aspects_long_df.groupby("aspect").agg(
        mention_count=("id_unik", "count"),
    ).reset_index()
    sent_pivot = (
        aspects_long_df.groupby(["aspect", "aspect_sentiment"]).size()
        .unstack(fill_value=0)
        .reindex(columns=["Positif", "Netral", "Negatif"], fill_value=0)
        .reset_index()
    )
    aspects_summary_df = agg.merge(sent_pivot, on="aspect", how="left")
    aspects_summary_df["positive_pct"] = round(100 * aspects_summary_df["Positif"] / aspects_summary_df["mention_count"], 2)
    aspects_summary_df["neutral_pct"] = round(100 * aspects_summary_df["Netral"] / aspects_summary_df["mention_count"], 2)
    aspects_summary_df["negative_pct"] = round(100 * aspects_summary_df["Negatif"] / aspects_summary_df["mention_count"], 2)
    aspects_summary_df["negativity_rate"] = aspects_summary_df["negative_pct"]
    aspects_summary_df = aspects_summary_df.sort_values("mention_count", ascending=False)
    aspects_summary_df.to_csv(f"{PRECOMP_DIR}/aspects_summary.csv", index=False)
    print("Aspect summary disimpan.")

# ---------------------------------------------------------------------------
# 7. SIMPAN DATASET YANG DIPERKAYA
# ---------------------------------------------------------------------------
df_out = df.drop(columns=["vec_text", "topic_weight"])
df_out.to_csv(OUT_CSV, index=False)
print(f"Dataset diperkaya disimpan sebagai {OUT_CSV} ({len(df_out)} baris).")
print("SELESAI.")
