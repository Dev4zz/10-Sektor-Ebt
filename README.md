# Dashboard Analisis Sentimen & Topic/Aspect — 10 Sektor EBT Indonesia

Dashboard interaktif (Streamlit + Plotly) untuk menganalisis sentimen, topik, dan aspek
percakapan publik mengenai 10 sektor Energi Baru Terbarukan (EBT) di Indonesia:
Energi Surya, Energi Bayu, Energi Air, Energi Laut, Panas Bumi, Energi Nuklir,
Biomassa, Biogas, Bahan Bakar Nabati, dan PSEL.

Dataset (`master_sentiment_3.csv`) **sudah dibersihkan dan sudah dilabeli sentimennya**
sebelumnya. Pipeline pada repo ini **tidak** melakukan pelabelan ulang sentimen — ia
hanya menambahkan analisis topik (topic modelling) dan aspek (aspect-based sentiment)
di atas kolom yang sudah ada.

## Isi Folder

```
ebt_dashboard/
├── app.py                      # Dashboard Streamlit (8 tab)
├── build_analysis.py           # Script yang menghasilkan seluruh analisis topic & aspect
├── master_sentiment_3.csv      # Dataset asli + kolom topic_id/topic_name/topic_keywords/aspects
├── requirements.txt
├── README.md
├── EBT_Analysis_Colab.ipynb    # Notebook (identik dengan build_analysis.py, versi Colab)
└── precomputed/
    ├── topics_summary.csv              # topic_id, topic_name, keywords, mention_count, dst.
    ├── aspects_long.csv                # 1 baris = 1 mention aspek (long format)
    ├── aspects_summary.csv             # agregat sentimen per aspek
    ├── keywords_unigram.csv
    ├── keywords_bigram.csv
    ├── keywords_trigram.csv
    ├── tfidf_keywords.csv               # top TF-IDF keyword per sektor
    └── tfidf_keywords_by_sentiment.csv  # top TF-IDF keyword utk komentar Positif vs Negatif
```

## Menjalankan Dashboard Secara Lokal

1. Buat virtual environment (opsional tapi disarankan):
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. (Sekali saja) download stopwords Bahasa Indonesia untuk NLTK, jika ingin
   menjalankan ulang `build_analysis.py`:
   ```bash
   python -c "import nltk; nltk.download('stopwords')"
   ```
4. Jalankan dashboard (dari dalam folder `ebt_dashboard/`):
   ```bash
   streamlit run app.py
   ```
5. Buka browser ke `http://localhost:8501` (biasanya terbuka otomatis).

> `master_sentiment_3.csv` dan folder `precomputed/` sudah disertakan (hasil pra-komputasi),
> jadi dashboard bisa langsung dijalankan tanpa menjalankan `build_analysis.py` lagi.
> Jalankan ulang `build_analysis.py` hanya jika Anda mengganti dataset sumber
> (`master_sentiment.csv` di folder induk).

## Menjalankan via Google Colab

1. Upload `EBT_Analysis_Colab.ipynb` ke Google Colab (atau buka langsung dari Google Drive).
2. Upload juga `master_sentiment_3.csv`, `app.py`, `requirements.txt`, dan folder
   `precomputed/` ke sesi Colab yang sama (drag-drop ke panel Files, atau mount Google Drive).
3. Jalankan seluruh cell notebook (cell terakhir berisi analisis; sel-sel di
   bagian bawah menyiapkan dan menjalankan Streamlit via tunnel publik karena
   Colab tidak mengekspos port secara langsung):
   ```python
   !pip install -q streamlit plotly localtunnel-py 2>/dev/null
   !npm install -g localtunnel -q
   ```
4. Jalankan Streamlit di background lalu buka tunnel:
   ```python
   !streamlit run app.py --server.port 8501 &>/content/logs.txt &
   import time; time.sleep(5)
   !npx localtunnel --port 8501
   ```
5. Klik URL yang muncul dari `localtunnel` (masukkan IP yang ditampilkan perintah
   `!curl https://loca.lt/mytunnelpassword` jika diminta password tunnel).

Alternatif tunnel lain yang bisa dipakai jika `localtunnel` tidak stabil: `ngrok`
(memerlukan token akun ngrok gratis) atau `cloudflared`.

## Struktur Kolom Dataset Final (`master_sentiment_3.csv`)

| Kolom             | Tipe    | Keterangan |
|-------------------|---------|------------|
| `id_unik`         | string  | ID unik komentar |
| `platform`        | string  | youtube / tiktok / twitter / instagram / portal_berita |
| `sektor`          | string  | salah satu dari 10 sektor EBT |
| `sumber`          | string  | akun/sumber asli (disamarkan di dashboard demi privasi) |
| `text_content`    | string  | teks komentar asli |
| `text_clean`      | string  | teks setelah proses cleaning (dari data asli, tidak diubah) |
| `word_count`      | int     | jumlah kata `text_clean` |
| `timestamp`, `ts` | string  | timestamp asli |
| `tanggal`         | date    | tanggal komentar |
| `minggu`          | string  | rentang minggu ISO (mis. `2026-07-06/2026-07-12`) |
| `sentiment`       | string  | Positif / Netral / Negatif (**sudah ada dari dataset asli**) |
| `sentiment_score` | float   | skor confidence sentimen asli |
| `topic_id`        | string  | ID topik hasil NMF, unik per sektor (mis. `Energi Surya_T3`) |
| `topic_name`      | string  | nama topik (3 keyword teratas topik tsb) |
| `topic_keywords`  | string  | 10 keyword teratas topik tsb (dipisah koma) |
| `aspects`         | string  | daftar aspek terdeteksi & sentimennya, format `aspek:sentimen\|aspek:sentimen` |

## Metodologi Singkat

**Topic Modelling** — NMF (Non-negative Matrix Factorization) di atas representasi
TF-IDF (unigram+bigram), dijalankan **terpisah per sektor**. NMF dipilih dibanding
BERTopic/sentence-transformers karena teks di dataset ini sangat pendek (median 12
kata/komentar, banyak singkatan & slang media sosial), sehingga sentence embedding
tidak banyak menambah sinyal dibanding pendekatan berbasis kata, sementara NMF jauh
lebih ringan, deterministik, dan kata kuncinya mudah diaudit manusia. Jumlah topik
**tidak** ditentukan manual/tetap — mengikuti heuristik skala data (kira-kira 1 topik
per 120 komentar, dibatasi ke rentang 4–12 topik) sehingga bervariasi otomatis
antar sektor (lihat fungsi `n_topics_for()` di `build_analysis.py`). Dokumen dengan
skor topik dominan di bawah ambang tertentu ditandai `Campuran / Tidak
Terklasifikasi Jelas` daripada dipaksakan masuk ke satu topik.

**Aspect-Based Sentiment Analysis (ABSA)** — menggunakan pendekatan **lexicon +
clause-splitting**, bukan model machine learning. Setiap komentar dipecah menjadi
klausa (dipisah oleh koma, titik, atau kata penghubung kontras seperti "tetapi",
"namun", "sedangkan"). Setiap klausa dicek terhadap 13 kamus kata kunci aspek
(mis. teknologi pembangkit, pembebasan lahan, kebijakan & regulasi, dst — lihat
dict `ASPECTS` di `build_analysis.py`). Sentimen aspek diambil dari kata-kata
positif/negatif dalam klausa itu sendiri (lexicon ~40 kata masing-masing); jika
klausa tidak mengandung sinyal lexicon yang jelas, sentimen komentar keseluruhan
dipakai sebagai fallback. Pendekatan ini memungkinkan satu komentar memiliki
beberapa aspek dengan sentimen yang berbeda (sesuai contoh di brief: teknologi EBT
positif, tapi pembebasan lahan negatif, dalam satu komentar yang sama).

## Keterbatasan Analisis

1. **Bukan pelabelan sentimen ulang** — kolom `sentiment` & `sentiment_score` berasal
   dari proses sebelumnya (di luar scope pipeline ini) dan diterima apa adanya.
2. **Data sangat noisy** — median komentar hanya 12 kata, dan sebagian besar berasal
   dari komentar publik yang seringkali *off-topic* terhadap sektor EBT itu sendiri
   (mis. komentar tentang topik lain yang kebetulan muncul di video/artikel bertopik
   EBT). Sekitar 10–15% komentar per sektor berakhir di kategori topik "Campuran /
   Tidak Terklasifikasi Jelas".
3. **ABSA berbasis lexicon, bukan model ABSA terlatih** — akurasi pendeteksian aspek
   & sentimen lokal bergantung pada cakupan kamus kata kunci yang dibuat manual;
   sarkasme, negasi kompleks, atau istilah baru yang tidak ada di kamus dapat
   terlewat atau salah diklasifikasi. Hanya ~34% komentar (5.071 dari 15.074)
   berhasil dipetakan ke minimal satu aspek — sisanya tidak menyentuh salah satu
   dari 13 aspek yang didefinisikan (bisa jadi karena benar-benar tidak membahas
   aspek tsb, atau kata kunci yang dipakai berbeda dari kamus).
4. **Data bukan sampel representatif** — komentar berasal dari platform media sosial
   & portal berita tertentu, dengan distribusi platform yang timpang (YouTube &
   TikTok mendominasi > 80% data). Kesimpulan **tidak** dapat digeneralisasi sebagai
   "opini publik Indonesia" secara keseluruhan.
5. **Distribusi sektor tidak seimbang** — Energi Nuklir menyumbang ±33% dari seluruh
   data (banyak dipicu oleh momen berita nasional/politik yang menyebut nuklir),
   sementara Biogas hanya ±4%. Perbandingan volume absolut antar sektor harus selalu
   dibaca berdampingan dengan rate (%), bukan angka absolut saja.
6. **Deteksi "lonjakan" & "kampanye terkoordinasi" bersifat indikatif, bukan
   konklusif** — memakai ambang statistik sederhana (z-score volume mingguan,
   duplikasi teks identik ≥5x). Ini butuh investigasi manual lebih lanjut
   (metadata akun, pola waktu posting, dsb.) sebelum disimpulkan sebagai bukti
   kampanye terkoordinasi yang sesungguhnya.
7. **Tidak ada klaim kausal** — semua insight dalam dashboard bersifat deskriptif
   (korelasional/agregatif). Dashboard secara eksplisit membedakan pernyataan
   faktual (angka hasil hitung) dari interpretasi (mis. dugaan penyebab lonjakan).

## Privasi

Kolom `sumber` (akun/username asli) disamarkan di seluruh tampilan dashboard
menjadi label `User#XXXXXX` (hash terpotong) atau `Anonim`, kecuali dataset itu
sendiri (`master_sentiment_3.csv`) yang tetap menyimpan data asli untuk keperluan
audit oleh tim yang berwenang — file mentah ini sebaiknya **tidak disebarluaskan**
di luar tim internal.
