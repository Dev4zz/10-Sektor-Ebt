"""Generate EBT_Analysis_Colab.ipynb from build_analysis.py by splitting on section markers."""
import json
import re

SRC = "build_analysis.py"
OUT = "EBT_Analysis_Colab.ipynb"

with open(SRC, encoding="utf-8") as f:
    content = f.read()

# split on lines like: # 1. STOPWORDS  (section header comments)
pattern = re.compile(r"^# -{10,}\n# (\d+\..*)\n# -{10,}\n", re.MULTILINE)
parts = pattern.split(content)
# parts[0] = module docstring + imports before first section
# then alternating: header_title, section_body, header_title, section_body, ...

cells = []


def md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code_cell(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.splitlines(keepends=True)}


cells.append(md_cell(
    "# Analisis Topic & Aspect — 10 Sektor EBT Indonesia\n\n"
    "Notebook ini menjalankan **pipeline analisis** (bukan pelabelan sentimen ulang) di atas "
    "`master_sentiment.csv` yang sudah bersih dan sudah dilabeli sentimen. Notebook ini identik "
    "secara logika dengan `build_analysis.py` pada repo yang sama, dipecah per bagian agar mudah "
    "dijalankan & diperiksa langkah demi langkah di Google Colab.\n\n"
    "**Cara pakai di Colab:**\n"
    "1. Upload `master_sentiment.csv` (dataset sumber) ke root sesi Colab, atau mount Google Drive.\n"
    "2. Jalankan seluruh cell secara berurutan.\n"
    "3. Cell paling akhir menjalankan dashboard Streamlit via tunnel publik."
))

cells.append(code_cell(
    "# Jika berjalan di Google Colab, install dependency yang belum tersedia\n"
    "import importlib, subprocess, sys\n"
    "for pkg in ['scikit-learn', 'nltk', 'wordcloud']:\n"
    "    try:\n"
    "        importlib.import_module(pkg.replace('-', '_'))\n"
    "    except ImportError:\n"
    "        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', pkg])\n"
))

cells.append(code_cell(
    "# Pastikan master_sentiment.csv sudah diupload ke direktori kerja Colab ini\n"
    "# (Files panel di sebelah kiri -> Upload -> pilih master_sentiment.csv)\n"
    "import os\n"
    "print('File tersedia:', [f for f in os.listdir('.') if f.endswith('.csv')])\n"
))

# module header (docstring) as markdown
header_text = parts[0]
header_text = header_text.split('"""')[1] if '"""' in header_text else ""
if header_text.strip():
    cells.append(md_cell("## Ringkasan Metodologi\n\n```\n" + header_text.strip() + "\n```"))

# remaining imports/globals before section 1 (path constants) - adapt for colab (no ../ parent)
pre_code = parts[0]
# strip the docstring block
pre_code = re.sub(r'^""".*?"""\n', "", pre_code, flags=re.DOTALL)
pre_code = pre_code.replace('INPUT_CSV = "../master_sentiment.csv"', 'INPUT_CSV = "master_sentiment.csv"  # sesuaikan path jika perlu')
pre_code = pre_code.replace('OUT_CSV = "master_sentiment_3.csv"', 'OUT_CSV = "master_sentiment_3.csv"')
pre_code = pre_code.replace('PRECOMP_DIR = "precomputed"', 'PRECOMP_DIR = "precomputed"\nos.makedirs(PRECOMP_DIR, exist_ok=True)')
cells.append(code_cell(pre_code.strip() + "\n"))

# now iterate header/body pairs
for i in range(1, len(parts), 2):
    title = parts[i].strip()
    body = parts[i + 1] if i + 1 < len(parts) else ""
    cells.append(md_cell(f"## {title}"))
    body_clean = body.strip("\n")
    if body_clean.strip():
        cells.append(code_cell(body_clean + "\n"))

cells.append(md_cell(
    "## Menjalankan Dashboard Streamlit dari Colab\n\n"
    "Colab tidak mengekspos port secara langsung, sehingga kita memakai tunnel publik "
    "(`localtunnel`) agar dashboard `app.py` dapat diakses dari browser. "
    "Pastikan `app.py`, `requirements.txt`, dan folder `precomputed/` (hasil cell-cell di atas) "
    "berada di direktori kerja yang sama dengan `master_sentiment_3.csv`."
))

cells.append(code_cell(
    "!pip install -q streamlit plotly\n"
    "!npm install -g localtunnel -q\n"
))

cells.append(code_cell(
    "import time\n"
    "get_ipython().system_raw('streamlit run app.py --server.port 8501 &>/content/logs.txt &')\n"
    "time.sleep(6)\n"
    "print('Password tunnel (jika diminta) adalah IP publik berikut:')\n"
    "!curl -s ipv4.icanhazip.com\n"
))

cells.append(code_cell(
    "!npx localtunnel --port 8501\n"
))

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "colab": {"provenance": []},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(notebook, f, ensure_ascii=False, indent=1)

print(f"Notebook ditulis: {OUT} ({len(cells)} cells)")
