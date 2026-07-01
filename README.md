# Social Commerce Growth Intelligence Platform

Project data science end-to-end untuk perilaku belanja pelanggan, funnel conversion, sistem rekomendasi produk, dan optimasi marketing campaign melalui uplift modeling.

---

## 1. Problem & Solution

### Business Problem
1. **Kebocoran Corong Konversi (Funnel Leakage):** Platform tidak mengetahui di tahap mana pelanggan paling banyak gugur (*drop-off*) dalam proses belanja dari melihat produk hingga melakukan pembayaran.
2. **Ketiadaan Personalisasi Rekomendasi:** Platform menyajikan rekomendasi statis/non-personal, menurunkan engagement dan nilai rata-rata pesanan (*Average Order Value* / AOV).
3. **Budget Marketing Tidak Efisien:** Kampanye promosi dan diskon disebarkan secara merata (*blanket promotions*), menyebabkan pemborosan biaya iklan pada pelanggan yang sebenarnya akan tetap membeli tanpa adanya promo (*sure things*).

### Proposed Solution
1. **Marketplace Funnel Analysis:** Visualisasi interaktif dari conversion funnel untuk mendeteksi bottleneck utama secara daily/weekly.
2. **Personalized Recommender:** Model rekomendasi *Item-to-Item Collaborative Filtering* berbasis cosine similarity untuk mendorong penjualan produk terkait (*cross-selling*).
3. **Uplift Modeling & Marketing Experimentation:** Estimasi kenaikan konversi (*conversion lift*) melalui A/B testing Treatment vs Control, pengujian signifikansi statistik (Chi-Square), serta identifikasi segmen pelanggan yang memberikan respons uplift tertinggi demi efisiensi budget promosi.

---

## 2. System Architecture & Flow Diagram

Sistem ini didesain dengan memisahkan modul kode produksi (`src/`), alur eksperimen (`notebooks/`), agregasi summaries (`data/processed/`), dan visualisasi antarmuka (`dashboard/`):

- `src/` - Modul reusable python:
  - `data_preprocessing.py`: Pembersihan data, data splitting temporal, pemetaan kategori, dan eksportir dashboard summaries.
  - `metrics.py`: Evaluator Precision/Recall/NDCG@K, catalog coverage, category diversity, bootstrapping confidence intervals, dan cold/warm-start user evaluations.
  - `recommender.py`: Implementasi model rekomendasi (Popularity baseline dan Item-to-Item Collaborative Filtering).
  - `uplift_model.py`: Loader Criteo/synthetic uplift data, kalkulator lift (absolut & relatif), 95% Wald CI, Chi-Square significance test, dan analisis segmen.
  - `risk_moderator.py`: Loader Jigsaw/synthetic toxicity data, TF-IDF NLP text classifier, dan product risk assessor.
- `notebooks/` - Jupyter Notebooks yang dirancang berjalan end-to-end:
  - `01_data_understanding.ipynb`: Pembersihan awal, analisis distribusi event, analisis corong konversi (funnel), daily trends, dan data quality check.
  - `02_product_category_analysis.ipynb`: Performa katalog produk, category conversion, dan star products identification.
  - `03_recommendation_model.ipynb`: Pelatihan dan evaluasi akurasi/diversitas sistem rekomendasi.
  - `04_uplift_campaign_analysis.ipynb`: Evaluasi dampak kampanye pemasaran menggunakan dataset Criteo Uplift dengan segmentasi pelanggan.
  - `05_trust_safety_risk_scoring.ipynb`: Klasifikasi teks ulasan toxic menggunakan NLP dan analisis hotspot risiko produk.

```mermaid
flowchart TD
    subgraph Data_Sources [1. Data Sources]
        RR[RetailRocket ZIP events/properties]
        CR[Criteo Uplift campaigns csv.gz]
        JS[Jigsaw Toxicity comments zip]
    end

    subgraph Modular_Code [2. Modular Codebase / src]
        DP[data_preprocessing.py]
        REC[recommender.py]
        MET[metrics.py]
        UM[uplift_model.py]
        RM[risk_moderator.py]
    end

    subgraph Pipelines [3. Execution Pipelines]
        N1[01_data_understanding.ipynb]
        N2[02_product_category_analysis.ipynb]
        N3[03_recommendation_model.ipynb]
        N4[04_uplift_campaign_analysis.ipynb]
        N5[05_trust_safety_risk_scoring.ipynb]
    end

    subgraph Summaries [4. Dashboard Summaries / data/processed]
        F_CSV[(dashboard_funnel_summary.csv)]
        T_CSV[(dashboard_daily_trends.csv)]
        P_CSV[(dashboard_top_products.csv)]
        C_CSV[(dashboard_top_categories.csv)]
        R_CSV[(dashboard_recommendation_metrics.csv)]
        U_CSV[(dashboard_uplift_summary.csv)]
        RS_CSV[(dashboard_risk_summary.csv)]
        FC_CSV[(dashboard_flagged_comments_sample.csv)]
    end

    subgraph Dashboard [5. Interactive Streamlit Dashboard]
        ST[Streamlit App / dashboard/app.py]
    end

    %% Data flow to modules
    RR --> DP
    CR --> UM
    JS --> RM

    %% Modules relationship
    MET --> REC

    %% Modules to pipelines
    DP --> N1 & N2
    DP & REC & MET --> N3
    UM --> N4
    RM --> N5

    %% Pipelines to outputs
    N1 --> F_CSV & T_CSV
    N2 --> P_CSV & C_CSV
    N3 --> R_CSV
    N4 --> U_CSV
    N5 --> RS_CSV & FC_CSV

    %% Summaries to Streamlit Dashboard
    F_CSV & T_CSV & P_CSV & C_CSV & R_CSV & U_CSV & RS_CSV & FC_CSV --> ST
```

---

## 3. Folder Directory Structure

```text
social-commerce-growth-intelligence-platform/
│
├── data/
│   ├── raw/                      # File dataset mentah (.zip, .csv.gz)
│   └── processed/                # File dataset olahan & summaries CSV dashboard
│
├── src/                          # Modul Python utama (reusable)
│   ├── data_preprocessing.py     # Pembersihan data & penyiapan agregasi
│   ├── metrics.py                # Metrik evaluasi rekomendasi (precision, recall, diversity)
│   ├── recommender.py            # Model Popularity & Item-to-Item k-NN
│   ├── uplift_model.py           # Loader & kalkulator lift (Wald CI, Chi-square p-value)
│   └── risk_moderator.py         # Loader & classifier toxic, risk scoring product
│
├── notebooks/                    # Jupyter Notebooks eksekusi pipeline
│   ├── 01_data_understanding.ipynb
│   ├── 02_product_category_analysis.ipynb
│   ├── 03_recommendation_model.ipynb
│   ├── 04_uplift_campaign_analysis.ipynb
│   └── 05_trust_safety_risk_scoring.ipynb
│
├── dashboard/                    # Implementasi dashboard
│   └── app.py                    # Aplikasi Streamlit premium dashboard MVP
│
├── reports/                      # Laporan dokumentasi bisnis & teknis
│   ├── business_report.md        # Laporan pertumbuhan bisnis & rekomendasi budget
│   ├── model_card.md             # Model card detail teknis k-NN recommender
│   └── recommendation_baseline_report.md # Detail evaluasi & metrik rekomendasi
│
├── requirements.txt              # Daftar dependensi package Python
└── README.md                     # Dokumentasi panduan lengkap project
```

---

## 4. Methodology & Core Methods

### A. Preprocessing & Data Splitting
- **Time-Based Splitting:** Untuk evaluasi model rekomendasi yang realistis, dataset dipecah secara temporal (80% awal untuk training, 20% akhir untuk testing). Hal ini mencegah bias kebocoran data masa depan (*data leakage*).
- **Interaction Weighting:** Membuat matriks interaksi terbobot: `view` = 1, `addtocart` = 3, `transaction` = 5.

### B. Recommendation Engine
- **Nearest Neighbors (Cosine Similarity):** Model k-NN yang menghitung kemiripan kosinus antar vektor interaksi produk dalam ruang sparse matrix:
  $$\text{Cosine Similarity}(u, v) = \frac{u \cdot v}{\|u\| \|v\|}$$
- **Catalog Coverage & Diversity:** Evaluasi seberapa banyak produk katalog yang berhasil direkomendasikan dan seberapa bervariasi kategori rekomendasi dalam satu daftar rekomendasi.

### C. Uplift Modeling & A/B Testing
- **Conversion Lift:** Mengukur selisih tingkat konversi antara Treatment group ($p_t$) dan Control group ($p_c$):
  $$\text{Absolute Lift} = p_t - p_c$$
  $$\text{Relative Lift} = \frac{p_t - p_c}{p_c}$$
- **Wald Confidence Intervals (95%):** Mengestimasi ketidakpastian lift absolut:
  $$\text{SE} = \sqrt{\frac{p_t(1-p_t)}{n_t} + \frac{p_c(1-p_c)}{n_c}}$$
  $$\text{Margin of Error} = 1.96 \times \text{SE}$$
- **Chi-Square Significance Test:** Menguji apakah kenaikan konversi dipicu oleh kampanye pemasaran atau hanya kebetulan statistik (menggunakan tabel kontingensi).

### D. Toxicity NLP & Risk Moderation (Trust & Safety)
- **TF-IDF + Logistic Regression:** Mengonversi ulasan teks bebas menjadi representasi numerik menggunakan bobot kepentingan kata (*Term Frequency-Inverse Document Frequency*), lalu diklasifikasikan menggunakan fungsi sigmoid regresi logistik untuk mendapatkan skor probabilitas toksisitas teks (skor 0-1).
- **Product Risk Index & Category:** Menghitung rasio ulasan melanggar (*violation rate*) untuk tiap produk/seller:
  $$\text{Violation Rate} = \frac{\text{Flagged Reviews (Toxicity Prob} \ge 0.5\text{)}}{\text{Total Reviews}}$$
  Kategori risiko ditentukan sebagai:
  - *High Risk:* Violation Rate $\ge$ 20% DAN minimal terdapat 2 ulasan toxic.
  - *Medium Risk:* Violation Rate $\ge$ 5%.
  - *Low Risk:* Violation Rate < 5%.

### E. Model & Analytical Design (Descriptive, Inferential, and Predictive)

Sistem ini didesain menggunakan tiga jenis pendekatan analitik yang disesuaikan dengan kebutuhan pemecahan masalah bisnis di tiap modulnya:

1. **Analisis Deskriptif (Descriptive Analytics - Notebook 01 & 02):**
   * **Tujuan:** Mengidentifikasi kebocoran corong konversi (*funnel leak*) dan tren penjualan aktual.
   * **Pendekatan:** *Tidak menggunakan Machine Learning.* Kita menggunakan agregasi data historis riil (Pandas `groupby`, `sum`, `count`) karena stakeholder bisnis membutuhkan pelaporan KPI riil yang akurat, bukan ramalan/estimasi model.
2. **Analisis Inferensial (Inferential Statistics - Notebook 04):**
   * **Tujuan:** Membuktikan dampak sebab-akibat (*causation*) kampanye pemasaran promosi terhadap peningkatan konversi ulasan.
   * **Pendekatan:** *Tidak menggunakan Machine Learning.* Menggunakan uji hipotesis statistika (**Chi-Square Test** & **Wald Confidence Interval**) untuk mendapatkan kepastian signifikansi ilmiah (**P-Value**) bahwa promo benar-benar memberikan dampak nyata, bukan kebetulan statistik.
3. **Analisis Prediktif (Predictive Machine Learning - Notebook 03 & 05):**
   * **Tujuan:** Memberikan rekomendasi produk personal masa depan dan melakukan moderasi otomatis ulasan toxic baru.
   * **Pendekatan:** *Menggunakan Machine Learning klasik (Scikit-Learn).*
     - **k-Nearest Neighbors (k-NN)** berbasis Cosine Similarity untuk mesin rekomendasi produk.
     - **Logistic Regression Classifier** + TF-IDF Vectorizer untuk klasifikasi toksisitas teks ulasan.
     - **Mengapa tidak Deep Learning/DL?** Kita sengaja menghindari model Deep Learning yang berat (seperti Transformer BERT/GPT) demi menjaga efisiensi RAM/CPU lokal, kecepatan training pipeline, dan sebagai standar industri untuk mendirikan **Version 1 (V1) Baselines** yang ringkas sebelum beralih ke model yang lebih kompleks.

---

## 5. Tech Stack

- **Core Language:** Python 3.13
- **Data Engineering:** Pandas, Numpy, DuckDB
- **Machine Learning / Modeling:** Scikit-learn (k-Nearest Neighbors, Sparse CSR Matrix representation), Scipy (Chi-Square test)
- **Interactive Visualization:** Streamlit (UI & tab layout), Plotly Express & Graph Objects (charting)
- **Execution Pipeline:** Jupyter, nbconvert

---

## 6. Installation & How to Run

### Langkah 1: Clone Repository
```bash
git clone https://github.com/username/social-commerce-growth-intelligence-platform.git
cd social-commerce-growth-intelligence-platform
```

### Langkah 2: Setup Virtual Environment
```bash
# Membuat virtual environment
python -m venv .venv

# Mengaktifkan virtual environment
# Di Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Di Linux/macOS:
source .venv/bin/activate

# Mengunduh dependensi
pip install -r requirements.txt
```

### Langkah 3: Siapkan Dataset Mentah
1. Letakkan file dataset RetailRocket `retailrocket.zip` di dalam folder `data/raw/`.
2. Letakkan file dataset Criteo Uplift `criteo-uplift-v2.1.csv.gz` di dalam folder `data/raw/`.
3. Letakkan file dataset Jigsaw `jigsaw-toxic-comment-classification-challenge.zip` di dalam folder `data/raw/`.

### Langkah 4: Jalankan Notebook Pipelines
Jalankan perintah berikut untuk mengekstrak data mentah, membersihkannya, melatih model rekomendasi, menghitung uplift campaign, mendeteksi ulasan toxic, dan memproduksi data summaries:
```bash
# Menyelaraskan script modifikasi notebook
python scratch/refactor_notebooks.py

# Menjalankan seluruh notebook pipeline secara berurutan
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_understanding.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_product_category_analysis.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_recommendation_model.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/04_uplift_campaign_analysis.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/05_trust_safety_risk_scoring.ipynb
```

### Langkah 5: Jalankan Dashboard Streamlit
```bash
streamlit run dashboard/app.py
```
Akses dashboard di browser Anda pada alamat **`http://localhost:8501`**.
