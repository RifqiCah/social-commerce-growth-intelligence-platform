# Model Card: Personalized Product Recommender System

## Model Details

- **Nama Model:** Item-to-Item Collaborative Filtering Recommender
- **Versi:** 1.0.0
- **Jenis Model:** Collaborative Filtering berbasis kemiripan item (*cosine similarity*) menggunakan algoritme k-Nearest Neighbors (k-NN).
- **Library Pendukung:** `scikit-learn` (k-NN), `scipy` (CSR Sparse Matrix representation), `pandas`, `numpy`.
- **Developer:** Tim Data Science Social Commerce Platform
- **Tanggal Rilis:** 1 Juli 2026

---

## Intended Use

- **Tujuan Penggunaan:** Merekomendasikan produk terpersonalisasi kepada pengguna terdaftar berdasarkan riwayat interaksi mereka di platform.
- **Lokasi Widget:** Widget rekomendasi pada halaman PDP (*Product Detail Page*) bertajuk "Pengguna yang melihat produk ini juga membeli..." atau di halaman Checkout keranjang belanja.
- **Target Pengguna:** Pengguna aktif yang memiliki minimal 3 interaksi terdaftar di platform (*Warm-start users*).
- **Keterbatasan Model:** Model ini tidak dapat memprediksi rekomendasi yang akurat untuk pengguna baru tanpa riwayat interaksi (*Cold-start users*). Dalam skenario cold-start, sistem secara otomatis dialihkan ke fallback *Popularity-based Recommender*.

---

## Training & Dataset Details

- **Dataset Utama:** RetailRocket events log (`events.csv`).
- **Dimensi Dataset:** 2,756,101 interaksi (setelah pembersihan duplikasi dan nilai kosong).
- **Jenis Interaksi & Pembobotan (Interaction Matrix):**
  - `view` = 1
  - `addtocart` = 3
  - `transaction` = 5
- **Strategi Pembagian Data (Data Splitting):**
  - Pembagian berbasis waktu (*time-based / temporal split*) dengan rasio 80% data awal untuk pelatihan dan 20% data akhir untuk evaluasi. Ini menyimulasi perilaku model di dunia nyata secara lebih akurat dibanding pembagian acak biasa (*random split*).

---

## Model Evaluation Metrics

Evaluasi dilakukan menggunakan bootstrapping 100 sampel pada 3,000 pengguna uji terpilih (seed `42`):

1. **Akurasi Konversi (Relevansi Pembelian Aktual):**
   - **Precision@10:** `0.00186` (Peningkatan konversi personalisasi dibanding popularitas baseline `0.00162`).
   - **Recall@10:** `0.01314` (Peningkatan dari popularitas baseline `0.01197`).
   - **NDCG@10:** `0.01184` (Peningkatan dari popularitas baseline `0.01110`).

2. **Kesehatan Distribusi & Pengalaman Pengguna:**
   - **Catalog Coverage@10:** Mengukur persentase produk unik dalam katalog yang berhasil direkomendasikan kepada pengguna uji. Model Item-to-Item memiliki coverage jauh lebih tinggi dibanding Popularity baseline.
   - **Category Diversity@10:** Mengukur keberagaman kategori produk dalam daftar 10 rekomendasi pengguna. Nilai tinggi pada model Item-to-Item mengindikasikan daftar rekomendasi yang bervariatif dan tidak membosankan.

---

## Training Configuration & Hyperparameters

- **Top N Popular Items Subset:** 3,000 item terpopuler digunakan untuk membatasi ukuran matriks interaksi item-user guna menjaga efisiensi komputasi dan memori RAM.
- **k-Nearest Neighbors (k-NN) Parameters:**
  - `metric`: `cosine` (Mengukur kemiringan sudut antar vektor interaksi item).
  - `algorithm`: `brute` (Sesuai untuk perhitungan sparse matrix).
  - `n_neighbors`: 30 (Mencari 30 item terdekat/paling mirip).
- **Fallback Threshold:** Pengguna dengan <= 2 interaksi di data training dianggap *Cold-start* dan menerima rekomendasi Popularity.

---

## Ethical & Fairness Considerations

- **Filter Keamanan:** Model rekomendasi dilindungi dari risiko bias produk tunggal dengan menyertakan *diversity penalty* pada tingkat penayangan kategori produk.
- **Fairness:** Model diuji secara terpisah untuk pengguna aktif (*high interaction*) dan pengguna kasual (*low interaction*) guna memastikan layanan rekomendasi tetap relevan bagi seluruh segmentasi trafik platform.
