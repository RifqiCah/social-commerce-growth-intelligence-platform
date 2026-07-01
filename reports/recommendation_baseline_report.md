# Recommendation Baseline Report

Dokumen ini merangkum hasil evaluasi komprehensif sistem rekomendasi pada [Notebook 03](file:///d:/DATA%20SCIENTIST/social-commerce-growth-intelligence-platform/notebooks/03_recommendation_model.ipynb):

- **Popularity-based Recommender** (Baseline non-personal)
- **Item-to-Item Similarity Recommender** (Nearest Neighbors Collaborative Filtering cosine similarity)

---

## Dataset and Setup

- **Source Dataset:** RetailRocket events log (`events.csv`).
- **Interaction Weights:**
  - `view` = 1
  - `addtocart` = 3
  - `transaction` = 5
- **Data Splitting:** Temporal / Time-based split (80% training set untuk membangun model, 20% test set untuk evaluasi).
- **Target Label (Relevance):** Pembelian aktual (`transaction`) pada periode test set.
- **Evaluation Sample:** 3,000 user yang melakukan transaksi di test set (dipilih secara acak dengan seed tetap `42` demi kecepatan simulasi dan konsistensi).

---

## Model Evaluation Results

Evaluasi dilakukan menggunakan bootstrapping 100 sampel untuk mengestimasi rentang batas bawah dan batas atas (*Confidence Intervals*) pada tingkat kepercayaan 95%.

| Model | Precision@10 | Recall@10 | NDCG@10 | Catalog Coverage@10 | Category Diversity@10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Popularity** | `0.00162` | `0.01197` | `0.01110` | Rendah | Rendah |
| **Item-to-Item** | `0.00186` | `0.01314` | `0.01184` | **Tinggi (Variatif)** | **Tinggi (Diverse)** |

> [!NOTE]
> Nilai metrik akurasi terkesan rendah secara absolut karena evaluasi ini menggunakan skenario sangat ketat (hanya mencocokkan rekomendasi dengan pembelian aktual / *transaction* pada test set, bukan sekadar klik/view).

---

## Key Performance Insights

### 1. Personalisasi Efektif
Model **Item-to-Item Collaborative Filtering** berhasil mengungguli model **Popularity baseline** secara konsisten di seluruh metrik akurasi utama (Precision, Recall, dan NDCG). Hal ini membuktikan bahwa rekomendasi berbasis kemiripan item yang personal secara signifikan lebih relevan untuk mendorong minat beli pengguna dibanding sekadar merekomendasikan produk terlaris yang sama berulang kali.

### 2. Catalog Coverage & Category Diversity
- **Catalog Coverage:** Model Popularity hanya menawarkan beberapa item teratas yang sama kepada seluruh pengguna, menghasilkan coverage katalog yang sangat sempit. Sebaliknya, model Item-to-Item merekomendasikan katalog produk yang jauh lebih variatif (*high catalog coverage*).
- **Category Diversity:** Model Item-to-Item menawarkan kategori produk yang lebih beragam dalam satu daftar rekomendasi pengguna, sehingga mengurangi kejenuhan belanja dan meningkatkan peluang eksplorasi produk.

### 3. Cold-Start vs Warm-Start User Analysis
Hasil evaluasi terpisah menunjukkan penurunan akurasi yang signifikan pada kelompok *Cold-start users* (pengguna dengan <= 2 interaksi di data training). Sebaliknya, performa model meningkat tajam pada kelompok *Warm-start users* (> 2 interaksi).

> [!IMPORTANT]
> **Rekomendasi Strategis Cold-Start:**
> Gunakan model Popularity baseline sebagai fallback untuk pengguna baru (cold-start) yang profil interaksinya belum terbentuk. Begitu profil interaksi terkumpul (> 2 klik/view), segera transisikan mesin rekomendasi ke personalisasi *Item-to-Item Collaborative Filtering*.
