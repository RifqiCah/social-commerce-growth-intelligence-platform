# Metric Definition

Dokumen ini mendefinisikan metric utama untuk proyek Social Commerce Growth Intelligence Platform.

## 1. Funnel Metrics

### 1.1 View Count
Jumlah event `view` pada dataset events.

### 1.2 Add-to-Cart Count
Jumlah event `addtocart` pada dataset events.

### 1.3 Transaction Count
Jumlah event `transaction` pada dataset events.

### 1.4 View-to-Cart Rate
Persentase user yang melanjutkan dari view ke add-to-cart.

Rumus:

`add_to_cart_count / view_count`

### 1.5 Cart-to-Transaction Rate
Persentase user yang melanjutkan dari add-to-cart ke transaction.

Rumus:

`transaction_count / add_to_cart_count`

### 1.6 Overall Conversion Rate
Persentase transaksi dibanding total view.

Rumus:

`transaction_count / view_count`

## 2. User Metrics

### 2.1 Active Users
Jumlah unik user yang melakukan interaksi pada periode tertentu.

### 2.2 Repeat Users
Jumlah user yang melakukan lebih dari satu event.

### 2.3 Average Events per User
Rata-rata jumlah event per user.

Rumus:

`total_events / unique_users`

## 3. Product Metrics

### 3.1 Top Viewed Products
Produk dengan jumlah view tertinggi.

### 3.2 Top Converted Products
Produk dengan jumlah transaction tertinggi.

### 3.3 Product Conversion Rate
Persentase transaction per product dibanding view per product.

Rumus:

`transaction_count_per_item / view_count_per_item`

## 4. Category Metrics

### 4.1 Top Categories by Event Volume
Kategori dengan total event tertinggi setelah menggabungkan item properties dan category tree.

### 4.2 Category Conversion Rate
Persentase transaction terhadap view pada level kategori.

Rumus:

`category_transactions / category_views`

### 4.3 Category Performance Mix
Kombinasi total events, views, add-to-cart, dan transactions untuk melihat kesehatan kategori.

## 5. Data Quality Metrics

### 5.1 Missing Values
Jumlah nilai kosong per kolom.

### 5.2 Duplicate Rows
Jumlah row yang identik penuh di seluruh kolom.

### 5.3 Unique Items
Jumlah item unik pada dataset events.

### 5.4 Unique Users
Jumlah visitor unik pada dataset events.

## 6. Notes

- Metric funnel dipakai untuk dashboard marketplace dan laporan bisnis.
- Metric product/category dipakai untuk analisis performa katalog dan prioritas rekomendasi.
- Metric recommendation dan uplift akan ditambahkan pada notebook berikutnya.
