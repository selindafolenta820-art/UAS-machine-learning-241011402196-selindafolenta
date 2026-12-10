# UAS Machine Learning
## K-Means Clustering, PCA, dan Q-Learning

**Repository:** `UAS-machine-learning-241011402196-selindafolenta`

---

## 1. Identitas Mahasiswa

| Keterangan | Data |
|---|---|
| Nama | Selinda Folenta |
| NIM | 241011402196 |
| Kelas | Reguler B |
| Mata Kuliah | Machine Learning |
| `RANDOM_STATE` | **96** |

Nilai `RANDOM_STATE = 96` digunakan karena dua digit terakhir NIM adalah **96**, sesuai ketentuan tugas.

## 2. Deskripsi

Repository ini berisi pengerjaan Ujian Akhir Semester (UAS) mata kuliah Machine Learning. Pengerjaan mengikuti urutan soal pada notebook dosen dan mencakup implementasi algoritma menggunakan NumPy, Pandas, dan Matplotlib.

Materi yang dikerjakan:
- **Bagian A — K-Means Clustering:** segmentasi pelanggan kedai kopi berdasarkan jumlah kunjungan dan rata-rata belanja.
- **Bagian B — PCA + K-Means:** reduksi dimensi dan segmentasi smartphone berdasarkan tujuh fitur spesifikasi.
- **Bagian C — Q-Learning:** pembelajaran agen untuk mencari jalur dari titik awal (`S`) menuju tujuan (`G`) pada labirin yang memiliki tembok, lubang, dan lumpur.
- **Bagian D — Pemahaman Konsep:** jawaban lima pertanyaan teori.
- **Bonus — Perbandingan Scikit-learn:** membandingkan hasil implementasi sendiri dengan library Scikit-learn.

## 3. Struktur Repository

```text
UAS-machine-learning-241011402196-selindafolenta/
├── README.md
├── tugas_UAS.ipynb
├── Kopi_Data.csv
├── Smartphone_Data.csv
└── Maze_Map.csv
```

| File | Isi |
|---|---|
| `README.md` | Identitas, penjelasan tugas, struktur file, dan panduan menjalankan notebook |
| `tugas_UAS.ipynb` | Jawaban A1–A5, B1–B6, C1–C6, D1–D5, dan bagian Bonus |
| `Kopi_Data.csv` | 120 data pelanggan kedai kopi; kolom `Kunjungan` dan `Belanja` |
| `Smartphone_Data.csv` | 120 data smartphone; tujuh fitur spesifikasi |
| `Maze_Map.csv` | Peta labirin berukuran 7 × 9 tanpa header |

## 4. Dataset dan Arti Kolom

### 4.1 `Kopi_Data.csv`

Dataset terdiri dari **120 baris** dan dua kolom:
- `Kunjungan`: jumlah kunjungan pelanggan per bulan.
- `Belanja`: rata-rata belanja per kunjungan dalam ribu rupiah.

Dataset tidak memiliki label cluster. Label cluster dibentuk oleh algoritma K-Means selama proses pengerjaan.

### 4.2 `Smartphone_Data.csv`

Dataset terdiri dari **120 baris** dan tujuh fitur:

| Fitur | Satuan / Arti |
|---|---|
| `Harga` | Juta rupiah |
| `RAM` | GB |
| `Storage` | GB |
| `Kamera` | Megapiksel (MP) |
| `Baterai` | mAh |
| `Berat` | Gram |
| `Layar` | Inci |

Dataset tidak menyediakan label segmen. Segmen dibentuk dari hasil PCA dan K-Means.

### 4.3 `Maze_Map.csv`

Peta labirin berukuran **7 baris × 9 kolom**, tanpa header.

| Simbol | Arti |
|---|---|
| `S` | Titik awal (start) |
| `G` | Tujuan (goal) |
| `H` | Lubang; keadaan terminal sesuai aturan environment |
| `W` | Tembok; tidak dapat dilewati |
| `M` | Lumpur; dapat dilewati dengan reward/penalti khusus |
| `.` | Sel kosong |

## 5. Cakupan Pengerjaan

| Bagian | Soal | Pekerjaan utama |
|---|---|---|
| A — K-Means | A1–A5 | Memuat data, visualisasi, scaling, sensitivitas centroid, Elbow Method, Silhouette Score, pemilihan K, profiling cluster, dan prediksi pelanggan baru |
| B — PCA + K-Means | B1–B6 | Korelasi, scaling, explained variance, scree plot, reduksi dimensi, loading, clustering ruang PCA, profiling segmen, dan prediksi smartphone baru |
| C — Q-Learning | C1–C6 | Visualisasi labirin, environment dengan lumpur, random agent, training, learning curve, policy, jalur hasil belajar, eksperimen reward lumpur, dan eksperimen hyperparameter |
| D — Konsep | D1–D5 | Jawaban konsep supervised, unsupervised, reinforcement learning, evaluasi clustering, PCA, exploration–exploitation, dan reward |
| Bonus | Bonus | Perbandingan hasil implementasi sendiri dengan Scikit-learn pada data yang sama |

## 6. Ringkasan Hasil Eksperimen

**Angka hasil akhir tidak ditulis secara perkiraan.** Nilai di bawah harus diambil dari output notebook setelah seluruh sel berhasil dijalankan dengan dataset pada repository ini dan `RANDOM_STATE = 96`.

| Komponen | Hasil yang dilaporkan | Sumber output |
|---|---|---|
| K-Means pelanggan kopi | Nilai K terpilih dan Silhouette Score | A3 |
| Profil pelanggan kopi | Rata-rata fitur dan jumlah anggota tiap cluster | A4 |
| Prediksi pelanggan baru | Cluster P1–P5 | A5 |
| PCA smartphone | Explained variance ratio dan kumulatif PC | B2 |
| Loading PCA | Kontribusi tujuh fitur pada PC1 dan PC2 | B3 |
| K-Means smartphone | K terpilih dan Silhouette Score pada ruang PCA | B4 |
| Profil segmen smartphone | Rata-rata tujuh fitur dan jumlah anggota cluster | B5 |
| Prediksi smartphone baru | Segmen H1–H4 | B6 |
| Q-Learning | Rata-rata reward, status episode, dan learning curve | C3 |
| Policy Q-Learning | Q-value, status, panjang jalur, dan total reward | C4 |
| Eksperimen reward lumpur | Reward rute dan hasil tiap variasi penalti | C5 |
| Eksperimen hyperparameter | Perbandingan alpha dan epsilon decay | C6 |
| Perbandingan Scikit-learn | Inertia, Silhouette Score, explained variance, dan hasil clustering | Bonus |

Grafik dan tabel terperinci untuk setiap komponen ditampilkan pada sel jawaban terkait di `tugas_UAS.ipynb`, sehingga angka ringkasan dapat diperiksa kembali terhadap perhitungan dan visualisasinya.

## 7. Implementasi dan Batasan Library

Sesuai ketentuan tugas, bagian utama mengimplementasikan sendiri komponen berikut:
- `StandardScaler`
- `KMeans`
- `silhouette_score`
- `PCA`
- `GridWorld`
- `QLearning`
- Fungsi visualisasi labirin (`draw_grid`)

Library utama:
- NumPy untuk perhitungan numerik dan implementasi algoritma.
- Pandas untuk membaca, mengolah, dan menyajikan tabel data.
- Matplotlib untuk grafik dan visualisasi.

**Scikit-learn hanya digunakan pada bagian Bonus** untuk pembanding, bukan sebagai pengganti implementasi utama.

## 8. Cara Menjalankan Notebook

1. Buka file `tugas_UAS.ipynb` di Google Colab atau Jupyter Notebook.
2. Pastikan ketiga file CSV berada pada repository yang sama atau tersedia pada URL dataset yang dipanggil notebook.
3. Pastikan koneksi internet aktif jika notebook mengambil dataset dari repository materi dosen.
4. Jalankan seluruh sel secara berurutan melalui **Runtime → Run all** di Google Colab.
5. Periksa setiap bagian A1 sampai Bonus. Pastikan tidak ada sel yang gagal dan semua tabel serta grafik tampil.
6. Simpan notebook setelah seluruh sel selesai dijalankan agar output ikut tersimpan.
7. Periksa kembali bahwa notebook yang diunggah ke GitHub adalah notebook yang sudah memiliki output.

## 9. Pemeriksaan Sebelum Pengumpulan

- [ ] Repository berstatus **Public**.
- [ ] `README.md` tersedia pada halaman utama repository.
- [ ] `tugas_UAS.ipynb` berisi semua jawaban dan output hasil Run All.
- [ ] `Kopi_Data.csv` berisi 120 baris data dan dua kolom sesuai sumber.
- [ ] `Smartphone_Data.csv` berisi 120 baris data dan tujuh kolom sesuai sumber.
- [ ] `Maze_Map.csv` berisi peta 7 × 9 tanpa header.
- [ ] `RANDOM_STATE` bernilai 96.
- [ ] Grafik, tabel, dan analisis pada notebook dapat dibaca dan tidak terpotong.
- [ ] Ringkasan angka pada README sudah dicocokkan dengan output notebook.
- [ ] Link repository GitHub sudah dikirim pada halaman UAS di Mentari.

---

**Catatan integritas hasil:** Ringkasan numerik harus diisi dari hasil eksekusi notebook yang sebenarnya. Jangan menyalin angka contoh atau mengarang nilai metrik, jumlah cluster, explained variance, maupun jalur Q-Learning.
