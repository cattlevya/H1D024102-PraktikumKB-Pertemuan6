# H1D024102-PraktikumKB-Pertemuan6

Pengumpulan tugas praktikum Kecerdasan Buatan pertemuan 6.

## Implementasi Jaringan Syaraf Tiruan (JST)

Program ini mengimplementasikan dua algoritma Jaringan Syaraf Tiruan (JST) menggunakan bahasa pemrograman Python, yaitu **Perceptron** untuk menyelesaikan masalah OR dan **Backpropagation** untuk menyelesaikan masalah XOR.

---

### 1. Studi Kasus 1 — Masalah OR dengan Perceptron (`Perceptron.py` & `Perceptron_or.py`)

Program ini mengimplementasikan model Perceptron berlayer tunggal untuk menyelesaikan masalah logika OR dengan data bipolar.

#### a. Parameter Pelatihan
- **Input & Target** : Bipolar (-1 dan 1)
- **Learning Rate (α)** : 0.1
- **Bobot Awal** : 0
- **Max Epoch** : 10

#### b. Data Latih (Tabel Kebenaran OR Bipolar)

| x1 | x2 | t  |
|----|----|----|
|  1 |  1 |  1 |
|  1 | -1 |  1 |
| -1 |  1 |  1 |
| -1 | -1 | -1 |

#### c. Arsitektur Kelas `Perceptron`

| No | Fungsi | Deskripsi |
|---|---|---|
| 1 | `__init__()` | Konstruktor — menyimpan learning rate dan max epoch |
| 2 | `weighted_sum()` | Menghitung nilai y_in = b + Σ(x_i × w_i) |
| 3 | `predict()` | Menerapkan fungsi aktivasi bipolar (output 1 atau -1) |
| 4 | `plot_decision_boundary()` | Memvisualisasikan garis pemisah data setiap epoch |
| 5 | `fit()` | Fungsi utama — menjalankan proses pelatihan Perceptron |

#### d. Proses Pelatihan (Fungsi `fit()`)

1. Inisialisasi bobot dan bias = 0.
2. Untuk setiap epoch, iterasi seluruh pasang input dan target.
3. Hitung y_in = b + Σ(x_i × w_i).
4. Aktivasi y_in dengan fungsi aktivasi bipolar → output y.
5. Hitung error = target - y.
6. Jika error ≠ 0, perbarui bobot dan bias dengan Delta Rule:
   - Δw_i = α × (t_i - y_i) × x_i
   - w_i_baru = w_i_lama + Δw_i
   - Δb = α × (t_i - y_i)
   - b_baru = b_lama + Δb
7. Hitung Sum Square Error (SSE). Berhenti jika SSE = 0 atau max epoch tercapai.

#### e. Output Program
- Grafik **Decision Boundary** ditampilkan setiap epoch menggunakan `matplotlib`.
- Hasil perhitungan lengkap (bobot, bias, error tiap iterasi) tersimpan di file **`HasilPerceptron.txt`**.

#### f. Contoh Output Grafik Perceptron

![Output Grafik Perceptron](outputgrafik1.jpeg)

---

### 2. Studi Kasus 2 — Masalah XOR dengan Backpropagation (`Backpropagation.py` & `Backpropagation_xor.py`)

Program ini mengimplementasikan model Backpropagation multi-layer untuk menyelesaikan masalah logika XOR dengan data bipolar. Masalah XOR tidak dapat diselesaikan oleh Perceptron berlayer tunggal karena data tidak bersifat linearly separable, sehingga dibutuhkan hidden layer.

#### a. Parameter Pelatihan
- **Input & Target** : Bipolar (-1 dan 1)
- **Learning Rate (α)** : 0.3
- **Max Epoch** : 1000
- **Target Error (SSE)** : 0.001
- **Bobot & Bias Awal** : Random (0 sampai 1)

#### b. Data Latih (Tabel Kebenaran XOR Bipolar)

| x1 | x2 | t  |
|----|----|----|
|  1 |  1 | -1 |
|  1 | -1 |  1 |
| -1 |  1 |  1 |
| -1 | -1 | -1 |

#### c. Arsitektur Jaringan

| Layer | Jumlah Neuron | Keterangan |
|---|---|---|
| Input Layer | 2 | Menerima input x1 dan x2 |
| Hidden Layer | 2 | Lapisan tersembunyi |
| Output Layer | 1 | Menghasilkan output y |

#### d. Arsitektur Kelas `Backpropagation`

| No | Fungsi | Deskripsi |
|---|---|---|
| 1 | `__init__()` | Konstruktor — menyimpan parameter dan inisialisasi bobot random |
| 2 | `bi_sigmoid()` | Fungsi aktivasi sigmoid bipolar / tanh |
| 3 | `deriv_bi_sigmoid()` | Turunan fungsi tanh untuk backward propagation |
| 4 | `plot_error()` | Memvisualisasikan penurunan SSE setiap epoch |
| 5 | `fit()` | Fungsi utama — menjalankan forward dan backward propagation |

#### e. Proses Pelatihan (Fungsi `fit()`)

**Forward Propagation:**
1. Operasikan input layer dengan hidden layer: h_in = b_hidden + Σ(x_i × w_hidden_i)
2. Aktivasi hidden layer dengan tanh: h = tanh(h_in)
3. Operasikan hidden layer dengan output layer: y_in = b_output + Σ(h_i × w_output_i)
4. Aktivasi output layer dengan tanh: y = tanh(y_in)

**Backward Propagation:**
5. Hitung error output: error = target - y
6. Hitung delta output: δ_output = error × (1 - y²)
7. Hitung error hidden: error_hidden = Σ(δ_output_i × w_output_i^T)
8. Hitung delta hidden: δ_hidden = error_hidden × (1 - h²)
9. Perbarui bobot dan bias output layer:
   - Δw_output = Σ(h_i^T × δ_output_i) × α
   - Δb_output = Σ(δ_output_i) × α
10. Perbarui bobot dan bias hidden layer:
    - Δw_hidden = Σ(x_i × δ_hidden_i) × α
    - Δb_hidden = Σ(δ_hidden_i) × α
11. Hitung SSE rata-rata. Berhenti jika SSE < target error atau max epoch tercapai.

#### f. Output Program
- Grafik **penurunan SSE setiap epoch** ditampilkan menggunakan `matplotlib`.
- Hasil perhitungan lengkap (forward & backward propagation tiap data, bobot baru, SSE) tersimpan di file **`hasilBackpropagation.txt`**.

#### g. Contoh Output Grafik Backpropagation

![Output Grafik Backpropagation](outputgrafik2.jpeg)

---

### 3. Fungsi Aktivasi yang Digunakan

| Fungsi Aktivasi | Rumus | Digunakan Pada |
|---|---|---|
| Bipolar (Step) | y = 1 jika y_in ≥ 0, y = -1 jika y_in < 0 | Perceptron (`predict()`) |
| Sigmoid Bipolar (tanh) | y = tanh(y_in) | Backpropagation (`bi_sigmoid()`) |
| Turunan tanh | y' = 1 - y² | Backpropagation (`deriv_bi_sigmoid()`) |

---

### 4. Library yang Digunakan

**a. `numpy`**
Digunakan untuk operasi matriks dan array numerik, meliputi perkalian dot product (`np.dot()`), inisialisasi bobot random (`np.random.rand()`), dan operasi vektor lainnya.

**b. `matplotlib`**
Digunakan untuk menampilkan visualisasi grafik, yaitu:
- Grafik **Decision Boundary** pada setiap epoch pelatihan Perceptron.
- Grafik **penurunan Sum Square Error (SSE)** pada setiap epoch pelatihan Backpropagation.

---

### 5. Struktur File

| File | Deskripsi |
|---|---|
| `Perceptron.py` | Definisi kelas Perceptron beserta seluruh fungsinya |
| `Perceptron_or.py` | File eksekusi — inisialisasi data OR dan pemanggilan model Perceptron |
| `Backpropagation.py` | Definisi kelas Backpropagation beserta seluruh fungsinya |
| `Backpropagation_xor.py` | File eksekusi — inisialisasi data XOR dan pemanggilan model Backpropagation |
| `outputgrafik1.jpeg` | Contoh output grafik Decision Boundary hasil pelatihan Perceptron |
| `outputgrafik2.jpeg` | Contoh output grafik penurunan SSE hasil pelatihan Backpropagation |
| `HasilPerceptron.txt` | File output hasil perhitungan Perceptron (dibuat otomatis saat program dijalankan) |
| `hasilBackpropagation.txt` | File output hasil perhitungan Backpropagation (dibuat otomatis saat program dijalankan) |

---

### 6. Cara Menjalankan Program

```bash
# Install dependencies
pip install numpy matplotlib

# Jalankan Studi Kasus 1 — Masalah OR dengan Perceptron
python Perceptron_or.py

# Jalankan Studi Kasus 2 — Masalah XOR dengan Backpropagation
python Backpropagation_xor.py
```
