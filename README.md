# E-Nose SPS | Tahap pengolahan offline

Pipeline penelitian dan pembelajaran offline dengan dashboard Streamlit read-only. Data asli tetap pada `data/raw/Datasets/`. Jika unduhan tidak menyertakan folder raw, ekstrak ZIP asli sehingga folder `Datasets` berada di bawah `data/raw`. Jangan ekstrak ZIP hasil proyek di dalam folder ZIP lain tanpa memastikan lokasi script.

## Windows PowerShell

```powershell
cd "C:\lokasi\ENose_SPS"
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe process_all_datasets.py
.\.venv\Scripts\python.exe -m pytest tests/test_dsp.py -q
# Jika Rust stable dan Visual Studio Build Tools terpasang:
cargo test --manifest-path src/rust/Cargo.toml
.\.venv\Scripts\python.exe tests/compare_rust.py
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

Paket menggunakan CSV untuk fitur dan ringkasan, NPZ untuk matriks per rekaman (ukuran besar), PNG untuk figur perwakilan. Contoh membaca hasil:

```python
import numpy as np
from pathlib import Path
p = next(Path('data/cleaned/beef').glob('*.npz'))
with np.load(p, allow_pickle=False) as f:
    print(f.files, f['x'].shape, f['axis'], f['channels'])
```

Matriks `x` mempunyai orientasi N x C. `axis` asli float64; array hasil float32 untuk penghematan penyimpanan, perhitungan internal float64. Nama kanal dan metadata di `reports/inventory.csv`. File sumber dan SHA256 dicatat di `reports/archive_inventory.csv`. `reports/processing_manifest.csv` adalah indeks untuk dashboard mendatang; baris Not Applicable tidak mempunyai output file. `data/features/*/filtered.csv` memakai data cleaned tanpa filter jika filter tidak berlaku; lihat `reports/filter_comparison.csv`.

Kode inti Python terpisah di `src/python/dsp.py` dan `loaders.py`, evaluasi di `models.py`. Rust murni std library mencakup kombinasi, konvolusi, DFT/IDFT, radix-2, Goertzel dan persamaan beda. Benchmark Rust tersedia di `results/benchmark/python_rust.csv` (lima operasi PASS pada lingkungan ini); integrasi Rust ke pipeline delapan dataset belum dilakukan. Hasil numerik Python ada di `results/validation`.

## Dashboard Streamlit

Jalankan `.\.venv\Scripts\python.exe -m streamlit run dashboard.py`. Dashboard bersifat read-only: hanya membaca NPZ, CSV, PNG, dan JSON hasil pengolahan; tidak menghitung ulang sinyal dan tidak membuat data dummy. Halaman mencakup ikhtisar/kesehatan, data raw, cleaning, preprocessing, filtering, frekuensi, fitur, PCA, model, benchmark Python vs Rust, serta validasi/integritas. Pratinjau raw memerlukan `data/raw/Datasets/`; cleaned tidak pernah dipakai sebagai pengganti raw. Opsi yang tidak applicable ditampilkan eksplisit, bukan sebagai file hilang.

## Batas interpretasi

- Parameter filter merupakan kandidat eksploratif, bukan cutoff optimal berbasis ground truth. Tidak menyatakan RMSE antara raw dan smooth sebagai error fisik atau SNR. Grafik hanya perwakilan tiap dataset; matriks tersedia per rekaman yang memenuhi prasyarat.
- Z-score, relative response dan anchor awal bersifat eksploratif; bukan kalibrasi udara bersih. Klasifier/regresi menggunakan fitur raw/clean/filtered dan scaler/imputer yang dipasang dalam setiap fold. Filter offline simetris dapat melihat sampel sesudah titik waktu; bukan penilaian deteksi realtime.
- NH3/H2: sumbu indeks tersimpan; satuan konsentrasi tidak disebut dalam dokumentasi sumber. Jangan menyebut Hz atau ppm sebagai metadata pasti.
- Pork: gunakan kode Sxxx, jangan memutuskan arah persentase tanpa pemeriksaan artikel; batch/identitas spesimen tidak ada; 300 file memiliki 60 baris dan 120 file memiliki 120 baris, sehingga sumbu bersama adalah indeks. Arsip menyimpan salinan metadata macOS; tidak diperlakukan sebagai rekaman.
- Calibration: 46 kolom berdasarkan kode sumber, nama positional field_05...field_50; waktu asli diuji. Data <= -1000 ditandai kandidat; hanya sentinel tepat -5000 dimasking; hanya gap maksimal 2 dengan timestamp monoton diinterpolasi; tidak mengklaim seluruh nilai negatif gangguan. Tidak memfilter deret tidak seragam atau kanal masih invalid. Drift correction berbasis gas acuan belum dikerjakan.
- Polymer: 47 jendela nominal 80 sampel dan sisa 40 sampel; onset deteksi tidak identik dengan validasi label. Tidak mengarang label uap.
- Staircase: 15 titik 2.6 sampai 5.4 V. Spektrum cycles/V bukan frekuensi temporal.
- Fruit: per sensor, objek, tanggal UTC, gap >300 s; late fusion pada objek/tanggal yang sama, label diperiksa konsistensinya. Ini aturan sesi eksploratif, bukan sinkronisasi fisik. Tidak ada FFT temporal langsung. Tidak mengasumsikan keenam kanal NIR adalah titik waktu.
- Mixed explosives: file merupakan augmented, identitas parent tidak tersedia. Hanya pengolahan sinyal deskriptif, tidak melaporkan model deteksi tervalidasi atau performa independen.
- Tidak semua tugas P1–P8 selesai. Lihat laporan dan `method_map.csv` untuk status. Dashboard Streamlit read-only tersedia di `dashboard.py` dan `dashboard_app/`.

`process_all_datasets.py` juga menjalankan benchmark Python, uji Rust bila cargo tersedia, dan membangun laporan Markdown. Paket matriks terpisah harus diekstrak ke direktori induk yang sama sehingga bergabung dalam `ENose_SPS/`. `rerun_models.py` dan `rerun_selected.py` disertakan untuk debugging.
