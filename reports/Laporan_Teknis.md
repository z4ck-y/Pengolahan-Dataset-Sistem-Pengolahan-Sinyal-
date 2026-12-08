# Laporan teknis pengolahan sinyal Electronic Nose

**Sistem Pengolahan Sinyal | Teknik Instrumentasi ITS | Tahap pengolahan offline**

## 1. Tujuan dan sumber
Dua modul yang diunggah: Ahmad Radhy, *Sistem Pengolahan Sinyal: Kombinasi sinyal, konvolusi, dan DFT* (160 halaman, 2026); Ahmad Radhy, *Pengolahan Sinyal Electronic Nose: Konvolusi, DFT, dan Filter Digital Lanjut dengan Python, Rust, dan Qt* (47 halaman PDF, November 2026). Seluruh halaman diekstrak dan dipetakan pada `module_page_index.csv`; `method_map.csv` mencatat metode, persamaan, parameter, sumber dan status implementasi. Bab 7 modul lanjut P1–P8 menjadi acuan, bukan klaim bahwa seluruh rubrik selesai. Raw file asli diperiksa CRC, 1.335 file tanpa perbedaan. Arsip hasil tidak menyertakan ulang raw ZIP karena pengguna sudah memilikinya.

## 2. Inventarisasi aktual
| dataset | records | rows | channels_min | channels_max | filter_applied |
| --- | --- | --- | --- | --- | --- |
| beef | 12 | 26640 | 11 | 11 | 12 |
| calibration | 419 | 609374 | 46 | 46 | 118 |
| explosives | 420 | 126000 | 7 | 7 | 420 |
| fruit | 3642 | 18174 | 1 | 6 | 0 |
| nh3h2 | 35 | 52535 | 10 | 10 | 35 |
| polymer | 1 | 3800 | 56 | 56 | 1 |
| pork | 420 | 32400 | 10 | 10 | 420 |
| staircase | 99 | 1485 | 30 | 30 | 99 |

Total 5,048 rekaman/segmen, 870,408 baris. Jumlah Fruit merupakan segmen teknis, bukan objek independen. Pork 300 berkas 60 baris dan 120 berkas 120 baris, bertentangan dengan klaim 60 baris dalam dokumentasi. Sumbu indeks dipakai untuk semua rekaman Pork agar komparasi konsisten, dengan 2 s sebagai nilai nominal dari modul hanya untuk rekaman 60 baris. NH3/H2: sumbu indeks, unit konsentrasi tidak diketahui. Staircase: 15 titik tegangan 2,6–5,4 V; cycles/V, bukan Hz. Calibration: 419 berkas (modul menyebut 418), 46 kolom sesuai potongan kode asli, nama positional karena identitas individual belum terkonfirmasi. Mixed Explosives: tujuh kolom termasuk suhu dan data sudah augmented. Fruit: dua CSV tanpa label; satu memakai level; tidak dibuat label baru. `archive_inventory.csv`, `inventory.csv`, dan `class_distribution.csv` menyimpan rincian.

## 3. Audit dan cleaning
| dataset | missing | inf | saturation | interpolated | invalid | repeated | duplicate_value_rows | spikes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| beef | 0 | 0 | 0 | 0 | 0 | 77071 | 2 | 2152 |
| calibration | 0 | 0 | 92781 | 0 | 92781 | 4177914 | 31 | 383598 |
| explosives | 0 | 0 | 0 | 0 | 0 | 389433 | 3307 | 82 |
| fruit | 0 | 0 | 0 | 0 | 0 | 7857 | 9315 | 11 |
| nh3h2 | 0 | 0 | 0 | 0 | 0 | 191621 | 34 | 4 |
| polymer | 0 | 0 | 0 | 0 | 0 | 784 | 0 | 5652 |
| pork | 0 | 0 | 0 | 0 | 0 | 194561 | 843 | 346 |
| staircase | 0 | 0 | 0 | 0 | 0 | 17 | 0 | 234 |

Angka berulang dan duplicate_value_rows merupakan **kandidat pola amplitudo berulang**, bukan rekaman duplikat terbukti. Kandidat spike memakai median lokal dan 6× MAD (bukan bukti kesalahan sensor). Tidak dihapus secara otomatis. Calibration memiliki 107,421 nilai <= -1000, tetapi hanya 92,781 nilai sentinel tepat -5000 pada 8 berkas dimasking. Nilai lain dipertahankan untuk menghindari menghapus respons negatif yang mungkin valid. Hanya gap maksimal dua sampel dengan tetangga valid dan waktu monoton diinterpolasi. 92,781 sel tetap invalid; tidak disamakan dengan nol. Data tanpa NaN/Inf tidak berarti bebas noise. Audit lengkap per rekaman di `quality_audit.csv`.

## 4. Preprocessing, kombinasi, konvolusi
Anchor median sampai 10 sampel awal, bukan bukti baseline udara bersih. Z-score dan respons relatif disimpan untuk perbandingan deskriptif; tidak digunakan sebagai scaler lintas fold. Kombinasi pasangan terstandardisasi: sum, difference, product, weighted 0.7/0.3, mean, beda indeks, Hann, gating, shift. Statistik RMS, energi matematis (bukan joule), varians, rentang di `combined_statistics.csv`. Konvolusi shift-and-add dari definisi, full/same/valid, FFT zero-padded; kernel MA dan SG, MA refleksi untuk mengurangi efek tepi. `same` dengan asumsi luar dukungan nol terpisah dari MA refleksi. Matriks NPZ memuat kernel, input, output, serta sumbu. Perbedaan kernel tidak otomatis menunjukkan filter yang lebih baik.

## 5. Frekuensi dan filter
DFT via FFT, amplitudo dengan koreksi coherent gain empat jendela, fase, periodogram, Welch, STFT pada kanal perwakilan, serta Parseval. Sumbu: Hz untuk detik yang teruji seragam, cycles/min untuk beef, cycles/stored_index untuk NH3 dan Pork, cycles/V_heater untuk staircase. Fruit tidak dihitung FFT langsung. Calibration dengan timestamp tidak seragam atau semua kanal invalid tidak difilter temporal. LPF FIR orde 6 dan Butterworth orde 4 kandidat dengan cutoff ternormalisasi 0,03 (beef) atau 0,08 cycles per step; bukan parameter optimal yang telah divalidasi eksperimen. HP/BP/BS FIR diuji sintetis, tidak diterapkan sebagai filter produksi. Kausal vs zero phase dibandingkan. Median tidak diklaim LTI. Hasil perbandingan aktual berikut adalah selisih terhadap cleaned signal, bukan error terhadap sinyal benar.

| dataset | filter_count | median_change | median_alt_change |
| --- | --- | --- | --- |
| beef | 12 | 0.403812 | 0.36501 |
| calibration | 118 | 0.0 | 0.0 |
| explosives | 420 | 0.256581 | 0.438217 |
| fruit | 0 | 0.0 | 0.0 |
| nh3h2 | 35 | 0.009426 | 0.102147 |
| polymer | 1 | 197.55857 | 279.074448 |
| pork | 420 | 1.005579 | 1.540506 |
| staircase | 99 | 0.005366 | 0.032558 |

## 6. Ekstraksi fitur dan PCA
Statistik raw, cleaned dan filtered tersedia di `descriptive_stats.csv`; feature CSV per dataset mencakup mean, median, variance, std, RMS, energy, peak relatif titik awal, tail, AUC dan slope hanya jika sumbu monoton, serta magnitudo DFT, centroid, spectral entropy, spectral energy dan dominant bin bila berlaku. AUC hanya integral pada sumbu asli; tidak berarti satuan waktu pada indeks/tegangan. Fitur t90, recovery time, band power yang khusus fase paparan belum lengkap. PCA 2D/3D, loadings, explained variance dan silhouette bersifat deskriptif in-sample; bukan prediksi. Untuk Polymer tersedia fitur 47 jendela 80 sampel nominal dan deteksi onset berbasis SG/cross-correlation; label uap tiap jendela tidak tersedia pada workbook. Fruit fusi fitur gas dan NIR per objek dan tanggal, tanpa interpolasi antar sensor. Hanya konsensus label asli digunakan untuk prediksi, bukan untuk segmentasi.

## 7. Evaluasi klasifikasi
| dataset | stage | feature_set | model | accuracy | F1_macro | validation |
| --- | --- | --- | --- | --- | --- | --- |
| beef | windows | time | knn | 0.6914 | 0.5779 | LeaveOneGroupOut |
| beef | windows | time | lda | 0.786 | 0.6545 | LeaveOneGroupOut |
| calibration | filtered | time | knn | 0.1098 | 0.1162 | LeaveOneGroupOut |
| calibration | filtered | time | lda | 0.1981 | 0.1976 | LeaveOneGroupOut |
| staircase | filtered | time | knn | 0.8788 | 0.8706 | StratifiedKFold |
| staircase | filtered | time | lda | 1.0 | 1.0 | StratifiedKFold |
| staircase | filtered | fourier | knn | 0.8889 | 0.8879 | StratifiedKFold |
| staircase | filtered | fourier | lda | 0.9899 | 0.9899 | StratifiedKFold |
| staircase | raw | time | knn | 0.8687 | 0.8566 | StratifiedKFold |
| staircase | raw | time | lda | 0.9899 | 0.9899 | StratifiedKFold |
| staircase | raw | fourier | knn | 0.8889 | 0.8876 | StratifiedKFold |
| staircase | raw | fourier | lda | 0.9899 | 0.9899 | StratifiedKFold |
| pork | filtered | time | knn | 0.9119 | 0.9117 | StratifiedKFold |
| pork | filtered | time | lda | 0.9357 | 0.9329 | StratifiedKFold |
| pork | filtered | fourier | knn | 0.6095 | 0.5962 | StratifiedKFold |
| pork | filtered | fourier | lda | 0.6286 | 0.6164 | StratifiedKFold |
| pork | raw | time | knn | 0.9095 | 0.9086 | StratifiedKFold |
| pork | raw | time | lda | 0.931 | 0.9277 | StratifiedKFold |
| pork | raw | fourier | knn | 0.6167 | 0.6036 | StratifiedKFold |
| pork | raw | fourier | lda | 0.6262 | 0.6143 | StratifiedKFold |
| fruit | fused_raw | time | knn | 0.7099 | 0.603 | GroupKFold |
| fruit | fused_raw | time | lda | 0.662 | 0.5156 | GroupKFold |
| fruit | fused_cleaned | time | knn | 0.7099 | 0.603 | GroupKFold |
| fruit | fused_cleaned | time | lda | 0.662 | 0.5156 | GroupKFold |
| fruit | fused_filtered | time | knn | 0.7099 | 0.603 | GroupKFold |
| fruit | fused_filtered | time | lda | 0.662 | 0.5156 | GroupKFold |

Beef leave-one-cut-out menggunakan 888 jendela 30 menit; klasifikasi label akhir jendela. Filter simetris digunakan offline, bukan jaminan real-time. Pork dan Staircase stratified CV per rekaman, tanpa ID spesimen/batch sehingga hanya hasil eksploratif dan kemungkinan korelasi antarulangan. Calibration leave-one-batch-out; model baseline tanpa koreksi drift gas acuan; nilai rendah menunjukkan tantangan generalisasi, bukan bukti kausal. Fruit GroupKFold berdasarkan objek; fusi tanggal bukan sinkronisasi eksak. Mixed Explosives tidak diberi angka klasifikasi independen karena file augmented dan parent ID tidak tersedia. Polymer tidak diberi angka klasifikasi/regresi karena label siklus tidak tersedia. Imputasi median dan standardisasi dipasang dalam setiap fold. Confusion matrix dan prediksi out-of-fold tersimpan.

## 8. Evaluasi regresi
| dataset | stage | model | target | MAE | RMSE | R2 | validation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| beef | windows | ridge | 0.0 | 0.4172 | 0.5847 | 0.7297 | LeaveOneGroupOut |
| nh3h2 | filtered | ridge | 0.0 | 5.6402 | 7.6183 | 0.9942 | LeaveOneGroupOut |
| nh3h2 | filtered | ridge | 1.0 | 3.474 | 4.6398 | 0.9979 | LeaveOneGroupOut |

Target Beef adalah TVC sebagaimana kolom asli, target NH3/H2 adalah Gas A dan Gas B (target 0/1 masing-masing). Unit NH3/H2 tidak ditulis pada dokumentasi asli; jangan melabeli RMSE sebagai ppm secara pasti. Leave-one-condition-out; hanya 35 kondisi sehingga tidak membuktikan kemampuan lintas perangkat atau eksperimen baru. Grafik actual/predicted dan residual tersedia.

## 9. Validasi dan benchmark
17 pemeriksaan numerik Python: 17 PASS, 0 FAIL. Galat absolut maksimum 1.838e-13, toleransi 1e-9. `pytest` dijalankan. Benchmark Python 17 baris, 17 PASS; median waktu di CSV merupakan pengukuran di lingkungan ini. Status benchmark Rust dan angka speedup lintas bahasa tercatat pada `results/benchmark/python_rust.csv`; angka tersebut hanya berlaku untuk sinyal uji pada lingkungan pengukuran. Reproduksibilitas penuh belum diuji dengan pengulangan keseluruhan pipeline dan hash matriks; pemeriksaan CRC raw dan keberadaan output manifest berbeda dari validasi numerik lintas platform.

## 10. Status proyek P1–P8
| Paket | Hasil | Keterbatasan |
| --- | --- | --- |
| P1 Beef | MA vs SG, fitur dan LOGO cut, TVC ridge | Evaluasi selisih waktu transisi label TVC belum dihitung |
| P2 Pork | Analisis kuantisasi dasar, fitur waktu vs Fourier, CV | Dither sintetis dan uji antar spesimen belum selesai |
| P3 Mixed Explosives | Audit, spektrum, filter dan PCA deskriptif | Parent augmented tidak tersedia; tidak ada klaim deteksi independen |
| P4 Polymer | SG derivative, cross-correlation, STFT, 47 segmen nominal | Label per siklus tidak tersedia; validasi onset dan model belum selesai |
| P5 Staircase | Sumbu tegangan, slope, Fourier, klasifikasi | Validasi independen belum tersedia |
| P6 Calibration | Mask sentinel, perbandingan filter bila seragam, PCA/silhouette, leave-batch-out | Drift correction referensi dan validasi pengurangan drift belum selesai |
| P7 NH3/H2 | Kombinasi, indeks, ridge dua keluaran | Uji robust sintetis dan ketidakpastian prediksi belum selesai |
| P8 Fruit | Segmentasi waktu, fusi fitur, GroupKFold | Resampling tervalidasi belum dilakukan, label sebagian hilang |

## 11. Kesimpulan
Fondasi pipeline kedelapan dataset telah dijalankan dan hasil nyata disimpan. Pengolahan mempertahankan struktur rekaman, tidak mengarang sampling frequency, dan tidak mengganti data asli dengan dummy. Ini hasil baseline penelitian, bukan seluruh target ilmiah final: beberapa algoritma lanjutan dan validasi khusus P1–P8 masih belum dilakukan. Benchmark Rust tersedia untuk sinyal uji; integrasi penuh ke pipeline belum dikerjakan. `processing_manifest.csv` dan data NPZ/CSV menjadi kontrak dashboard Streamlit read-only yang tersedia di `dashboard.py` dan `dashboard_app/`.
