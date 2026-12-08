from pathlib import Path
import pandas as pd, numpy as np,json
r=Path(__file__).resolve().parent;p=r/'reports';q=pd.read_csv(p/'quality_audit.csv');c=pd.read_csv(p/'filter_comparison.csv');i=pd.read_csv(p/'inventory.csv');m=pd.read_csv(r/'results/model_metrics.csv');v=pd.read_csv(r/'results/validation/python_tests.csv');b=pd.read_csv(r/'results/benchmark/python_benchmark.csv');manifest=pd.read_csv(p/'processing_manifest.csv');
# Add traceability to existing manifest without changing generated numerical outputs.
refs={'cleaned':'M1 p14,125; M2 Bab 1 p2-4, Bab 4 p19','preprocessed':'M1 p26,32; M2 Eq.1.2 p2','combined':'M1 p16-43','convolved':'M1 p46-83; M2 Bab 2 p6-10','filtered':'M1 p62-82; M2 Bab 4 p16-21','frequency':'M1 p85-122; M2 Bab 3 p11-15'}
manifest['module_reference']=manifest.stage.map(refs);manifest['input_file']=manifest.source.map(lambda s:'data/raw/Datasets/'+s);manifest.loc[manifest.stage.isin(['preprocessed','combined','convolved','filtered','frequency']),'input_file']=manifest.apply(lambda a:f'data/cleaned/{a.dataset}/{a.record}.npz',axis=1);manifest.to_csv(p/'processing_manifest.csv',index=False)
s=q.groupby('dataset').agg(records=('record','count'),rows=('rows','sum'),channels_min=('channels','min'),channels_max=('channels','max'),missing=('missing','sum'),inf=('infinity','sum'),saturation=('saturation_candidates','sum'),low_candidates=('low_value_candidates','sum'),interpolated=('interpolated','sum'),invalid=('remaining_invalid','sum'),repeated=('repeated_adjacent_values','sum'),duplicate_value_rows=('duplicate_value_rows','sum'),spikes=('spike_candidates','sum'),regular=('regular_axis','sum')).join(c.groupby('dataset').filter_applied.sum().rename('filter_applied'));s.to_csv(p/'dataset_summary.csv');q.groupby(['dataset','label'],dropna=False).size().reset_index(name='records').to_csv(p/'class_distribution.csv',index=False)
# actual correlation and statistics of combined signals, preserving channel provenance from manifest
stats=[]
for f in sorted((r/'data/combined').rglob('*.npz')):
 with np.load(f) as d:
  x=d['x'].astype(float);names=d['names'];
  for j,name in enumerate(names):
   a=x[:,j];a=a[np.isfinite(a)];stats.append(dict(dataset=f.parent.name,record=f.stem,operation=name,valid=len(a),rms=np.sqrt(np.mean(a*a)) if len(a) else np.nan,energy=np.sum(a*a) if len(a) else np.nan,variance=np.var(a) if len(a) else np.nan,peak_to_peak=np.ptp(a) if len(a) else np.nan))
pd.DataFrame(stats).to_csv(p/'combined_statistics.csv',index=False)
# Output existence verification; N/A is explicit.
missing=[x for x in manifest.output.dropna() if not (r/x).is_file()];(r/'results/validation/manifest_integrity.json').write_text(json.dumps({'listed_outputs':int(manifest.output.notna().sum()),'missing_outputs':missing,'status':'PASS' if not missing else 'FAIL'},indent=2))
# tabulate with no optional external dependency
def md(df):
    df=df.fillna('').astype(str);return '| '+' | '.join(map(str,df.columns))+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(row)+' |' for row in df.to_numpy())
qcal=q[q.dataset=='calibration']; pork=q[q.dataset=='pork']; filt=c.groupby('dataset').agg(filter_count=('filter_applied','sum'),median_change=('filter_vs_clean_RMSE','median'),median_alt_change=('alternative_vs_clean_RMSE','median')).round(6).reset_index();main=s[['records','rows','channels_min','channels_max','filter_applied']].reset_index();audit=s[['missing','inf','saturation','interpolated','invalid','repeated','duplicate_value_rows','spikes']].reset_index();mod=m.loc[m.accuracy.notna(),['dataset','stage','feature_set','model','accuracy','F1_macro','validation']].round(4);reg=m.loc[m.RMSE.notna(),['dataset','stage','model','target','MAE','RMSE','R2','validation']].round(4)
text=f'''# Laporan teknis pengolahan sinyal Electronic Nose

**Sistem Pengolahan Sinyal | Teknik Instrumentasi ITS | Tahap pengolahan offline**

## 1. Tujuan dan sumber
Dua modul yang diunggah: Ahmad Radhy, *Sistem Pengolahan Sinyal: Kombinasi sinyal, konvolusi, dan DFT* (160 halaman, 2026); Ahmad Radhy, *Pengolahan Sinyal Electronic Nose: Konvolusi, DFT, dan Filter Digital Lanjut dengan Python, Rust, dan Qt* (47 halaman PDF, November 2026). Seluruh halaman diekstrak dan dipetakan pada `module_page_index.csv`; `method_map.csv` mencatat metode, persamaan, parameter, sumber dan status implementasi. Bab 7 modul lanjut P1–P8 menjadi acuan, bukan klaim bahwa seluruh rubrik selesai. Raw file asli diperiksa CRC, 1.335 file tanpa perbedaan. Arsip hasil tidak menyertakan ulang raw ZIP karena pengguna sudah memilikinya.

## 2. Inventarisasi aktual
{md(main)}

Total {len(q):,} rekaman/segmen, {q.rows.sum():,} baris. Jumlah Fruit merupakan segmen teknis, bukan objek independen. Pork 300 berkas 60 baris dan 120 berkas 120 baris, bertentangan dengan klaim 60 baris dalam dokumentasi. Sumbu indeks dipakai untuk semua rekaman Pork agar komparasi konsisten, dengan 2 s sebagai nilai nominal dari modul hanya untuk rekaman 60 baris. NH3/H2: sumbu indeks, unit konsentrasi tidak diketahui. Staircase: 15 titik tegangan 2,6–5,4 V; cycles/V, bukan Hz. Calibration: 419 berkas (modul menyebut 418), 46 kolom sesuai potongan kode asli, nama positional karena identitas individual belum terkonfirmasi. Mixed Explosives: tujuh kolom termasuk suhu dan data sudah augmented. Fruit: dua CSV tanpa label; satu memakai level; tidak dibuat label baru. `archive_inventory.csv`, `inventory.csv`, dan `class_distribution.csv` menyimpan rincian.

## 3. Audit dan cleaning
{md(audit)}

Angka berulang dan duplicate_value_rows merupakan **kandidat pola amplitudo berulang**, bukan rekaman duplikat terbukti. Kandidat spike memakai median lokal dan 6× MAD (bukan bukti kesalahan sensor). Tidak dihapus secara otomatis. Calibration memiliki {int(qcal.low_value_candidates.sum()):,} nilai <= -1000, tetapi hanya {int(qcal.saturation_candidates.sum()):,} nilai sentinel tepat -5000 pada {int((qcal.saturation_candidates>0).sum())} berkas dimasking. Nilai lain dipertahankan untuk menghindari menghapus respons negatif yang mungkin valid. Hanya gap maksimal dua sampel dengan tetangga valid dan waktu monoton diinterpolasi. {int(qcal.remaining_invalid.sum()):,} sel tetap invalid; tidak disamakan dengan nol. Data tanpa NaN/Inf tidak berarti bebas noise. Audit lengkap per rekaman di `quality_audit.csv`.

## 4. Preprocessing, kombinasi, konvolusi
Anchor median sampai 10 sampel awal, bukan bukti baseline udara bersih. Z-score dan respons relatif disimpan untuk perbandingan deskriptif; tidak digunakan sebagai scaler lintas fold. Kombinasi pasangan terstandardisasi: sum, difference, product, weighted 0.7/0.3, mean, beda indeks, Hann, gating, shift. Statistik RMS, energi matematis (bukan joule), varians, rentang di `combined_statistics.csv`. Konvolusi shift-and-add dari definisi, full/same/valid, FFT zero-padded; kernel MA dan SG, MA refleksi untuk mengurangi efek tepi. `same` dengan asumsi luar dukungan nol terpisah dari MA refleksi. Matriks NPZ memuat kernel, input, output, serta sumbu. Perbedaan kernel tidak otomatis menunjukkan filter yang lebih baik.

## 5. Frekuensi dan filter
DFT via FFT, amplitudo dengan koreksi coherent gain empat jendela, fase, periodogram, Welch, STFT pada kanal perwakilan, serta Parseval. Sumbu: Hz untuk detik yang teruji seragam, cycles/min untuk beef, cycles/stored_index untuk NH3 dan Pork, cycles/V_heater untuk staircase. Fruit tidak dihitung FFT langsung. Calibration dengan timestamp tidak seragam atau semua kanal invalid tidak difilter temporal. LPF FIR orde 6 dan Butterworth orde 4 kandidat dengan cutoff ternormalisasi 0,03 (beef) atau 0,08 cycles per step; bukan parameter optimal yang telah divalidasi eksperimen. HP/BP/BS FIR diuji sintetis, tidak diterapkan sebagai filter produksi. Kausal vs zero phase dibandingkan. Median tidak diklaim LTI. Hasil perbandingan aktual berikut adalah selisih terhadap cleaned signal, bukan error terhadap sinyal benar.

{md(filt)}

## 6. Ekstraksi fitur dan PCA
Statistik raw, cleaned dan filtered tersedia di `descriptive_stats.csv`; feature CSV per dataset mencakup mean, median, variance, std, RMS, energy, peak relatif titik awal, tail, AUC dan slope hanya jika sumbu monoton, serta magnitudo DFT, centroid, spectral entropy, spectral energy dan dominant bin bila berlaku. AUC hanya integral pada sumbu asli; tidak berarti satuan waktu pada indeks/tegangan. Fitur t90, recovery time, band power yang khusus fase paparan belum lengkap. PCA 2D/3D, loadings, explained variance dan silhouette bersifat deskriptif in-sample; bukan prediksi. Untuk Polymer tersedia fitur 47 jendela 80 sampel nominal dan deteksi onset berbasis SG/cross-correlation; label uap tiap jendela tidak tersedia pada workbook. Fruit fusi fitur gas dan NIR per objek dan tanggal, tanpa interpolasi antar sensor. Hanya konsensus label asli digunakan untuk prediksi, bukan untuk segmentasi.

## 7. Evaluasi klasifikasi
{md(mod)}

Beef leave-one-cut-out menggunakan 888 jendela 30 menit; klasifikasi label akhir jendela. Filter simetris digunakan offline, bukan jaminan real-time. Pork dan Staircase stratified CV per rekaman, tanpa ID spesimen/batch sehingga hanya hasil eksploratif dan kemungkinan korelasi antarulangan. Calibration leave-one-batch-out; model baseline tanpa koreksi drift gas acuan; nilai rendah menunjukkan tantangan generalisasi, bukan bukti kausal. Fruit GroupKFold berdasarkan objek; fusi tanggal bukan sinkronisasi eksak. Mixed Explosives tidak diberi angka klasifikasi independen karena file augmented dan parent ID tidak tersedia. Polymer tidak diberi angka klasifikasi/regresi karena label siklus tidak tersedia. Imputasi median dan standardisasi dipasang dalam setiap fold. Confusion matrix dan prediksi out-of-fold tersimpan.

## 8. Evaluasi regresi
{md(reg)}

Target Beef adalah TVC sebagaimana kolom asli, target NH3/H2 adalah Gas A dan Gas B (target 0/1 masing-masing). Unit NH3/H2 tidak ditulis pada dokumentasi asli; jangan melabeli RMSE sebagai ppm secara pasti. Leave-one-condition-out; hanya 35 kondisi sehingga tidak membuktikan kemampuan lintas perangkat atau eksperimen baru. Grafik actual/predicted dan residual tersedia.

## 9. Validasi dan benchmark
{len(v)} pemeriksaan numerik Python: {int((v.status=='PASS').sum())} PASS, {int((v.status=='FAIL').sum())} FAIL. Galat absolut maksimum {v.max_abs_error.max():.3e}, toleransi 1e-9. `pytest` dijalankan. Benchmark Python {len(b)} baris, {int((b.status=='PASS').sum())} PASS; median waktu di CSV merupakan pengukuran di lingkungan ini. Status benchmark Rust dan angka speedup lintas bahasa tercatat pada `results/benchmark/python_rust.csv`; angka tersebut hanya berlaku untuk sinyal uji pada lingkungan pengukuran. Reproduksibilitas penuh belum diuji dengan pengulangan keseluruhan pipeline dan hash matriks; pemeriksaan CRC raw dan keberadaan output manifest berbeda dari validasi numerik lintas platform.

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
'''
(p/'Laporan_Teknis.md').write_text(text,encoding='utf-8');print('report written; manifest missing outputs:',len(missing));print(s.to_string());print('metrics rows',len(m),'figures',len(list((r/'figures').rglob('*.png'))))
