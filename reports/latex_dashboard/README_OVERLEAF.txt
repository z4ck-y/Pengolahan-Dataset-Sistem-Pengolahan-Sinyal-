PAKET LAPORAN LATEX - DASHBOARD ENOSE SPS
==========================================

Isi paket:
- main.tex
- images/ (enam gambar: empat tangkapan layar dashboard dan dua gambar pipeline)
- README_OVERLEAF.txt

CARA MEMAKAI DI OVERLEAF
------------------------
1. Masuk ke Overleaf, pilih New Project > Upload Project.
2. Unggah berkas ZIP ini.
3. Pastikan main.tex menjadi main document.
4. Pilih compiler pdfLaTeX.
5. Klik Recompile dua kali agar daftar isi, daftar gambar, dan daftar tabel terisi.

EDIT SEBELUM DIKIRIM
--------------------
Buka main.tex dan ubah dua baris berikut pada bagian preamble:

\newcommand{\authorname}{Nama Mahasiswa}
\newcommand{\authornrp}{NRP 0000000000}

Nama mata kuliah dan tanggal juga dapat diubah melalui:

\newcommand{\coursename}{Sistem Pengolahan Sinyal}
\newcommand{\reportdate}{Desember 2026}

CATATAN
-------
- Laporan ini disusun dari hasil pengolahan yang tersimpan dan tidak menjalankan ulang DSP.
- Semua gambar berada di folder images/ dengan path relatif yang sudah benar.
- Tidak diperlukan BibTeX; referensi memakai environment thebibliography.
- Jika muncul peringatan "No file main.lof" pada kompilasi pertama, abaikan dan kompilasi ulang.
