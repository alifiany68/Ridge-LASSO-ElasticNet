# Analisis Faktor Migrasi TKI Menggunakan Regresi Regulasi (Ridge, LASSO, Elastic Net)

Repositori ini memuat dataset makroekonomi kuartalan (2015–2024) serta skrip Python yang digunakan untuk mengkaji faktor-faktor yang memengaruhi jumlah migrasi Tenaga Kerja Indonesia (TKI) ke luar negeri dan mengatasi potensi multikolinearitas antarvariabel prediktor. Hasil analisis pada proyek ini telah melalui proses bimbingan dan verifikasi akademik (KAREL).

## Ringkasan Proyek
Data makroekonomi deret waktu kuartalan diolah dan dibandingkan performanya antara regresi klasik (**OLS**) dengan metode regresi regulasi (**Ridge**, **LASSO**, dan **Elastic Net**) menggunakan validasi silang (*5-fold Cross Validation*). Pendekatan regulasi—khususnya **LASSO**—digunakan untuk menjaga stabilitas estimasi di tengah korelasi antarprediktor sekaligus melakukan seleksi variabel.

## Variabel yang Dianalisis
* **Variabel Dependen:** Jumlah migrasi TKI (orang)
* **Variabel Independen:**
  * Tingkat Pengangguran Terbuka (TPT)
  * Rata-rata Upah Minimum Provinsi (UMP)
  * Remitansi
  * *Gross Domestic Product* (GDP)
  * Variabel *dummy* kebijakan efisiensi anggaran

## Isi Repositori
* `data_fix.xlsx` — Dataset awal sebelum standarisasi.
* `data_standarisasi.xlsx` — Dataset hasil proses standarisasi variabel.
* `STANDARISASI.py` — Skrip standarisasi data.
* `MULTIKOLINEARITAS.py` — Skrip pemeriksaan multikolinearitas antarvariabel.
* `plot_RIDGE.py`, `plot_LASSO.py`, `plot_Elastic-Net.py` — Skrip pemodelan regulasi dan visualisasi hasil tuning/evaluasi.
* `Perbandingan koefisien.py` — Skrip perbandingan nilai koefisien antarmodel.
* `Nilai R-Squred dan RMSE.py` — Skrip evaluasi metrik performa model ($R^2$ dan RMSE).

## Ringkasan Temuan Utama
* Evaluasi multikolinearitas dan pemodelan regulasi menunjukkan bahwa pendekatan penalti mampu membantu menjaga kestabilan estimasi model pada data makroekonomi.
* **LASSO** menonjol karena memberikan performa prediksi yang kompetitif ($R^2 = 0,6363$ dan $\text{RMSE} = 0,5651$ pada evaluasi model regulasi) sekaligus menyederhanakan model melalui seleksi variabel.

## Catatan Pengerjaan & Data
* Data bersumber dari rujukan data resmi/publikasi terkait yang digunakan dalam penyusunan Karya Ilmiah (KAREL) Program Studi Statistika.
* Skrip Python disusun secara bertahap per tahapan analisis dan hasilnya telah diverifikasi bersama dosen pembimbing.
