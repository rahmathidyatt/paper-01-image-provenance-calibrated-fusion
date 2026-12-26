# Calibrated Fusion of Invisible Watermarking and Perceptual Hashing for Image Provenance Verification after Generative Editing

Repositori ini berisi notebook, protokol, manifest lisensi, dan tabel hasil dari penelitian di atas. Penelitian ini menguji empat watermark (TrustMark, DwtDctSvd, RivaGAN, WAM) dan tiga pencocok visual (pHash, DINOv2, CLIP) pada 300 foto MS-COCO 2017 yang diedit dengan tujuh jenis suntingan, lalu menggabungkan bukti tersebut dengan Calibrated Fusion untuk memutuskan apakah sebuah gambar dapat dihubungkan dengan foto sumber yang terdaftar. Model yang sudah dibekukan kemudian diuji pada 150 foto baru.

Penulis: Rahmat Hidayat.

## Struktur

```
notebook/   Notebook Google Colab yang dijalankan, lengkap dengan keluarannya
protokol/   Pengaturan setiap tahap yang dikunci sebelum eksperimen
manifest/   Daftar foto sumber dan distraktor beserta lisensinya
hasil/      Tabel hasil dari setiap notebook
arsip/      Notebook, protokol, dan hasil versi awal yang sudah digantikan
```

## Urutan menjalankan

| Notebook | Isi | Perangkat |
|---|---|---|
| `01_DATA_MENTAH` | Memilih 300 foto sumber dan 1,080 distraktor (1,000 MS-COCO, 80 Wikimedia Commons) | CPU |
| `03_EKSPERIMEN_UTAMA` | Menyisipkan 4 watermark, menjalankan 17 suntingan per versi (20,400 gambar), dan membaca ulang payload | GPU T4 |
| `04_PENCOCOKAN_FUSION` | Ekstraksi fitur pHash, DINOv2, CLIP, Calibrated Fusion v1, dan uji open-set | GPU T4 |
| `06_FITUR_TANPA_CROP` | Ekstraksi ulang fitur DINOv2 dan CLIP dari seluruh gambar | GPU T4 |
| `06b_FUSION_V2_TANPA_CROP` | Calibrated Fusion v2, pembanding, ablasi, kalibrasi, dan 10 pembagian data tambahan | CPU |
| `06c_SKALABILITAS_TANPA_CROP` | Uji ukuran galeri, waktu pencarian, dan diagram reliabilitas | CPU |
| `07a_DATA_BARU` | Memilih 150 foto sumber baru (50 terdaftar, 100 tidak terdaftar) | CPU |
| `07b_EDIT_DATA_BARU` | Menyisipkan watermark dan menjalankan suntingan pada foto baru (10,200 gambar) | GPU T4 |
| `07c_FITUR_DATA_BARU` | Ekstraksi fitur foto baru | GPU T4 |
| `07d_UJI_DATA_BARU` | Uji model dan ambang yang dibekukan pada foto baru | CPU |
| `08_DIAGNOSIS_PER_JENIS_EDIT` | Penelusuran kueri yang berbeda hasil antara v1 dan v2 | CPU |

Angka fusi, pencocokan visual, dan skalabilitas di naskah berasal dari notebook 06b, 06c, 07d, dan 08.

Judul notebook memakai kode JATIKARYA, yaitu nama proyek penelitian ini. Eksperimen A adalah eksperimen utama pada 300 foto, dan Eksperimen B adalah pengujian pada 150 foto baru.

Folder `arsip` berisi notebook `04b_FUSION_V2` dan `05_SKALABILITAS` beserta protokol dan hasilnya. Keduanya memakai fitur dari potongan tengah gambar dan digantikan oleh notebook 06b dan 06c. Notebook 06b memakai tabel dari 04b hanya untuk memeriksa bahwa metode tanpa DINOv2 dan CLIP memberi angka yang sama.

Notebook 03 dan 07b dijalankan per batch 50 foto, sehingga keluaran batch yang terlihat berasal dari sesi terakhir. Tabel gabungannya memuat semua foto.

Setiap notebook membaca keluaran notebook sebelumnya dari Google Drive. Notebook uji pendahuluan tidak disertakan karena tidak dipakai untuk angka di naskah.

## Lingkungan

Python 3.13, PyTorch 2.14.1, diffusers 0.43.0, transformers 5.24.0, trustmark 0.9.2, invisible-watermark 0.2.0, onnxruntime-gpu 1.32.0, simple-lama-inpainting 0.1.2, lpips 0.1.4, WAM commit 2c08af0, scikit-learn 1.6.1, NumPy 2.4.6, dan SciPy 1.16.3.

Checkpoint: `stable-diffusion-v1-5/stable-diffusion-inpainting` (ganti objek), `stable-diffusion-v1-5/stable-diffusion-v1-5` (regenerasi), `big-lama` (hapus objek), dan `wam_mit` (WAM).

Seed: 20261207 (pemilihan foto sumber dan distraktor), 20261211 (pembagian utama), 20261314 sampai 20261323 (10 pembagian tambahan), 20261220 (pemilihan foto baru).

## Isi folder hasil

| Folder | Berkas utama |
|---|---|
| `03_eksperimen_utama` | `registrasi_watermark.csv`, `hasil_edit.csv` |
| `04_pencocokan_fusion` | `tabel_utama_split_utama.csv`, `statistik_bootstrap_mcnemar.csv`, `pembagian_ulang.csv`, `skor_per_kueri_split_utama.csv` |
| `06_fitur_tanpa_crop` | `ringkasan_fitur_tanpa_crop.json` |
| `06b_fusion_v2_tanpa_crop` | `tabel_utama_v2.csv`, `statistik_bootstrap_mcnemar_v2.csv`, `rank1_tertutup.csv`, `kalibrasi_v2.csv`, `tar_per_jenis_edit_v2.csv`, `pembagian_ulang_baru_v2.csv` |
| `06c_skalabilitas_tanpa_crop` | `kurva_ukuran_galeri.csv`, `waktu_pencarian.csv`, `ekstrapolasi_phash.csv`, `reliabilitas_per_bin.csv` |
| `07a_data_baru` | `ringkasan_data_baru.json` |
| `07b_edit_data_baru` | `registrasi_watermark.csv`, `hasil_edit.csv` |
| `07c_fitur_data_baru` | `ringkasan_fitur_data_baru.json` |
| `07d_uji_data_baru` | `tabel_utama_data_baru.csv`, `statistik_bootstrap_mcnemar_data_baru.csv`, `per_jenis_edit_data_baru.csv`, `kalibrasi_data_baru.csv` |
| `08_diagnosis` | `diagnosis_per_jenis_edit.csv` |

Sebagian besar folder memuat `catatan.txt` yang menjelaskan isi berkasnya. Nilai TAR, FAR, dan MisID di `pembagian_ulang.csv` dan `pembagian_ulang_baru_v2.csv` ditulis sebagai proporsi (kalikan 100 untuk persen), sedangkan berkas hasil lainnya sudah dalam persen.

## Data gambar

Foto sumber, distraktor, gambar ber-watermark, dan 30,600 gambar hasil edit tidak diunggah ke repositori ini. Foto MS-COCO dan Wikimedia Commons tetap mengikuti lisensi pemiliknya, dan setiap foto dapat diunduh ulang dari URL yang tercatat di folder `manifest`. Foto MS-COCO yang dipakai berlisensi Attribution, tanpa batasan hak cipta yang diketahui, atau karya Pemerintah AS. Foto Wikimedia Commons berlisensi CC0, domain publik, atau CC BY. Foto MS-COCO yang memuat anotasi orang dikecualikan.
