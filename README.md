# AI Fitness Trainer — Proyek Akhir Mata Kuliah Komputer Vision

Aplikasi pelatih kebugaran pintar berbasis **Computer Vision** menggunakan **Python**, **OpenCV**, dan **MediaPipe BlazePose (33 Titik Sendi Tubuh)** untuk mendeteksi gerakan olahraga, menghitung repetisi otomatis, serta memberikan koreksi postur secara *real-time*.

---

## Fitur Unggulan Aplikasi

1. **Deteksi 33 Titik Sendi (*Human Pose Estimation*):**
   Menggunakan arsitektur **Google MediaPipe BlazePose** (`PoseLandmarker` *Lite* & *Full*) yang berjalan *real-time* di CPU laptop secara *offline*.
2. **5 Jenis Gerakan Olahraga + Koreksi Postur Otomatis:**
   - **Bicep Curl:** Menghitung sudut siku (*Bahu – Siku – Pergelangan*) + mendeteksi kesalahan ayunan siku (*elbow drift*).
   - **Squat:** Menghitung sudut tekukan lutut (*Pinggul – Lutut – Mata Kaki*) + mendeteksi punggung terlalu condong/bungkuk & kedalaman *squat*.
   - **Push-Up:** Menghitung sudut siku + memeriksa kelurusan garis tubuh (*Bahu – Pinggul – Mata Kaki*) agar pinggul tidak melorot.
   - **Shoulder Press:** Menghitung dorongan beban di atas kepala + mendeteksi ketidakseimbangan (*asymmetry*) tangan kiri dan kanan.
   - **Plank (*Isometric Timer*):** Menghitung waktu detik **hanya** selama garis punggung & pinggul lurus; timer otomatis dijeda jika postur salah.
3. **3 Mode Sumber Input (Sangat Aman untuk Demo Kelas!):**
   - **Live Webcam:** Deteksi langsung di depan kamera laptop dengan efek cermin (*mirror*).
   - **File Video (`.mp4` / `.webm`):** Unggah rekaman video olahraga atau pilih video sampel bawaan, lengkap dengan fitur **Ekspor Video Hasil CV (`.mp4`)**.
   - **Simulasi AI:** Menguji algoritma sudut vektor & *Finite State Machine* tanpa kamera, dilengkapi sakelar **"Simulasikan Postur Salah"** untuk mendemokan cara AI mendeteksi kesalahan postur.
4. **Inspektor Akademik Computer Vision:**
   Menampilkan nilai *Dot Product* vektor $(\vec{BA} \cdot \vec{BC})$, magnitudo segmen tulang, nilai $\cos(\theta)$, skor *confidence* keypoint, serta grafik gelombang sudut sendi secara langsung di layar.
5. **Pelatih Suara (*Indonesian Voice Coach*), Screenshot Laporan (`.png`), & Ekspor Riwayat CSV.**

---

## Cara Menjalankan Aplikasi (Sangat Mudah!)

### Cara 1 — Klik 2x File Launcher (Paling Praktis)
- Klik 2x file **`JALANKAN_APLIKASI.bat`** di folder ini.
- Browser akan otomatis terbuka ke alamat **`http://127.0.0.1:8000`**.

### Cara 2 — Lewat Terminal / Command Prompt
```powershell
.\.venv\Scripts\python.exe app.py
```

### Cara 3 — Mode Jendela OpenCV Murni (`cv2.imshow`)
Jika dosen meminta demo menggunakan jendela OpenCV klasik tanpa browser:
- Klik 2x **`JALANKAN_OPENCV_DESKTOP.bat`**, atau jalankan:
```powershell
.\.venv\Scripts\python.exe desktop_cv.py
```
*(Tekan tombol `1`–`5` di keyboard untuk mengganti jenis olahraga, `R` untuk reset repetisi, `Q` untuk keluar).*

### Cara 4 — File Google Colab (`.ipynb`)
Jika dosen meminta lampiran dalam format notebook seperti saat praktikum kuliah, buka atau unggah file **`Fitness_Trainer_Komputer_Vision.ipynb`** ke Google Colab.

---

## Konsep & Metodologi Computer Vision (Bahan Presentasi Dosen)

Alur kerja (*pipeline*) sistem terdiri dari 5 tahap utama:

1. **Akuisisi Citra & Konversi Ruang Warna (`OpenCV`):**
   Citra dari webcam/video dibaca dalam format `BGR` oleh OpenCV, kemudian dikonversi ke `RGB` agar sesuai dengan spesifikasi input tensor model *BlazePose*.
2. **Ekstraksi Keypoint (*Pose Estimation*):**
   Model `MediaPipe PoseLandmarker` memprediksi 33 titik anatomi tubuh $(x, y, z, \text{visibility})$. Sistem secara cerdas memilih sisi tubuh (Kiri atau Kanan) yang memiliki nilai *visibility confidence* tertinggi terhadap kamera.
3. **Perhitungan Sudut Sendi Berbasis Aljabar Vektor 2D (`core/geometry.py`):**
   Diberikan tiga titik sendi berurutan $A(x_a, y_a)$, titik tumpu/sendi tengah $B(x_b, y_b)$, dan $C(x_c, y_c)$:
   $$\vec{BA} = (x_a - x_b,\; y_a - y_b), \quad \vec{BC} = (x_c - x_b,\; y_c - y_b)$$
   $$\theta = \arccos\left(\frac{\vec{BA} \cdot \vec{BC}}{\|\vec{BA}\| \cdot \|\vec{BC}\|}\right) \times \frac{180^\circ}{\pi}$$
4. **Peredaman Noise Sinyal (*Exponential Moving Average / EMA*):**
   Koordinat keypoint pada video *real-time* sering mengalami getaran mikro (*jitter*). Filter *low-pass* EMA diterapkan pada sinyal sudut:
   $$S_t = \alpha X_t + (1 - \alpha) S_{t-1} \quad (\alpha = 0.35)$$
5. **Klasifikasi Fase Gerakan dengan *Finite State Machine (FSM)* (`core/exercises.py`):**
   Untuk mencegah penghitungan ganda (*double counting*), repetisi hanya dihitung ketika sudut melewati siklus penuh:
   `POSISI AWAL (EXTENDED)` $\rightarrow$ melewati ambang batas puncak kontraksi `CONTRACTED` $\rightarrow$ kembali penuh ke `EXTENDED` (**+1 Repetisi**).

---

## Struktur Folder Proyek

```text
Fitness Trainer/
├── app.py                                  # Server Web & WebSocket Real-Time Computer Vision
├── desktop_cv.py                           # Aplikasi Jendela OpenCV Murni (cv2.imshow)
├── Fitness_Trainer_Komputer_Vision.ipynb   # Notebook Google Colab untuk laporan akademik
├── JALANKAN_APLIKASI.bat                   # Shortcut 1-klik membuka Web Dashboard
├── JALANKAN_OPENCV_DESKTOP.bat             # Shortcut 1-klik membuka Jendela OpenCV
├── setup_models.py                         # Pengunduh model MediaPipe (.task)
├── generate_samples.py                     # Pembuat video sampel pengujian (.mp4)
├── requirements.txt                        # Daftar pustaka Python
├── core/
│   ├── geometry.py                         # Rumus sudut vektor 2D & EMA Low-Pass Filter
│   ├── pose_detector.py                    # Wrapper MediaPipe BlazePose & Renderer Skeleton OpenCV
│   ├── exercises.py                        # Logika FSM 5 gerakan olahraga & koreksi postur
│   └── simulator.py                        # Model kinematika 33 sendi untuk simulasi & pengujian
├── models/                                 # File bobot model offline (pose_landmarker_lite/full.task)
├── samples/                                # Video sampel bawaan (.mp4) siap uji
├── outputs/                                # Hasil ekspor video CV & riwayat latihan JSON
└── static/                                 # Antarmuka Web Dashboard (HTML5, CSS3, Canvas JS)
```

---

## Tips Menjawab Pertanyaan Dosen Saat Presentasi

- **"Mengapa menggunakan Pose Estimation (Keypoint) dibandingkan klasifikasi gambar CNN biasa?"**
  > *Jawaban:* CNN klasifikasi gambar biasa hanya mengenali label statis dan membutuhkan ribuan dataset video latihan. Dengan *Human Pose Estimation* + geometri vektor, kita mengekstraksi struktur kerangka tubuh (*skeleton*) secara langsung sehingga dapat mengukur **sudut biomekanika secara presisi (dalam derajat)** dan memberikan koreksi bagian tubuh mana yang salah secara *real-time* di CPU tanpa GPU mahal.
- **"Bagaimana cara mengatasi titik sendi yang bergetar (*noise*) sehingga repetisi tidak salah hitung?"**
  > *Jawaban:* Kami menggabungkan dua teknik: (1) **Exponential Moving Average (EMA)** dengan $\alpha = 0.35$ untuk memperhalus sinyal sudut antar-frame, dan (2) **Histeresis pada Finite State Machine (FSM)**, yaitu memisahkan ambang batas sudut saat menekuk dan meluruskan (misalnya pada *Squat* harus turun hingga $\le 100^\circ$ baru masuk fase bawah, dan harus berdiri kembali hingga $\ge 158^\circ$ baru dihitung 1 repetisi).
