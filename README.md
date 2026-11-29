# Kaggle AI Studio

Aplikasi web lokal untuk memakai **kuota AI Kaggle** (default **$10/hari** dan
**$100/bulan**) lewat **Kaggle Model Proxy** — backend yang sama dengan library
resmi [Kaggle/kaggle-benchmarks](https://github.com/Kaggle/kaggle-benchmarks).

Fitur:

- **Dashboard kuota** — sisa bulanan/harian, biaya aktual per request, reset time.
- **Chat streaming multi-model** — pilih model, system prompt, max tokens, reasoning effort; setiap jawaban menampilkan token, latensi, dan biaya.
- **Benchmark** — menjalankan task asli `kaggle-benchmarks` (`@kbench.task` + assertions) ke beberapa model sekaligus, lengkap dengan matriks pass/fail, biaya, dan durasi.
- **Model catalog** — 20 model Kaggle, status ketersediaan di-probe otomatis, estimasi harga input/output per 1M token.
- **Auto-refresh token** — token Model Proxy berumur ~2 jam; aplikasi membuat token baru lewat Kaggle API sebelum kedaluwarsa.

## Jalankan

```bash
cd /kaggle/working/kaggle-ai-studio
python3 app.py
```

Buka **http://localhost:8000** (atau port 8000 dari environment Anda).

Alternatif:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

## Persyaratan

- Python 3.11+
- Paket: `fastapi`, `uvicorn`, `openai`, `kaggle`, `kagglesdk`, `python-dotenv`
- Untuk benchmark: `hishel[httpx]`, `playwright` (tanpa browser), `panel`, `docker`, `pydantic`, `protobuf`
- Kredensial Kaggle yang bisa memanggil `kaggle benchmarks auth` (di notebook Kaggle, environment sudah menyediakannya).

```bash
pip install -r requirements.txt
```

Library `kaggle-benchmarks` sudah di-vendor di `vendor/kaggle_benchmarks`
(versi 0.6.3, lisensi Apache 2.0) supaya aplikasi tidak bergantung pada
instalasi global.

## Cara kerja token

0. **Token Kaggle sendiri (opsional):** simpan token API `KGAT_...` ke
   `data/kaggle_access_token` (permission 0600). Aplikasi akan memakai token
   itu — bukan kredensial notebook — untuk membuat token Model Proxy dan
   membaca kuota. Token ini tidak pernah dikirim ke browser.
1. Saat start, aplikasi membaca `MODEL_PROXY_URL` / `MODEL_PROXY_API_KEY` dari environment atau `data/credentials.json`.
2. Jika token tidak ada/kedaluwarsa, aplikasi memanggil Kaggle API `CreateDefaultModelProxyToken` (sama seperti `kaggle benchmarks auth`).
3. Token disimpan di `data/credentials.json` dengan permission `0600` dan tidak pernah dikirim ke frontend.
4. Sebelum request, token dicek; jika tersisa < 15 menit, token diperbarui otomatis.

## Katalog & keterbatasan model

Aplikasi mengambil **seluruh** katalog benchmark (40 model) dari
`ApiListBenchmarkModelsRequest` dengan mengikuti pagination, lalu mem-probe
setiap model dengan token Model Proxy lokal.

Token yang dibuat lewat `kaggle benchmarks auth` / `CreateDefaultModelProxyToken`
**sengaja dibatasi** oleh Kaggle ke subset kecil untuk pengembangan lokal
(`LLMS_AVAILABLE` bukan daftar lengkap). Model di luar subset itu mengembalikan
404 meskipun slugnya benar — ini tidak bisa diatasi dengan mengubah env var.

Untuk memakai **semua** model, aplikasi ini menyediakan mode **Kaggle** di tab
Benchmark:

1. Pilih **Mode eksekusi → Kaggle (40)**.
2. Pilih task dan model mana saja (termasuk model yang berstatus *tidak tersedia*
   secara lokal), lalu klik **Jalankan di Kaggle**.
3. Aplikasi otomatis:
   - mengirim task ke akun Kaggle Anda (`kaggle benchmarks tasks push`),
   - menjadwalkan run untuk tiap model,
   - memantau status hingga selesai,
   - mengunduh artifact `.run.json` resmi dan menampilkan assertion, output,
     token, biaya, dan latensi di matriks yang sama seperti mode lokal.

Mode ini memakai token proxy di sisi Kaggle yang memiliki akses ke katalog
penuh. Task yang sudah pernah dikirim tidak dikirim ulang. Secara manual,
perintah yang setara adalah:

```bash
kaggle benchmarks tasks models
kaggle benchmarks tasks run NAMA_TASK -m SLUG_MODEL --wait
```

Untuk **chat** dengan model di luar subset lokal, tab **Chat** juga punya mode
**Kaggle**. Pilih mode tersebut, lalu model mana saja dari ke-40 katalog bisa
digunakan. Setiap pesan dikirim sebagai satu task `kas-chat` ke Kaggle, dijalankan
dengan model terpilih, lalu artifact `chat_result.json`-nya diunduh dan
ditampilkan sebagai balasan (token, biaya, dan latensi ikut ditampilkan).

Karena setiap giliran menjalankan task, mode ini **bukan streaming** dan
membutuhkan waktu sekitar 1 menit per pesan. Mode **Lokal** tetap mendukung
streaming SSE instan untuk 7 model yang diizinkan token lokal.

## Kuota

Kuota dibaca dari endpoint Kaggle `GetModelProxyQuotas`:

- `$10` per hari
- `$100` per bulan

Biaya per request diambil dari field `usage.cost` (nanodolar) yang
dikembalikan Model Proxy. Dashboard menampilkan angka resmi dari Kaggle,
sedangkan riwayat lokal (SQLite) dipakai untuk analisis per model.

## Struktur

```
kaggle-ai-studio/
├── app.py                 # FastAPI: auth, quota, chat SSE, benchmark SSE, SQLite
├── kbench_tasks.py        # task @kbench.task + assertions
├── static/
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── favicon.svg
├── vendor/kaggle_benchmarks/   # library resmi (Apache 2.0)
├── data/                  # SQLite + credentials + kaggle_access_token (0600)
├── requirements.txt
└── run.sh
```

## Endpoint utama

| Method | Path | Keterangan |
| --- | --- | --- |
| GET | `/api/status` | status token, kuota, katalog, engine |
| GET | `/api/quota` | kuota harian/bulanan |
| GET | `/api/models` | katalog + status probe + harga terukur |
| POST | `/api/models/refresh` | probe ulang semua model (memakai sedikit kuota) |
| POST | `/api/refresh` | refresh token + kuota |
| POST | `/api/chat` | SSE streaming chat (mode lokal) |
| POST | `/api/chat-kaggle` | SSE chat satu giliran via task Kaggle (semua model) |
| GET | `/api/benchmark/tasks` | daftar task benchmark |
| POST | `/api/benchmark` | SSE hasil benchmark |
| GET | `/api/usage` | agregat pemakaian lokal |

## Keamanan

- Kode model pada task **Code Fix** dijalankan di subprocess `python -I` dengan allow-list AST (tanpa import/attribute/dunder), builtins terbatas, dan timeout 8 detik.
- Tidak ada eksekusi kode model di proses utama.
- Aplikasi ini untuk pemakaian lokal; jangan expose port 8000 ke publik tanpa autentikasi tambahan.

## Lisensi

Kode aplikasi: MIT. Library `kaggle-benchmarks` di `vendor/` tetap Apache 2.0
(lihat `vendor/kaggle_benchmarks/LICENSE`).
