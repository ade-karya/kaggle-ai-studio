# Kaggle AI Studio

Aplikasi web lokal untuk memakai **kuota AI Kaggle** (default **$10/hari** dan
**$100/bulan**) lewat **Kaggle Model Proxy** — backend yang sama dengan library
resmi [Kaggle/kaggle-benchmarks](https://github.com/Kaggle/kaggle-benchmarks).

Fitur:

- **Provider API** — gateway dengan protokol **OpenAI**, **Claude (Anthropic)**, dan **Gemini** di `https://llm.riau.ai/`, melayani **semua model** katalog Kaggle.
- **Token API** — buat, rotate, dan cabut token (`sk-rio-…`) dari dashboard atau CLI; hanya hash token yang disimpan.
- **Dashboard kuota** — sisa bulanan/harian, biaya aktual per request, reset time.
- **Chat streaming multi-model** — pilih model, system prompt, max tokens, reasoning effort; setiap jawaban menampilkan token, latensi, dan biaya.
- **Benchmark** — menjalankan task asli `kaggle-benchmarks` (`@kbench.task` + assertions) ke beberapa model sekaligus, lengkap dengan matriks pass/fail, biaya, dan durasi.
- **Model catalog** — semua model dari katalog Kaggle, status ketersediaan di-probe otomatis, estimasi harga input/output per 1M token.
- **Capabilities** — tiap model card menampilkan **Tools, Thinking, Vision, Embedding, Decision**; juga tersedia di `/api/models`, `/v1/models`, `/v1beta/models`, dan `/api/provider/info` (lihat [docs/API.md](docs/API.md)).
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

## Provider API — `https://llm.riau.ai/`

**Dokumentasi lengkap (OpenAI, Anthropic, Gemini): [docs/API.md](docs/API.md)**

Aplikasi ini juga berfungsi sebagai **provider LLM** yang bisa dipakai SDK
OpenAI, Claude/Anthropic, dan Gemini. Satu katalog model, tiga protokol:

| Protokol | Endpoint utama | Autentikasi |
| --- | --- | --- |
| OpenAI Chat Completions | `POST /v1/chat/completions`, `GET /v1/models` | `Authorization: Bearer sk-rio-…` |
| Claude / Anthropic Messages | `POST /v1/messages`, `POST /v1/messages/count_tokens` | `x-api-key: sk-rio-…` |
| Gemini generateContent | `POST /v1beta/models/{model}:generateContent`, `:streamGenerateContent`, `GET /v1beta/models` | `x-goog-api-key: sk-rio-…` atau `?key=sk-rio-…` |

Base URL default adalah `https://llm.riau.ai` dan dapat diubah lewat
`PUBLIC_BASE_URL`. Semua model katalog Kaggle muncul di ketiga endpoint model
list, termasuk model yang tidak tersedia lewat token Model Proxy lokal.

### Membuat token

Langsung dari dashboard: buka tab **API** lalu klik **Generate token**. Token
hanya ditampilkan sekali.

Atau lewat terminal (berguna untuk deployment publik):

```bash
python3 manage.py create-key "laptop" --days 30
python3 manage.py list-keys
python3 manage.py rotate-key 1
python3 manage.py revoke-key 1
```

Token disimpan sebagai hash SHA-256 di `data/studio.db`; token asli tidak bisa
dibaca lagi dari server. Setiap token punya statistik request, token, dan biaya
sendiri.

### Contoh

OpenAI Python:

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://llm.riau.ai/v1",
    api_key="sk-rio-...",
)
response = client.chat.completions.create(
    model="google/gemini-3.5-flash-lite",
    messages=[{"role": "user", "content": "Halo!"}],
)
print(response.choices[0].message.content)
```

Claude / Anthropic Python:

```python
from anthropic import Anthropic

client = Anthropic(
    base_url="https://llm.riau.ai",
    api_key="sk-rio-...",
)
message = client.messages.create(
    model="anthropic/claude-sonnet-5@default",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Halo!"}],
)
print(message.content[0].text)
```

Gemini Python:

```python
from google import genai

client = genai.Client(
    api_key="sk-rio-...",
    http_options={"base_url": "https://llm.riau.ai"},
)
response = client.models.generate_content(
    model="google/gemini-3.8-flash",
    contents="Halo!",
)
print(response.text)
```

Streaming dan tool/function calling diterjemahkan untuk ketiga protokol. Untuk
model yang berjalan lokal, streaming berasal langsung dari Model Proxy. Gunakan
nama model persis dari `GET /v1/models` (atau tab **Models**).

### OpenCode — provider native

OpenCode bisa memakai gateway ini langsung sebagai provider, dengan protokol
**native** untuk tiap keluarga model:

| Keluarga | Paket OpenCode | Endpoint gateway |
| --- | --- | --- |
| Claude | `@opencode/ai/providers/anthropic` | `/v1/messages` |
| Gemini / Gemma | `@opencode/ai/providers/google` | `/v1beta/models/{model}:…` |
| GPT / gpt-oss | `@opencode/ai/providers/openai/chat` | `/v1/chat/completions` |
| xAI / Kimi | `@opencode/ai/providers/openai-compatible` | `/v1/chat/completions` |

Buat atau tulis ulang config OpenCode secara otomatis dari katalog yang sedang
aktif:

```bash
# buat token baru khusus OpenCode lalu tulis ~/.config/opencode/opencode.json
python3 manage.py opencode-config --create-key

# atau pakai token yang sudah ada
python3 manage.py opencode-config --api-key sk-rio-...

# gateway publik
python3 manage.py opencode-config --url https://llm.riau.ai --api-key sk-rio-...
```

Perintah ini mendaftarkan **semua model** katalog di provider `kaggle` dan
menambahkan override paket native per model. Config dibaca otomatis oleh
OpenCode, jadi tidak perlu restart. Pilih model lewat `/models` atau langsung:

```bash
opencode run -m kaggle/anthropic/claude-sonnet-5@default "Halo"
opencode run -m kaggle/google/gemini-3.5-flash-lite "Halo"
opencode run -m kaggle/openai/gpt-oss-120b "Halo"
```

Contoh bentuk config yang dihasilkan (disederhanakan):

```jsonc title="~/.config/opencode/opencode.json"
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "kaggle": {
      "name": "Kaggle AI Studio",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://127.0.0.1:8000/v1",
        "apiKey": "sk-rio-..."
      },
      "models": {
        "anthropic/claude-sonnet-5@default": {
          "package": "@opencode/ai/providers/anthropic",
          "settings": { "baseURL": "http://127.0.0.1:8000/v1" }
        },
        "google/gemini-3.5-flash-lite": {
          "package": "@opencode/ai/providers/google",
          "settings": { "baseURL": "http://127.0.0.1:8000/v1beta" }
        },
        "openai/gpt-oss-120b": {
          "package": "@opencode/ai/providers/openai/chat",
          "settings": { "baseURL": "http://127.0.0.1:8000/v1" }
        }
      }
    }
  }
}
```

Tool calling native Gemini memerlukan `thoughtSignature`. Gateway meneruskannya
dari id tool-call Model Proxy (`…__mpthought__…`) ke part `functionCall` saat
membalas klien, lalu mengemasnya kembali saat klien mengirim lanjutan.

### Semua model

- Model yang diizinkan token Model Proxy lokal berjalan cepat dan streaming.
- Model lain otomatis dialihkan ke infrastruktur Kaggle (task `kas-chat`).
  Fallback ini **bukan streaming token-per-token** dan biasanya memakan waktu
  sekitar satu menit per request. Request fallback diserialisasi agar run
  Kaggle tidak bertabrakan.
- **Tool/function calling bekerja untuk semua model.** Model lokal memakai
  function calling native Model Proxy; model fallback Kaggle memakai function
  calling native kbench (skema OpenAI diterjemahkan ke callable di notebook).
  Bila backend menolak `tools`, gateway otomatis memakai instruksi JSON sebagai
  fallback. `tool_choice` (`auto`, `required`, `none`, dan tool tertentu) ikut
  diteruskan. Percakapan lanjutan dengan `role: "tool"` juga didukung.
- `PROVIDER_REMOTE_FALLBACK=0` mematikan fallback (hanya subset lokal).
- `PROVIDER_REMOTE_ALL=1` memaksa semua model lewat Kaggle.
- `PROVIDER_MAX_TOKENS` mengatur batas output (default `16384`).

### Deployment publik

Set `ADMIN_TOKEN` agar halaman token bisa dikelola dari domain publik, lalu
jalankan aplikasi di belakang reverse proxy TLS:

```bash
export ADMIN_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
export PUBLIC_BASE_URL="https://llm.riau.ai"
uvicorn app:app --host 127.0.0.1 --port 8000
```

Contoh reverse proxy TLS:

- Cloudflare Tunnel: `deploy/cloudflared.yml` (hostname `llm.riau.ai` → `127.0.0.1:8000`).
- Caddy dengan sertifikat otomatis: `deploy/Caddyfile`.

```bash
caddy run --config deploy/Caddyfile
# atau, bila memakai Cloudflare Tunnel:
cloudflared tunnel run <nama-tunnel> --config deploy/cloudflared.yml
```

Tanpa `ADMIN_TOKEN`, endpoint admin hanya menerima request langsung dari
localhost/private network. Di belakang reverse proxy (`X-Forwarded-For`),
`ADMIN_TOKEN` selalu diwajibkan. Endpoint protokol (`/v1/...` dan
`/v1beta/...`) selalu memerlukan token API yang dibuat di atas.

Endpoint dashboard yang menghabiskan kuota (`/api/chat`, `/api/chat-kaggle`,
`/api/benchmark`, `/api/kaggle-benchmark`, `/api/models/refresh`, `/api/refresh`)
juga hanya tersedia untuk admin. Jika `ADMIN_TOKEN` diset, masukkan nilainya di
tab **API** agar tab Chat dan Benchmark tetap bisa dipakai dari browser. Statistik
kuota, usage, dan katalog tetap bisa dibaca tanpa token.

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
digunakan. Aplikasi memakai **worker persisten** (`kas-chat-worker-v3`): satu
task version dibuat sekali, lalu **satu run Kaggle tetap hidup** dan mengambil
setiap pesan dari endpoint relay aplikasi. Pesan pertama perlu waktu untuk
menyalakan worker (~25 detik); pesan berikutnya dalam sesi yang sama dibalas
dalam **~1–3 detik** tanpa run atau versi task baru. Token, biaya, dan latensi
tetap ditampilkan. Worker berhenti setelah menganggur 2 jam atau setelah
4 jam berjalan, lalu pesan berikutnya menyalakan worker baru. State worker
disimpan di SQLite, jadi restart server tidak perlu menyalakan worker lagi selama
worker Kaggle masih hidup dan mengirim heartbeat. Validasi versi pertama
diarahkan ke model pilihan, sehingga tidak ada run model default tambahan.
Worker memerlukan `PUBLIC_BASE_URL` HTTPS yang bisa diakses Kaggle. Jika gagal
disiapkan, aplikasi jatuh ke alur `kas-chat-relay` (satu run per pesan) atau ke
alur task-per-pesan.

Mode Kaggle **bukan streaming token-per-token**: balasan muncul setelah model
selesai. Mode **Lokal** tetap mendukung streaming SSE instan untuk 7 model yang
diizinkan token lokal.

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
├── provider.py            # Gateway OpenAI / Anthropic / Gemini + manajemen token
├── manage.py              # CLI: token API + config OpenCode native
├── kbench_tasks.py        # task @kbench.task + assertions
├── static/
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── favicon.svg
├── docs/API.md            # dokumentasi lengkap 3 protokol API
├── deploy/Caddyfile       # contoh reverse proxy TLS untuk llm.riau.ai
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
| GET | `/api/provider/info` | info gateway, base URL, protokol |
| GET/POST | `/api/provider/keys` | daftar / buat token API |
| POST | `/api/provider/keys/{id}/rotate` | rotate token |
| DELETE | `/api/provider/keys/{id}` | cabut token |
| POST | `/v1/chat/completions` | OpenAI Chat Completions |
| GET | `/v1/models` | daftar model (OpenAI/Anthropic) |
| POST | `/v1/messages` | Anthropic Messages |
| POST | `/v1/messages/count_tokens` | estimasi token Anthropic |
| GET | `/v1beta/models` | daftar model Gemini |
| POST | `/v1beta/models/{model}:generateContent` | Gemini non-streaming |
| POST | `/v1beta/models/{model}:streamGenerateContent` | Gemini streaming (SSE dengan `?alt=sse`) |

## Keamanan

- Kode model pada task **Code Fix** dijalankan di subprocess `python -I` dengan allow-list AST (tanpa import/attribute/dunder), builtins terbatas, dan timeout 8 detik.
- Tidak ada eksekusi kode model di proses utama.
- Token API provider disimpan hanya sebagai hash SHA-256; token asli hanya ditampilkan sekali saat dibuat.
- Endpoint protokol selalu memerlukan token API. Endpoint admin dan endpoint dashboard yang memakai kuota memerlukan `ADMIN_TOKEN` saat diakses dari domain publik/reverse proxy; tanpa itu hanya localhost/private network yang diizinkan. Browser juga dibatasi ke request same-origin.
- Jangan expose port 8000 ke publik tanpa reverse proxy TLS dan `ADMIN_TOKEN`.

## Lisensi

Kode aplikasi: MIT. Library `kaggle-benchmarks` di `vendor/` tetap Apache 2.0
(lihat `vendor/kaggle_benchmarks/LICENSE`).
