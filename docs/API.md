# Dokumentasi API Kaggle AI Studio

Gateway ini mengekspos **satu katalog model** (40 model Kaggle) lewat **tiga protokol**:
OpenAI Chat Completions, Anthropic Messages, dan Google Gemini generateContent.

Seluruh contoh di bawah sudah diuji terhadap server di `https://llm.riau.ai`
dengan model `openai/gpt-6.2-astra` (GPT-6.2 Astra) dan function calling.

**Buka dokumentasi ini di web:**

- <https://llm.riau.ai/guide> — halaman HTML (alias: `/docs/api`)
- <https://llm.riau.ai/api/docs.md> — sumber Markdown mentah
- <https://llm.riau.ai/docs> — Swagger/OpenAPI interaktif

Di dashboard, klik **Dokumentasi** di sidebar atau tombol **Dokumentasi API**
di tab API.

---

## Daftar isi

- [1. Ringkasan endpoint](#1-ringkasan-endpoint)
- [2. Autentikasi & API key](#2-autentikasi--api-key)
- [3. Model](#3-model)
  - [Capabilities](#capabilities)
- [4. Parameter umum & pemetaan antar-protokol](#4-parameter-umum--pemetaan-antar-protokol)
- [5. Protokol OpenAI](#5-protokol-openai)
- [6. Protokol Anthropic / Claude](#6-protokol-anthropic--claude)
- [7. Protokol Gemini](#7-protokol-gemini)
- [8. Error](#8-error)
- [9. Kuota & biaya](#9-kuota--biaya)
- [10. Troubleshooting](#10-troubleshooting)

---

## 1. Ringkasan endpoint

Base URL: **`https://llm.riau.ai`**

| Protokol | Endpoint | Autentikasi |
| --- | --- | --- |
| OpenAI | `POST /v1/chat/completions` | `Authorization: Bearer sk-rio-…` |
| OpenAI | `GET /v1/models`, `GET /v1/models/{model}` | `Authorization: Bearer sk-rio-…` |
| Anthropic | `POST /v1/messages` | `x-api-key: sk-rio-…` |
| Anthropic | `POST /v1/messages/count_tokens` | `x-api-key: sk-rio-…` |
| Anthropic | `GET /v1/models` | `x-api-key: sk-rio-…` |
| Gemini | `POST /v1beta/models/{model}:generateContent` | `x-goog-api-key: sk-rio-…` atau `?key=sk-rio-…` |
| Gemini | `POST /v1beta/models/{model}:streamGenerateContent?alt=sse` | sama |
| Gemini | `POST /v1beta/models/{model}:countTokens` | sama |
| Gemini | `GET /v1beta/models`, `GET /v1beta/models/{model}` | sama |
| Info gateway | `GET /api/provider/info` | tanpa token (bisa dibatasi admin) |

Alias tambahan (kompatibilitas SDK Gemini yang memakai jalur OpenAI):
`POST /v1beta/openai/chat/completions` dan `GET /v1beta/openai/models` —
perilakunya identik dengan endpoint OpenAI di atas.

> **Penting:** jalur lengkapnya adalah `/v1/chat/completions`.
> `POST /chat/completions` (tanpa `/v1`) akan mengembalikan **404 Not Found**.

Info gateway secara langsung:

```bash
curl https://llm.riau.ai/api/provider/info
```

Respons (diringkas):

```json
{
  "name": "Kaggle AI Studio Gateway",
  "base_url": "https://llm.riau.ai",
  "model_count": 40,
  "key_prefix": "sk-rio-",
  "max_tokens": 16384,
  "remote_fallback": true,
  "protocols": {
    "openai": {"chat": "/v1/chat/completions", "models": "/v1/models"},
    "anthropic": {"messages": "/v1/messages", "count_tokens": "/v1/messages/count_tokens", "models": "/v1/models"},
    "gemini": {
      "generate": "/v1beta/models/{model}:generateContent",
      "stream": "/v1beta/models/{model}:streamGenerateContent?alt=sse",
      "models": "/v1beta/models"
    }
  }
}
```

---

## 2. Autentikasi & API key

Semua endpoint protokol (`/v1/...`, `/v1beta/...`) **wajib** memakai token API
berawalan `sk-rio-`. Token Kaggle/Model Proxy **tidak** dipakai oleh klien.

### Membuat token

**CLI (paling mudah):**

```bash
python3 manage.py create-key "laptop" --days 30
python3 manage.py create-key "selamanya" --days 0
python3 manage.py list-keys
python3 manage.py rotate-key 1     # cabut ID 1, buat token pengganti
python3 manage.py revoke-key 1
```

Token hanya ditampilkan **sekali** saat dibuat. Di database (`data/studio.db`)
hanya disimpan hash SHA-256 dan prefix `sk-rio-…`.

**Dashboard:** tab **API → Generate token**.

**REST API** (membutuhkan `ADMIN_TOKEN` sebagai header `X-Admin-Token`):

```bash
curl -X POST https://llm.riau.ai/api/provider/keys \
  -H "X-Admin-Token: $ADMIN_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"name":"laptop","expires_in_days":30}'
```

```bash
# daftar / rotate / cabut
curl -H "X-Admin-Token: $ADMIN_TOKEN" https://llm.riau.ai/api/provider/keys
curl -X POST -H "X-Admin-Token: $ADMIN_TOKEN" https://llm.riau.ai/api/provider/keys/1/rotate
curl -X DELETE -H "X-Admin-Token: $ADMIN_TOKEN" https://llm.riau.ai/api/provider/keys/1
```

### Header yang diterima

Gateway menerima salah satu dari (dicari dalam urutan ini):

| Header / query | Contoh | Biasa dipakai |
| --- | --- | --- |
| `Authorization: Bearer …` | `Bearer sk-rio-…` | OpenAI |
| `x-api-key: …` | `sk-rio-…` | Anthropic |
| `x-goog-api-key: …` | `sk-rio-…` | Gemini |
| `api-key: …` | `sk-rio-…` | alternatif |
| `?key=…` | `?key=sk-rio-…` | Gemini |

Jadi token yang sama bisa dipakai di ketiga protokol.

### Cek token berhasil

```bash
KEY="sk-rio-…"

# OpenAI
curl -H "Authorization: Bearer $KEY" https://llm.riau.ai/v1/models

# Anthropic (juga memakai /v1/models)
curl -H "x-api-key: $KEY" https://llm.riau.ai/v1/models

# Gemini
curl -H "x-goog-api-key: $KEY" https://llm.riau.ai/v1beta/models
```

### `ADMIN_TOKEN` vs token API

- **Token API (`sk-rio-…`)** → untuk endpoint protokol; boleh dipakai publik.
- **`ADMIN_TOKEN`** → untuk mengelola token dan endpoint dashboard yang
  menghabiskan kuota (`/api/chat`, `/api/benchmark`, `/api/refresh`, dll).
  Dikirim sebagai `X-Admin-Token` (atau bearer). Tanpa `ADMIN_TOKEN`, endpoint
  admin hanya menerima request localhost/private network.

Jangan pernah mengirim `ADMIN_TOKEN` ke klien/browser.

---

## 3. Model

### Nama model

Gunakan slug persis dari `GET /v1/models`, misalnya:

```
openai/gpt-6.2-astra
anthropic/claude-sonnet-5@default
google/gemini-3.5-flash-lite
```

Resolver model juga menerima:
- awalan `models/` (format Gemini): `models/openai/gpt-6.2-astra`
- format `provider:model`: `openai:gpt-6.2-astra`
- nama tampilan: `GPT-6.2 Astra`
- bagian akhir slug saja: `gpt-6.2-astra` (jika tidak ambigu)

Jika `model` tidak dikirim, gateway memakai `PROVIDER_DEFAULT_MODEL`
(default: `google/gemini-3.5-flash-lite`).

### Katalog per protokol

**OpenAI / Anthropic** — `GET /v1/models`:

```json
{
  "object": "list",
  "data": [
    {
      "id": "openai/gpt-6.2-astra",
      "object": "model",
      "owned_by": "OpenAI",
      "name": "GPT-6.2 Astra",
      "metadata": {"provider": "OpenAI", "reasoning": true, "available_locally": false}
    }
  ]
}
```

Dengan `x-api-key` (protokol Anthropic), responsnya memakai format Anthropic:
`{"data":[{"type":"model","id":"…","display_name":"…"}],"has_more":false,…}`.

**Gemini** — `GET /v1beta/models`:

```json
{
  "models": [
    {
      "name": "models/openai/gpt-6.2-astra",
      "displayName": "GPT-6.2 Astra",
      "inputTokenLimit": 1000000,
      "outputTokenLimit": 16384,
      "supportedGenerationMethods": ["generateContent", "streamGenerateContent", "countTokens"]
    }
  ]
}
```

### Ketersediaan & latensi

- `available_locally: true` → model lewat Model Proxy Kaggle, streaming token-per-token, cepat.
- `available_locally: false` → otomatis dialihkan ke infrastruktur Kaggle
  (`PROVIDER_REMOTE_FALLBACK=auto`). Request pertama memakan waktu ~25–30 detik;
  request berikutnya biasanya ~2–7 detik karena worker Kaggle sudah aktif.
- Fallback **bukan** streaming token-per-token (response datang setelah selesai),
  tetapi **function calling tetap bekerja** untuk semua model.
- `PROVIDER_REMOTE_FALLBACK=0` → hanya model lokal.
- `PROVIDER_REMOTE_ALL=1` → paksa semua lewat Kaggle.

### Capabilities

Setiap model memiliki peta `capabilities` dengan lima kunci berikut:

| Capability | Arti di gateway | Sumber nilai |
| --- | --- | --- |
| `tools` | Function/tool calling (native atau fallback instruksi JSON) | `true` untuk semua model — didukung gateway, [lihat function calling](#function-calling) |
| `thinking` | Reasoning effort (`low`/`medium`/`high`) + `reasoning_content` | `supportsReasoningEffort` dari katalog Kaggle |
| `vision` | Input gambar/video | `inputModalities` mengandung `MODALITY_IMAGE` / `MODALITY_VIDEO`; `null` bila belum diketahui |
| `embedding` | Endpoint embedding | `false` — dideklarasikan sebagai label, gateway ini belum menyediakan `/v1/embeddings` |
| `decision` | Label kemampuan keputusan/pemilihan | `false` — belum ada endpoint khusus; pemilihan tool tersedia lewat `tool_choice` |

Nilai `true` = didukung, `false` = tidak tersedia, `null` = belum diketahui
(katalog tidak menyebutkan modalitas).

**Reasoning native.** Gateway menerjemahkan kontrol thinking dari protokol
native ke `reasoning_effort` backend: `thinking.budget_tokens` /
`output_config.effort` untuk Claude, dan
`generationConfig.thinkingConfig` (`thinkingLevel` atau `thinkingBudget`) untuk
Gemini. Sebaliknya, bila backend mengirim teks reasoning (`reasoning_content`,
atau blok ` thinking…</think>` di dalam content), gateway mengembalikannya sebagai
blok `thinking` + `thinking_delta` (Anthropic) atau part `thought: true`
(Gemini), termasuk pada response non-streaming. Model Proxy Kaggle dapat
melaporkan token reasoning tanpa teksnya, jadi blok thinking bisa kosong
meskipun model benar-benar berpikir.

**Cara membaca capability:**

```bash
KEY="sk-rio-…"

# Dashboard: capability ikut di tiap model
curl http://localhost:8000/api/models

# OpenAI: capabilities di objek model
curl -H "Authorization: Bearer $KEY" https://llm.riau.ai/v1/models

# Anthropic
curl -H "x-api-key: $KEY" https://llm.riau.ai/v1/models

# Gemini
curl -H "x-goog-api-key: $KEY" https://llm.riau.ai/v1beta/models

# Ringkasan agregat + deskripsi
curl https://llm.riau.ai/api/provider/info
```

Contoh objek model OpenAI:

```json
{
  "id": "openai/gpt-6.2-astra",
  "object": "model",
  "owned_by": "OpenAI",
  "metadata": {"reasoning": true, "available_locally": false},
  "capabilities": {
    "tools": true,
    "thinking": true,
    "vision": null,
    "embedding": false,
    "decision": false
  }
}
```

Contoh entri agregat dari `GET /api/provider/info`:

```json
{
  "key": "thinking",
  "name": "Thinking",
  "description": "Reasoning effort (low/medium/high) dan reasoning_content.",
  "supported": true,
  "models": 40,
  "total": 40
}
```

Di antarmuka web, kelima capability ditampilkan sebagai chip pada
**setiap model card** di tab Models, sebagai badge di panel Chat, dan sebagai
kartu ringkasan di tab Provider API.

Cara pakai kemampuan yang sudah fungsional:

- **Tools** → `tools` + `tool_choice` ([OpenAI](#function-calling), [Anthropic](#melanjutkan-percakapan-setelah-tool_use), [Gemini](#melanjutkan-setelah-functioncall))
- **Thinking** → `reasoning_effort` pada protokol OpenAI
- **Vision** → `image_url` (OpenAI), blok `image` (Anthropic), `inlineData` (Gemini)

---

## 4. Parameter umum & pemetaan antar-protokol

| Fitur | OpenAI | Anthropic | Gemini |
| --- | --- | --- | --- |
| Teks | `messages[].content` | `messages[].content` (string / blok) | `contents[].parts[].text` |
| Instruksi sistem | `{"role":"system"}` | field `system` (atau role `system`) | `systemInstruction.parts[].text` |
| Riwayat asisten | `role: "assistant"` | blok `text` / `tool_use` | `role: "model"` |
| Hasil tool | `{"role":"tool","tool_call_id":…,"content":…}` | blok `tool_result` di `role:"user"` | blok `functionResponse` di `contents` |
| Definisi tool | `tools[].function` | `tools[].input_schema` | `tools[].functionDeclarations[]` |
| Paksa tool | `tool_choice` | `tool_choice` | `toolConfig.functionCallingConfig` |
| Batas output | `max_tokens` / `max_completion_tokens` | `max_tokens` (wajib) | `generationConfig.maxOutputTokens` |
| Sampling | `temperature`, `top_p`, `stop` | `temperature`, `top_p`, `stop_sequences` | `generationConfig.temperature/topP/stopSequences` |
| Reasoning | `reasoning_effort` / `reasoning.effort` | — | — |
| Streaming | `"stream": true` | `"stream": true` | action `:streamGenerateContent?alt=sse` |

Catatan parameter:

- `max_tokens` dibatasi ke rentang **16–16384** (`PROVIDER_MAX_TOKENS`); nilai di atasnya dipotong, di bawahnya dinaikkan ke 16.
- `reasoning_effort` hanya diteruskan untuk protokol OpenAI; nilainya `low`, `medium`, atau `high`. Teks reasoning muncul sebagai `reasoning_content` pada respons OpenAI.
- `temperature`, `top_p`, `stop` diteruskan apa adanya ke backend bila diberikan.

### Pemetaan `tool_choice`

| OpenAI | Anthropic | Gemini |
| --- | --- | --- |
| `"auto"` | `{"type":"auto"}` | `mode: "AUTO"` |
| `"required"` | `{"type":"any"}` | `mode: "ANY"` |
| `"none"` | `{"type":"none"}` | `mode: "NONE"` |
| `{"type":"function","function":{"name":"get_weather"}}` | `{"type":"tool","name":"get_weather"}` | `mode:"ANY"`, `allowedFunctionNames:["get_weather"]` |

### Pemetaan `finish_reason` / `stop_reason`

| Backend | OpenAI | Anthropic | Gemini |
| --- | --- | --- | --- |
| selesai normal | `stop` | `end_turn` | `STOP` |
| memanggil tool | `tool_calls` | `tool_use` | `STOP` (ada `functionCall`) |
| batas token | `length` | `max_tokens` | `MAX_TOKENS` |
| safety | `content_filter` | `refusal` | `SAFETY` |

### Pemetaan usage

| OpenAI | Anthropic | Gemini |
| --- | --- | --- |
| `usage.prompt_tokens` | `usage.input_tokens` | `usageMetadata.promptTokenCount` |
| `usage.completion_tokens` | `usage.output_tokens` | `usageMetadata.candidatesTokenCount` |
| `usage.total_tokens` | — | `usageMetadata.totalTokenCount` |
| `usage.cost_usd` | tidak ada di body (lihat `/api/usage`) | tidak ada di body |

Estimasi token (`/v1/messages/count_tokens`, `:countTokens`) memakai
perkiraan `~4 karakter = 1 token`, bukan tokenizer resmi model.

---

## 5. Protokol OpenAI

### Endpoint

```
POST https://llm.riau.ai/v1/chat/completions
Authorization: Bearer sk-rio-…
Content-Type: application/json
```

Body yang dikenal: `model`, `messages`, `max_tokens` / `max_completion_tokens`
/ `max_output_tokens`, `temperature`, `top_p`, `stop`, `tools`, `tool_choice`,
`reasoning_effort`, `stream`, `stream_options.include_usage`.

### Contoh curl — chat biasa

```bash
KEY="sk-rio-…"
curl https://llm.riau.ai/v1/chat/completions \
  -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "openai/gpt-6.2-astra",
    "messages": [
      {"role": "system", "content": "Jawab singkat."},
      {"role": "user", "content": "Katakan OK saja"}
    ],
    "max_tokens": 64
  }'
```

Respons:

```json
{
  "id": "chatcmpl-…",
  "object": "chat.completion",
  "model": "openai/gpt-6.2-astra",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "OK"},
    "finish_reason": "stop",
    "logprobs": null
  }],
  "usage": {
    "prompt_tokens": 10,
    "completion_tokens": 4,
    "total_tokens": 14,
    "cost_usd": 0.00024
  },
  "system_fingerprint": "kas-gateway"
}
```

### Python SDK

```bash
pip install openai
```

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://llm.riau.ai/v1",   # ← harus diakhiri /v1
    api_key="sk-rio-…",
)

response = client.chat.completions.create(
    model="openai/gpt-6.2-astra",
    messages=[
        {"role": "system", "content": "Jawab singkat."},
        {"role": "user", "content": "Katakan OK saja"},
    ],
    max_tokens=64,
)
print(response.choices[0].message.content)
print("biaya USD:", response.usage.cost_usd if hasattr(response.usage, "cost_usd") else None)
```

### Streaming

```python
stream = client.chat.completions.create(
    model="openai/gpt-6.2-astra",
    messages=[{"role": "user", "content": "Tulis puisi pendek"}],
    max_tokens=128,
    stream=True,
    stream_options={"include_usage": True},
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

Bentuk SSE (server → klien):

```
data: {"id":"chatcmpl-…","object":"chat.completion.chunk","choices":[{"delta":{"role":"assistant","content":""},"finish_reason":null}]}

data: {"id":"chatcmpl-…","choices":[{"delta":{"content":"Di "},"finish_reason":null}]}

data: {"id":"chatcmpl-…","choices":[{"delta":{},"finish_reason":"stop"}]}

data: {"id":"chatcmpl-…","choices":[],"usage":{"prompt_tokens":10,…,"cost_usd":0.00024}}

data: [DONE]
```

Baris `: ping` bisa muncul sebagai keep-alive.

### Function calling

```python
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Ambil cuaca terkini untuk sebuah kota",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "Nama kota"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["location"],
        },
    },
}]

first = client.chat.completions.create(
    model="openai/gpt-6.2-astra",
    messages=[{"role": "user", "content": "Cuaca di Jakarta pakai Celsius?"}],
    tools=tools,
    tool_choice={"type": "function", "function": {"name": "get_weather"}},
)
call = first.choices[0].message.tool_calls[0]
print(call.function.name, call.function.arguments)
# get_weather {"location": "Jakarta", "unit": "celsius"}

second = client.chat.completions.create(
    model="openai/gpt-6.2-astra",
    messages=[
        {"role": "user", "content": "Cuaca di Jakarta pakai Celsius?"},
        first.choices[0].message,
        {
            "role": "tool",
            "tool_call_id": call.id,
            "content": '{"temperature":31,"unit":"celsius","condition":"Berawan sebagian"}',
        },
    ],
    tools=tools,
)
print(second.choices[0].message.content)
# Di Jakarta saat ini, suhunya 31 °C dan langit berawan sebagian.
```

Respons saat model memanggil tool:

```json
{
  "choices": [{
    "message": {
      "role": "assistant",
      "content": null,
      "tool_calls": [{
        "id": "call_1",
        "type": "function",
        "function": {
          "name": "get_weather",
          "arguments": "{\"location\": \"Jakarta\", \"unit\": \"celsius\"}"
        }
      }]
    },
    "finish_reason": "tool_calls"
  }]
}
```

Tool call juga dikirim dalam chunk SSE (`delta.tool_calls[].function.arguments`
dipotong-potong), lalu diakhiri `finish_reason: "tool_calls"`.

---

## 6. Protokol Anthropic / Claude

### Endpoint

```
POST https://llm.riau.ai/v1/messages
x-api-key: sk-rio-…
anthropic-version: 2023-06-01      ← opsional, diterima SDK
Content-Type: application/json
```

`max_tokens` **wajib** sesuai konvensi Anthropic (nilai tetap dibatasi 16–16384).

### Contoh curl — chat + tool

```bash
KEY="sk-rio-…"
curl https://llm.riau.ai/v1/messages \
  -H "x-api-key: $KEY" \
  -H 'anthropic-version: 2023-06-01' \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "openai/gpt-6.2-astra",
    "max_tokens": 256,
    "system": "Gunakan tool get_weather saat ditanya cuaca.",
    "messages": [
      {"role": "user", "content": "Cuaca di Bandung pakai Celsius?"}
    ],
    "tools": [{
      "name": "get_weather",
      "description": "Ambil cuaca terkini untuk sebuah kota",
      "input_schema": {
        "type": "object",
        "properties": {
          "location": {"type": "string"},
          "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
        },
        "required": ["location"]
      }
    }],
    "tool_choice": {"type": "any"}
  }'
```

Respons (hasil uji nyata):

```json
{
  "id": "msg_…",
  "type": "message",
  "role": "assistant",
  "model": "openai/gpt-6.2-astra",
  "content": [
    {
      "type": "tool_use",
      "id": "call_1",
      "name": "get_weather",
      "input": {"location": "Bandung, Indonesia", "unit": "celsius"}
    }
  ],
  "stop_reason": "tool_use",
  "stop_sequence": null,
  "usage": {
    "input_tokens": 287,
    "output_tokens": 34,
    "cache_creation_input_tokens": 0,
    "cache_read_input_tokens": 0
  }
}
```

### Python SDK

```bash
pip install anthropic
```

```python
from anthropic import Anthropic

client = Anthropic(
    base_url="https://llm.riau.ai",   # SDK akan menambahkan /v1/messages
    api_key="sk-rio-…",
)

message = client.messages.create(
    model="openai/gpt-6.2-astra",
    max_tokens=256,
    system="Jawab singkat.",
    messages=[{"role": "user", "content": "Halo!"}],
)
print(message.content[0].text)
```

### Melanjutkan percakapan setelah `tool_use`

Kirim kembali blok `tool_use` sebagai assistant, lalu blok `tool_result`
di dalam pesan `user`:

```python
messages = [
    {"role": "user", "content": "Cuaca di Bandung pakai Celsius?"},
    {"role": "assistant", "content": [
        {"type": "tool_use", "id": "call_1", "name": "get_weather",
         "input": {"location": "Bandung", "unit": "celsius"}}
    ]},
    {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "call_1",
         "content": '{"temperature":28,"unit":"celsius","condition":"Hujan ringan"}'}
    ]},
]
followup = client.messages.create(
    model="openai/gpt-6.2-astra", max_tokens=256, tools=tools, messages=messages
)
print(followup.content[0].text)
```

### Streaming

```python
with client.messages.stream(
    model="openai/gpt-6.2-astra",
    max_tokens=128,
    messages=[{"role": "user", "content": "Tulis puisi pendek"}],
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
```

Urutan event SSE yang dikirim gateway:

```
event: message_start
event: content_block_start      (type text atau tool_use)
event: content_block_delta      (text_delta / input_json_delta)
event: content_block_stop
event: message_delta            (stop_reason + output_tokens)
event: message_stop
```

`ping` dapat muncul sebagai keep-alive; `event: error` dikirim bila backend gagal.

### Hitung token

```bash
curl https://llm.riau.ai/v1/messages/count_tokens \
  -H "x-api-key: $KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"openai/gpt-6.2-astra","messages":[{"role":"user","content":"halo"}]}'
# {"input_tokens":8}
```

---

## 7. Protokol Gemini

### Endpoint

```
POST https://llm.riau.ai/v1beta/models/{model}:generateContent
POST https://llm.riau.ai/v1beta/models/{model}:streamGenerateContent?alt=sse
POST https://llm.riau.ai/v1beta/models/{model}:countTokens
GET  https://llm.riau.ai/v1beta/models

x-goog-api-key: sk-rio-…
Content-Type: application/json
```

Autentikasi juga bisa memakai `?key=sk-rio-…`. Nama model boleh dengan atau
tanpa awalan `models/`.

Field body yang dikenal: `contents`, `systemInstruction` /
`system_instruction`, `generationConfig` / `generation_config`
(`maxOutputTokens`, `temperature`, `topP`, `stopSequences`), `tools`
(`functionDeclarations`), dan `toolConfig.functionCallingConfig`.

### Contoh curl — generateContent + tool

```bash
KEY="sk-rio-…"
curl "https://llm.riau.ai/v1beta/models/openai/gpt-6.2-astra:generateContent" \
  -H "x-goog-api-key: $KEY" \
  -H 'Content-Type: application/json' \
  -d '{
    "systemInstruction": {"parts": [{"text": "Gunakan tool get_weather saat ditanya cuaca."}]},
    "contents": [
      {"role": "user", "parts": [{"text": "Cuaca di Surabaya pakai Celsius?"}]}
    ],
    "generationConfig": {"maxOutputTokens": 256},
    "tools": [{
      "functionDeclarations": [{
        "name": "get_weather",
        "description": "Ambil cuaca terkini untuk sebuah kota",
        "parameters": {
          "type": "object",
          "properties": {
            "location": {"type": "string"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
          },
          "required": ["location"]
        }
      }]
    }],
    "toolConfig": {
      "functionCallingConfig": {
        "mode": "ANY",
        "allowedFunctionNames": ["get_weather"]
      }
    }
  }'
```

Respons (hasil uji nyata):

```json
{
  "candidates": [{
    "content": {
      "parts": [{
        "functionCall": {
          "name": "get_weather",
          "args": {"location": "Surabaya", "unit": "celsius"}
        }
      }],
      "role": "model"
    },
    "finishReason": "STOP",
    "index": 0,
    "safetyRatings": []
  }],
  "usageMetadata": {
    "promptTokenCount": 289,
    "candidatesTokenCount": 32,
    "totalTokenCount": 321
  },
  "modelVersion": "openai/gpt-6.2-astra"
}
```

Respons teks biasa memakai `{"candidates":[{"content":{"parts":[{"text":"…"}],"role":"model"},…}]}`.

### Thought signature (Gemini)

Untuk model Gemini yang berjalan lokal, part `functionCall` juga membawa
`thoughtSignature`:

```json
{
  "parts": [{
    "functionCall": {"name": "get_weather", "args": {"location": "Surabaya"}},
    "thoughtSignature": "EqQBCgEBAVjVB3t0…"
  }]
}
```

Saat mengirim hasil tool, sertakan kembali part `functionCall` tersebut
**lengkap dengan `thoughtSignature`** di `contents` (role `model`), lalu
`functionResponse` di role `user`. Gateway mengemas signature ke id tool-call
untuk Model Proxy; tanpa signature, upstream menolak dengan
`Function call is missing a thought_signature` (HTTP 400). SDK resmi
(`google-genai`, OpenCode, dan OpenCode's Google provider) melakukannya
otomatis.

### Python SDK

```bash
pip install google-genai
```

```python
from google import genai

client = genai.Client(
    api_key="sk-rio-…",
    http_options={"base_url": "https://llm.riau.ai"},
)

response = client.models.generate_content(
    model="openai/gpt-6.2-astra",
    contents="Halo, katakan OK saja",
    config={"max_output_tokens": 64},
)
print(response.text)
```

Function calling:

```python
response = client.models.generate_content(
    model="openai/gpt-6.2-astra",
    contents="Cuaca di Jakarta pakai Celsius?",
    config={
        "max_output_tokens": 256,
        "tools": [{
            "function_declarations": [{
                "name": "get_weather",
                "description": "Ambil cuaca terkini untuk sebuah kota",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["location"],
                },
            }]
        }],
        "tool_config": {
            "function_calling_config": {
                "mode": "ANY",
                "allowed_function_names": ["get_weather"],
            }
        },
    },
)
call = response.candidates[0].content.parts[0].function_call
print(call.name, call.args)
```

### Melanjutkan setelah `functionCall`

Tambahkan `functionCall` sebagai pesan `role: "model"`, lalu
`functionResponse` sebagai pesan `role: "user"`:

```python
contents = [
    {"role": "user", "parts": [{"text": "Cuaca di Jakarta pakai Celsius?"}]},
    {"role": "model", "parts": [{
        "functionCall": {"name": "get_weather", "args": {"location": "Jakarta", "unit": "celsius"}}
    }]},
    {"role": "user", "parts": [{
        "functionResponse": {
            "name": "get_weather",
            "response": {"temperature": 31, "unit": "celsius", "condition": "Berawan sebagian"},
        }
    }]},
]
print(client.models.generate_content(
    model="openai/gpt-6.2-astra", contents=contents
).text)
```

### Streaming

Dengan `?alt=sse`, gateway mengirim SSE:

```
data: {"candidates":[{"content":{"parts":[{"text":"Di "}],"role":"model"},"index":0}]}

data: {"candidates":[{"content":{"parts":[{"text":"Jakarta…"}],"role":"model"},"index":0}]}

data: {"candidates":[{"finishReason":"STOP","index":0,"safetyRatings":[]}],"usageMetadata":{…},"modelVersion":"…"}
```

Tanpa `alt=sse`, respons berupa **array JSON** berisi potongan-potongan
`{"candidates":[…]}` (format streamGenerateContent bawaan Gemini).

Via SDK:

```python
for chunk in client.models.generate_content_stream(
    model="openai/gpt-6.2-astra",
    contents="Tulis puisi pendek",
    config={"max_output_tokens": 128},
):
    print(chunk.text or "", end="", flush=True)
```

> Untuk model yang lewat fallback Kaggle, streaming Gemini mengirim teks
> setelah model selesai, bukan token-per-token.

### Hitung token

```bash
curl "https://llm.riau.ai/v1beta/models/openai/gpt-6.2-astra:countTokens" \
  -H "x-goog-api-key: $KEY" \
  -H 'Content-Type: application/json' \
  -d '{"contents":[{"role":"user","parts":[{"text":"halo"}]}]}'
# {"totalTokens":8}
```

---

## 8. Error

Gateway mengembalikan format error sesuai protokol yang dipakai.

| Status | Penyebab umum |
| --- | --- |
| `400` | Body bukan JSON, `messages`/`contents` kosong, role tidak dikenal, tool invalid |
| `401` | Token tidak ada / invalid / dicabut / kedaluwarsa |
| `404` | Model tidak dikenal, aksi Gemini tidak didukung, salah jalur URL |
| `429` | Kuota bulanan hampir habis (`< $0.005`) |
| `5xx` | Backend Kaggle/Model Proxy gagal |

**OpenAI:**

```json
{"error":{"message":"API key tidak valid.","type":"invalid_request_error","param":null,"code":"invalid_api_key"}}
```

**Anthropic:**

```json
{"type":"error","error":{"type":"authentication_error","message":"API key tidak valid."}}
```

**Gemini:**

```json
{"error":{"code":401,"message":"API key tidak valid.","status":"UNAUTHENTICATED"}}
```

Saat error terjadi di tengah streaming, error dikirim sebagai chunk SSE
(`data: {...}` untuk OpenAI/Gemini, `event: error` untuk Anthropic).

---

## 9. Kuota & biaya

- Kuota resmi Kaggle: `$10/hari` dan `$100/bulan` (dari `GetModelProxyQuotas`).
- Biaya per request berasal dari `usage.cost` (nanodolar) Model Proxy.
- Respons OpenAI menyertakan `usage.cost_usd` (dalam dolar).
- Statistik per token API (request, token, biaya) bisa dilihat di:

```bash
python3 manage.py list-keys
curl http://localhost:8000/api/usage
```

- Dashboard: `GET /api/status`, `GET /api/quota`.

Contoh biaya hasil uji: `openai/gpt-6.2-astra`, 10 prompt token + 4 completion
token → `$0.00024`; percakapan tool-calling lengkap → `$0.0076`.

---

## 10. Troubleshooting

**`404 Not Found` saat memanggil `/chat/completions`**
Gunakan `/v1/chat/completions`. Jika memakai SDK OpenAI, set
`base_url="https://llm.riau.ai/v1"`.

**`401 API key tidak ditemukan / tidak valid`**
Buat token dengan `python3 manage.py create-key`, lalu kirim header yang
sesuai protokol. Cek prefix `sk-rio-…` dan masa berlakunya dengan
`python3 manage.py list-keys`.

**Model `404 Model tidak dikenal`**
Ambil slug persis dari `GET /v1/models`. Nama model di UI belum tentu slug.

**Request pertama lambat (~30 detik)**
Model di luar subset lokal memakai fallback Kaggle. Worker persisten membuat
request berikutnya jauh lebih cepat.

**Streaming tidak token-per-token**
Fallback Kaggle mengirim jawaban setelah selesai. Gunakan model dengan
`available_locally: true` untuk SSE instan.

**Function calling tidak menghasilkan `tool_calls`**
Pastikan definisi tool sesuai format protokol (`function` untuk OpenAI,
`input_schema` untuk Anthropic, `functionDeclarations` untuk Gemini) dan
`tool_choice` tidak `"none"` / `mode: "NONE"`.

**Endpoint admin ditolak dari publik**
Kirim `X-Admin-Token: <ADMIN_TOKEN>`. Tanpa itu, akses admin hanya dari
localhost/private network.
