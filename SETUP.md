# Setup Instructions

## Prerequisites

- Docker Desktop (with Docker Compose)
- Node.js 18+ and npm
- A Gemini API key (or OpenRouter API key)
- A Sarvam AI API key (for speech-to-text and text-to-speech)

## Quick Start

### 1. Configure environment variables

**Root `.env`** (copy from `.env.example`):

```
BANK_CONTROL_TOKEN=<any-random-string>
BANK_DEMO_TPIN=1234
```

**`services/conversation/.env`** (copy from `.env.example`):

```
NLU_PROVIDER=openrouter
OPENROUTER_API_KEY=sk-xxxxjhujll
OPENROUTER_MODEL=openai/gpt-4o-mini
OPENROUTER_TIMEOUT_SECONDS=20
```

**`services/voice/.env`** (copy from `.env.example`):

```
SARVAM_API_KEY=<your-sarvam-api-key>
VITE_CONVERSATION_WS_URL=ws://127.0.0.1:8000
CONTROL_API_URL=http://127.0.0.1:8001
```

### 2. Add required data files

Copy these files (not in repo, provided separately):

**Bank data:**
- `Inbound_Voice_Agent_Dummy_Data.xlsx` → `services/bank/data/`

**Knowledge base (pre-processed chunks):**
- `services/conversation/data/` folder containing:
  - `source/` — original DOCX files
  - `processed/` — extracted JSON
  - `kb_review_inputs/` — reviewed rate chunks
  - `kb_unified_ingestion/` — final chunked JSONL files

### 3. Start backend services

```bash
docker compose up -d --build
docker compose run --rm seed
```

First start downloads the embedding model (~470 MB) and builds the knowledge-base index.

### 4. Start the voice interface

```bash
cd services/voice
npm install
npm run dev
```

Open https://localhost:5173 in your browser. HTTPS is required for microphone access.

## Service Endpoints

| Service                  | URL                    |
| ------------------------ | ---------------------- |
| Voice UI                 | https://localhost:5173 |
| Conversation (WebSocket) | ws://127.0.0.1:8000    |
| Control API              | http://127.0.0.1:8001  |
| Simulated Bank           | http://127.0.0.1:8002  |
| PostgreSQL               | 127.0.0.1:5432         |

## Testing a Call

1. Open the voice UI in Chrome/Edge
2. Click "Start Call" to begin
3. Enter the demo T-PIN (1234) when prompted via keypad
4. Speak naturally in English, Hindi, or Hinglish
5. Try: "Mera balance kya hai?" or "Block my debit card"

## Stopping Services

```bash
docker compose down      # Stop services, keep data
docker compose down -v   # Stop services and delete data
```

## Supported Languages

- **Full support**: English, Hindi, Hinglish
- **Validated**: Kannada, Tamil, Malayalam, Odia, Bengali

## Demo Credentials

All demo customers share T-PIN: `1234`
