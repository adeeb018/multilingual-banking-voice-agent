# Team Vyuha — Simulated Banking Voice Agent

A standalone Vite, React, Tailwind CSS, and Lucide frontend in `services/voice`. Sections B and C are simulated in memory. The app needs no Python service, database, or runtime proxy.

## Run locally

Use Node.js 20.19+ or a supported newer LTS release.

```sh
cd services/voice
npm install
npm run dev
```

Open the localhost URL shown by Vite. Offline Mock Mode starts enabled. Start a call and choose a test utterance to exercise the UI without microphone permission or API credits. To test capture in offline mode, explicitly choose an **Optional mock mic transcript** and click **Test mic with sample**. This submits the selected fixture after capture. Use Sarvam mode for transcription of your actual speech. Playback uses an installed on-device browser voice for the detected language when available.

Run `npm test` for the state machine checks, `npm run build` to create `dist/`, and `npm run preview` to serve the production build locally. Static hosting needs HTTPS for microphone access outside localhost.

## Try the demo flows

| Flow | Steps |
| --- | --- |
| Public FAQ | Start a call. Use **English** for FD rates or **Kannada** for branch timings. With live audio, try asking about EMI rules. |
| Balance | Choose **Hinglish**, click **Show demo T-PIN**, enter the displayed code on the keypad, and press `#`. The transcript displays the demo balance and masked debit card. |
| Block debit card | Choose **Block card**, use the keypad if prompted, and look for `ACT-9081` in the confirmation card. **Yes · 78%** gives a clarify turn. **Yes** or **Haan** within 60 seconds blocks the card and opens the Fraud & Disputes screen-pop. |
| Change a channel | In a fresh call choose **Disable ATM** or **Disable ECOM**, verify on the keypad, then use **Yes** and **Approve**. **Deny** or expiry leaves the channel on. |
| Low confidence | Choose **Unclear · 58%** to trigger `CLARIFY`. |
| Barge-in | During playback click **Push to talk**. In live mode, speaking over playback also interrupts it once the mic has been opened during the call. The console logs the interrupted reply and flags the following input payload. A headset can reduce playback leakage into the mic. |

**Push to talk** starts capture. Click again to stop, or wait for about 950 ms of silence after speech. Enable Auto-VAD to start subsequent captures on speech while the mic is open. End the call to release the mic. Starting another call resets the bank fixtures and telemetry.

L0 is anonymous, L1 is a sensitive request awaiting verification, L2 is keypad T-PIN verified, and L3 records a successful app approval. Each channel change requires its own approval. The browser generates a fresh demo T-PIN for each call and reveals it on request while verification is pending. This is simulated verification. Real DTMF verification belongs to Section C once its endpoint and shared contract are available. Keypad digits stay in transient memory and are excluded from speech, transcript, JSON payloads, and audit logs. A→B inspection displays redacted packets. The audit drawer shows events from the current or most recently ended call.

## Live Sarvam mode

Turn off **Demo Offline Mock Mode** to enable the **Sarvam API key** field. Enter a demo subscription key to enable **Start call**. The header saves the key in this browser's local storage. You can also copy `.env.example` to `.env.local` and set `VITE_SARVAM_API_KEY` before starting Vite. A saved value takes priority. Both choices expose the key to browser users, and Vite embeds any configured fallback in the build. Use a disposable demo key and avoid publishing a build with a key embedded.

The browser posts recordings directly to [Sarvam STT](https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/how-to/keyterms) as 16 kHz mono PCM WAV multipart uploads. Browser recordings are converted to WAV locally before upload. The request is sent with `saaras:v4`, `codemix`, and banking keyterms. It uses Sarvam's language detection probability as the requested demo `stt_confidence` proxy. Missing confidence triggers clarification, as do scores below 0.70. Card block and channel change voice confirmations require 0.85 or higher. [Sarvam TTS](https://docs.sarvam.ai/api-reference/text-to-speech/convert) uses `bulbul:v4-flash`, `simran_en_customer`, pace 1.05, and the detected language.

Live calls depend on Sarvam accepting cross-origin requests from the page's origin, valid credits, microphone access, and browser audio playback permission. Use Chrome, Edge, or Firefox with WebM recording support. Use only simulated caller information. Speech is sent to Sarvam before transcript redaction. TTFA measures from utterance submission to audio start. Turn latency finalizes when playback ends, is interrupted, or exits without audio. TTFA is blank when playback never starts.
