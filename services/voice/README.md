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
| Balance | Choose **Hinglish**, click **Show demo T-PIN**, enter the displayed code on the keypad, and press `#`. The transcript displays the demo balance and masked debit card. After verification, the simulated bank panel shows the masked accounts, cards, deposits and loan. |
| Block debit card | Choose **Block card**, use the keypad if prompted, and look for `ACT-9081` in the confirmation card. **Yes · 78%** gives a clarify turn. **Yes** or **Haan** within 60 seconds blocks the card and opens the Fraud & Disputes screen-pop. |
| Change a channel | In a fresh call choose **Disable ATM** or **Disable ECOM**, verify on the keypad, then use **Yes** and **Approve**. **Deny** or expiry leaves the channel on. |
| Low confidence | Choose **Unclear · 58%** to trigger `CLARIFY`. |
| Barge-in | During playback click **Push to talk**. In live mode, speaking over playback also interrupts it once the mic has been opened during the call. For a spoken interruption, the console reports the time from the first analyser frame over the threshold to the browser pause call. The metric covers the detection window and pause request. The next transcript also carries the barge-in flag. A headset can reduce playback leakage into the mic. |

**Push to talk** starts capture. Click again to stop, or wait for about 950 ms of silence after speech. Enable Auto-VAD to start subsequent captures on speech while the mic is open. End the call to release the mic. Starting another call resets the bank fixtures and telemetry.

L0 is anonymous, L1 is a sensitive request awaiting verification, L2 is keypad T-PIN verified, and L3 records a successful app approval. Each channel change requires its own approval. The browser generates a fresh demo T-PIN for each call and reveals it on request while verification is pending. This is simulated verification. Real DTMF verification belongs to Section C once its verification endpoint is available. Keypad digits stay in transient memory and are excluded from speech, transcript, JSON payloads, and audit logs. A→B inspection displays redacted packets. The audit drawer shows events from the current or most recently ended call.

## Live Sarvam mode

Copy `.env.example` to `.env.development.local` and set `SARVAM_API_KEY`. Restart `npm run dev` and turn off **Demo Offline Mock Mode**. For `npm run preview`, provide the server key through the process environment or an ignored `.env.local` file.

The browser sends speech requests to the local Vite server. The server forwards those requests to Sarvam and supplies the key. Static hosting supports offline demos. Live deployment requires a server that implements the same `/api/sarvam/` routes and controls access to them.

The local proxy forwards recordings to [Sarvam STT](https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/how-to/keyterms) as 16 kHz mono PCM WAV multipart uploads. Browser recordings are converted to WAV locally before upload. The request is sent with `saaras:v4`, `codemix`, and banking keyterms. It uses Sarvam's language detection probability as the requested demo `stt_confidence` proxy. Missing confidence triggers clarification, as do scores below 0.70. Card block and channel change voice confirmations require 0.85 or higher. [Sarvam TTS](https://docs.sarvam.ai/api-reference/text-to-speech/convert) uses `bulbul:v4-flash`, `simran_en_customer`, pace 1.05, and the detected language.

Before live playback, the app normalizes rupee amounts and percentages for English and Hindi/Hinglish speech while preserving the displayed reply. Live calls depend on the voice server having a valid Sarvam key and credits, microphone access, and browser audio playback permission. Use Chrome, Edge, or Firefox with WebM recording support. Use only simulated caller information. Speech is sent to Sarvam before transcript redaction. TTFA measures from utterance submission to audio start. Turn latency finalizes when playback ends, is interrupted, or exits without audio. TTFA is blank when playback never starts.

## Measure end-to-end barge-in

Use a second device to record both the caller and the speaker while interrupting the agent mid-reply. In the recording, measure from the first audible caller speech to the last audible agent audio. Repeat several times and compare the measured intervals against the 250 ms target. This includes the microphone and speaker paths that the browser diagnostic omits.

## Section B WebSocket test

Set `VITE_CONVERSATION_WS_URL=ws://127.0.0.1:8000` in `.env.development.local` alongside `SARVAM_API_KEY`, then restart Vite. Run the configured [conversation service](../conversation/README.md) separately. Switch off **Demo Offline Mock Mode**, start a call, and wait for Section B's greeting. Use **Push to talk** and ask a public question such as “What are your FD rates?” Inspect A → B for the redacted transcript, Sarvam's language and confidence, the barge-in flag, and the shared event fields: schema version 1, a UUID message ID, and a UTC timestamp. Inspect B → A for the backend reply and decision.

Section B mode uses the real transcript exchange for supported speech turns. Empty and low-confidence speech is clarified locally. Keypad digits and simulated bank actions stay out of the WebSocket. Section C verification remains a separate integration. Omit the WebSocket URL to use local routing, or switch on Offline Mock Mode for canned transcripts.

## Section C keypad verification

Set `CONTROL_API_URL=http://127.0.0.1:8001` in the voice service's local env alongside the Section B URL, then restart Vite. Start [Control](../control/README.md), including its demo bank PIN and audit configuration. In live mode enter a registered **demo caller ID** before starting the call (for example `7107420369` with Control's in-memory demo bank). Once Control identifies the caller, use the keypad and press # to submit the configured demo PIN. For a lockout test, start a separate call and submit three incorrect PINs.

The Control session shares Section B's call ID. The keypad sends digits only to Control through the local voice proxy. The UI displays the Control verification result and attempts remaining. Section B must be connected to Control to use verified state in banking operations.

For the post-PIN handshake preview, set `VITE_VERIFY_ON_REQUEST=true` and restart Vite. The live keypad waits for a Section B reply with `response_type: "verification_required"`. The microphone stops and remains disabled during that keypad prompt. A wrong PIN leaves the keypad open. Success and lockout close it. The default retains the standalone Control keypad test while Section B adopts the new contract.

The preview submits the PIN to Control and displays the result locally. Sending the digit-free verification result over WebSocket and resuming the original action are pending the agreed shared event contract.

## Spoken mobile identification

Start a live call without filling in the demo caller ID and ask for a balance. When Section B sends `identification_required`, say the registered demo mobile number. The next eligible speech turn sends only the normalized 10-digit number to Section B for its Control lookup. The Voice transcript and payload inspector display a redacted copy. Regular speech masking and the separate T-PIN keypad are unaffected. If the server requests the number again, the next reply can carry it.
