import { correctedBalanceTranscript, spokenAccountSuffix, spokenCardSuffix, spokenMobileNumber } from './services/spokenIdentification.js'
import { canOpenControlKeypad, requestsVerification } from './services/verificationPrompt.js'
import { endControlSession, getControlSession, getControlSnapshot, startControlSession, verifyControlPin } from './services/controlClient.js'
import { useEffect, useRef, useState } from 'react'
import { initialBank, redact, route, samples } from './engine/mockBankRouter.js'
import { openCapture } from './services/capture.js'
import { synthesize, transcribe } from './services/sarvamClient.js'

import { createTranscriptEvent, createVerificationResultEvent, openConversation, responseLocale } from './services/conversationClient.js'
import { createKbWaitingController } from './services/kbWaiting.js'
import { createDemoPin } from './engine/demoPin.js'

const clock = () => new Date().toISOString()
const elapsed = (start) => Math.round(performance.now() - start)
const read = (name, fallback) => {
  try { return localStorage.getItem(name) ?? fallback } catch { return fallback }
}
const save = (name, value) => {
  try { localStorage.setItem(name, value) } catch { /* Keep settings in this tab. */ }
}
const conversationUrl = import.meta.env.VITE_CONVERSATION_WS_URL?.trim()
const requestOnlyPin = import.meta.env.VITE_VERIFY_ON_REQUEST === 'true'
const inputPhases = ['ready', 'speaking', 'synthesizing']

export default function useVoiceDesk() {
  const [offline, setOffline] = useState(() => read('vyuha-offline', 'true') === 'true')
  const [bank, setBank] = useState(initialBank)
  const [status, setStatus] = useState('idle')
  const [turns, setTurns] = useState([])
  const [audit, setAudit] = useState([])
  const [pinLength, setPinLength] = useState(0)
  const [demoPin, setDemoPin] = useState('')
  const [callerId, setCallerId] = useState('')
  const [control, setControl] = useState(null)
  const [pinBusy, setPinBusy] = useState(false)
  const [pinRequested, setPinRequested] = useState(false)
  const [level, setLevel] = useState(0)
  const [error, setError] = useState('')
  const [barge, setBarge] = useState(null)
  const [auto, setAuto] = useState(false)
  const [sample, setSample] = useState('')
  const [seconds, setSeconds] = useState(0)
  const audio = useRef(null)
  const rt = useRef({ bank: initialBank(), session: 0, status: 'idle', pin: '', sequence: 0, awaitingMobile: false, awaitingAccountSelection: false, awaitingCardSelection: false, activeTurnId: null, kbWaiting: null }).current
  if (!rt.kbWaiting) {
    rt.kbWaiting = createKbWaitingController({
      isOffline: () => latest.current.offline,
      getAudio: () => audio.current,
      synthesizeSpeech: synthesize,
      isTurnActive: (turnId) => rt.status === 'waiting' && rt.activeTurnId === turnId,
    })
  }
  const latest = useRef({})
  latest.current = { offline, auto, sample, tick, beginRecording }

  function phase(value) {
    rt.status = value
    setStatus(value)
  }
  function log(event, details = {}) {
    const item = { id: ++rt.sequence, timestamp: clock(), event, ...details }
    setAudit((items) => [item, ...items])
  }
  function stopSpeech(interrupt = false, speechOnset) {
    rt.kbWaiting?.cancel()
    const interruptedText = interrupt && rt.status === 'speaking' ? rt.playback?.text : null
    audio.current?.pause()
    const detectionToPauseMs = speechOnset == null ? null : elapsed(speechOnset)
    if (interruptedText) {
      rt.barge = {
        barge_in: true,
        interrupted_text: interruptedText,
        trigger: speechOnset == null ? 'manual' : 'speech',
        detection_to_pause_ms: detectionToPauseMs,
      }
      setBarge(rt.barge)
      log('BARGE_IN', rt.barge)
    }
    rt.playback?.finish()
    rt.playback = null
    if (audio.current) {
      audio.current.removeAttribute('src')
      audio.current.load()
    }
    if (rt.utterance) {
      rt.utterance = null
      window.speechSynthesis?.cancel()
    }
  }

  async function speak(text, language, start, update) {
    const controller = new AbortController()
    const playback = {
      text,
      finish() {
        controller.abort()
        update({ turn_latency_ms: elapsed(start) })
      },
    }
    rt.playback = playback
    const done = () => {
      if (rt.playback !== playback) return
      playback.finish()
      rt.playback = null
      rt.utterance = null
      phase('ready')
      // Auto-open mic for continuous listening after greeting/speech finishes
      if (!latest.current.offline && rt.session && latest.current.auto) {
        if (!rt.capture) {
          // Capture was closed (e.g. during PIN verification) - re-open it
          rt.autoMicPending = false
          setTimeout(() => rt.mic?.(), 0)
        } else {
          // Mic is already open - ensure we're ready for voice detection
          // The capture module will call voice() when it detects speech
          setLevel(0)
        }
      }
    }
    const began = () => {
      if (rt.playback !== playback) return
      update({ ttfa_ms: elapsed(start) })
      phase('speaking')
    }
    const fail = (cause) => {
      if (rt.playback !== playback) return
      setError(cause)
      log('PLAYBACK_ERROR')
      done()
    }
    const { offline: mock } = latest.current
    if (mock) {
      const voice = window.speechSynthesis?.getVoices().find((item) =>
        item.localService && item.lang.startsWith(language.slice(0, 2)))
      if (!voice) return done()
      const utterance = new SpeechSynthesisUtterance(text)
      utterance.voice = voice
      utterance.lang = language
      utterance.onstart = began
      utterance.onend = done
      utterance.onerror = () => fail('The installed browser voice could not play this reply.')
      rt.utterance = utterance
      phase('synthesizing')
      window.speechSynthesis.speak(utterance)
      return
    }

    phase('synthesizing')
    const timeout = setTimeout(() => fail('Sarvam speech playback timed out.'), 20_000)
    controller.signal.addEventListener('abort', () => clearTimeout(timeout), { once: true })
    try {
      const source = await synthesize(text, language, controller.signal)
      if (controller.signal.aborted || rt.playback !== playback) return
      const player = audio.current
      player.onplaying = began
      player.onended = done
      player.onerror = () => fail('The Sarvam audio could not be played.')
      player.src = source
      await player.play()
    } catch (cause) {
      fail(cause.message)
    } finally {
      clearTimeout(timeout)
    }
  }

  function setVerificationPrompt(requested, turnId = null) {
    rt.verificationTurnId = requested ? turnId : null
    rt.pinRequested = requested
    setPinRequested(requested)
    if (requested) {
      rt.capture?.close()
      rt.capture = null
      setLevel(0)
    }
  }

  function presentRemote(id, incoming, reply, start, interruption) {
    rt.activeTurnId = null
    stopSpeech(false)
    rt.awaitingMobile = reply.response_type === 'identification_required'
    rt.awaitingAccountSelection = reply.response_type === 'account_selection_required'
    rt.awaitingCardSelection = reply.response_type === 'card_selection_required'
    if (reply.card_display && /^[0-9]{4}$/.test(reply.card_display.last4)) {
      const previous = rt.bank.remoteCard
      const sameCard = previous?.last4 === reply.card_display.last4 && previous?.card_type === reply.card_display.card_type
      rt.bank = { ...rt.bank, remoteCard: {
        ...(sameCard ? previous : {}), ...reply.card_display,
        status: reply.card_display.status ?? (sameCard ? previous.status : null),
        channels: { ...(sameCard ? previous.channels : {}), ...reply.card_display.channels },
      } }
      setBank(rt.bank)
    }
    if (requestOnlyPin && rt.controlId && requestsVerification(reply) && canOpenControlKeypad(rt.controlStatus, true, true)) {
      setVerificationPrompt(true, reply.turn_id)
    }
    // Update bank state with warm transfer info when a human handoff occurs
    if (reply.warm_transfer) {
      setBank((prev) => ({ ...prev, transfer: reply.warm_transfer }))
    }
    const outgoing = { ...reply, ttfa_ms: null, turn_latency_ms: elapsed(start) }
    void refreshControlView(rt.session)
    const stamp = clock()
    setTurns((items) => {
      const completed = { id, stamp, incoming, outgoing, interruption }
      return items.some((item) => item.id === id)
        ? items.map((item) => item.id === id ? { ...completed, stamp: item.stamp } : item)
        : [...items, completed]
    })
    log(reply.decision || 'SECTION_B_REPLY', { turn_id: id })
    const update = (patch) => setTurns((items) => items.map((item) => item.id === id
      ? { ...item, outgoing: { ...item.outgoing, ...patch } } : item))
    void speak(reply.spoken_response, responseLocale(reply.response_language, rt.language), start, update)
  }

  async function sendRemote(event, start, session) {
    if (rt.pinRequested) return
    const id = ++rt.sequence
    const interruption = rt.barge
    rt.barge = null
    const packet = createTranscriptEvent({
      callSessionId: rt.callId,
      turnId: id,
      transcript: redact(event.transcript),
      confidence: event.stt_confidence,
      language: event.language_code,
      bargeIn: Boolean(interruption),
    })
    // Keep the raw mobile, account suffix, or card suffix out of React state, the inspector, and the audit feed.
    const mobile = spokenMobileNumber(event.transcript, rt.awaitingMobile)
    const accountSuffix = spokenAccountSuffix(event.transcript, rt.awaitingAccountSelection && ['L2', 'L3'].includes(rt.bank.auth_level))
    const correctedBalance = !rt.awaitingAccountSelection
      ? correctedBalanceTranscript(event.transcript, packet.transcript, ['L2', 'L3'].includes(rt.bank.auth_level))
      : null
    const cardSuffix = spokenCardSuffix(event.transcript, rt.awaitingCardSelection)
    rt.awaitingMobile = false
    rt.awaitingAccountSelection = false
    rt.awaitingCardSelection = false
    rt.activeTurnId = String(id)
    phase('waiting')
    try {
      if (!rt.conversation) throw new Error('Section B is disconnected. End the call and reconnect.')
      const forwardedTranscript = mobile ?? accountSuffix ?? cardSuffix ?? correctedBalance
      const replyPending = rt.conversation.send(
        forwardedTranscript ? { ...packet, transcript: forwardedTranscript } : packet
      )
      const stamp = clock()
      setTurns((items) => [...items, { id, stamp, incoming: packet, outgoing: null, interruption }])
      const reply = await replyPending
      if (rt.session === session) presentRemote(id, packet, reply, start, interruption)
    } catch (cause) {
      if (rt.session !== session) return
      rt.activeTurnId = null
      rt.kbWaiting?.cancel(String(id))
      setError(cause.message)
      setTurns((items) => items.map((item) => item.id === id ? { ...item, failed: true } : item))
      log('CONVERSATION_ERROR', { turn_id: id })
      phase('ready')
    }
  }

  // After Control checks a keypad PIN, tell Section B the outcome so it can
  // resume the request that triggered verification. The PIN digits never go
  // here; Section B gets only the result, over the call's existing socket.
  async function forwardVerification(result, session, verificationTurnId) {
    if (!rt.conversation) return
    const id = ++rt.sequence
    const packet = createVerificationResultEvent({
      callSessionId: rt.controlId,
      turnId: verificationTurnId,
      verified: result.verified,
      authLevel: result.auth_level,
      attemptsLeft: result.attempts_left,
      verificationLocked: result.verification_locked,
      reason: result.reason ?? null,
    })
    const start = performance.now()
    phase('waiting')
    try {
      const reply = await rt.conversation.send(packet)
      if (rt.session === session) presentRemote(id, packet, reply, start)
    } catch (cause) {
      if (rt.session !== session) return
      setError(cause.message)
      log('CONVERSATION_ERROR', { turn_id: id })
      phase('ready')
    }
  }

  async function connectConversation(session) {
    phase('waiting')
    const start = performance.now()
    try {
      const connection = openConversation(conversationUrl, rt.callId, {
        onKbProcessingStarted(reply) {
          if (rt.session !== session) return
          void rt.kbWaiting.startWaiting({
            turnId: reply.turn_id,
            language: reply.response_language,
            locale: responseLocale(reply.response_language, rt.language),
          })
        },
      })
      rt.conversation = connection
      const greeting = await connection.greeting
      if (rt.session === session) presentRemote(++rt.sequence, null, greeting, start)
    } catch (cause) {
      if (rt.session !== session) return
      setError(cause.message)
      log('CONVERSATION_ERROR')
      phase('ready')
    }
  }

  function dispatch(event, start = performance.now()) {
    const result = route(rt.bank, event)
    if (!result) {
      if (event.type === 'speech') phase('ready')
      return
    }
    rt.bank = result.state
    setBank(result.state)
    setSeconds(result.state.pending ? Math.max(0, Math.ceil((result.state.pending.expires_at - Date.now()) / 1000)) : 0)
    if (!result.state.after_pin) {
      rt.pin = ''
      setPinLength(0)
    }
    const id = ++rt.sequence
    const base = { call_session_id: rt.callId, turn_id: id }
    const interruption = rt.barge || { barge_in: false }
    const incoming = event.type === 'speech'
      ? { ...base, type: 'user_transcript', transcript: redact(event.transcript), language_code: event.language_code, stt_confidence: event.stt_confidence, source: event.source, ...interruption }
      : event.type === 'pin' ? { ...base, type: 'dtmf_verification', verified: event.verified, ...interruption }
        : event.type === 'push' ? { ...base, type: 'app_approval', approved: event.approved, ...interruption } : null
    if (incoming) rt.barge = null
    const outgoing = {
      ...base, action: result.action, spoken_response: result.text, auth_level: result.state.auth_level,
      confirmation_token: result.state.pending?.confirmation_token ?? null,
      expires_at: result.state.pending?.expires_at ?? null,
      card_status: result.state.card_status, channels: result.state.channels,
      warm_transfer: result.state.transfer, ttfa_ms: null, turn_latency_ms: elapsed(start),
    }
    const stamp = clock()
    setTurns((items) => [...items, { id, stamp, incoming, outgoing }])
    log(result.action, { turn_id: id, auth_level: outgoing.auth_level, confirmation_token: outgoing.confirmation_token })
    const update = (patch) => setTurns((items) => items.map((item) => item.id === id
      ? { ...item, outgoing: { ...item.outgoing, ...patch } } : item))
    if (event.type !== 'tick') void speak(result.text, rt.language || 'hi-IN', start, update)
  }

  async function recorded(blob, session) {
    if (rt.session !== session || rt.pinRequested) return
    const start = performance.now()
    phase('transcribing')
    const config = latest.current
    const controller = new AbortController()
    rt.request = controller
    const timeout = setTimeout(() => controller.abort(), 20_000)
    try {
      if (!blob.size) throw new Error('The microphone returned an empty recording.')
      const fixture = config.offline ? samples[config.sample] : null
      if (config.offline && !fixture) return phase('ready')
      const event = fixture
        ? { transcript: fixture[1], language_code: fixture[2], stt_confidence: .96, source: 'mock_mic' }
        : { ...await transcribe(blob, controller.signal), source: 'sarvam' }
      if (rt.session !== session) return
      rt.language = event.language_code
      const speech = { ...event, type: 'speech' }
      if (rt.remote && speech.transcript.trim() && speech.stt_confidence >= .70) {
        clearTimeout(timeout)
        await sendRemote(speech, start, session)
      } else {
        dispatch(speech, start)
      }
    } catch (cause) {
      if (rt.session !== session) return
      setError(controller.signal.aborted ? 'Sarvam transcription timed out. Try again.' : cause.message)
      log('CAPTURE_ERROR')
      phase('ready')
    } finally {
      clearTimeout(timeout)
      if (rt.request === controller) rt.request = null
    }
  }

  function beginRecording(speechOnset) {
    if (rt.pinRequested || !rt.capture || !inputPhases.includes(rt.status)) return
    stopSpeech(true, speechOnset)
    setError('')
    const session = rt.session
    const failed = (cause) => {
      if (rt.session !== session) return
      rt.capture?.close()
      rt.capture = null
      log('CAPTURE_ERROR')
      setError(cause.message)
      phase('ready')
    }
    try {
      rt.capture.start((blob) => void recorded(blob, session), failed)
      phase('recording')
    } catch (cause) { failed(cause) }
  }

  async function mic() {
    if (rt.pinRequested) return
    if (rt.status === 'recording') return rt.capture?.stop()
    if (!inputPhases.includes(rt.status) || (latest.current.offline && latest.current.sample === '')) return
    if (rt.capture) return beginRecording()
    stopSpeech(true)
    setError('')
    phase('connecting')
    const session = rt.session
    try {
      const capture = await openCapture({
        level: (value) => { if (rt.session === session) setLevel(value) },
        voice: (speechOnset) => {
          if (rt.session === session && !latest.current.offline && (rt.status === 'speaking' ||
              (latest.current.auto && rt.status === 'ready'))) latest.current.beginRecording(speechOnset)
        },
        quiet: () => { if (rt.session === session) rt.capture?.stop() },
      })
      if (rt.session !== session) return capture.close()
      rt.capture = capture
      phase('ready')
      // In auto mode, wait for voice detection; otherwise start recording immediately
      if (!latest.current.auto) beginRecording()
    } catch (cause) {
      if (rt.session !== session) return
      setError(cause.name === 'NotAllowedError' ? 'Microphone permission was denied. Allow access or try a sample.' : cause.message)
      log('CAPTURE_ERROR')
      phase('ready')
    }
  }
  rt.mic = mic  // Store reference for deferred auto-open after greeting

  function tick() {
    if (rt.status === 'idle' || !rt.bank.pending) return
    setSeconds(Math.max(0, Math.ceil((rt.bank.pending.expires_at - Date.now()) / 1000)))
    dispatch({ type: 'tick' })
  }

  function close() {
    rt.session += 1
    if (rt.controlId) void endControlSession(rt.controlId).catch(() => {})
    rt.controlId = null
    rt.controlStatus = null
    rt.verificationTurnId = null
    rt.awaitingMobile = false
    rt.awaitingAccountSelection = false
    rt.awaitingCardSelection = false
    rt.activeTurnId = null
    rt.kbWaiting?.reset()
    rt.pinRequested = false
    rt.pinBusy = false
    rt.autoMicPending = false
    rt.conversation?.close()
    rt.conversation = null
    rt.request?.abort()
    rt.request = null
    rt.capture?.close()
    rt.capture = null
    rt.pin = ''
    rt.demoPin = ''
    stopSpeech()
  }
  useEffect(() => {
    try { localStorage.removeItem('vyuha-key') } catch { /* Storage can be unavailable. */ }
    const timer = setInterval(() => latest.current.tick(), 200)
    return () => { clearInterval(timer); close() }
  }, [])

  function setControlStatus(next) {
    rt.controlStatus = next
    setControl(next)
  }

  function updateControl(result, message = '') {
    setControlStatus({
      identified: result.identified ?? result.reason !== 'not_identified',
      verified: result.auth_level === 'L2' || result.auth_level === 'L3',
      locked: result.verification_locked,
      attemptsLeft: result.attempts_left,
      maskedMobile: result.masked_mobile ?? rt.controlStatus?.maskedMobile ?? null,
      message,
    })
    rt.bank = { ...rt.bank, auth_level: result.auth_level }
    setBank(rt.bank)
  }

  function applySnapshot(snapshot) {
    const verified = snapshot.auth_level === 'L2' || snapshot.auth_level === 'L3'
    const debit = snapshot.cards?.find((card) => card.card_type === 'debit')
    rt.bank = {
      ...rt.bank,
      auth_level: snapshot.auth_level,
      profile: verified && snapshot.cards ? snapshot : null,
      card_status: debit ? String(debit.status).toUpperCase() : rt.bank.card_status,
      channels: debit?.controls
        ? { ATM: Boolean(debit.controls.ATM), POS: Boolean(debit.controls.POS), ECOM: Boolean(debit.controls.ECOM) }
        : rt.bank.channels,
    }
    setBank(rt.bank)
  }

  async function refreshControlView(session) {
    if (!rt.controlId || rt.session !== session) return
    try {
      const status = await getControlSession(rt.controlId)
      if (rt.session !== session) return
      updateControl(status, rt.controlStatus?.message || '')
      if (status.auth_level === 'L2' || status.auth_level === 'L3') {
        const snapshot = await getControlSnapshot(rt.controlId)
        if (rt.session !== session) return
        applySnapshot(snapshot)
      }
    } catch {
      if (rt.session === session && (rt.controlStatus?.verified)) {
        setError('Could not load the verified customer details from Control.')
      }
    }
  }

  async function startConnectedCall(session) {
    if (__CONTROL_ENABLED__) {
      phase('connecting')
      const id = rt.callId
      try {
        const result = await startControlSession(id, callerId)
        if (rt.session !== session) {
          await endControlSession(id).catch(() => {})
          return
        }
        rt.controlId = id
        updateControl(result)
      } catch {
        if (rt.session !== session) return
        setControlStatus({ message: 'Control is unavailable. You can continue without PIN verification.' })
        log('CONTROL_SESSION_ERROR')
      }
    }
    await connectConversation(session)
    // Enable continuous listening for live calls (mic opens when greeting finishes)
    if (rt.session === session && !latest.current.offline) {
      setAuto(true)
      rt.autoMicPending = true
    }
  }

  async function submitControlPin(digits) {
    stopSpeech(false)
    const session = rt.session
    const verificationTurnId = rt.verificationTurnId
    const turnId = ++rt.sequence
    rt.pinBusy = true
    setPinBusy(true)
    setError('')
    try {
      const result = await verifyControlPin(rt.controlId, turnId, digits)
      if (rt.session !== session) return
      const message = result.verified ? 'T-PIN verified.'
        : result.verification_locked ? 'Verification locked for this call.'
          : result.reason === 'wrong_pin' ? 'Incorrect T-PIN.'
            : 'Control could not verify the T-PIN.'
      const resolved = result.verified || result.verification_locked || result.reason === 'not_identified'
      updateControl(result, message)
      if (result.verified) await refreshControlView(session)
      if (resolved) {
        setVerificationPrompt(false)
      }
      log(result.verified ? 'PIN_VERIFIED' : result.verification_locked ? 'PIN_LOCKED' : 'PIN_NOT_VERIFIED',
        { turn_id: turnId, auth_level: result.auth_level })
      if (
        (resolved || result.reason === 'wrong_pin') &&
        verificationTurnId != null
      ) {
        await forwardVerification(result, session, verificationTurnId)
      }
    } catch {
      if (rt.session === session) setError('Could not confirm the PIN result with Control. Start a new call before trying again.')
      if (rt.session === session) {
        setControlStatus({ ...rt.controlStatus, unavailable: true })
        setVerificationPrompt(false)
      }
    } finally {
      if (rt.session === session) {
        rt.pinBusy = false
        setPinBusy(false)
      }
    }
  }

  function toggleCall() {
    if (rt.status !== 'idle') {
      close()
      rt.bank = { ...rt.bank, pending: null, after_pin: null, auth_level: 'L0' }
      setBank(rt.bank)
      setPinLength(0)
      setDemoPin('')
      setControl(null)
      setPinRequested(false)
      setPinBusy(false)
      setLevel(0)
      setSeconds(0)
      setError('')
      log('CALL_ENDED')
      phase('idle')
      return
    }
    rt.session += 1
    rt.callId = crypto.randomUUID?.() || 'demo-' + Date.now()
    rt.bank = initialBank()
    rt.barge = null
    rt.language = 'en-IN'
    rt.remote = Boolean(conversationUrl && !latest.current.offline)
    rt.demoPin = rt.remote ? '' : createDemoPin()
    setDemoPin(rt.demoPin)
    setBank(rt.bank)
    setTurns([])
    setAudit([])
    setBarge(null)
    setError('')
    phase('ready')
    log('CALL_STARTED', { mode: latest.current.offline ? 'mock' : rt.remote ? 'live-websocket' : 'live' })
    if (rt.remote) void startConnectedCall(rt.session)
  }

  function send(event) {
    if (!inputPhases.includes(rt.status)) return
    stopSpeech(true)
    setError('')
    phase('ready')
    if (event.language_code) rt.language = event.language_code
    dispatch(event)
  }

  function keypad(value) {
    const liveKeypad = rt.controlId && canOpenControlKeypad(rt.controlStatus, requestOnlyPin, rt.pinRequested)
    if (!inputPhases.includes(rt.status) || rt.pinBusy || (!liveKeypad && !rt.bank.after_pin)) return
    if (value === '*') rt.pin = rt.pin.slice(0, -1)
    else if (value === '#') {
      if (rt.pin.length !== 4) return setError('Enter four digits before pressing #.')
      const digits = rt.pin
      rt.pin = ''
      setPinLength(0)
      if (liveKeypad) return void submitControlPin(digits)
      return send({ type: 'pin', verified: digits === rt.demoPin })
    } else if (rt.pin.length < 4) rt.pin += value
    setPinLength(rt.pin.length)
  }

  return {
    active: status !== 'idle', canInput: inputPhases.includes(status),
    micAvailable: !pinRequested && (!offline || sample !== ''),
    pinRequested, liveKeypad: Boolean(rt.controlId && canOpenControlKeypad(control, requestOnlyPin, pinRequested)),
    conversationEnabled: Boolean(conversationUrl && !offline), offline, bank, status, turns, audit, demoPin, pinLength, level, error, barge, auto, sample, seconds, audio,
    controlEnabled: Boolean(__CONTROL_ENABLED__ && conversationUrl && !offline),
    control, callerId, setCallerId, pinBusy,
    toggleCall, mic, keypad, setAuto, setSample,
    setOffline(value) { setOffline(value); save('vyuha-offline', String(value)) },
    quick(transcript, language_code, stt_confidence = .97) {
      if (!rt.remote) send({ type: 'speech', transcript, language_code, stt_confidence, source: 'sample' })
    },
    push(approved) { send({ type: 'push', approved }) },
  }
}
