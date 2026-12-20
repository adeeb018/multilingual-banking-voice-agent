import assert from 'node:assert/strict'
import test from 'node:test'
import { createVerificationResultEvent, openConversation } from './conversationClient.js'
import { canOpenControlKeypad, requestsVerification } from './verificationPrompt.js'

function installMockWebSocket() {
  const original = globalThis.WebSocket
  const sockets = []

  class MockWebSocket {
    static OPEN = 1
    static CLOSED = 3

    constructor(url) {
      this.url = String(url)
      this.readyState = MockWebSocket.OPEN
      this.sent = []
      this.listeners = new Map()
      sockets.push(this)
    }

    addEventListener(type, fn) {
      const list = this.listeners.get(type) ?? []
      list.push(fn)
      this.listeners.set(type, list)
    }

    emit(type, event = {}) {
      for (const fn of this.listeners.get(type) ?? []) fn(event)
    }

    send(data) {
      this.sent.push(JSON.parse(data))
    }

    close() {
      this.readyState = MockWebSocket.CLOSED
    }
  }

  globalThis.WebSocket = MockWebSocket
  return {
    sockets,
    restore() {
      globalThis.WebSocket = original
    },
  }
}

function createPinFlowHarness({ verifyControlPin, conversation, audio }) {
  const rt = {
    session: 1,
    controlId: 'CS-PIN-1',
    controlStatus: { identified: true, verified: false, locked: false, attemptsLeft: 3 },
    status: 'ready',
    sequence: 1,
    pinRequested: true,
    verificationTurnId: '1',
    pinBusy: false,
    playback: null,
    conversation,
  }
  const audit = []
  const errors = []

  function phase(next) {
    rt.status = next
  }

  function log(event, details = {}) {
    audit.push({ event, ...details })
  }

  function stopSpeech(interrupt = false) {
    if (interrupt && rt.status === 'speaking' && rt.playback?.text) {
      log('BARGE_IN', { text: rt.playback.text })
    }
    audio.pause()
    rt.playback?.finish()
    rt.playback = null
    audio.removeAttribute('src')
    audio.load()
  }

  function setVerificationPrompt(requested, turnId = null) {
    rt.verificationTurnId = requested ? turnId : null
    rt.pinRequested = requested
  }

  function updateControl(result) {
    rt.controlStatus = {
      identified: result.identified ?? result.reason !== 'not_identified',
      verified: result.auth_level === 'L2' || result.auth_level === 'L3',
      locked: result.verification_locked,
      attemptsLeft: result.attempts_left,
    }
  }

  function startSpeak(text) {
    const controller = new AbortController()
    const playback = {
      text,
      finish() {
        controller.abort()
      },
    }
    rt.playback = playback
    phase('speaking')
    audio.src = `audio:${text}`
    audio.onended = () => {
      if (rt.playback !== playback) return
      playback.finish()
      rt.playback = null
      phase('ready')
    }
    return playback
  }

  function presentRemote(reply) {
    stopSpeech(false)
    if (
      rt.controlId &&
      requestsVerification(reply) &&
      canOpenControlKeypad(rt.controlStatus, true, true)
    ) {
      setVerificationPrompt(true, reply.turn_id)
    }
    startSpeak(reply.spoken_response)
  }

  async function forwardVerification(result, session, verificationTurnId) {
    const packet = createVerificationResultEvent({
      callSessionId: rt.controlId,
      turnId: verificationTurnId,
      verified: result.verified,
      authLevel: result.auth_level,
      attemptsLeft: result.attempts_left,
      verificationLocked: result.verification_locked,
      reason: result.reason ?? null,
    })
    phase('waiting')
    try {
      const reply = await rt.conversation.send(packet)
      if (rt.session === session) presentRemote(reply)
    } catch (cause) {
      if (rt.session !== session) return
      errors.push(cause.message)
      log('CONVERSATION_ERROR', { turn_id: verificationTurnId })
      phase('ready')
    }
  }

  async function submitControlPin(digits) {
    stopSpeech(false)
    const session = rt.session
    const verificationTurnId = rt.verificationTurnId
    const turnId = ++rt.sequence
    rt.pinBusy = true
    try {
      const result = await verifyControlPin(rt.controlId, turnId, digits)
      if (rt.session !== session) return
      const resolved = result.verified || result.verification_locked || result.reason === 'not_identified'
      updateControl(result)
      if (resolved) {
        setVerificationPrompt(false)
      }
      log(
        result.verified ? 'PIN_VERIFIED' : result.verification_locked ? 'PIN_LOCKED' : 'PIN_NOT_VERIFIED',
        { turn_id: turnId, auth_level: result.auth_level },
      )
      if ((resolved || result.reason === 'wrong_pin') && verificationTurnId != null) {
        await forwardVerification(result, session, verificationTurnId)
      }
    } catch (cause) {
      if (rt.session === session) errors.push(cause.message)
    } finally {
      if (rt.session === session) rt.pinBusy = false
    }
  }

  return { rt, audit, errors, submitControlPin }
}

function makeAudioMock() {
  const ops = []
  return {
    ops,
    src: '',
    onended: null,
    pause() {
      ops.push('pause')
    },
    removeAttribute(attr) {
      if (attr === 'src') this.src = ''
    },
    load() {
      ops.push('load')
    },
  }
}

async function connectMockClient(wsEnv, sessionId) {
  const client = openConversation('ws://localhost:8000', sessionId)
  const socket = wsEnv.sockets.at(-1)
  socket.emit('message', {
    data: JSON.stringify({
      event: 'agent_response',
      schema_version: 1,
      message_id: 'm-init',
      call_session_id: sessionId,
      turn_id: 'initial',
      occurred_at: '2026-12-20T07:00:00Z',
      spoken_response: 'Hello',
      response_language: 'en',
      decision: 'greeting',
      response_type: 'greeting',
    }),
  })
  await client.greeting
  return { client, socket }
}

test('wrong_pin with 2 and 1 attempts remaining forwards VerificationResultEvent, keeps keypad open, and prevents stale audio race', async () => {
  const wsEnv = installMockWebSocket()
  const audio = makeAudioMock()
  try {
    const { client, socket } = await connectMockClient(wsEnv, 'CS-PIN-1')
    const responses = [
      { attempts_left: 2, text: 'The T-PIN entered was incorrect. You have 2 attempts left.' },
      { attempts_left: 1, text: 'The T-PIN entered was incorrect. You have 1 attempt left.' },
    ]
    let verifyIdx = 0
    const harness = createPinFlowHarness({
      conversation: client,
      audio,
      verifyControlPin: async () => {
        const current = responses[verifyIdx++]
        return {
          call_session_id: 'CS-PIN-1',
          verified: false,
          auth_level: 'L1',
          attempts_left: current.attempts_left,
          verification_locked: false,
          reason: 'wrong_pin',
        }
      },
    })

    // Attempt 1: 2 attempts remaining
    const p1 = harness.submitControlPin('9999')
    await new Promise((r) => setTimeout(r, 0))
    assert.equal(socket.sent.length, 1)
    assert.equal(socket.sent[0].event, 'verification_result')
    assert.equal(socket.sent[0].turn_id, '1')
    assert.equal(socket.sent[0].attempts_left, 2)
    assert.equal(socket.sent[0].reason, 'wrong_pin')
    assert.ok(!JSON.stringify(socket.sent[0]).includes('9999'))
    assert.equal(harness.rt.pinRequested, true)

    socket.emit('message', {
      data: JSON.stringify({
        event: 'agent_response',
        schema_version: 1,
        message_id: 'm-r1',
        call_session_id: 'CS-PIN-1',
        turn_id: '1',
        occurred_at: '2026-12-20T07:00:01Z',
        spoken_response: responses[0].text,
        response_language: 'en',
        decision: 'clarify',
        response_type: 'verification_required',
      }),
    })
    await p1
    assert.equal(harness.rt.status, 'speaking')
    assert.equal(harness.rt.pinRequested, true)
    assert.equal(harness.rt.verificationTurnId, '1')
    const staleOnEnded = audio.onended

    // Attempt 2 while Attempt 1 TTS is still speaking -> stopSpeech(false) cancels Attempt 1
    const p2 = harness.submitControlPin('8888')
    await new Promise((r) => setTimeout(r, 0))
    assert.equal(harness.rt.status, 'waiting')
    // Stale onended from Attempt 1 must NOT overwrite 'waiting' with 'ready'
    staleOnEnded?.()
    assert.equal(harness.rt.status, 'waiting')
    assert.equal(harness.audit.some((e) => e.event === 'BARGE_IN'), false)

    assert.equal(socket.sent.length, 2)
    assert.equal(socket.sent[1].turn_id, '1')
    assert.equal(socket.sent[1].attempts_left, 1)
    assert.ok(!JSON.stringify(socket.sent[1]).includes('8888'))

    socket.emit('message', {
      data: JSON.stringify({
        event: 'agent_response',
        schema_version: 1,
        message_id: 'm-r2',
        call_session_id: 'CS-PIN-1',
        turn_id: '1',
        occurred_at: '2026-12-20T07:00:02Z',
        spoken_response: responses[1].text,
        response_language: 'en',
        decision: 'clarify',
        response_type: 'verification_required',
      }),
    })
    await p2
    assert.equal(harness.rt.pinRequested, true)
    assert.equal(harness.rt.verificationTurnId, '1')
    assert.ok(!JSON.stringify(harness.audit).includes('9999'))
    assert.ok(!JSON.stringify(harness.audit).includes('8888'))
    client.close()
  } finally {
    wsEnv.restore()
  }
})

test('correct TPIN after incorrect attempt closes prompt and forwards verified result; lockout closes prompt', async () => {
  const wsEnv = installMockWebSocket()
  const audio = makeAudioMock()
  try {
    const { client, socket } = await connectMockClient(wsEnv, 'CS-PIN-1')
    let mode = 'success'
    const harness = createPinFlowHarness({
      conversation: client,
      audio,
      verifyControlPin: async () => {
        if (mode === 'success') {
          return {
            call_session_id: 'CS-PIN-1',
            verified: true,
            auth_level: 'L2',
            attempts_left: 2,
            verification_locked: false,
            reason: null,
          }
        }
        return {
          call_session_id: 'CS-PIN-1',
          verified: false,
          auth_level: 'L1',
          attempts_left: 0,
          verification_locked: true,
          reason: 'locked',
        }
      },
    })

    const pOk = harness.submitControlPin('1234')
    await new Promise((r) => setTimeout(r, 0))
    assert.equal(harness.rt.pinRequested, false)
    assert.equal(socket.sent[0].verified, true)
    assert.ok(!JSON.stringify(socket.sent[0]).includes('1234'))
    socket.emit('message', {
      data: JSON.stringify({
        event: 'agent_response',
        schema_version: 1,
        message_id: 'm-ok',
        call_session_id: 'CS-PIN-1',
        turn_id: '1',
        occurred_at: '2026-12-20T07:00:03Z',
        spoken_response: 'Your balance is five thousand rupees.',
        response_language: 'en',
        decision: 'personal_banking_query',
        response_type: 'personal_banking_query',
      }),
    })
    await pOk
    assert.equal(harness.rt.pinRequested, false)

    // Lockout scenario
    mode = 'locked'
    harness.rt.pinRequested = true
    harness.rt.verificationTurnId = '2'
    const pLock = harness.submitControlPin('0000')
    await new Promise((r) => setTimeout(r, 0))
    assert.equal(harness.rt.pinRequested, false)
    assert.equal(socket.sent[1].verification_locked, true)
    assert.equal(socket.sent[1].attempts_left, 0)
    socket.emit('message', {
      data: JSON.stringify({
        event: 'agent_response',
        schema_version: 1,
        message_id: 'm-lock',
        call_session_id: 'CS-PIN-1',
        turn_id: '2',
        occurred_at: '2026-12-20T07:00:04Z',
        spoken_response: 'Verification is locked for this call.',
        response_language: 'en',
        decision: 'workflow_unavailable',
        response_type: 'workflow_unavailable',
      }),
    })
    await pLock
    assert.equal(harness.rt.pinRequested, false)
    client.close()
  } finally {
    wsEnv.restore()
  }
})

test('forwarding error on wrong_pin preserves keypad state for retry without corrupting verificationTurnId', async () => {
  const wsEnv = installMockWebSocket()
  const audio = makeAudioMock()
  try {
    const { client, socket } = await connectMockClient(wsEnv, 'CS-PIN-1')
    const harness = createPinFlowHarness({
      conversation: client,
      audio,
      verifyControlPin: async () => ({
        call_session_id: 'CS-PIN-1',
        verified: false,
        auth_level: 'L1',
        attempts_left: 2,
        verification_locked: false,
        reason: 'wrong_pin',
      }),
    })

    const pErr = harness.submitControlPin('7777')
    await new Promise((r) => setTimeout(r, 0))
    socket.emit('message', {
      data: JSON.stringify({
        event: 'error',
        schema_version: 1,
        message_id: 'm-err',
        call_session_id: 'CS-PIN-1',
        turn_id: '1',
        occurred_at: '2026-12-20T07:00:05Z',
        code: 'service_unavailable',
        detail: 'Temporary error',
        retryable: true,
      }),
    })
    await pErr
    assert.equal(harness.errors.length, 1)
    assert.equal(harness.rt.pinRequested, true)
    assert.equal(harness.rt.verificationTurnId, '1')
    assert.equal(harness.rt.pinBusy, false)
    assert.equal(harness.rt.status, 'ready')
    client.close()
  } finally {
    wsEnv.restore()
  }
})
