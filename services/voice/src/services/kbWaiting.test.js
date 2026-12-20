import assert from 'node:assert/strict'
import test from 'node:test'
import { createTranscriptEvent, openConversation, responseLocale } from './conversationClient.js'
import { createKbWaitingController, waitingPhrase, WAITING_PHRASES } from './kbWaiting.js'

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

function makeAudioMock() {
  const events = []
  return {
    events,
    src: '',
    onplaying: null,
    onended: null,
    onerror: null,
    pause() {
      events.push('pause')
    },
    removeAttribute(name) {
      if (name === 'src') this.src = ''
      events.push(`remove:${name}`)
    },
    load() {
      events.push('load')
    },
    async play() {
      events.push(`play:${this.src}`)
    },
  }
}

test('conversationClient forwards valid kb_processing_started without settling pending turn', async () => {
  const wsEnv = installMockWebSocket()
  try {
    const notifications = []
    const client = openConversation('ws://localhost:8000', 'CS-100', {
      onKbProcessingStarted: (ev) => notifications.push(ev),
    })
    const socket = wsEnv.sockets[0]

    socket.emit('message', {
      data: JSON.stringify({
        event: 'agent_response',
        schema_version: 1,
        message_id: 'm-init',
        call_session_id: 'CS-100',
        turn_id: 'initial',
        occurred_at: '2026-12-20T06:00:00Z',
        spoken_response: 'Hello from Shreya.',
        response_language: 'en',
        decision: 'greeting',
        response_type: 'greeting',
      }),
    })
    await client.greeting

    const packet = createTranscriptEvent({
      callSessionId: 'CS-100',
      turnId: 1,
      transcript: 'What is FD interest rate?',
      confidence: 0.96,
      language: 'en-IN',
      bargeIn: false,
    })
    let settled = false
    const pending = client.send(packet).then((res) => {
      settled = true
      return res
    })

    // Wrong call_session_id -> ignored
    socket.emit('message', {
      data: JSON.stringify({
        event: 'kb_processing_started',
        schema_version: 1,
        message_id: 'm-wrong-sess',
        call_session_id: 'CS-OTHER',
        turn_id: '1',
        occurred_at: '2026-12-20T06:00:01Z',
        response_language: 'en',
      }),
    })
    // Stale turn_id -> ignored
    socket.emit('message', {
      data: JSON.stringify({
        event: 'kb_processing_started',
        schema_version: 1,
        message_id: 'm-stale',
        call_session_id: 'CS-100',
        turn_id: '0',
        occurred_at: '2026-12-20T06:00:01Z',
        response_language: 'en',
      }),
    })
    // Valid notification -> forwarded
    socket.emit('message', {
      data: JSON.stringify({
        event: 'kb_processing_started',
        schema_version: 1,
        message_id: 'm-ok',
        call_session_id: 'CS-100',
        turn_id: '1',
        occurred_at: '2026-12-20T06:00:01Z',
        response_language: 'hi',
      }),
    })
    // Duplicate notification for same turn -> ignored
    socket.emit('message', {
      data: JSON.stringify({
        event: 'kb_processing_started',
        schema_version: 1,
        message_id: 'm-dup',
        call_session_id: 'CS-100',
        turn_id: '1',
        occurred_at: '2026-12-20T06:00:02Z',
        response_language: 'hi',
      }),
    })

    await Promise.resolve()
    assert.equal(notifications.length, 1)
    assert.equal(notifications[0].response_language, 'hi')
    assert.equal(settled, false)

    // Final response resolves pending once
    socket.emit('message', {
      data: JSON.stringify({
        event: 'agent_response',
        schema_version: 1,
        message_id: 'm-final',
        call_session_id: 'CS-100',
        turn_id: '1',
        occurred_at: '2026-12-20T06:00:03Z',
        spoken_response: 'FD rates start at 7.25%.',
        response_language: 'hi',
        decision: 'kb_query',
        response_type: 'kb_query',
      }),
    })
    const finalReply = await pending
    assert.equal(settled, true)
    assert.equal(finalReply.spoken_response, 'FD rates start at 7.25%.')
    client.close()
  } finally {
    wsEnv.restore()
  }
})

test('conversationClient extends pending timeout once to 60s on kb_processing_started and keeps 45s otherwise', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const wsEnv = installMockWebSocket()
  try {
    const client = openConversation('ws://localhost:8000', 'CS-TIMEOUT')
    const socket = wsEnv.sockets[0]
    socket.emit('message', {
      data: JSON.stringify({
        event: 'agent_response',
        schema_version: 1,
        message_id: 'm-init',
        call_session_id: 'CS-TIMEOUT',
        turn_id: 'initial',
        occurred_at: '2026-12-20T06:00:00Z',
        spoken_response: 'Hi',
        response_language: 'en',
        decision: 'greeting',
        response_type: 'greeting',
      }),
    })
    await client.greeting

    const p1 = client.send(createTranscriptEvent({
      callSessionId: 'CS-TIMEOUT', turnId: 1, transcript: 'KB?', confidence: 0.9, language: 'en-IN', bargeIn: false,
    }))
    t.mock.timers.tick(10_000)
    socket.emit('message', {
      data: JSON.stringify({
        event: 'kb_processing_started',
        schema_version: 1,
        message_id: 'm-prog-1',
        call_session_id: 'CS-TIMEOUT',
        turn_id: '1',
        occurred_at: '2026-12-20T06:00:10Z',
        response_language: 'en',
      }),
    })
    // Advance past 45s default deadline (total 50s) -> still pending!
    t.mock.timers.tick(40_000)
    // Duplicate notification at 50s must NOT extend another 60s
    socket.emit('message', {
      data: JSON.stringify({
        event: 'kb_processing_started',
        schema_version: 1,
        message_id: 'm-prog-dup',
        call_session_id: 'CS-TIMEOUT',
        turn_id: '1',
        occurred_at: '2026-12-20T06:00:50Z',
        response_language: 'en',
      }),
    })
    // Total 60s from first notification -> times out
    t.mock.timers.tick(20_000)
    await assert.rejects(p1, /timed out/)
  } finally {
    wsEnv.restore()
  }
})

test('conversationClient uses 45s default timeout, clears timer on reply, and cleans up on close', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const wsEnv = installMockWebSocket()
  try {
    const client = openConversation('ws://localhost:8000', 'CS-45S')
    const socket = wsEnv.sockets[0]
    socket.emit('message', {
      data: JSON.stringify({
        event: 'agent_response',
        schema_version: 1,
        message_id: 'm-init',
        call_session_id: 'CS-45S',
        turn_id: 'initial',
        occurred_at: '2026-12-20T06:00:00Z',
        spoken_response: 'Hi',
        response_language: 'en',
        decision: 'greeting',
        response_type: 'greeting',
      }),
    })
    await client.greeting

    // Turn 1: reply at 40s succeeds and clears the 45s timer
    const p1 = client.send(createTranscriptEvent({
      callSessionId: 'CS-45S', turnId: 1, transcript: 'FD rate?', confidence: 0.9, language: 'en-IN', bargeIn: false,
    }))
    t.mock.timers.tick(40_000)
    socket.emit('message', {
      data: JSON.stringify({
        event: 'agent_response',
        schema_version: 1,
        message_id: 'm-1',
        call_session_id: 'CS-45S',
        turn_id: '1',
        occurred_at: '2026-12-20T06:00:40Z',
        spoken_response: 'FD rate is 7.25%.',
        response_language: 'en',
        decision: 'kb_query',
        response_type: 'kb_query',
      }),
    })
    const reply1 = await p1
    assert.equal(reply1.spoken_response, 'FD rate is 7.25%.')
    t.mock.timers.tick(10_000)
    assert.equal(socket.readyState, 1)

    // Turn 2: times out at 45s and closes socket once
    const p2 = client.send(createTranscriptEvent({
      callSessionId: 'CS-45S', turnId: 2, transcript: 'Balance?', confidence: 0.9, language: 'en-IN', bargeIn: false,
    }))
    t.mock.timers.tick(44_999)
    assert.equal(socket.readyState, 1)
    t.mock.timers.tick(1)
    await assert.rejects(p2, /timed out/)
    assert.equal(socket.readyState, 3)
  } finally {
    wsEnv.restore()
  }
})

test('conversationClient close settles pending turn once and clears timeout', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const wsEnv = installMockWebSocket()
  try {
    const client = openConversation('ws://localhost:8000', 'CS-CLOSE')
    const socket = wsEnv.sockets[0]
    let rejections = 0
    const greetingPromise = client.greeting.catch((err) => {
      rejections += 1
      throw err
    })
    client.close()
    await assert.rejects(greetingPromise, /Call ended/)
    t.mock.timers.tick(60_000)
    assert.equal(rejections, 1)
    assert.equal(socket.readyState, 3)
  } finally {
    wsEnv.restore()
  }
})

test('waitingPhrase covers en, hi, hinglish, and ml', () => {
  assert.equal(waitingPhrase('en'), WAITING_PHRASES.en)
  assert.equal(waitingPhrase('hi'), WAITING_PHRASES.hi)
  assert.equal(waitingPhrase('hinglish'), WAITING_PHRASES.hinglish)
  assert.equal(waitingPhrase('ml'), WAITING_PHRASES.ml)
  assert.equal(waitingPhrase('ml-IN'), WAITING_PHRASES.ml)
})

test('kbWaiting aborts in-flight synthesis, prevents delayed playback, and isolates TTS errors', async () => {
  const player = makeAudioMock()
  let activeTurn = '1'
  let resolveSynth
  let capturedSignal
  let synthCalls = 0

  const waiting = createKbWaitingController({
    isOffline: () => false,
    getAudio: () => player,
    synthesizeSpeech: async (_phrase, _locale, signal) => {
      synthCalls += 1
      capturedSignal = signal
      return new Promise((resolve, reject) => {
        resolveSynth = resolve
        signal.addEventListener('abort', () => reject(new Error('aborted')), { once: true })
      })
    },
    isTurnActive: (turnId) => activeTurn === turnId,
  })

  const first = waiting.startWaiting({ turnId: '1', language: 'en', locale: 'en-IN' })
  // Duplicate call for same turn is ignored
  await waiting.startWaiting({ turnId: '1', language: 'en', locale: 'en-IN' })
  assert.equal(synthCalls, 1)

  // Final response arrives while waiting TTS is still synthesizing
  activeTurn = null
  waiting.cancel()
  assert.equal(capturedSignal.aborted, true)
  resolveSynth?.('data:audio/wav;base64,WAIT')
  await first
  assert.equal(player.events.some((e) => e.startsWith('play:')), false)

  // Waiting TTS failure does not reject or throw
  activeTurn = '2'
  const failingWaiting = createKbWaitingController({
    isOffline: () => false,
    getAudio: () => player,
    synthesizeSpeech: async () => { throw new Error('Sarvam TTS 503') },
    isTurnActive: (turnId) => activeTurn === turnId,
  })
  await assert.doesNotReject(() => failingWaiting.startWaiting({ turnId: '2', language: 'hi', locale: 'hi-IN' }))
  assert.equal(failingWaiting.isPlaying(), false)
})

test('integration: kb_processing_started plays waiting audio then stops cleanly when agent_response arrives', async () => {
  const wsEnv = installMockWebSocket()
  const player = makeAudioMock()
  let activeTurnId = '1'
  const playedSequence = []

  const waiting = createKbWaitingController({
    isOffline: () => false,
    getAudio: () => player,
    synthesizeSpeech: async (phrase, locale) => {
      playedSequence.push(`synth-wait:${locale}:${phrase}`)
      return 'data:audio/wav;base64,WAITING'
    },
    isTurnActive: (turnId) => activeTurnId === turnId,
  })

  try {
    const client = openConversation('ws://localhost:8000', 'CS-INT', {
      onKbProcessingStarted(ev) {
        void waiting.startWaiting({
          turnId: ev.turn_id,
          language: ev.response_language,
          locale: responseLocale(ev.response_language, 'en-IN'),
        })
      },
    })
    const socket = wsEnv.sockets[0]
    socket.emit('message', {
      data: JSON.stringify({
        event: 'agent_response',
        schema_version: 1,
        message_id: 'm-init',
        call_session_id: 'CS-INT',
        turn_id: 'initial',
        occurred_at: '2026-12-20T06:00:00Z',
        spoken_response: 'Hello',
        response_language: 'en',
        decision: 'greeting',
        response_type: 'greeting',
      }),
    })
    await client.greeting

    const pending = client.send(createTranscriptEvent({
      callSessionId: 'CS-INT', turnId: 1, transcript: 'What is AU Royale?', confidence: 0.96, language: 'en-IN', bargeIn: false,
    }))

    // Section B emits kb_processing_started
    socket.emit('message', {
      data: JSON.stringify({
        event: 'kb_processing_started',
        schema_version: 1,
        message_id: 'm-prog',
        call_session_id: 'CS-INT',
        turn_id: '1',
        occurred_at: '2026-12-20T06:00:01Z',
        response_language: 'en',
      }),
    })
    await new Promise((r) => setTimeout(r, 0))
    assert.ok(player.events.includes('play:data:audio/wav;base64,WAITING'))

    // Section B emits final agent_response
    socket.emit('message', {
      data: JSON.stringify({
        event: 'agent_response',
        schema_version: 1,
        message_id: 'm-final',
        call_session_id: 'CS-INT',
        turn_id: '1',
        occurred_at: '2026-12-20T06:00:03Z',
        spoken_response: 'AU Royale is a priority savings account.',
        response_language: 'en',
        decision: 'kb_query',
        response_type: 'kb_query',
      }),
    })
    const finalReply = await pending
    activeTurnId = null
    waiting.cancel()

    assert.equal(finalReply.spoken_response, 'AU Royale is a priority savings account.')
    assert.ok(player.events.includes('pause'))
    assert.equal(player.src, '')
    assert.equal(waiting.isPlaying(), false)
    assert.equal(playedSequence.length, 1)
    client.close()
  } finally {
    wsEnv.restore()
  }
})
