const timeoutMs = 30_000
const kbExtendedTimeoutMs = 60_000

export function createTranscriptEvent({ callSessionId, turnId, transcript, confidence, language, bargeIn }) {
  return {
    event: 'user_transcript',
    schema_version: 1,
    message_id: crypto.randomUUID(),
    call_session_id: callSessionId,
    turn_id: String(turnId),
    occurred_at: new Date().toISOString(),
    transcript,
    stt_confidence: confidence,
    detected_language: language,
    barge_in: bargeIn,
  }
}

export function createVerificationResultEvent({
  callSessionId, turnId, verified, authLevel, attemptsLeft, verificationLocked, reason,
}) {
  return {
    event: 'verification_result',
    schema_version: 1,
    message_id: crypto.randomUUID(),
    call_session_id: callSessionId,
    turn_id: String(turnId),
    occurred_at: new Date().toISOString(),
    verified,
    auth_level: authLevel,
    attempts_left: attemptsLeft,
    verification_locked: verificationLocked,
    reason: reason ?? null,
  }
}

export function openConversation(baseUrl, sessionId, options = {}) {
  const { onKbProcessingStarted } = options
  const url = new URL(baseUrl)
  if (!['ws:', 'wss:'].includes(url.protocol)) throw new Error('The conversation URL must start with ws:// or wss://.')
  url.pathname = url.pathname.replace(/\/$/, '') + '/ws/call/' + encodeURIComponent(sessionId)
  const socket = new WebSocket(url)
  let pending

  function settle(error, reply) {
    const request = pending
    if (!request) return
    pending = null
    clearTimeout(request.timer)
    if (error) request.reject(error)
    else request.resolve(reply)
  }

  function scheduleTimeout(request, durationMs) {
    clearTimeout(request.timer)
    request.timer = setTimeout(() => {
      if (pending !== request) return
      settle(new Error('Section B timed out. End the call and reconnect.'))
      socket.close()
    }, durationMs)
  }

  function waitFor(turnId) {
    return new Promise((resolve, reject) => {
      const request = { turnId, timer: null, kbProgressSeen: false, resolve, reject }
      pending = request
      scheduleTimeout(request, timeoutMs)
    })
  }

  socket.addEventListener('message', ({ data }) => {
    let reply
    try { reply = JSON.parse(data) } catch { settle(new Error('Section B sent invalid JSON.')); return }
    if (reply?.event === 'error') {
      settle(new Error(typeof reply.detail === 'string' ? reply.detail : 'Section B rejected the turn.'))
      return
    }
    if (reply?.event === 'kb_processing_started') {
      if (!pending || reply.call_session_id !== sessionId || reply.turn_id !== pending.turnId || pending.kbProgressSeen) {
        return
      }
      pending.kbProgressSeen = true
      scheduleTimeout(pending, kbExtendedTimeoutMs)
      try {
        onKbProcessingStarted?.(reply)
      } catch {
        // Notification callback errors must never reject or disrupt the pending turn.
      }
      return
    }
    if (reply?.event !== 'agent_response' || reply.call_session_id !== sessionId ||
        reply.turn_id !== pending?.turnId) return
    if (typeof reply.spoken_response !== 'string' || !reply.spoken_response.trim()) {
      settle(new Error('Section B sent an empty reply.'))
      return
    }
    settle(null, reply)
  })
  socket.addEventListener('error', () => settle(new Error('Could not connect to Section B. Check that its WebSocket server is running.')))
  socket.addEventListener('close', () => settle(new Error('The Section B connection closed. Start a new call to reconnect.')))

  return {
    greeting: waitFor('initial'),
    send(packet) {
      if (socket.readyState !== WebSocket.OPEN) throw new Error('Section B is disconnected. End the call and reconnect.')
      if (pending) throw new Error('Section B is still processing the previous turn.')
      socket.send(JSON.stringify(packet))
      return waitFor(packet.turn_id)
    },
    close() {
      settle(new Error('Call ended.'))
      socket.close()
    },
  }
}

export function responseLocale(language, fallback) {
  if (language === 'hinglish') return 'hi-IN'
  if (/^[a-z]{2}$/.test(language)) return language + '-IN'
  return /^[a-z]{2}-[A-Z]{2}$/.test(language) ? language : fallback
}
