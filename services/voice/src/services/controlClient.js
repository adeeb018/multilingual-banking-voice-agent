const sessionPath = (id) => 'sessions/' + encodeURIComponent(id)

async function send(path, method, body) {
  const response = await fetch('./api/control/' + path, {
    method,
    headers: body ? { 'Content-Type': 'application/json' } : undefined,
    body: body ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(10_000),
    keepalive: method === 'DELETE',
  })
  if (!response.ok) throw new Error('Control request failed (HTTP ' + response.status + ').')
  if (response.status === 204) return
  return response.json()
}

function validStatus(result, callSessionId) {
  return result.call_session_id === callSessionId &&
    ['L0', 'L1', 'L2', 'L3'].includes(result.auth_level) &&
    Number.isInteger(result.attempts_left) && result.attempts_left >= 0 &&
    typeof result.verification_locked === 'boolean'
}

async function request(path, method, body) {
  const result = await send(path, method, body)
  if (!result) return
  if (!validStatus(result, body.call_session_id)) {
    throw new Error('Control returned an invalid verification status.')
  }
  return result
}

export function startControlSession(id, callerId) {
  return request('sessions', 'POST', {
    call_session_id: id,
    channel: 'phone',
    ...(callerId ? { caller_id: callerId } : {}),
  })
}

export function endControlSession(id) {
  return send(sessionPath(id), 'DELETE')
}

export async function getControlSession(id) {
  const result = await send(sessionPath(id), 'GET')
  if (!validStatus(result, id) || typeof result.identified !== 'boolean') {
    throw new Error('Control returned an invalid session status.')
  }
  return result
}

export async function getControlSnapshot(id) {
  const result = await send(sessionPath(id) + '/snapshot', 'GET')
  if (!validStatus(result, id) || typeof result.identified !== 'boolean') {
    throw new Error('Control returned an invalid customer snapshot.')
  }
  return result
}

export function verifyControlPin(id, turnId, digits) {
  return request('dtmf', 'POST', {
    event: 'dtmf',
    schema_version: 1,
    message_id: crypto.randomUUID(),
    call_session_id: id,
    turn_id: String(turnId),
    occurred_at: new Date().toISOString(),
    purpose: 'tpin_entry',
    digits,
    complete: true,
  })
}
