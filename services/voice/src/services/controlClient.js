const sessionPath = (id) => 'sessions/' + encodeURIComponent(id)

async function request(path, method, body) {
  const response = await fetch('./api/control/' + path, {
    method,
    headers: body ? { 'Content-Type': 'application/json' } : undefined,
    body: body ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(10_000),
    keepalive: method === 'DELETE',
  })
  if (!response.ok) throw new Error('Control request failed (HTTP ' + response.status + ').')
  if (response.status === 204) return
  const result = await response.json()
  if (result.call_session_id !== body.call_session_id ||
      !['L0', 'L1', 'L2', 'L3'].includes(result.auth_level) ||
      !Number.isInteger(result.attempts_left) || result.attempts_left < 0 ||
      typeof result.verification_locked !== 'boolean') {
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
  return request(sessionPath(id), 'DELETE')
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
