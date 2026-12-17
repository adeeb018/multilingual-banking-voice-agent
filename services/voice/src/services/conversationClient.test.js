import assert from 'node:assert/strict'
import test from 'node:test'
import { createVerificationResultEvent } from './conversationClient.js'

test('verification result event carries only the outcome, never the PIN', () => {
  const event = createVerificationResultEvent({
    callSessionId: 'CS-1', turnId: 7, verified: true, authLevel: 'L2',
    attemptsLeft: 3, verificationLocked: false, reason: null,
  })
  assert.equal(event.event, 'verification_result')
  assert.equal(event.schema_version, 1)
  assert.equal(event.call_session_id, 'CS-1')
  assert.equal(event.turn_id, '7')
  assert.equal(event.verified, true)
  assert.equal(event.auth_level, 'L2')
  assert.equal(event.attempts_left, 3)
  assert.equal(event.verification_locked, false)
  assert.equal(event.reason, null)
  assert.ok(typeof event.message_id === 'string' && event.message_id.length > 0)
  assert.doesNotThrow(() => new Date(event.occurred_at).toISOString())
  assert.ok(!('digits' in event) && !('tpin' in event))
})

test('a missing reason becomes null, and the turn id is a string', () => {
  const event = createVerificationResultEvent({
    callSessionId: 'CS-2', turnId: 12, verified: false, authLevel: 'L1',
    attemptsLeft: 2, verificationLocked: false,
  })
  assert.equal(event.reason, null)
  assert.equal(event.turn_id, '12')
})
