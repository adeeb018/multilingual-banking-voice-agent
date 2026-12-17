import assert from 'node:assert/strict'
import test from 'node:test'
import { canOpenControlKeypad, requestsVerification } from './verificationPrompt.js'

test('request-driven keypad waits for the explicit Section B reply', () => {
  const control = { identified: true }
  assert.equal(requestsVerification({ response_type: 'personal_banking_query' }), false)
  assert.equal(canOpenControlKeypad(control, true, false), false)
  assert.equal(requestsVerification({ response_type: 'verification_required' }), true)
  assert.equal(canOpenControlKeypad(control, true, true), true)
})

test('request-driven keypad handles newly identified callers and terminal verification states', () => {
  assert.equal(canOpenControlKeypad({ identified: false }, true, true), true)
  for (const state of [{ verified: true }, { locked: true }, { unavailable: true }, null]) {
    assert.equal(canOpenControlKeypad(state, true, true), false)
  }
  assert.equal(canOpenControlKeypad({ identified: true }, false, false), true)
})
