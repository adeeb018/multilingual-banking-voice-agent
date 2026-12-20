import test from 'node:test'
import assert from 'node:assert/strict'
import { initialBank, redact, route, samples } from './mockBankRouter.js'

const speech = (transcript, confidence = .97, language_code = 'en-IN') =>
  ({ type: 'speech', transcript, stt_confidence: confidence, language_code })
const request = (text) => route(initialBank(), speech(text)).state
const pin = (state, now = 1000) => route(state, { type: 'pin', verified: true }, now)

test('public queries, low confidence, and keypad verification', () => {
  assert.equal(route(initialBank(), speech('FD rates')).action, 'PUBLIC_FAQ')
  assert.equal(route(initialBank(), speech('Branch timing', .69)).action, 'CLARIFY')
  assert.equal(route(initialBank(), speech('EMI rules', null)).action, 'CLARIFY')
  const state = request('What is my balance?')
  assert.equal(state.auth_level, 'L1')
  assert.equal(route(state, speech('1234')).action, 'REQUEST_PIN')
  assert.equal(route(state, { type: 'pin', verified: false }).action, 'PIN_REJECTED')
  const verified = pin(state)
  assert.equal(verified.state.auth_level, 'L2')
  assert.match(verified.text, /₹13,86,108\.00.*3257/)
  assert.equal(verified.state.profile.cards[0].last4, '3257')
  assert.equal(verified.state.profile.accounts[0].masked_account_no, 'XXXXXX0001')
})

test('card block commits only on an unexpired, high-confidence explicit confirmation', () => {
  const { state, action } = pin(request('Block my debit card'))
  assert.equal(action, 'PREPARE')
  assert.equal(state.pending.confirmation_token, 'ACT-9081')
  assert.equal(state.pending.expires_at, 61_000)
  assert.equal(state.card_status, 'ACTIVE')
  assert.equal(route(state, speech('Yes please'), 2000).action, 'AWAIT_CONFIRMATION')
  assert.equal(route(state, speech('Yes', .849), 2000).action, 'CLARIFY')
  assert.equal(route(state, speech('Yes'), 61_000).action, 'EXPIRED')
  assert.equal(route(state, { type: 'tick' }, 60_999), null)
  const blocked = route(state, speech('Haan', .85), 2000)
  assert.equal(blocked.action, 'EXECUTE')
  assert.equal(blocked.state.card_status, 'BLOCKED')
  assert.equal(blocked.state.transfer.queue, 'Fraud & Disputes')
  assert.equal(route(blocked.state, speech('Yes'), 3000).state.transfer, blocked.state.transfer)
})

test('channel change requires both voice confirmation and app approval', () => {
  const { state } = pin(request('Turn off ECOM usage'))
  const approve = { type: 'push', approved: true }
  assert.equal(route(state, approve, 2000), null)
  assert.equal(route(state, speech('Yes', .78), 2000).action, 'CLARIFY')
  const confirmed = route(state, speech('Yes'), 2000).state
  assert.equal(confirmed.channels.ECOM, true)
  assert.equal(route(confirmed, { ...approve, approved: false }, 3000).state.channels.ECOM, true)
  const executed = route(confirmed, approve, 3000)
  assert.equal(executed.state.auth_level, 'L3')
  assert.deepEqual(executed.state.channels, { ATM: true, POS: true, ECOM: false })
  assert.equal(executed.state.profile.cards[0].controls.ECOM, false)
})

test('every language sample routes and stored transcript redacts PIN-like sequences', () => {
  const actions = ['PUBLIC_FAQ', 'REQUEST_PIN', 'REQUEST_PIN', 'PUBLIC_FAQ', 'REQUEST_PIN']
  samples.forEach(([, transcript, lang], index) => {
    assert.equal(route(initialBank(), speech(transcript, .97, lang)).action, actions[index])
  })
  for (const secret of ['1234', '1 2 3 4', '१२३४', 'one two three four', 'एक दो तीन चार']) {
    assert.equal(redact('My PIN is ' + secret), 'My PIN is [REDACTED]')
  }
})

test('preserves explicitly stated card suffixes while masking other numbers', () => {
  assert.equal(redact('Debit card ending in 3257.'), 'Debit card ending in 3257.')
  assert.equal(redact('Debit card ending in three two five seven.'), 'Debit card ending in 3257.')
  assert.equal(redact('Debit card जो end हो रहा है, 3257.'), 'Debit card ending in 3257.')
  assert.equal(redact('Debit card ending in 3257 and my PIN is 4821.'), 'Debit card ending in 3257 and my PIN is [REDACTED].')
  assert.equal(redact('Debit card ending in 1234 5678 9012 3257.'), 'Debit card ending in [REDACTED].')
  assert.equal(redact('मेरा debit card block करो ending with 7787.'), 'मेरा debit card block करो ending with 7787.')
  assert.equal(redact('मेरा debit card block करो ending with ७७८७.'), 'मेरा debit card block करो ending with 7787.')
  assert.equal(redact('मेरा debit card block करो 7787.'), 'मेरा debit card block करो [REDACTED].')
  assert.equal(redact('Debit card block karo, PIN 7787.'), 'Debit card block karo, PIN [REDACTED].')
  assert.equal(redact('3257'), '[REDACTED]')
})

test('redacts three-digit CVV/CVC labels while preserving ordinary three-digit numbers', () => {
  assert.equal(redact('CVV 123'), 'CVV [REDACTED]')
  assert.equal(redact('CVC 456'), 'CVC [REDACTED]')
  assert.equal(redact('My CVV is 123.'), 'My CVV is [REDACTED].')
  assert.equal(redact('FD for 180 days'), 'FD for 180 days')
  assert.equal(redact('500 rupees'), '500 rupees')
  assert.equal(redact('123'), '123')
})
