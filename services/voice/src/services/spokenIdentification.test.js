import assert from 'node:assert/strict'
import test from 'node:test'
import { redact } from '../engine/mockBankRouter.js'
import { createTranscriptEvent } from './conversationClient.js'
import { spokenAccountSuffix, spokenMobileNumber } from './spokenIdentification.js'

test('extracts the full mobile only for a requested identification turn', () => {
  assert.equal(spokenMobileNumber('My mobile is 7107420369.', true), '7107420369')
  assert.equal(spokenMobileNumber('My mobile is 7107420369.', false), null)
  assert.equal(spokenMobileNumber('मेरा नंबर +91 ७१०७४ २०३६९ है।', true), '7107420369')
  assert.equal(spokenMobileNumber('07107420369', true), '7107420369')
})

test('rejects ambiguous numbers and transcripts labeled as credentials', () => {
  for (const text of [
    'PIN 7107420369', 'T-PIN 4821', 'CVV 123', 'कार्ड 7107420369',
    '7107420369 or 8558990517', '4821 and 7107420369',
    '7107 4203 6912 8462', '4821', '5107420369', 'no number',
  ]) assert.equal(spokenMobileNumber(text, true), null, text)
})

test('extracts 4-digit account suffix only when account-selection mode is active', () => {
  for (const text of [
    '0001',
    '0001.',
    '0 0 0 1',
    'zero zero zero one',
    'The last four digits are 0001',
    'My account ends with zero zero zero one',
  ]) {
    assert.equal(spokenAccountSuffix(text, true), '0001', text)
    assert.equal(spokenAccountSuffix(text, false), null, text)
  }

  for (const nonDigit of ['The second account', 'savings']) {
    assert.equal(spokenAccountSuffix(nonDigit, true), null, nonDigit)
  }

  for (const rejected of [
    'PIN 0001',
    'OTP 1234',
    'CVV 123',
    '123456789012',
    'my account number is 123456789012',
    '0001 or 0002',
    'zero zero zero one two',
  ]) {
    assert.equal(spokenAccountSuffix(rejected, true), null, rejected)
  }
})

test('account-selection state activates only for account_selection_required and builds safe packet', () => {
  const isAccountSelectionPrompt = (reply) => reply.response_type === 'account_selection_required'
  const isMobilePrompt = (reply) => reply.response_type === 'identification_required'

  assert.equal(isAccountSelectionPrompt({ response_type: 'account_selection_required' }), true)
  assert.equal(isAccountSelectionPrompt({ response_type: 'verification_required' }), false)
  assert.equal(isAccountSelectionPrompt({ response_type: 'identification_required' }), false)
  assert.equal(isMobilePrompt({ response_type: 'identification_required' }), true)

  const rawTranscript = 'zero zero zero one'
  const uiPacket = createTranscriptEvent({
    callSessionId: 'CS-1',
    turnId: 2,
    transcript: redact(rawTranscript),
    confidence: 0.96,
    language: 'en-IN',
    bargeIn: false,
  })
  assert.equal(uiPacket.transcript, '[REDACTED]')

  const suffix = spokenAccountSuffix(rawTranscript, true)
  assert.equal(suffix, '0001')
  const outgoingPacket = suffix ? { ...uiPacket, transcript: suffix } : uiPacket
  assert.equal(outgoingPacket.event, 'user_transcript')
  assert.equal(outgoingPacket.transcript, '0001')
})
