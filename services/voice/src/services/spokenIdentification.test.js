import assert from 'node:assert/strict'
import test from 'node:test'
import { redact } from '../engine/mockBankRouter.js'
import { createTranscriptEvent } from './conversationClient.js'
import { correctedBalanceTranscript, spokenAccountCorrection, spokenAccountSuffix, spokenCardSuffix, spokenMobileNumber } from './spokenIdentification.js'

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

test('spokenCardSuffix extracts four-digit card suffixes only while awaitingCardSelection', () => {
  for (const accepted of [
    '4821',
    '4 8 2 1',
    '4821.',
    'four eight two one',
    'The last four digits are 4821',
    'My credit card 4821',
    'credit card ending in 4821',
    '४८२१',
  ]) {
    assert.equal(spokenCardSuffix(accepted, true), '4821', accepted)
    assert.equal(spokenCardSuffix(accepted, false), null, accepted)
  }

  for (const rejected of [
    'PIN 4821',
    'TPIN 4821',
    'OTP 1234',
    'CVV 123',
    'card number 4111222233334821',
    '4111222233334821',
    '4821 or 0106',
    'four eight two one zero',
  ]) {
    assert.equal(spokenCardSuffix(rejected, true), null, rejected)
  }
})

test('card-selection state activates only for card_selection_required and keeps raw digits out of UI packet', () => {
  const isCardSelectionPrompt = (reply) => reply.response_type === 'card_selection_required'

  assert.equal(isCardSelectionPrompt({ response_type: 'card_selection_required' }), true)
  assert.equal(isCardSelectionPrompt({ response_type: 'missing_information' }), false)
  assert.equal(isCardSelectionPrompt({ response_type: 'account_selection_required' }), false)
  assert.equal(isCardSelectionPrompt({ response_type: 'verification_required' }), false)

  for (const rawTranscript of ['4821', 'four eight two one']) {
    const uiPacket = createTranscriptEvent({
      callSessionId: 'CS-CARD-1',
      turnId: 2,
      transcript: redact(rawTranscript),
      confidence: 0.96,
      language: 'en-IN',
      bargeIn: false,
    })
    assert.equal(uiPacket.transcript, '[REDACTED]')

    const suffix = spokenCardSuffix(rawTranscript, true)
    assert.equal(suffix, '4821')
    const outgoingPacket = suffix ? { ...uiPacket, transcript: suffix } : uiPacket
    assert.equal(outgoingPacket.event, 'user_transcript')
    assert.equal(outgoingPacket.transcript, '4821')
  }
})

test('leaves cancellation with a mobile number for conversation handling', () => {
  assert.equal(spokenMobileNumber('Cancel the request, my mobile is 7107420369.', true), null)
  assert.equal(spokenMobileNumber("I don't want to share my number 7107420369", true), null)
  assert.equal(spokenCardSuffix('Cancel, card ending 3257', true), null)
  for (const text of [
    'Cancel, account ending 0001',
    'Do not show account ending 0001',
    'Don’t check account ending 0001',
    'Never mind, account 0002',
  ]) assert.equal(spokenAccountSuffix(text, true), null, text)
  assert.equal(spokenAccountSuffix('Account ending 0002', true), '0002')
  assert.equal(spokenAccountSuffix("I don't know the type, account ending 0002", true), '0002')
  assert.equal(spokenAccountSuffix('नहीं, मेरा मतलब 0002 है', true), '0002')
  assert.equal(spokenAccountSuffix('My OTP is 0002', true), null)
})

test('selects only the corrected suffix in the AU mid-conversation example', () => {
  const question = 'Tell me the balance in the account ending in 4521. Sorry, I meant 4512.'
  assert.equal(spokenAccountCorrection(question, true), '4512')
  assert.equal(spokenAccountSuffix(question, true), '4512')
  const masked = redact(question)
  assert.equal(masked, 'Tell me the balance in the account ending in [REDACTED]. Sorry, I meant [REDACTED].')
  assert.equal(correctedBalanceTranscript(question, masked, true), 'Tell me the balance in the account ending in [REDACTED]. Sorry, I meant 4512.')
  assert.equal(correctedBalanceTranscript(question, masked, false), null)
  assert.equal(spokenAccountCorrection(question, false), null)
  assert.equal(spokenAccountCorrection('Account ending in 4521. My PIN is 4512.', true), null)
  assert.equal(spokenAccountCorrection('Account ending in 4521 or 4512.', true), null)
})
