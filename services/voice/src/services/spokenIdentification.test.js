import assert from 'node:assert/strict'
import test from 'node:test'
import { spokenMobileNumber } from './spokenIdentification.js'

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
