import assert from 'node:assert/strict'
import test from 'node:test'
import { normalizeSpeech } from './normalizeSpeech.js'

test('keeps lakh and crore attached to scaled rupee amounts', () => {
  assert.equal(normalizeSpeech('FDs below ₹3 crore.', 'en-IN'), 'FDs below three crore rupees.')
  assert.equal(normalizeSpeech('Deposit ₹1.5 lakh.', 'en-IN'), 'Deposit one point five lakh rupees.')
  assert.equal(normalizeSpeech('₹1.05 crore', 'en-IN'), 'one point zero five crore rupees')
  assert.equal(normalizeSpeech('₹1.5 lakh और ₹3 crore', 'hi-IN'), '1.5 लाख रुपये और 3 करोड़ रुपये')
})

test('handles Rs and Rs. while retaining ordinary rupee and paise readings', () => {
  assert.equal(normalizeSpeech('Rs 3 crore and Rs.1.5 lakh', 'en-IN'), 'three crore rupees and one point five lakh rupees')
  assert.equal(normalizeSpeech('Rs. 12.50, INR 1.01', 'en-IN'), 'twelve rupees and fifty paise, one rupee and one paisa')
  assert.equal(normalizeSpeech('₹1,42,850.00 at 7.25%. Card XXXX-4512.', 'en-IN'),
    'one lakh forty two thousand eight hundred fifty rupees at seven point two five percent. Card XXXX-4512.')
})
