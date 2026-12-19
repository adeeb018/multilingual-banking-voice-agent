const credentialWords = /\b(?:t[ -]?pin|pin|otp|cvv|passcode|password|card)\b|पिन|ओटीपी|सीवीवी|पासवर्ड|कार्ड/iu
const localDigitZeros = '०০੦୦௦೦൦'

export function spokenMobileNumber(transcript, awaitingMobile) {
  if (!awaitingMobile || credentialWords.test(transcript)) return null
  const normalized = transcript.replace(/[०-९০-৯੦-੯୦-୯௦-௯೦-೯൦-൯]/g, (digit) => {
    const code = digit.charCodeAt(0)
    const zero = [...localDigitZeros].find((candidate) =>
      code >= candidate.charCodeAt(0) && code <= candidate.charCodeAt(0) + 9)
    return String(code - zero.charCodeAt(0))
  })
  const groups = normalized.match(/\+?\p{Nd}(?:[\s.,-]*\p{Nd})*/gu) ?? []
  if (groups.length !== 1) return null

  const digits = groups[0].replace(/[+\s.,-]/g, '')
  if (/^(?:91|0)?[6-9][0-9]{9}$/.test(digits)) return digits.slice(-10)
  return null
}
