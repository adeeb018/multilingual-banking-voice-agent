const credentialWords = /\b(?:t[ -]?pin|pin|otp|cvv|passcode|password|card)\b|पिन|ओटीपी|सीवीवी|पासवर्ड|कार्ड/iu
const accountCredentialWords = /\b(?:t[ -]?pin|pin|otp|cvv|passcode|password|card|account\s*(?:number|no\.?))\b|पिन|ओटीपी|सीवीवी|पासवर्ड|कार्ड|खाता\s*(?:नंबर|संख्या)|അക്കൗണ്ട്\s*നമ്പർ/iu
const cardCredentialWords = /\b(?:t[ -]?pin|pin|otp|cvv|passcode|password|card\s*(?:number|no\.?)|account\s*(?:number|no\.?))\b|पिन|ओटीपी|सीवीवी|पासवर्ड|कार्ड\s*(?:नंबर|संख्या)|खाता\s*(?:नंबर|संख्या)|കാർഡ്\s*നമ്പർ|അക്കൗണ്ട്\s*നമ്പർ/iu
const localDigitZeros = '०০੦୦௦೦൦'
const englishDigits = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine']
const spokenDigitRun = /(?<!\p{L})(?:(?:zero|one|two|three|four|five|six|seven|eight|nine)[\s,.-]+){3,}(?:zero|one|two|three|four|five|six|seven|eight|nine)(?!\p{L})/giu

function normalizeLocalDigits(text) {
  return text.replace(/[०-९০-৯੦-੯୦-୯௦-௯೦-೯൦-൯]/g, (digit) => {
    const code = digit.charCodeAt(0)
    const zero = [...localDigitZeros].find((candidate) =>
      code >= candidate.charCodeAt(0) && code <= candidate.charCodeAt(0) + 9)
    return String(code - zero.charCodeAt(0))
  })
}

export function spokenMobileNumber(transcript, awaitingMobile) {
  if (!awaitingMobile || credentialWords.test(transcript)) return null
  const normalized = normalizeLocalDigits(transcript)
  const groups = normalized.match(/\+?\p{Nd}(?:[\s.,-]*\p{Nd})*/gu) ?? []
  if (groups.length !== 1) return null

  const digits = groups[0].replace(/[+\s.,-]/g, '')
  if (/^(?:91|0)?[6-9][0-9]{9}$/.test(digits)) return digits.slice(-10)
  return null
}

function extractSpokenFourDigitSuffix(transcript, credentialPattern) {
  if (typeof transcript !== 'string') return null
  if (credentialPattern.test(transcript)) return null
  const normalized = normalizeLocalDigits(transcript)
  if (/\p{Nd}(?:[\s.,-]*\p{Nd}){4,}/u.test(normalized)) return null

  const groups = normalized.match(/\p{Nd}(?:[\s.,-]*\p{Nd})*/gu) ?? []
  if (groups.length > 1) return null
  if (groups.length === 1) {
    const digits = groups[0].replace(/[\s.,-]+/g, '')
    return /^[0-9]{4}$/.test(digits) ? digits : null
  }

  const spokenMatches = normalized.match(spokenDigitRun) ?? []
  if (spokenMatches.length !== 1) return null
  const words = spokenMatches[0].toLowerCase().split(/[\s,.-]+/).filter(Boolean)
  if (words.length !== 4 || words.some((word) => !englishDigits.includes(word))) return null
  return words.map((word) => String(englishDigits.indexOf(word))).join('')
}

export function spokenAccountSuffix(transcript, awaitingAccountSelection) {
  if (!awaitingAccountSelection) return null
  return extractSpokenFourDigitSuffix(transcript, accountCredentialWords)
}

export function spokenCardSuffix(transcript, awaitingCardSelection) {
  if (!awaitingCardSelection) return null
  return extractSpokenFourDigitSuffix(transcript, cardCredentialWords)
}
