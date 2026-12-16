const small = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine',
  'ten', 'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen']
const tens = ['', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety']
const scales = [[10_000_000, 'crore'], [100_000, 'lakh'], [1000, 'thousand'], [100, 'hundred']]

function indianNumber(value) {
  for (const [size, label] of scales) {
    if (value >= size) {
      const remainder = value % size
      const spoken = indianNumber(Math.floor(value / size)) + ' ' + label
      return remainder ? spoken + ' ' + indianNumber(remainder) : spoken
    }
  }
  if (value < 20) return small[value]
  const units = value % 10
  return tens[Math.floor(value / 10)] + (units ? ' ' + small[units] : '')
}

function spokenDecimal(fraction) {
  return fraction ? ' point ' + [...fraction].map((digit) => small[Number(digit)]).join(' ') : ''
}

export function normalizeSpeech(text, language) {
  const hindi = /^(hi(?:-|$)|hinglish$)/i.test(language)
  const english = /^en(?:-|$)/i.test(language)
  if (!hindi && !english) return text
  return text
    .replace(/(?:₹\s*|\bINR\s+|\bRs\.?\s*)(\d+(?:,\d+)*)(?:\.(\d+))?(?:\s*(lakh|crore)s?\b)?/gi, (match, whole, fraction, scale) => {
      const rupees = Number(whole.replaceAll(',', ''))
      if (!Number.isSafeInteger(rupees) || rupees >= 1_000_000_000) return match
      if (scale) {
        const unit = scale.toLowerCase()
        if (hindi) return rupees + (fraction ? '.' + fraction : '') + (unit === 'lakh' ? ' लाख रुपये' : ' करोड़ रुपये')
        return indianNumber(rupees) + spokenDecimal(fraction) + ' ' + unit + ' rupees'
      }
      if (fraction?.length > 2) return match
      const paise = Number((fraction || '').padEnd(2, '0'))
      if (hindi) return rupees + (rupees === 1 ? ' रुपया' : ' रुपये') + (paise ? ' और ' + paise + (paise === 1 ? ' पैसा' : ' पैसे') : '')
      return indianNumber(rupees) + (rupees === 1 ? ' rupee' : ' rupees') +
        (paise ? ' and ' + indianNumber(paise) + (paise === 1 ? ' paisa' : ' paise') : '')
    })
    .replace(/\b(\d{1,3})(?:\.(\d+))?\s*%/g, (_, whole, fraction) => {
      const number = whole + (fraction ? '.' + fraction : '')
      if (hindi) return number + ' प्रतिशत'
      return indianNumber(Number(whole)) + spokenDecimal(fraction) + ' percent'
    })
}
