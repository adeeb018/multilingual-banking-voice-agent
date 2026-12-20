export const samples = [
  ['English', 'What are your FD rates?', 'en-IN'],
  ['Hinglish', 'Mera account balance batao', 'hi-IN'],
  ['Hindi', 'मेरा डेबिट कार्ड ब्लॉक करो', 'hi-IN'],
  ['Kannada', 'ಬ್ಯಾಂಕ್ ಶಾಖೆಯ ಸಮಯ ಏನು?', 'kn-IN'],
  ['Tamil', 'ATM பயன்பாட்டை நிறுத்துங்கள்', 'ta-IN'],
]
export const shortcuts = [
  ['Block card', 'Block my debit card'], ['Disable ATM', 'Turn off ATM usage'],
  ['Disable ECOM', 'Turn off ECOM usage'], ['Yes', 'Yes'], ['Haan', 'Haan'],
  ['No', 'No'], ['Yes · 78%', 'Yes', .78], ['Unclear · 58%', 'Balance', .58],
]
export const initialBank = () => ({
  auth_level: 'L0', card_status: 'ACTIVE', channels: { ATM: true, POS: true, ECOM: true },
  after_pin: null, pending: null, transfer: null, profile: null,
})

export function demoProfile(state) {
  const blocked = state.card_status === 'BLOCKED'
  return {
    masked_mobile: '71XXXXXX69',
    total_balance: '1386108',
    accounts: [
      { account_type: 'Digital', masked_account_no: 'XXXXXX0001', balance: '946213' },
      { account_type: 'Digital', masked_account_no: 'XXXXXX0002', balance: '439895' },
    ],
    cards: [
      {
        card_type: 'debit', variant: 'RuPay Platinum', last4: '3257',
        status: blocked ? 'blocked' : 'active',
        controls: { ECOM: state.channels.ECOM, POS: state.channels.POS, ATM: state.channels.ATM },
      },
      {
        card_type: 'credit', variant: 'Zenith+', last4: '0106', status: 'active',
        credit_limit: '200000', outstanding: '110785', available_limit: '89215',
        bill_date: '2026-05-23', due_date: '2026-12-15',
      },
    ],
    fds: [{ amount: '2337433', interest_rate: '6.62', maturity_date: '2028-05-14' }],
    loans: [{ outstanding: '246493', emi_amount: '9164', emis_paid: 15, emis_left: 37, next_emi_date: '2027-09-09' }],
  }
}

const cardSuffixCue = /\bcard\s+(?:(?:block|ब्लॉक)\s+(?:करो|करें|kar\s+do)\s+)?(?:ending(?:\s+(?:in|with))?|last\s+(?:four|4)(?:\s+digits?)?(?:\s+(?:is|are))?|(?:जो\s+)?end\s+हो\s+रहा\s+है)[\s,:-]*$/iu
const englishDigits = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine']

function redactNumber(match, offset, transcript) {
  if (!cardSuffixCue.test(transcript.slice(0, offset))) return '[REDACTED]'
  const numeric = match.replace(/[\s.,-]+/g, '')
    .replace(/[०-९]/g, (digit) => String(digit.charCodeAt(0) - '०'.charCodeAt(0)))
  if (/^[0-9]{4}$/.test(numeric)) return numeric
  const words = match.toLowerCase().split(/[\s,-]+/)
  if (words.length !== 4 || words.some((word) => !englishDigits.includes(word))) return '[REDACTED]'
  return words.map((word) => englishDigits.indexOf(word)).join('')
}

export function redact(value) {
  return value
    .replace(/\b(cvv|cvc)\b([\s,:-]*(?:(?:is|hai|है|ആണ്)[\s,:-]*)?)(?:\p{Nd}[\s-]*){2}\p{Nd}(?![\s.,-]*\p{Nd})/giu, '$1$2[REDACTED]')
    .replace(/(?:\p{Nd}[\s.,-]*){3}\p{Nd}(?:[\s.,-]*\p{Nd})*/gu, redactNumber)
    .replace(/(?<!\p{L})(?:(?:one|two|three|four|five|six|seven|eight|nine|zero|ek|do|teen|char|chaar|paanch|che|saat|aath|nau|एक|दो|तीन|चार|पाँच|छह|सात|आठ|नौ|ಶೂನ್ಯ|ಒಂದು|ಎರಡು|ಮೂರು|ನಾಲ್ಕು|ஒன்று|இரண்டு|மூன்று|நான்கு)[\s,-]+){3,}(?:one|two|three|four|five|six|seven|eight|nine|zero|ek|do|teen|char|chaar|paanch|che|saat|aath|nau|एक|दो|तीन|चार|पाँच|छह|सात|आठ|नौ|ಶೂನ್ಯ|ಒಂದು|ಎರಡು|ಮೂರು|ನಾಲ್ಕು|ஒன்று|இரண்டு|மூன்று|நான்கு)(?!\p{L})/giu, redactNumber)
    .replace(/\bcard\s+(?:जो\s+)?end\s+हो\s+रहा\s+है[\s,:-]*(\d{4})(?![\s.,-]*\d)/giu, 'card ending in $1')
}

const reply = (state, action, text) => ({ state, action, text })
const pinPrompt = 'Please enter your four-digit T-PIN on the keypad.'
const verified = (state) => ['L2', 'L3'].includes(state.auth_level)
function stage(state, intent, now) {
  if (intent.kind === 'balance') return reply(state, 'BALANCE', 'Your available balance is ₹13,86,108.00. Your debit card ends in 3257.')
  if (state.card_status === 'BLOCKED') return reply(state, 'ALREADY_BLOCKED', 'Your demo debit card is already blocked.')
  if (intent.kind === 'channel' && !state.channels[intent.channel]) return reply(state, 'ALREADY_OFF', intent.channel + ' usage is already off.')
  const block = intent.kind === 'block'
  const phase = block ? 'PREPARE' : 'PUSH_APPROVAL'
  const pending = { ...intent, phase, confirmation_token: 'ACT-9081', expires_at: now + 60_000 }
  return reply({ ...state, pending }, phase, block
    ? 'Please say Yes or Haan within 60 seconds to confirm blocking your demo card.'
    : 'Say Yes or Haan to confirm, then approve the channel change in the simulated mobile app.')
}

function detect(text) {
  if (/balance|बैलेंस|शेष|ಬ್ಯಾಲೆನ್ಸ್|இருப்பு/iu.test(text)) return { kind: 'balance' }
  if (/block|ब्लॉक|ಅವರೋಧ|ಬ್ಲಾಕ್|முடக்கு/iu.test(text) && /card|कार्ड|ಕಾರ್ಡ್|அட்டை/iu.test(text)) return { kind: 'block' }
  const channel = /e[ -]?com/i.test(text) ? 'ECOM' : /atm|एटीएम/i.test(text) ? 'ATM' : null
  return channel && /off|disable|stop|band|बंद|ನಿಲ್ಲಿಸಿ|நிறுத்து|முடக்கு/iu.test(text) ? { kind: 'channel', channel } : null
}

export function route(state, event, now = Date.now()) {
  const result = routeTurn(state, event, now)
  if (!result || !verified(result.state)) return result
  return { ...result, state: { ...result.state, profile: demoProfile(result.state) } }
}

function routeTurn(state, event, now) {
  const pending = state.pending
  if (pending && now >= pending.expires_at) return reply({ ...state, pending: null }, 'EXPIRED', 'The approval window expired. Please request the action again.')
  if (event.type === 'tick') return null
  if (event.type === 'pin') {
    if (!state.after_pin) return null
    if (!event.verified) return reply(state, 'PIN_REJECTED', 'That T-PIN did not match. Please try the keypad again.')
    return stage({ ...state, auth_level: 'L2', after_pin: null }, state.after_pin, now)
  }
  if (event.type === 'push') {
    if (pending?.phase !== 'PUSH_APPROVAL') return null
    if (!event.approved) return reply({ ...state, pending: null }, 'PUSH_DENIED', 'The app declined the channel change.')
    if (!pending.confirmed || !verified(state)) return null
    return reply({ ...state, auth_level: 'L3', pending: null, channels: { ...state.channels, [pending.channel]: false } },
      'EXECUTE', pending.channel + ' usage is now off on your demo card.')
  }

  const text = event.transcript.trim()
  const hindi = event.language_code === 'hi-IN'
  if (!text || !(event.stt_confidence >= .70)) return reply(state, 'CLARIFY', hindi ? 'कृपया थोड़ा साफ़ बोलकर फिर से बताइए।' : 'Please repeat that clearly.')
  if (/^(no|nahin|nahi|cancel|नहीं|रद्द)[.!।\s]*$/iu.test(text) && (pending || state.after_pin)) {
    return reply({ ...state, pending: null, after_pin: null }, 'CANCEL', 'I cancelled the pending request.')
  }
  if (pending) {
    if (!/^(yes|haan|han|हाँ|हां|ಹೌದು|ஆம்)[.!।\s]*$/iu.test(text)) {
      return reply(state, 'AWAIT_CONFIRMATION', pending.confirmed ? 'Please respond to the approval in the mobile app.' : 'Please say Yes or Haan to confirm, or No to cancel.')
    }
    if (!(event.stt_confidence >= .85)) return reply(state, 'CLARIFY', 'Please repeat your confirmation clearly. The request is still pending.')
    if (pending.kind === 'channel') return reply({ ...state, pending: { ...pending, confirmed: true } }, 'AWAIT_PUSH', 'Voice confirmation received. Please approve the request in the mobile app.')
    if (!verified(state)) return reply({ ...state, pending: null }, 'AUTH_REQUIRED', pinPrompt)
    return reply({
      ...state, pending: null, card_status: 'BLOCKED', channels: { ...state.channels, ATM: false, ECOM: false },
      transfer: { queue: 'Fraud & Disputes', reason: 'Confirmed demo debit card block', card: 'XXXX-3257' },
    }, 'EXECUTE', 'Your demo debit card is now blocked. I’m connecting you with Fraud & Disputes.')
  }

  if (state.after_pin) return reply(state, 'REQUEST_PIN', pinPrompt)
  const intent = detect(text)
  if (intent) {
    if (verified(state)) return stage(state, intent, now)
    return reply({ ...state, auth_level: 'L1', after_pin: intent }, 'REQUEST_PIN', pinPrompt)
  }
  if (/\bfd\b|fixed deposit|एफडी|एफ डी|ನಿಶ್ಚಿತ ಠೇವಣಿ|வைப்பு/iu.test(text))
    return reply(state, 'PUBLIC_FAQ', hindi ? 'Demo FD की 12 महीने की दर सालाना 7 प्रतिशत है।' : 'The demo 12-month FD rate is 7 percent per year.')
  if (/branch|timing|शाखा|ಶಾಖೆ|கிளை/iu.test(text))
    return reply(state, 'PUBLIC_FAQ', hindi ? 'Demo शाखा सोमवार से शुक्रवार सुबह 10 से शाम 4 बजे तक खुलती है।' : 'Demo branches are open Monday to Friday, 10 AM to 4 PM.')
  if (/emi|ईएमआई|ಕಂತು|தவணை/iu.test(text))
    return reply(state, 'PUBLIC_FAQ', hindi ? 'Demo loan की EMI हर महीने की पाँच तारीख को देय है।' : 'Demo loan EMIs are due on the fifth of each month.')
  return reply(state, 'CLARIFY', 'I can help with FD rates, branch hours, EMI rules, balances, and card controls. What would you like to do?')
}
