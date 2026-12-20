export const WAITING_PHRASES = Object.freeze({
  en: 'Just a minute, please. Let me check that for you.',
  hi: 'एक मिनट रुकिए, मैं आपके लिए यह जानकारी जांचती हूँ।',
  hinglish: 'Ek minute rukiye, main aapke liye yeh check karti hoon.',
  ml: 'ഒരു നിമിഷം ദയവായി, ഞാൻ അത് പരിശോധിക്കാം.',
})

export function waitingPhrase(language) {
  const normalized = typeof language === 'string' ? language.trim().toLowerCase() : 'en'
  if (normalized in WAITING_PHRASES) return WAITING_PHRASES[normalized]
  const base = normalized.split('-')[0]
  return WAITING_PHRASES[base] ?? WAITING_PHRASES.en
}

export function createKbWaitingController({
  isOffline,
  getAudio,
  synthesizeSpeech,
  getSpeechSynthesis = () => globalThis.window?.speechSynthesis,
  isTurnActive,
}) {
  let active = null
  let lastWaitingTurnId = null

  function cleanupAudio(player) {
    if (!player) return
    player.pause?.()
    player.onplaying = null
    player.onended = null
    player.onerror = null
    player.removeAttribute?.('src')
    player.load?.()
  }

  function clearActive(token) {
    if (active !== token) return
    active = null
  }

  function cancel(turnId = null) {
    if (turnId === null || lastWaitingTurnId === turnId) {
      lastWaitingTurnId = null
    }
    const token = active
    if (!token) return
    active = null
    token.controller.abort()
    cleanupAudio(getAudio?.())
    if (token.utterance) {
      getSpeechSynthesis()?.cancel?.()
    }
  }

  function reset() {
    lastWaitingTurnId = null
    cancel(null)
  }

  async function startWaiting({ turnId, language, locale }) {
    if (!turnId || !isTurnActive(turnId) || lastWaitingTurnId === turnId) return
    cancel(null)
    lastWaitingTurnId = turnId
    const token = { turnId, controller: new AbortController(), utterance: null }
    active = token
    const phrase = waitingPhrase(language)

    if (isOffline?.()) {
      const synth = getSpeechSynthesis()
      const voices = synth?.getVoices?.() ?? []
      const voice = voices.find((item) =>
        item.localService && item.lang?.startsWith((locale || 'en-IN').slice(0, 2)))
      if (!voice || typeof globalThis.SpeechSynthesisUtterance !== 'function') {
        clearActive(token)
        return
      }
      const utterance = new globalThis.SpeechSynthesisUtterance(phrase)
      utterance.voice = voice
      utterance.lang = locale
      utterance.onend = () => clearActive(token)
      utterance.onerror = () => clearActive(token)
      token.utterance = utterance
      synth.speak(utterance)
      return
    }

    try {
      const source = await synthesizeSpeech(phrase, locale, token.controller.signal)
      if (active !== token || token.controller.signal.aborted || !isTurnActive(turnId)) {
        clearActive(token)
        return
      }
      const player = getAudio?.()
      if (!player) {
        clearActive(token)
        return
      }
      player.onended = () => {
        if (active === token) {
          cleanupAudio(player)
          clearActive(token)
        }
      }
      player.onerror = () => {
        if (active === token) {
          cleanupAudio(player)
          clearActive(token)
        }
      }
      player.src = source
      await player.play()
    } catch {
      if (active === token) {
        cleanupAudio(getAudio?.())
        clearActive(token)
      }
    }
  }

  return {
    startWaiting,
    cancel,
    reset,
    isPlaying: () => active !== null,
  }
}
