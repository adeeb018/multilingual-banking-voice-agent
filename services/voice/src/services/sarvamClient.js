import { normalizeSpeech } from './normalizeSpeech.js'
import { toSpeechWav } from './speechWav.js'

const terms = ['EMI', 'FD', 'debit card', 'block', 'T-PIN', 'balance', 'statement', 'AU Bank']

async function post(path, body, signal, json = false) {
  const headers = {}
  if (json) headers['Content-Type'] = 'application/json'
  let response
  try {
    response = await fetch('./api/sarvam/' + path, { method: 'POST', headers, body, signal })
  } catch (error) {
    if (signal.aborted) throw error
    throw new Error('Could not reach the local Sarvam proxy. Check that the voice server is running.')
  }
  if (response.status === 404) throw new Error('Sarvam is unavailable. Set SARVAM_API_KEY on the local voice server and restart it.')
  if (!response.ok) {
    const hint = { 400: 'Check the audio and model parameters.', 401: 'Check the API key.', 403: 'Check the API key and model access.', 429: 'Check your credits and rate limit.' }
    const payload = await response.json().catch(() => null)
    const message = payload?.error?.message ?? payload?.message ?? payload?.detail
    const requestId = payload?.request_id ?? response.headers.get('x-request-id')
    const safe = (value) => typeof value === 'string'
      ? value.replace(/\s+/g, ' ').trim().slice(0, 300)
      : ''
    const detail = safe(message) || hint[response.status] || 'Try again.'
    const reference = safe(requestId)
    throw new Error(`Sarvam ${path} returned HTTP ${response.status}. ${detail}${reference ? ' (Request ID: ' + reference + ')' : ''}`)
  }
  if (!response.headers.get('content-type')?.includes('application/json')) {
    throw new Error('Sarvam is unavailable. Set SARVAM_API_KEY on the local voice server and restart it, or enable Offline Mock Mode.')
  }
  return response.json()
}

export async function transcribe(blob, signal) {
  const form = new FormData()
  form.append('file', await toSpeechWav(blob), 'turn.wav')
  form.append('model', 'saaras:v4')
  form.append('mode', 'codemix')
  form.append('keyterms', JSON.stringify(terms))
  const body = await post('speech-to-text', form, signal)
  return {
    transcript: typeof body.transcript === 'string' ? body.transcript : '',
    language_code: body.language_code || 'hi-IN',
    stt_confidence: Number.isFinite(body.language_probability) ? body.language_probability : null,
  }
}

export async function synthesize(text, language, signal) {
  const body = await post('text-to-speech', JSON.stringify({
    text: normalizeSpeech(text, language || 'hi-IN'), target_language_code: language || 'hi-IN', model: 'bulbul:v4-flash',
    speaker: 'simran_en_customer', pace: 1.05,
  }), signal, true)
  const audio = body.audios?.[0]
  if (typeof audio !== 'string' || !audio) throw new Error('Sarvam returned no playable audio.')
  return audio.startsWith('data:audio/wav;base64,') ? audio : 'data:audio/wav;base64,' + audio
}
