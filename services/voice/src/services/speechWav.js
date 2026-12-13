const sampleRate = 16_000

export async function toSpeechWav(recording) {
  let decoded
  try {
    const decoder = new OfflineAudioContext(1, 1, sampleRate)
    decoded = await decoder.decodeAudioData(await recording.arrayBuffer())
  } catch {
    throw new Error('The browser could not decode the microphone recording. Try recording again.')
  }
  if (decoded.duration > 30) throw new Error('Record a turn shorter than 30 seconds.')
  if (!decoded.length) throw new Error('The recording was empty. Speak before stopping the microphone.')

  const renderer = new OfflineAudioContext(1, Math.ceil(decoded.duration * sampleRate), sampleRate)
  const source = renderer.createBufferSource()
  source.buffer = decoded
  source.connect(renderer.destination)
  source.start()
  const mono = await renderer.startRendering()
  return encodePcmWav(mono.getChannelData(0))
}

export function encodePcmWav(samples) {
  const dataBytes = samples.length * 2
  const buffer = new ArrayBuffer(44 + dataBytes)
  const view = new DataView(buffer)
  for (const [offset, label] of [[0, 'RIFF'], [8, 'WAVE'], [12, 'fmt '], [36, 'data']]) {
    for (let i = 0; i < label.length; i++) view.setUint8(offset + i, label.charCodeAt(i))
  }
  view.setUint32(4, 36 + dataBytes, true)
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true)
  view.setUint16(22, 1, true)
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, sampleRate * 2, true)
  view.setUint16(32, 2, true)
  view.setUint16(34, 16, true)
  view.setUint32(40, dataBytes, true)
  samples.forEach((sample, i) => {
    const clipped = Math.max(-1, Math.min(1, sample))
    view.setInt16(44 + i * 2, Math.round(clipped * (clipped < 0 ? 32768 : 32767)), true)
  })
  return new Blob([buffer], { type: 'audio/wav' })
}
