export async function openCapture({ level, voice, quiet }) {
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder || !window.AudioContext) {
    throw new Error('Microphone capture needs a supported browser on localhost or HTTPS.')
  }
  const mimeType = ['audio/webm;codecs=opus', 'audio/webm', 'audio/wav'].find((type) => MediaRecorder.isTypeSupported(type))
  if (!mimeType) throw new Error('WebM or WAV recording is unavailable. Try Chrome, Edge, or Firefox.')
  const context = new AudioContext()
  let stream
  let recorder
  let frame
  let started
  let lastVoice
  let voicedFrames = 0
  let speechOnset
  let lastUpdate = 0
  try {
    await context.resume()
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } })
    const analyser = context.createAnalyser()
    analyser.fftSize = 1024
    context.createMediaStreamSource(stream).connect(analyser)
    const data = new Float32Array(analyser.fftSize)
    function read(now) {
      frame = requestAnimationFrame(read)
      analyser.getFloatTimeDomainData(data)
      const rms = Math.sqrt(data.reduce((sum, n) => sum + n * n, 0) / data.length)
      if (now - lastUpdate >= 55) {
        level(rms)
        lastUpdate = now
      }
      if (rms >= .024) {
        if (!voicedFrames) speechOnset = performance.now()
        voicedFrames += 1
      } else {
        voicedFrames = 0
      }
      if (voicedFrames >= 3) {
        if (recorder?.state === 'recording') lastVoice = now
        else voice(speechOnset)
      }
      if (recorder?.state === 'recording' &&
          ((lastVoice && now - lastVoice >= 950) || (!lastVoice && now - started >= 5500) || now - started >= 25_000)) quiet()
    }
    frame = requestAnimationFrame(read)
  } catch (error) {
    stream?.getTracks().forEach((track) => track.stop())
    void context.close()
    throw error
  }
  const stop = () => { if (recorder?.state === 'recording') recorder.stop() }
  return {
    start(complete, failed) {
      const current = new MediaRecorder(stream, { mimeType })
      const chunks = []
      current.ondataavailable = ({ data }) => { if (data.size) chunks.push(data) }
      current.onstop = () => complete(new Blob(chunks, { type: current.mimeType }))
      current.onerror = () => failed(new Error('Microphone recording failed. Try again.'))
      started = performance.now()
      lastVoice = undefined
      current.start()
      recorder = current
    },
    stop,
    close() {
      cancelAnimationFrame(frame)
      if (recorder) recorder.onstop = null
      stop()
      stream.getTracks().forEach((track) => track.stop())
      void context.close()
    },
  }
}
