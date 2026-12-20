import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import tailwind from '@tailwindcss/vite'

export default defineConfig(({ mode }) => {
  const key = loadEnv(mode, process.cwd(), 'SARVAM_API_KEY').SARVAM_API_KEY?.trim()
  const controlApi = loadEnv(mode, process.cwd(), 'CONTROL_API_URL').CONTROL_API_URL?.trim()
  const proxy = key ? {
    '^/api/sarvam/(speech-to-text|text-to-speech)$': {
      target: 'https://api.sarvam.ai',
      changeOrigin: true,
      headers: { 'api-subscription-key': key },
      rewrite: (path) => path.slice('/api/sarvam'.length),
    },
  } : {}
  if (controlApi) {
    proxy['^/api/control/(sessions(?:/[^/?]+(?:/snapshot)?)?|dtmf)$'] = {
      target: controlApi,
      changeOrigin: true,
      rewrite: (path) => path.slice('/api/control'.length),
    }
  }
  return {
    define: { __CONTROL_ENABLED__: JSON.stringify(Boolean(controlApi)) },
    plugins: [react(), tailwind()],
    base: './',
    server: { host: '127.0.0.1', watch: { ignored: ['**/.npm-cache/**'] }, proxy },
    preview: { host: '127.0.0.1', proxy },
  }
})
