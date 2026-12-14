import { fileURLToPath } from 'node:url'
import vue from '@vitejs/plugin-vue'
import { defineConfig, loadEnv } from 'vite'

const projectRoot = fileURLToPath(new URL('../', import.meta.url))

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, projectRoot, [
    'CREDITRISK_API_PORT', 'CREDITRISK_API_TARGET', 'API_V1_PREFIX', 'SCORING_PREFIX',
  ])
  const upstream = env.CREDITRISK_API_TARGET || `http://127.0.0.1:${env.CREDITRISK_API_PORT || 8010}`
  const scoringPath = (env.API_V1_PREFIX || '/api/v1') + (env.SCORING_PREFIX || '/scoring')
  // Trình duyệt chỉ gọi /gateway/…; dev server (và nginx khi chạy Docker) chuyển tiếp sang API.
  const proxy = {
    '/gateway/': {
      target: upstream,
      rewrite: (path) => path.replace(/^\/gateway/, scoringPath),
    },
  }
  return {
    plugins: [vue()],
    server: { host: '127.0.0.1', port: 5180, proxy },
    preview: { host: '127.0.0.1', port: 4180, proxy },
  }
})
