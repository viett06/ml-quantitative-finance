<script setup>
import { onMounted, ref } from 'vue'
import { fetchFields, fetchModel, scoreApplication } from './api'
import ApplicationForm from './components/ApplicationForm.vue'
import ApplicationHistory from './components/ApplicationHistory.vue'
import ModelPanel from './components/ModelPanel.vue'
import ScoreCard from './components/ScoreCard.vue'

const TABS = { score: 'Chấm điểm', history: 'Lịch sử', model: 'Model & giám sát' }
const tab = ref('score')
const model = ref(null)
const fields = ref([])
const result = ref(null)
const busy = ref(false)
const error = ref('')
const loadError = ref('')

onMounted(async () => {
  try {
    ;[model.value, fields.value] = await Promise.all([fetchModel(), fetchFields()])
  } catch (e) {
    loadError.value = `Không kết nối được API: ${e.message}`
  }
})

async function submit(payload) {
  busy.value = true
  error.value = ''
  try {
    result.value = await scoreApplication(payload)
  } catch (e) {
    error.value = e.message
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <main class="shell">
    <header class="topbar">
      <div>
        <h1>Chấm điểm rủi ro tín dụng</h1>
        <p>Dự đoán xác suất vỡ nợ cho khoản vay 36 tháng · Logistic Regression viết bằng NumPy</p>
      </div>
      <span v-if="model" class="badge neutral">{{ model.version }}</span>
    </header>

    <p v-if="loadError" class="error">{{ loadError }}</p>

    <template v-else>
      <nav class="tabs">
        <button v-for="(label, key) in TABS" :key="key" type="button" :class="{ active: tab === key }" @click="tab = key">
          {{ label }}
        </button>
      </nav>

      <div v-if="tab === 'score'" class="grid-2">
        <div>
          <ApplicationForm v-if="fields.length" :fields="fields" :busy="busy" @submit="submit" />
          <p v-if="error" class="error">{{ error }}</p>
        </div>
        <ScoreCard :result="result" />
      </div>
      <ApplicationHistory v-else-if="tab === 'history'" />
      <ModelPanel v-else-if="model" :model="model" />
    </template>
  </main>
</template>
