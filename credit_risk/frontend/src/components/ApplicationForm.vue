<script setup>
import { computed, reactive, watch } from 'vue'
import { fieldLabel, OPTION_LABELS } from '../format'

const props = defineProps({
  fields: { type: Array, required: true },
  busy: { type: Boolean, default: false },
})
const emit = defineEmits(['submit'])

// Trường bắt buộc và vài trường lịch sử tín dụng quan trọng luôn hiện; phần còn lại nằm trong mục nâng cao.
const PRIMARY_OPTIONAL = ['emp_length_yrs', 'dti', 'inq_last_6mths', 'delinq_2yrs', 'revol_util', 'acc_open_past_24mths', 'mths_since_last_delinq']

const primary = computed(() => props.fields.filter((f) => f.required || PRIMARY_OPTIONAL.includes(f.name)))
const advanced = computed(() => props.fields.filter((f) => !f.required && !PRIMARY_OPTIONAL.includes(f.name)))

const SAMPLES = {
  safe: {
    loan_amnt: 8000, purpose: 'car', annual_inc: 150000, emp_length_yrs: 10, home_ownership: 'MORTGAGE',
    verification_status: 'Not Verified', dti: 5, fico_range_low: 800, inq_last_6mths: 0,
  },
  risky: {
    loan_amnt: 35000, purpose: 'small_business', annual_inc: 22000, home_ownership: 'RENT',
    verification_status: 'Verified', dti: 38, fico_range_low: 662, inq_last_6mths: 5, acc_open_past_24mths: 12,
  },
}

const form = reactive({})
function reset(values = {}) {
  for (const field of props.fields) form[field.name] = values[field.name] ?? (field.kind === 'categorical' ? field.options[0] : '')
}
watch(() => props.fields, () => reset(SAMPLES.safe), { immediate: true })

function payload() {
  // Ô trống không gửi lên → API điền median của tập train (hoặc hiểu là "chưa từng xảy ra" với các trường mths_since_*).
  return Object.fromEntries(
    Object.entries(form)
      .filter(([, value]) => value !== '' && value !== null)
      .map(([name, value]) => [name, typeof value === 'string' && props.fields.find((f) => f.name === name)?.kind === 'numeric' ? Number(value) : value]),
  )
}
</script>

<template>
  <form class="card" @submit.prevent="emit('submit', payload())">
    <div class="card-head">
      <h2>Hồ sơ vay 36 tháng</h2>
      <span class="hint">Ô trống = dùng giá trị điển hình</span>
    </div>

    <div class="fields">
      <label v-for="field in primary" :key="field.name" class="field" :title="field.description || ''">
        <span :class="{ required: field.required }">{{ fieldLabel(field.name) }}</span>
        <select v-if="field.kind === 'categorical'" v-model="form[field.name]">
          <option v-for="option in field.options" :key="option" :value="option">{{ OPTION_LABELS[option] || option }}</option>
        </select>
        <input v-else v-model="form[field.name]" type="number" step="any" min="0" :required="field.required"
               :placeholder="field.default != null ? `vd. ${field.default}` : ''" />
      </label>
    </div>

    <details class="advanced">
      <summary>Thông tin tín dụng chi tiết ({{ advanced.length }} trường, tùy chọn)</summary>
      <div class="fields">
        <label v-for="field in advanced" :key="field.name" class="field" :title="field.description || ''">
          <span>{{ fieldLabel(field.name) }}</span>
          <input v-model="form[field.name]" type="number" step="any" min="0"
                 :placeholder="field.default != null ? `vd. ${field.default}` : ''" />
        </label>
      </div>
    </details>

    <div class="actions">
      <button class="primary" type="submit" :disabled="busy">{{ busy ? 'Đang chấm điểm…' : 'Chấm điểm' }}</button>
      <button class="secondary" type="button" @click="reset(SAMPLES.safe)">Mẫu: hồ sơ tốt</button>
      <button class="secondary" type="button" @click="reset(SAMPLES.risky)">Mẫu: hồ sơ rủi ro</button>
      <button class="secondary" type="button" @click="reset()">Xóa trắng</button>
    </div>
  </form>
</template>
