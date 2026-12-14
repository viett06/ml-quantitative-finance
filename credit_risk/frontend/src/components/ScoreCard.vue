<script setup>
import { computed } from 'vue'
import { DECISIONS, dateTime, fieldLabel, OPTION_LABELS, pct } from '../format'

const props = defineProps({ result: { type: Object, default: null } })

// Thang hiển thị 0–60%: đủ chứa ngưỡng và hầu hết hồ sơ; PD lớn hơn dồn về mép phải.
const SCALE_MAX = 0.6
const position = (value) => `${Math.min(value / SCALE_MAX, 1) * 100}%`
const decision = computed(() => props.result && DECISIONS[props.result.decision])
const maxContribution = computed(() => {
  if (!props.result) return 1
  const all = [...props.result.reasons.increase_risk, ...props.result.reasons.decrease_risk]
  return Math.max(...all.map((r) => Math.abs(r.contribution)), 0.01)
})
const shown = (reason) => {
  if (reason.value === null) return 'không khai'
  if (typeof reason.value === 'string') return OPTION_LABELS[reason.value] || reason.value
  return reason.value.toLocaleString('vi-VN')
}
</script>

<template>
  <section class="card">
    <div class="card-head">
      <h2>Kết quả</h2>
      <span v-if="result" class="hint">#{{ result.id }} · {{ dateTime(result.created_at) }} · {{ result.model_version }}</span>
    </div>

    <p v-if="!result" class="empty">Nhập hồ sơ và bấm “Chấm điểm” để xem xác suất vỡ nợ.</p>

    <template v-else>
      <div class="card-head">
        <div>
          <div class="hint">Xác suất vỡ nợ (PD)</div>
          <div class="pd-value">{{ pct(result.pd) }}</div>
        </div>
        <span class="badge" :class="decision.tone">{{ decision.label }}</span>
      </div>

      <div class="scale" aria-hidden="true">
        <div class="zone" :style="{ left: position(result.threshold) }" />
        <div class="zone" :style="{ left: position(result.threshold + result.review_band) }" />
        <div class="marker" :style="{ left: position(result.pd) }" />
      </div>
      <div class="scale-labels">
        <span>0%</span>
        <span>duyệt &lt; {{ pct(result.threshold) }} · từ chối ≥ {{ pct(result.threshold + result.review_band) }}</span>
        <span>{{ pct(SCALE_MAX, 0) }}+</span>
      </div>

      <div class="reasons">
        <div class="up">
          <h3>Làm tăng rủi ro</h3>
          <ul>
            <li v-for="reason in result.reasons.increase_risk" :key="reason.feature">
              {{ fieldLabel(reason.feature) }}: <strong>{{ shown(reason) }}</strong>
              <div class="bar" :style="{ width: `${(reason.contribution / maxContribution) * 100}%` }" />
            </li>
            <li v-if="!result.reasons.increase_risk.length" class="hint">Không có</li>
          </ul>
        </div>
        <div class="down">
          <h3>Làm giảm rủi ro</h3>
          <ul>
            <li v-for="reason in result.reasons.decrease_risk" :key="reason.feature">
              {{ fieldLabel(reason.feature) }}: <strong>{{ shown(reason) }}</strong>
              <div class="bar" :style="{ width: `${(-reason.contribution / maxContribution) * 100}%` }" />
            </li>
            <li v-if="!result.reasons.decrease_risk.length" class="hint">Không có</li>
          </ul>
        </div>
      </div>
      <p class="hint" style="margin-top: 14px">
        Lý do được tính từ trọng số của Logistic Regression so với một hồ sơ trung bình. Model chỉ hỗ trợ cán bộ tín dụng, không tự quyết định cho vay.
      </p>
    </template>
  </section>
</template>
