<script setup>
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { fetchDrift } from '../api'
import { fieldLabel, pct, usdMillions } from '../format'

const props = defineProps({ model: { type: Object, required: true } })

const drift = ref(null)
const driftError = ref('')
let controller

async function loadDrift() {
  controller?.abort()
  controller = new AbortController()
  driftError.value = ''
  try {
    drift.value = await fetchDrift(controller.signal)
  } catch (e) {
    if (e.name !== 'AbortError') driftError.value = e.message
  }
}
onMounted(loadDrift)
onBeforeUnmount(() => controller?.abort())

const maxCalibration = computed(() => Math.max(...props.model.calibration.flatMap((r) => [r.predicted, r.observed])))
const weights = computed(() => Object.entries(props.model.top_weights).slice(0, 10))
const maxWeight = computed(() => Math.max(...weights.value.map(([, w]) => Math.abs(w))))
const DRIFT_TONE = { stable: 'good', watch: 'warn', shifted: 'bad' }
const DRIFT_LABEL = { stable: 'Ổn định', watch: 'Cần theo dõi', shifted: 'Đã dịch chuyển' }
</script>

<template>
  <div class="kpis">
    <div class="kpi">
      <div class="label">AUC trên tập test</div>
      <div class="value">{{ model.test_auc.toFixed(3) }}</div>
      <div class="sub">sub_grade của Lending Club: {{ model.benchmark_sub_grade_auc.toFixed(3) }}</div>
    </div>
    <div class="kpi">
      <div class="label">KS</div>
      <div class="value">{{ model.test_ks.toFixed(3) }}</div>
      <div class="sub">Gradient Boosting (đối chứng): AUC {{ model.challenger_gbm_auc.toFixed(3) }}</div>
    </div>
    <div class="kpi">
      <div class="label">Ngưỡng duyệt</div>
      <div class="value">PD &lt; {{ pct(model.threshold, 0) }}</div>
      <div class="sub">Vùng xem xét thủ công: +{{ pct(model.review_band, 0) }}</div>
    </div>
    <div class="kpi">
      <div class="label">Tỉ lệ vỡ nợ thực tế (test)</div>
      <div class="value">{{ pct(model.test_default_rate) }}</div>
      <div class="sub">{{ model.scope }}</div>
    </div>
  </div>

  <div class="grid-2">
    <section class="card">
      <div class="card-head">
        <h2>Lợi nhuận theo tỉ lệ duyệt (test)</h2>
        <span class="hint">So với xếp hạng sub_grade</span>
      </div>
      <table>
        <thead>
          <tr><th>Duyệt</th><th class="num">Vỡ nợ</th><th class="num">Model</th><th class="num">sub_grade</th><th class="num">Chênh lệch</th></tr>
        </thead>
        <tbody>
          <tr v-for="row in model.profit_by_approval_rate" :key="row.approval_rate">
            <td>{{ pct(row.approval_rate, 0) }}</td>
            <td class="num">{{ pct(row.default_rate_model) }}</td>
            <td class="num">{{ usdMillions(row.profit_model) }}</td>
            <td class="num">{{ usdMillions(row.profit_sub_grade) }}</td>
            <td class="num"><strong>{{ usdMillions(row.profit_model - row.profit_sub_grade) }}</strong></td>
          </tr>
        </tbody>
      </table>
      <p class="hint" style="margin-top: 10px">
        Lãi suất của Lending Club đã định giá theo rủi ro nên duyệt gần hết vẫn có lãi; model tạo khác biệt rõ nhất khi chỉ duyệt được 50–80% hồ sơ.
      </p>
    </section>

    <section class="card">
      <div class="card-head">
        <h2>Calibration (test)</h2>
        <span class="hint">Mờ = PD dự đoán · vạch đậm = tỉ lệ vỡ nợ thật</span>
      </div>
      <div class="bars">
        <div v-for="(row, index) in model.calibration" :key="index" class="row">
          <span>Nhóm {{ index + 1 }}</span>
          <div class="track">
            <div class="fill predicted" :style="{ width: `${(row.predicted / maxCalibration) * 100}%` }" />
            <div class="fill observed" :style="{ width: `${(row.observed / maxCalibration) * 100}%` }" />
          </div>
          <span class="hint">{{ pct(row.predicted) }} / {{ pct(row.observed) }}</span>
        </div>
      </div>
    </section>
  </div>

  <div class="grid-2" style="margin-top: 16px">
    <section class="card">
      <div class="card-head">
        <h2>Trọng số lớn nhất</h2>
        <span class="hint">Feature đã chuẩn hóa → so sánh được</span>
      </div>
      <div class="bars">
        <div v-for="[name, weight] in weights" :key="name" class="row">
          <span :title="name">{{ fieldLabel(name.split('=')[0].replace('__missing', '')) }}{{ name.includes('=') ? ` = ${name.split('=')[1]}` : '' }}{{ name.endsWith('__missing') ? ' (trống)' : '' }}</span>
          <div class="track">
            <div class="fill" :style="{ width: `${(Math.abs(weight) / maxWeight) * 100}%`, background: weight > 0 ? 'var(--bad)' : 'var(--good)' }" />
          </div>
          <span class="hint">{{ weight > 0 ? '+' : '' }}{{ weight.toFixed(2) }}</span>
        </div>
      </div>
    </section>

    <section class="card">
      <div class="card-head">
        <h2>Theo dõi drift (PSI)</h2>
        <button class="secondary" type="button" @click="loadDrift">Tính lại</button>
      </div>
      <p v-if="driftError" class="error">{{ driftError }}</p>
      <p v-else-if="!drift" class="empty">Đang tải…</p>
      <p v-else-if="drift.status === 'insufficient_data'" class="empty">
        Mới có {{ drift.samples }} hồ sơ; cần thêm hồ sơ để so sánh với phân phối lúc train.
      </p>
      <template v-else>
        <p class="hint" style="margin-top: 0">{{ drift.samples }} hồ sơ gần nhất so với tập train. PSI &lt; 0.1 ổn định, ≥ 0.25 đã dịch chuyển.</p>
        <table>
          <tbody>
            <tr v-for="item in drift.features" :key="item.feature">
              <td>{{ item.feature === 'pd' ? 'PD (điểm model)' : fieldLabel(item.feature) }}</td>
              <td class="num">{{ item.psi.toFixed(3) }}</td>
              <td class="num"><span class="badge" :class="DRIFT_TONE[item.status]">{{ DRIFT_LABEL[item.status] }}</span></td>
            </tr>
          </tbody>
        </table>
      </template>
    </section>
  </div>
</template>
