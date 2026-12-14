<script setup>
import { onBeforeUnmount, ref, watch } from 'vue'
import { deleteApplication, fetchApplication, fetchApplications } from '../api'
import { DECISIONS, dateTime, fieldLabel, OPTION_LABELS, pct } from '../format'
import ScoreCard from './ScoreCard.vue'

const PAGE_SIZE = 15
const decision = ref('')
const offset = ref(0)
const page = ref({ total: 0, items: [] })
const selected = ref(null)
const error = ref('')
let controller

async function load() {
  controller?.abort()
  controller = new AbortController()
  error.value = ''
  try {
    page.value = await fetchApplications({ limit: PAGE_SIZE, offset: offset.value, decision: decision.value }, controller.signal)
  } catch (e) {
    if (e.name !== 'AbortError') error.value = e.message
  }
}

async function open(id) {
  try {
    selected.value = await fetchApplication(id)
  } catch (e) {
    error.value = e.message
  }
}

async function remove(id) {
  if (!confirm(`Ẩn hồ sơ #${id} khỏi lịch sử? (xóa mềm, dữ liệu vẫn còn trong database)`)) return
  await deleteApplication(id)
  if (selected.value?.id === id) selected.value = null
  await load()
}

watch(decision, () => { offset.value = 0 })
watch([decision, offset], load, { immediate: true })
onBeforeUnmount(() => controller?.abort())

const shownValue = (value) => (typeof value === 'string' ? OPTION_LABELS[value] || value : value?.toLocaleString('vi-VN'))
</script>

<template>
  <div class="grid-2">
    <section class="card">
      <div class="card-head">
        <h2>Lịch sử chấm điểm</h2>
        <div class="toolbar">
          <select v-model="decision" aria-label="Lọc theo quyết định">
            <option value="">Tất cả quyết định</option>
            <option v-for="(meta, key) in DECISIONS" :key="key" :value="key">{{ meta.label }}</option>
          </select>
          <button class="secondary" type="button" @click="load">Tải lại</button>
        </div>
      </div>

      <p v-if="error" class="error">{{ error }}</p>
      <p v-else-if="!page.items.length" class="empty">Chưa có hồ sơ nào.</p>
      <table v-else>
        <thead>
          <tr><th>#</th><th>Thời gian</th><th class="num">PD</th><th>Quyết định</th><th /></tr>
        </thead>
        <tbody>
          <tr v-for="item in page.items" :key="item.id" class="clickable" :class="{ selected: selected?.id === item.id }" @click="open(item.id)">
            <td>{{ item.id }}</td>
            <td>{{ dateTime(item.created_at) }}</td>
            <td class="num">{{ pct(item.pd) }}</td>
            <td><span class="badge" :class="DECISIONS[item.decision].tone">{{ DECISIONS[item.decision].label }}</span></td>
            <td class="num"><button class="link danger" type="button" @click.stop="remove(item.id)">Ẩn</button></td>
          </tr>
        </tbody>
      </table>

      <div v-if="page.total > PAGE_SIZE" class="pager">
        <span>{{ offset + 1 }}–{{ Math.min(offset + PAGE_SIZE, page.total) }} / {{ page.total }}</span>
        <div>
          <button class="link" type="button" :disabled="offset === 0" @click="offset -= PAGE_SIZE">← Trước</button>
          <button class="link" type="button" :disabled="offset + PAGE_SIZE >= page.total" @click="offset += PAGE_SIZE">Sau →</button>
        </div>
      </div>
    </section>

    <div>
      <ScoreCard :result="selected" />
      <section v-if="selected" class="card">
        <h3 style="margin-bottom: 10px">Dữ liệu đã nhập</h3>
        <dl class="kv">
          <template v-for="(value, name) in selected.applicant" :key="name">
            <template v-if="value !== null">
              <dt>{{ fieldLabel(name) }}</dt>
              <dd>{{ shownValue(value) }}</dd>
            </template>
          </template>
        </dl>
      </section>
    </div>
  </div>
</template>
