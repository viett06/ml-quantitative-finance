export class ScoringRequestError extends Error {
  constructor(message, status, detail) {
    super(message)
    this.status = status
    this.detail = detail
  }
}

async function request(path, options = {}) {
  const response = await fetch(`/gateway/${path}`, {
    headers: options.body ? { 'Content-Type': 'application/json' } : undefined,
    ...options,
  })
  if (response.status === 204) return null
  const data = await response.json().catch(() => null)
  if (!response.ok) {
    // 422 của FastAPI trả danh sách lỗi theo từng trường → gom lại để hiện ngay dưới form.
    const detail = data?.detail
    const message = typeof detail === 'string'
      ? detail
      : Array.isArray(detail) ? detail.map((d) => `${d.loc.at(-1)}: ${d.msg}`).join(' · ') : ''
    throw new ScoringRequestError(message || `HTTP ${response.status}`, response.status, detail)
  }
  return data
}

export const fetchModel = (signal) => request('model', { signal })
export const fetchFields = (signal) => request('model/fields', { signal })
export const fetchDrift = (signal) => request('monitoring/drift', { signal })

export const scoreApplication = (payload) =>
  request('applications', { method: 'POST', body: JSON.stringify(payload) })

export const fetchApplications = ({ limit = 20, offset = 0, decision = '' } = {}, signal) => {
  const params = new URLSearchParams({ limit, offset })
  if (decision) params.set('decision', decision)
  return request(`applications?${params}`, { signal })
}

export const fetchApplication = (id, signal) => request(`applications/${id}`, { signal })
export const deleteApplication = (id) => request(`applications/${id}`, { method: 'DELETE' })
