import { useEffect, useState } from 'react'

type Connection = 'checking' | 'connected' | 'unavailable'

const apiBase = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '')
const connectionLabels: Record<Connection, string> = {
  checking: 'Checking connection',
  connected: 'API connected',
  unavailable: 'API unavailable',
}

function App() {
  const [connection, setConnection] = useState<Connection>('checking')
  const [check, setCheck] = useState(0)

  useEffect(() => {
    const controller = new AbortController()
    const timeout = window.setTimeout(() => {
      controller.abort()
      setConnection('unavailable')
    }, 5000)

    async function checkHealth() {
      try {
        const response = await fetch(`${apiBase}/api/health`, {
          signal: controller.signal,
          cache: 'no-store',
        })
        if (!response.ok) throw new Error('Health check failed')
        const payload = await response.json()
        if (!controller.signal.aborted) {
          setConnection(payload?.status === 'ok' ? 'connected' : 'unavailable')
        }
      } catch {
        if (!controller.signal.aborted) setConnection('unavailable')
      } finally {
        window.clearTimeout(timeout)
      }
    }

    void checkHealth()
    return () => {
      window.clearTimeout(timeout)
      controller.abort()
    }
  }, [check])

  return (
    <div className="min-h-screen lg:grid lg:grid-cols-[15rem_1fr]">
      <aside className="sidebar flex flex-col gap-8 px-5 py-6 lg:min-h-screen lg:px-6 lg:py-8">
        <a className="brand inline-flex w-fit items-center gap-3" href="#overview">
          <span className="brand-mark" aria-hidden="true">FS</span>
          FraudShield
        </a>
        <nav aria-label="Dashboard" className="flex flex-wrap gap-2 lg:flex-col">
          <a href="#overview">Overview</a>
          <a href="#system">System status</a>
        </nav>
      </aside>

      <main id="overview" className="mx-auto w-full max-w-6xl px-5 py-8 sm:px-10 lg:py-12">
        <header className="mb-6 flex flex-wrap items-center justify-between gap-4">
          <h1 className="text-2xl font-bold tracking-tight">Overview</h1>
          <p className={`status ${connection}`} role="status">{connectionLabels[connection]}</p>
        </header>

        <section className="hero rounded-3xl px-7 py-10 sm:px-10 sm:py-14" aria-labelledby="welcome">
          <div className="relative max-w-xl">
            <h2 id="welcome" className="text-4xl font-bold tracking-tight sm:text-5xl">
              Credit card fraud detection
            </h2>
            <p className="mt-4 max-w-md text-base leading-relaxed">
              Check the local API connection and see whether the fraud detection model is ready.
            </p>
          </div>
        </section>

        <section id="system" aria-labelledby="system-title" className="mt-10">
          <h2 id="system-title" className="mb-4 text-xl font-bold tracking-tight">System status</h2>
          <div className="grid gap-4 md:grid-cols-2">
            <article className="panel rounded-2xl p-6">
              <h3 className="font-semibold">Backend API</h3>
              <p className="mt-2">
                {connection === 'unavailable'
                  ? 'Start the FastAPI server and check the configured API URL.'
                  : <>The dashboard checks <code>/api/health</code> for a successful response.</>}
              </p>
              <button
                className="mt-5"
                type="button"
                disabled={connection === 'checking'}
                onClick={() => {
                  setConnection('checking')
                  setCheck((previous) => previous + 1)
                }}
              >
                Check connection
              </button>
            </article>
            <article className="panel rounded-2xl p-6">
              <h3 className="font-semibold">ML model</h3>
              <p className="model-status mt-3 inline-block rounded-full px-3 py-1 text-sm font-semibold">
                Not trained yet
              </p>
              <p className="mt-3">Fraud predictions are unavailable until a model is trained and integrated.</p>
            </article>
          </div>
        </section>
      </main>
    </div>
  )
}

export default App
