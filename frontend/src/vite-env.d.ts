/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** FastAPI base URL (e.g. http://localhost:8000). Unset = static mode. */
  readonly VITE_API_BASE?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}
