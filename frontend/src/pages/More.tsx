import { useSearchParams } from 'react-router'
import { Tabs } from '../components/controls'
import { PageHeader } from '../components/PageHeader'
import { EconometricsTab } from './more/Econometrics'
import { IntegrityTab } from './more/Integrity'
import { ScaleTab } from './more/Scale'

const TABS = [
  { id: 'econometrics', label: 'Econometrics' },
  { id: 'scale', label: 'Scale & compute' },
  { id: 'integrity', label: 'Integrity' },
] as const

type TabId = (typeof TABS)[number]['id']

export default function More() {
  const [params, setParams] = useSearchParams()
  const raw = params.get('tab')
  const tab: TabId = TABS.some((t) => t.id === raw) ? (raw as TabId) : 'econometrics'
  return (
    <div className="flex flex-col">
      <PageHeader eyebrow="More" title="Econometrics, compute and data integrity" />
      <Tabs label="Sections" tabs={[...TABS]} active={tab} onChange={(t) => setParams({ tab: t }, { replace: true })}>
        {tab === 'econometrics' && <EconometricsTab />}
        {tab === 'scale' && <ScaleTab />}
        {tab === 'integrity' && <IntegrityTab />}
      </Tabs>
    </div>
  )
}
