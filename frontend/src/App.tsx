import { lazy } from 'react'
import { Route, Routes } from 'react-router'
import { Shell } from './shell/Shell'

const Landing = lazy(() => import('./pages/Landing'))
const Simulator = lazy(() => import('./pages/Simulator'))
const Crisis = lazy(() => import('./pages/Crisis'))
const Recovery = lazy(() => import('./pages/Recovery'))
const More = lazy(() => import('./pages/More'))
const NotFound = lazy(() => import('./pages/NotFound'))

export default function App() {
  return (
    <Routes>
      <Route element={<Shell />}>
        <Route index element={<Landing />} />
        <Route path="simulator" element={<Simulator />} />
        <Route path="crisis" element={<Crisis />} />
        <Route path="recovery" element={<Recovery />} />
        <Route path="more" element={<More />} />
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  )
}
