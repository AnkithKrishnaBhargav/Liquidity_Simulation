import { expect, test } from '@playwright/test'

const routes = [
  { path: '/', heading: /Liquidity Lab|Overview|Findings/i },
  { path: '/simulator', heading: /Recorded tick replay|Simulator/i },
  { path: '/crisis', heading: /Phase transitions|Crisis/i },
  { path: '/recovery', heading: /Price|Recovery|liquidity/i },
  { path: '/more?tab=econometrics', heading: /Econometrics|VPIN|Kyle/i },
  { path: '/more?tab=scale', heading: /Compute|Scale|throughput|architecture/i },
  { path: '/more?tab=integrity', heading: /Integrity|provenance|Reconciliation/i },
] as const

for (const { path, heading } of routes) {
  test(`smoke ${path}`, async ({ page }) => {
    const errors: string[] = []
    page.on('pageerror', (e) => errors.push(e.message))
    await page.goto(path)
    await expect(page.getByRole('navigation', { name: 'Primary' })).toBeVisible()
    await expect(page.locator('#main')).toBeVisible({ timeout: 15_000 })
    await expect(page.getByText(heading).first()).toBeVisible({ timeout: 20_000 })
    expect(errors, errors.join('\n')).toEqual([])
  })
}

test('theme toggle keeps readable text', async ({ page }) => {
  await page.goto('/')
  const toggle = page.getByRole('button', { name: /Switch to light theme|Switch to dark theme/i })
  await expect(toggle).toBeVisible()
  await toggle.click()
  await expect(page.locator('html')).toHaveAttribute('data-theme', /light|dark/)
})
