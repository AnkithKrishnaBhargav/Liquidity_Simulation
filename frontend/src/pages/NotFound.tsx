import { Link, useLocation } from 'react-router'
import { EmptyState } from '../components/states'

export default function NotFound() {
  const { pathname } = useLocation()
  return (
    <EmptyState title={`No view at ${pathname}`}>
      <Link to="/" className="text-bid hover:underline">
        Back to the overview
      </Link>
    </EmptyState>
  )
}
