import { Component, type ReactNode } from 'react'
import { ErrorState } from '../components/states'

interface Props {
  children: ReactNode
}

/** Catches render errors in a route so the shell stays usable; the parent keys it by path to reset. */
export class RouteErrorBoundary extends Component<Props, { error: Error | null }> {
  state = { error: null as Error | null }

  static getDerivedStateFromError(error: Error) {
    return { error }
  }

  render() {
    if (this.state.error) {
      return (
        <ErrorState
          title="This view failed to render"
          error={this.state.error}
          retry={() => this.setState({ error: null })}
        />
      )
    }
    return this.props.children
  }
}
