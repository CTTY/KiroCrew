/**
 * A save the gateway refuses because the file changed on disk keeps the
 * buffer and offers Overwrite, which saves again with no baseline.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent } from '@testing-library/react'
import { Provider } from 'react-redux'
import { MemoryRouter } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

import { createTestStore } from './helpers'
import MarkdownPanel from '../components/MarkdownPanel'
import { FileChangedOnDiskError } from '../hooks/usePanelDocumentActions'

vi.mock('../pierre', () => ({
  PierreCode: () => <div data-testid="pierre-code" />,
  PierreEditor: () => <div data-testid="pierre-editor" />,
  PierreFilePair: () => <div data-testid="pierre-diff" />,
}))
vi.mock('../components/CodeEditor', () => ({
  CodeEditor: ({ content, onChange }: { content: string; onChange: (v: string) => void }) => (
    <textarea aria-label="source" data-testid="code-editor" value={content} onChange={e => onChange(e.target.value)} />
  ),
}))

const saveButton = () => screen.queryAllByRole('button', { name: 'Save' })[0] ?? null

describe('MarkdownPanel: a save refused as file_changed', () => {
  beforeEach(() => {
    globalThis.fetch = vi.fn(() => Promise.resolve({
      ok: true, status: 200, headers: { get: () => null },
      text: () => Promise.resolve('opened'), json: () => Promise.resolve({}),
    } as unknown as Response)) as unknown as typeof fetch
  })

  it('keeps the edits, shows the notice, and Overwrite saves with no baseline', async () => {
    const onSave = vi.fn<(p: string, c: string, e?: string) => Promise<void>>()
      .mockRejectedValueOnce(new FileChangedOnDiskError())
      .mockResolvedValueOnce(undefined)
    render(
      <Provider store={createTestStore()}>
        <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
          <MemoryRouter>
            <MarkdownPanel embedded filePath="/home/user/app/main.py" content="mine" savedBaseline="opened"
              onContentChange={vi.fn()} onSave={onSave} onClose={vi.fn()} />
          </MemoryRouter>
        </QueryClientProvider>
      </Provider>,
    )

    fireEvent.click(saveButton()!)
    await screen.findByTestId('markdown-panel-stale-save')
    expect(onSave).toHaveBeenLastCalledWith('/home/user/app/main.py', 'mine', 'opened')
    expect(screen.queryByTestId('markdown-panel-save-error')).toBeNull()
    expect((screen.getByTestId('code-editor') as HTMLTextAreaElement).value).toBe('mine')

    fireEvent.click(screen.getByTestId('markdown-panel-stale-overwrite'))
    await vi.waitFor(() => expect(onSave).toHaveBeenCalledTimes(2))
    expect(onSave).toHaveBeenLastCalledWith('/home/user/app/main.py', 'mine')
    await vi.waitFor(() => expect(screen.queryByTestId('markdown-panel-stale-save')).toBeNull())
  })
})
