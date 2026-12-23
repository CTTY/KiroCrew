// A save refused as file_changed keeps the buffer and offers Overwrite.
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, act } from '@testing-library/react'
import { Provider } from 'react-redux'
import { MemoryRouter } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

import { createTestStore } from './helpers'
import MarkdownPanel from '../components/MarkdownPanel'
import { FileChangedOnDiskError } from '../hooks/usePanelDocumentActions'

vi.mock('../pierre', () => ({ PierreCode: () => null, PierreEditor: () => null, PierreFilePair: () => null }))
vi.mock('../components/CodeEditor', () => ({
  CodeEditor: ({ content }: { content: string }) => <textarea data-testid="code-editor" value={content} readOnly />,
}))

const PATH = '/home/user/app/main.py'
type OnSave = (p: string, c: string, e?: string) => Promise<void>

async function renderDirty(onSave: OnSave) {
  render(
    <Provider store={createTestStore()}>
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <MemoryRouter>
          <MarkdownPanel embedded filePath={PATH} content="mine" savedBaseline="opened" onContentChange={vi.fn()} onSave={onSave} onClose={vi.fn()} />
        </MemoryRouter>
      </QueryClientProvider>
    </Provider>,
  )
  await act(async () => {})
}

describe('MarkdownPanel: a save refused as file_changed', () => {
  beforeEach(() => {
    globalThis.fetch = vi.fn(() => Promise.resolve({
      ok: true, status: 200, headers: { get: () => null }, text: () => Promise.resolve('opened'), json: () => Promise.resolve({}),
    } as unknown as Response)) as unknown as typeof fetch
  })

  it('keeps the edits, shows the notice, and Overwrite saves with no baseline', async () => {
    const onSave = vi.fn<OnSave>().mockRejectedValueOnce(new FileChangedOnDiskError()).mockResolvedValueOnce(undefined)
    await renderDirty(onSave)
    await act(async () => { fireEvent.click(screen.getAllByRole('button', { name: 'Save' })[0]) })
    expect(onSave).toHaveBeenLastCalledWith(PATH, 'mine', 'opened')
    expect(screen.getByTestId('markdown-panel-stale-save')).toBeInTheDocument()
    expect(screen.getByTestId('code-editor')).toHaveValue('mine')

    await act(async () => { fireEvent.click(screen.getByTestId('markdown-panel-stale-overwrite')) })
    expect(onSave).toHaveBeenLastCalledWith(PATH, 'mine')
    expect(screen.queryByTestId('markdown-panel-stale-save')).toBeNull()
  })

  it('runs one save at a time, so a second Cmd+S cannot read the first as a change', async () => {
    let finish!: () => void
    const onSave = vi.fn<OnSave>(() => new Promise<void>(r => { finish = r }))
    await renderDirty(onSave)
    fireEvent.keyDown(document, { key: 's', metaKey: true })
    fireEvent.keyDown(document, { key: 's', metaKey: true })
    expect(onSave).toHaveBeenCalledTimes(1)
    await act(async () => { finish() })
  })
})
