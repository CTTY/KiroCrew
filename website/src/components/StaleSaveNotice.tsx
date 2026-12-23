import { i18nT } from '../i18n/t'

const BUTTON = 'px-2 py-1 rounded-md text-[12px] font-medium border border-border text-text bg-transparent cursor-pointer hover:bg-bg-hover disabled:opacity-40'

/** Shown when a save was refused because the file changed on disk after the
 *  editor read it. The buffer still holds the edits: Reload discards them for
 *  the disk's text (it asks first), Overwrite saves them over the disk's text. */
export default function StaleSaveNotice({ saving, onReload, onOverwrite }: {
  saving: boolean
  onReload: () => void
  onOverwrite: () => void
}) {
  return (
    <div role="alert" className="flex flex-wrap items-center gap-2 text-[12px] text-text" data-testid="markdown-panel-stale-save">
      <span className="min-w-0 flex-1">{i18nT('components.markdownPanel.file_changed_on_disk')}</span>
      <button type="button" className={BUTTON} disabled={saving} onClick={onReload} data-testid="markdown-panel-stale-reload">{i18nT('components.markdownPanel.reload_from_disk')}</button>
      <button type="button" className={BUTTON} disabled={saving} onClick={onOverwrite} data-testid="markdown-panel-stale-overwrite">{i18nT('components.markdownPanel.overwrite_disk')}</button>
    </div>
  )
}
