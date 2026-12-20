/**
 * The local recogniser's prompt (`stt.initial_prompt`): text the model reads
 * before every recording and continues in the style of.
 *
 * Committed on blur, like the other typed rows of the Voice panel: a save per
 * keystroke would write the config file on every key. The gateway stores the
 * text as one passage (line breaks and runs of spaces become one space), so the
 * draft is folded the same way on blur: the box then shows what was stored, and
 * a blur that changed nothing but spacing saves nothing.
 */
import { useEffect, useState } from 'react'
import { SettingsInput } from '../../components/settings'
import { i18nT } from '../../i18n/t'

export default function SttRecognitionHint({ value, maxChars, disabled, onCommit }: {
  value: string
  /** The gateway's length limit, in characters. */
  maxChars?: number
  disabled?: boolean
  onCommit: (value: string) => void
}) {
  const [draft, setDraft] = useState(value)
  useEffect(() => { setDraft(value) }, [value])
  const commit = () => {
    const folded = draft.split(/\s+/).filter(Boolean).join(' ')
    setDraft(folded)
    if (folded !== value) onCommit(folded)
  }
  return (
    <SettingsInput
      multiline
      label={i18nT('pages.settings.sttSettings.initial_prompt')}
      hint={i18nT('pages.settings.sttSettings.initial_prompt_desc')}
      value={draft}
      onChange={setDraft}
      onBlur={commit}
      maxLength={maxChars}
      disabled={disabled}
      configKey="stt.initial_prompt"
    />
  )
}
