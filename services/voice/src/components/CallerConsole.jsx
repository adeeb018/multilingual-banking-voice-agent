import { useState } from 'react'
import { AudioLines, Grid2X2, Languages, Mic, Phone, PhoneOff, Square, Zap } from 'lucide-react'
import { samples, shortcuts } from '../engine/mockBankRouter.js'

const bars = [8, 13, 20, 12, 26, 32, 19, 36, 44, 27, 37, 29, 43, 20, 32, 23, 13, 25, 16, 9]
const statuses = {
  idle: 'Microphone idle', ready: 'Ready for caller', connecting: 'Waiting for microphone',
  waiting: 'Waiting for reply', recording: 'Listening', transcribing: 'Transcribing', synthesizing: 'Preparing reply', speaking: 'Agent speaking',
}

export default function CallerConsole({ desk }) {
  const recording = desk.status === 'recording'
  const speaking = desk.status === 'speaking'
  return (
    <section className="panel caller">
      <h2 className="panel-title"><Phone size={18} /> Caller console</h2>
      <div className="panel-body stack">
        {desk.controlEnabled && !desk.active && <label className="small">
          Demo caller ID
          <input className="button" type="tel" inputMode="numeric" autoComplete="off" maxLength={10}
            placeholder="Registered demo mobile" value={desk.callerId}
            onChange={(event) => desk.setCallerId(event.target.value.replace(/\D/g, ''))} />
        </label>}
        <button type="button" className={desk.active ? 'button danger full' : 'button primary full'} onClick={desk.toggleCall}>
          {desk.active ? <PhoneOff size={17} /> : <Phone size={17} />}{desk.active ? 'End call' : 'Start call'}
        </button>
        <div className="voice-box">
          <div className="voice-label"><AudioLines size={15} /> {statuses[desk.status]}</div>
          <div className={'wave ' + (recording || speaking ? 'wave-live' : '')} aria-hidden="true">
            {bars.map((height, index) => <i key={index} style={{
              height: (recording ? Math.max(5, height * Math.min(1.4, .25 + desk.level * 13)) : height) + 'px',
              animationDelay: index * -55 + 'ms',
            }} />)}
          </div>
          {/* Show push-to-talk only in offline mode; live calls use continuous listening */}
          {desk.offline && <button type="button" className="button mic-button" disabled={!recording && (!desk.canInput || !desk.micAvailable)} onClick={desk.mic}
            aria-pressed={recording}>
            {recording ? <Square size={15} /> : <Mic size={16} />}{recording ? 'Stop recording' : 'Test mic with sample'}
          </button>}
          {desk.offline && <p className="muted small">Offline uses sample transcripts. Turn off Mock Mode to transcribe your voice.</p>}
          {!desk.offline && desk.active && <p className="muted small"><Mic size={14} /> Listening continuously — speak naturally like a phone call.</p>}
        </div>
        {desk.barge && <div className="barge barge-active">
          <Zap size={14} /><span>Barge-in · {desk.barge.trigger}{desk.barge.detection_to_pause_ms != null && ` · detection to pause call ${desk.barge.detection_to_pause_ms} ms`}</span><p>{desk.barge.interrupted_text}</p>
        </div>}
        {(desk.bank.after_pin || desk.liveKeypad) && <PinKeypad desk={desk} />}
        {desk.pinRequested && <p className="small">Microphone paused for keypad verification.</p>}
        {desk.control && <p className="small" role="status">
          {desk.control.message || (desk.control.identified ? 'Caller identified.' : 'Caller ID not recognized by Control.')}
          {desk.control.identified && !desk.control.verified && !desk.control.locked && !desk.control.unavailable &&
            ' Attempts remaining: ' + desk.control.attemptsLeft + '.'}
        </p>}
        {!desk.conversationEnabled && <div className="section-line">
          <h3><Languages size={16} /> Test utterances</h3>
          <div className="chips">{samples.map(([label, transcript, lang]) =>
            <button className="button chip" type="button" key={label} title={transcript} disabled={!desk.canInput}
              onClick={() => desk.quick(transcript, lang)}>{label}</button>)}</div>
          <div className="chips scenarios">{shortcuts.map(([label, transcript, confidence]) =>
            <button className="button chip" type="button" key={label} disabled={!desk.canInput}
              onClick={() => desk.quick(transcript, label === 'Haan' ? 'hi-IN' : 'en-IN', confidence)}>{label}</button>)}</div>
          {desk.offline && <label className="sample-select">Optional mock mic transcript
            <select value={desk.sample} disabled={desk.active && !desk.canInput} onChange={(event) => desk.setSample(event.target.value)}>
              <option value="">Use sample buttons</option>
              {samples.map(([label], index) => <option key={label} value={index}>{label}</option>)}
            </select>
          </label>}
        </div>}
      </div>
    </section>
  )
}

function PinKeypad({ desk }) {
  const [revealed, setRevealed] = useState(false)
  return (
    <section className="pin-section" aria-label="T-PIN verification">
      <h3><Grid2X2 size={16} /> T-PIN verification</h3>
      <div className="pin-display" aria-label={desk.pinLength + ' of 4 digits entered'}>
        {Array.from({ length: 4 }, (_, index) => <i className={index < desk.pinLength ? 'filled' : ''} key={index} />)}
      </div>
      <div className="keypad">
        {'123456789*0#'.split('').map((value) => <button type="button" className="button digit" key={value}
          aria-label={value === '*' ? 'Backspace (*)' : value === '#' ? 'Submit PIN (#)' : value}
          disabled={!desk.canInput || desk.pinBusy} onClick={() => desk.keypad(value)}>{value}</button>)}
      </div>
      <p className="muted small">* deletes a digit · # submits</p>
      {!desk.controlEnabled && <div className="pin-actions">
        <button type="button" className="button chip" aria-expanded={revealed} onClick={() => setRevealed(!revealed)}>
          {revealed ? 'Hide demo T-PIN' : 'Show demo T-PIN'}
        </button>
        {revealed && <output className="pin-code" aria-label="Demo T-PIN">{desk.demoPin}</output>}
      </div>}
    </section>
  )
}