import { AudioLines, KeyRound, ShieldCheck } from 'lucide-react'
import CallerConsole from './components/CallerConsole.jsx'
import Transcript from './components/Transcript.jsx'
import BankConsole from './components/BankConsole.jsx'
import useVoiceDesk from './useVoiceDesk.js'

export default function App() {
  const desk = useVoiceDesk()
  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon"><AudioLines size={25} /></div>
          <div><strong>Team Vyuha</strong><p>Simulated Banking Voice Agent</p></div>
        </div>
        <span className="demo-badge"><ShieldCheck size={15} /> SIMULATED BANK – DEMO DATA</span>
      </header>
      <div className="config">
        <label className="key-field"><KeyRound size={17} /><span>Sarvam API key</span>
          <input type="password" placeholder={desk.offline ? "Switch off Offline Mock Mode" : "Enter subscription key"} value={desk.key} autoComplete="off"
            disabled={desk.active || desk.offline} onChange={(event) => desk.setKey(event.target.value)} />
        </label>
        <label className="switch-row"><input type="checkbox" role="switch" checked={desk.offline}
          disabled={desk.active} onChange={(event) => desk.setOffline(event.target.checked)} />
          Demo Offline Mock Mode
        </label>
      </div>
      <main className="workspace">
        <div className="workspace-heading">
          <h1>Voice operations console</h1>
          <span className={desk.active ? 'pill green' : 'pill'}><i className="dot" />{desk.active ? 'Call in progress' : 'Call idle'}</span>
        </div>
        {desk.error && <div className="error" role="alert">{desk.error}</div>}
        <div className="console-grid">
          <CallerConsole desk={desk} />
          <Transcript turns={desk.turns} active={desk.active} />
          <BankConsole desk={desk} />
        </div>
      </main>
      <audio ref={desk.audio} />
    </div>
  )
}
