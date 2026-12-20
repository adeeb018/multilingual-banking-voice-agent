import { ChevronDown, CircleCheck, ClipboardList, CreditCard, Headset, LockKeyhole, Smartphone, Timer, X } from 'lucide-react'

const authNames = { L0: 'Anonymous', L1: 'Verification pending', L2: 'T-PIN verified', L3: 'App approved' }

export default function BankConsole({ desk }) {
  const { bank, audit, seconds } = desk
  const pending = bank.pending
  const connected = desk.conversationEnabled
  const remoteCard = bank.remoteCard
  const status = connected ? remoteCard?.status?.toUpperCase() || 'UNKNOWN' : bank.card_status
  const channels = connected ? (remoteCard?.channels || {}) : bank.channels
  return (
    <section className="panel bank">
      <h2 className="panel-title"><Smartphone size={18} /> Simulated bank app</h2>
      <div className="panel-body stack">
        <div className="bank-card">
          <div className="bank-card-title"><CreditCard size={20} /><span>{connected ? (remoteCard ? `${remoteCard.card_type} card` : 'Selected card') : 'Demo debit card'}</span></div>
          <div className="card-number">{connected ? (remoteCard ? `Ending ${remoteCard.last4}` : 'No card selected') : 'XXXX-4512'}</div>
          <div className="card-meta"><span>AU Bank · Demo</span><span className={'pill ' + (status === 'ACTIVE' ? 'green' : status === 'BLOCKED' ? 'red' : '')}>{status}</span></div>
        </div>
        <div className="state-row"><span><LockKeyhole size={15} /> Authentication</span><span className="pill" title={authNames[bank.auth_level]}>{bank.auth_level} · {authNames[bank.auth_level]}</span></div>
        <div className="section-line bank-channels">
          <h3>Card channels</h3>
          {(connected ? ['ATM', 'ECOM', 'POS'].map(channel => [channel, channels[channel]]) : Object.entries(channels)).map(([channel, enabled]) =>
            <div className="state-row" key={channel}><span>{channel === 'ATM' ? 'ATM withdrawals' : channel === 'POS' ? 'Shop payments (POS)' : 'Online payments (ECOM)'}</span>
              <span className={'channel-state ' + (enabled ? 'enabled' : '')}><i />{enabled === undefined ? 'Unknown' : enabled ? 'On' : 'Off'}</span>
            </div>)}
        </div>

        {pending && <section className="pending-card" aria-label={pending.phase === 'PREPARE' ? 'Card block confirmation' : 'Mobile app approval'}>
          <h3>{pending.phase === 'PREPARE' ? <Timer size={17} /> : <Smartphone size={17} />}
            {pending.phase === 'PREPARE' ? 'Confirm card block' : 'Mobile approval request'}</h3>
          <div className="state-row"><code>{pending.confirmation_token}</code><strong>{seconds}s</strong></div>
          <progress value={seconds} max={60} aria-label="Confirmation time remaining" />
          {pending.phase === 'PREPARE' ? <p>Say Yes or Haan to confirm.</p> : <>
            <p>{pending.confirmed ? 'Approve turning off ' + pending.channel + ' usage.' : 'Say Yes or Haan to enable approval.'}</p>
            <div className="approval-actions">
              <button className="button primary" disabled={!desk.canInput || !pending.confirmed} onClick={() => desk.push(true)}><CircleCheck size={15} /> Approve</button>
              <button className="button" disabled={!desk.canInput} onClick={() => desk.push(false)}><X size={15} /> Deny</button>
            </div>
          </>}
        </section>}

        <section className="section-line">
          <h3><Headset size={17} /> Warm transfer</h3>
          {bank.transfer ? <div className="transfer-card" role="status">
            <strong>{bank.transfer.queue}</strong><p>{bank.transfer.reason}</p><code>{bank.transfer.card}</code>
          </div> : <p className="muted small">No transfer queued</p>}
        </section>

        <details className="audit" open>
          <summary><ClipboardList size={17} /> Call audit log <span className="pill">{audit.length}</span><ChevronDown size={16} className="chevron" /></summary>
          <ol className="audit-list" aria-label="call_audit_logs">
            {!audit.length && <li className="muted small">No events yet</li>}
            {audit.map((item) => <li className="audit-event" key={item.id}>
              <i className="dot" /><div><strong>{item.event}</strong>
                <time dateTime={item.timestamp}>{new Date(item.timestamp).toLocaleTimeString()}</time>
                {item.auth_level && <span className="muted small">{item.auth_level} · turn {item.turn_id}</span>}
                {item.interrupted_text && <p className="muted small">{item.interrupted_text}</p>}
              </div>
            </li>)}
          </ol>
        </details>
      </div>
    </section>
  )
}
