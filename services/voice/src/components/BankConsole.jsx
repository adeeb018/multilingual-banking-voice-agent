import { ChevronDown, CircleCheck, ClipboardList, CreditCard, Headset, Landmark, LockKeyhole, Smartphone, Timer, X } from 'lucide-react'

const authNames = { L0: 'Anonymous', L1: 'Verification pending', L2: 'T-PIN verified', L3: 'App approved' }
const channelNames = { ATM: 'ATM withdrawals', POS: 'Merchant payments (POS)', ECOM: 'Online payments (ECOM)' }

function rupees(value) {
  const amount = Number(value)
  if (!Number.isFinite(amount)) return value ?? '—'
  return '₹' + amount.toLocaleString('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
}

function cardStatus(status) {
  return String(status || '').toUpperCase()
}

export default function BankConsole({ desk }) {
  const { bank, audit, seconds, control } = desk
  const pending = bank.pending
  const verified = ['L2', 'L3'].includes(bank.auth_level)
  const profile = verified ? bank.profile : null
  const debit = profile?.cards?.find((card) => card.card_type === 'debit') || profile?.cards?.[0]
  const channels = verified ? (debit?.controls || bank.channels) : null

  return (
    <section className="panel bank">
      <h2 className="panel-title"><Smartphone size={18} /> Simulated bank app</h2>
      <div className="panel-body stack">
        {debit ? <div className="bank-card">
          <div className="bank-card-title"><CreditCard size={20} /><span>{debit.card_type === 'debit' ? 'Debit card' : 'Card'}{debit.variant ? ' · ' + debit.variant : ''}</span></div>
          <div className="card-number">XXXX-{debit.last4}</div>
          <div className="card-meta"><span>AU Bank · Demo</span><span className={'pill ' + (cardStatus(debit.status) === 'ACTIVE' ? 'green' : 'red')}>{cardStatus(debit.status)}</span></div>
        </div> : <div className="bank-card bank-card-empty">
          <div className="bank-card-title"><CreditCard size={20} /><span>Customer cards</span></div>
          <p>{verified ? 'Loading verified card and account details…' : 'Card and account details appear after T-PIN verification.'}</p>
        </div>}

        <div className="state-row"><span><LockKeyhole size={15} /> Authentication</span><span className="pill" title={authNames[bank.auth_level]}>{bank.auth_level} · {authNames[bank.auth_level]}</span></div>
        {(profile?.masked_mobile || control?.maskedMobile) &&
          <div className="state-row"><span>Registered mobile</span><span>{profile?.masked_mobile || control.maskedMobile}</span></div>}

        {profile && <>
          <div className="section-line">
            <h3><Landmark size={16} /> Accounts</h3>
            <div className="state-row"><span>Total balance</span><strong>{rupees(profile.total_balance)}</strong></div>
            {profile.accounts?.map((account) =>
              <div className="state-row" key={account.masked_account_no}>
                <span>{account.account_type} · {account.masked_account_no}</span>
                <span>{rupees(account.balance)}</span>
              </div>)}
          </div>

          {profile.cards?.filter((card) => card !== debit).map((card) =>
            <div className="section-line" key={card.card_type + card.last4}>
              <h3><CreditCard size={16} /> {card.card_type === 'credit' ? 'Credit card' : 'Card'}{card.variant ? ' · ' + card.variant : ''}</h3>
              <div className="state-row"><span>XXXX-{card.last4}</span><span className={'pill ' + (cardStatus(card.status) === 'ACTIVE' ? 'green' : 'red')}>{cardStatus(card.status)}</span></div>
              {card.outstanding != null && <div className="state-row"><span>Outstanding</span><span>{rupees(card.outstanding)}</span></div>}
              {card.available_limit != null && <div className="state-row"><span>Available limit</span><span>{rupees(card.available_limit)}</span></div>}
              {card.due_date && <div className="state-row"><span>Payment due</span><span>{card.due_date}</span></div>}
            </div>)}

          {!!profile.fds?.length && <div className="section-line">
            <h3>Fixed deposits</h3>
            {profile.fds.map((fd, index) =>
              <div className="state-row" key={fd.maturity_date + index}>
                <span>{rupees(fd.amount)} · {fd.interest_rate}%</span>
                <span>Matures {fd.maturity_date}</span>
              </div>)}
          </div>}

          {!!profile.loans?.length && <div className="section-line">
            <h3>Loans</h3>
            {profile.loans.map((loan, index) =>
              <div className="state-row" key={loan.next_emi_date + index}>
                <span>Outstanding {rupees(loan.outstanding)}</span>
                <span>EMI {rupees(loan.emi_amount)}</span>
              </div>)}
          </div>}
        </>}

        {channels && <div className="section-line bank-channels">
          <h3>Card channels</h3>
          {Object.entries(channels).map(([channel, enabled]) =>
            <div className="state-row" key={channel}><span>{channelNames[channel] || channel}</span>
              <span className={'channel-state ' + (enabled ? 'enabled' : '')}><i />{enabled ? 'On' : 'Off'}</span>
            </div>)}
        </div>}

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
            <strong>{bank.transfer.queue}</strong>
            <p>{bank.transfer.reason}</p>
            {(bank.transfer.handoff_id || bank.transfer.card) && <code>{bank.transfer.handoff_id || bank.transfer.card}</code>}
            {bank.transfer.call_summary && <details className="call-summary">
              <summary>Call summary</summary>
              <pre>{bank.transfer.call_summary}</pre>
            </details>}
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
