import { useEffect, useRef, useState } from 'react'
import { Braces, ChevronDown, Headset, MessageSquareText, Radio, UserRound } from 'lucide-react'

const formatTime = (stamp) => new Date(stamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
const ms = (value) => value == null ? '—' : value + ' ms'

function callerText(packet) {
  if (packet.event === 'verification_result') return packet.verified ? 'T-PIN verified on keypad' : 'Keypad verification failed'
  if (packet.type === 'dtmf_verification') return packet.verified ? 'T-PIN verified on keypad' : 'Keypad verification failed'
  if (packet.type === 'app_approval') return packet.approved ? 'Mobile approval accepted' : 'Mobile approval denied'
  return packet.transcript || 'No speech detected'
}

export default function Transcript({ turns, active }) {
  const [direction, setDirection] = useState('outgoing')
  const [selected, setSelected] = useState('latest')
  const feed = useRef(null)
  const last = turns.at(-1)
  const inspected = turns.find((turn) => turn.id === Number(selected)) || last
  const audioTurn = [...turns].reverse().find((turn) => turn.incoming)
  useEffect(() => {
    if (feed.current) feed.current.scrollTop = feed.current.scrollHeight
  }, [last?.id])

  return (
    <section className="panel transcript">
      <h2 className="panel-title"><MessageSquareText size={18} /> Live transcript <span className="pill quiet">Redacted</span></h2>
      <div className="telemetry">
        <div><span>TTFA</span><strong>{ms(audioTurn?.outgoing?.ttfa_ms)}</strong></div>
        <div><span>Turn latency</span><strong>{ms(audioTurn?.outgoing?.turn_latency_ms)}</strong></div>
        <div><span>Turns</span><strong>{turns.length}</strong></div>
      </div>
      <div className="messages" ref={feed} role="log" aria-label="Redacted transcript">
        {!turns.length && <div className="empty-transcript">
          <div className="empty-icon"><Radio size={25} /></div>
          <h3>{active ? 'Ready for your first turn' : 'Waiting for a call'}</h3>
          <p>{active ? 'Use the mic or select a test utterance.' : 'Start a call to open the caller console.'}</p>
        </div>}
        {turns.map(({ id, incoming, outgoing, stamp, failed }) => (
          <div className="exchange" key={id}>
            {incoming && <div className="message">
              <div className="avatar caller-avatar"><UserRound size={16} /></div>
              <div className="message-content">
                <div className="message-meta"><strong>Caller</strong><time dateTime={stamp}>{formatTime(stamp)}</time></div>
                <div className="bubble user-bubble">{callerText(incoming)}</div>
                {(incoming.event || incoming.type) === 'user_transcript' && <div className="tags">
                  <span className="pill">{incoming.detected_language || incoming.language_code}</span>
                  <span className={incoming.stt_confidence >= .85 ? 'pill green' : 'pill amber'}>
                    STT {incoming.stt_confidence == null ? 'unavailable' : Math.round(incoming.stt_confidence * 100) + '%'}
                  </span>
                  {incoming.barge_in && <span className="pill amber">Barge-in</span>}
                </div>}
              </div>
            </div>}
            {outgoing ? <div className="message">
              <div className="avatar agent-avatar"><Headset size={17} /></div>
              <div className="message-content">
                <div className="message-meta"><strong>Agent</strong><time dateTime={stamp}>{formatTime(stamp)}</time></div>
                <div className="bubble agent-bubble">{outgoing.spoken_response}</div>
                <div className="tags"><span className="pill green">{outgoing.decision || outgoing.action}</span></div>
              </div>
            </div> : <p className="muted small">{failed ? 'Section B did not return a reply.' : 'Waiting for Section B…'}</p>}
          </div>
        ))}
      </div>
      <details className="inspector" open>
        <summary><Braces size={17} /> Payload inspector <ChevronDown size={16} className="chevron" /></summary>
        <div className="inspector-actions">
          <div className="segments" aria-label="Payload direction">
            <button aria-pressed={direction === 'incoming'} onClick={() => setDirection('incoming')}>A → B</button>
            <button aria-pressed={direction === 'outgoing'} onClick={() => setDirection('outgoing')}>B → A</button>
          </div>
          <select aria-label="Inspect turn" value={turns.some((turn) => turn.id === Number(selected)) ? selected : 'latest'}
            onChange={(event) => setSelected(event.target.value)}>
            <option value="latest">Latest turn</option>
            {turns.map((turn, index) => <option key={turn.id} value={turn.id}>Turn {index + 1}</option>)}
          </select>
        </div>
        <pre>{inspected?.[direction] ? JSON.stringify(inspected[direction], null, 2) : 'No payload'}</pre>
      </details>
    </section>
  )
}
