import React, { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { ShieldCheck, ShieldAlert, Link2, Activity, ArrowRight, LockKeyhole, ScanSearch, Info } from 'lucide-react';
import './style.css';

const API = import.meta.env.VITE_API_URL || 'http://localhost:8000';
function apiErrorMessage(detail, fallback) {
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) return detail.map(item => item?.msg || String(item)).join('; ');
  if (detail && typeof detail === 'object') return detail.message || detail.msg || JSON.stringify(detail);
  return fallback;
}
function reputationMessage(check) {
  if (check.status === 'match') return 'Google Safe Browsing found this URL on its unsafe-resource list. Google’s results are not guaranteed.';
  if (check.status === 'no_match') return 'Google Safe Browsing found no known threat-list match. That does not prove the URL is safe.';
  if (check.status !== 'unavailable') return 'Online lookup is off; this result uses the local URL model only.';
  const guidance = {
    invalid_api_key_or_api_disabled: 'Google rejected the API key or Safe Browsing API is not enabled. Check both in Google Cloud, update the key in Terminal, then restart the backend.',
    quota_exceeded: 'Google Safe Browsing quota was exceeded. Check your Google Cloud quota; this result uses the local URL model only.',
    timeout: 'Google Safe Browsing took too long to respond. This result uses the local URL model only.',
    network_error: 'Google Safe Browsing could not be reached due to a network issue. This result uses the local URL model only.',
  };
  return `${guidance[check.error_type] || 'Google Safe Browsing could not complete the lookup. This result uses the local URL model only.'} (Code: ${check.error_type || 'unavailable'})`;
}
function App() {
  const [page, setPage] = useState('home');
  const [url, setUrl] = useState('');
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [onlineLookup, setOnlineLookup] = useState(false);
  const [onlineLookupKnown, setOnlineLookupKnown] = useState(false);
  useEffect(() => {
    let active = true;
    fetch(`${API}/health`).then(r => r.json()).then(data => {
      if (active) { setOnlineLookup(Boolean(data.online_lookup_enabled)); setOnlineLookupKnown(true); }
    }).catch(() => { if (active) setOnlineLookupKnown(true); });
    return () => { active = false; };
  }, []);
  async function submit(e) {
    e.preventDefault(); setError(''); setResult(null);
    if (!url.trim()) { setError('Paste a URL to begin.'); return; }
    setLoading(true);
    try {
      const response = await fetch(`${API}/predict`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ url: url.trim() }) });
      const body = await response.json();
      if (!response.ok) throw new Error(apiErrorMessage(body.detail, 'The prediction service could not process this URL.'));
      setResult(body);
    } catch (err) { setError(err.message || 'Unable to reach the PhishGuard API. Check that the backend is running.'); }
    finally { setLoading(false); }
  }
  return <div className="app-shell">
    <header className="topbar"><a className="brand" onClick={() => setPage('home')}><span className="brand-icon"><ShieldCheck size={21}/></span><span>phishguard<span className="brand-ai">.ai</span></span></a><nav><button className={page==='home'?'active':''} onClick={()=>setPage('home')}>Overview</button><button className={page==='predict'?'active':''} onClick={()=>setPage('predict')}>URL scanner</button><button className={page==='about'?'active':''} onClick={()=>setPage('about')}>About model</button></nav><span className="status"><i/> URL-only analysis</span></header>
    <main>
      {page==='home' && <><section className="hero"><div className="eyebrow"><span className="pulse"/> CSE305 · MACHINE LEARNING PROJECT</div><h1>Pause before you<br/><em>click.</em></h1><p className="lede">A machine learning assistant that examines the structure of a URL to flag patterns commonly associated with phishing.</p><button className="primary" onClick={()=>setPage('predict')}>Scan a URL <ArrowRight size={17}/></button><div className="hero-note"><LockKeyhole size={14}/> URLs are analyzed as text. We never open the website.</div><div className="orb orb-one"/><div className="orb orb-two"/></section><section className="feature-row"><article><div className="feature-icon blue"><Link2/></div><h3>URL structure</h3><p>Length, hostname, path, encoding and character patterns become model features.</p></article><article><div className="feature-icon green"><Activity/></div><h3>Instant signal</h3><p>A trained pipeline returns a phishing probability and a readable risk summary.</p></article><article><div className="feature-icon amber"><Info/></div><h3>Decision support</h3><p>Use the result as a warning cue. URL patterns alone cannot prove a site is safe.</p></article></section><section className="callout"><div><span className="eyebrow">HOW IT WORKS</span><h2>Text in. Risk signal out.</h2><p>Paste a link and PhishGuard extracts lexical signals locally within the model pipeline, then returns a probability. It makes no DNS, certificate, WHOIS or page-content requests.</p></div><button className="text-button" onClick={()=>setPage('about')}>Explore model <ArrowRight size={15}/></button></section></>}
      {page==='predict' && <section className="scanner-page"><div className="eyebrow"><ScanSearch size={15}/> URL SCANNER</div><h1>Check a link<br/><em>before you go.</em></h1><p className="lede">Paste the full URL. We’ll inspect its text patterns without visiting the page.</p><form className="scan-form" onSubmit={submit}><label htmlFor="url">URL to analyze</label><div className="input-wrap"><Link2 size={18}/><input id="url" value={url} onChange={e=>setUrl(e.target.value)} placeholder="https://example.com/account" maxLength="2048"/><button disabled={loading}>{loading?'Analyzing…':'Analyze URL'} {!loading&&<ArrowRight size={16}/>}</button></div><small>Up to 2,048 characters · Do not paste private or secret links</small></form>{onlineLookupKnown&&<div className={`privacy-note ${onlineLookup?'online':''}`}>{onlineLookup?'Google Safe Browsing lookup is on. Each submitted URL is sent to Google for a threat-list check.':'Online lookup is off. Only URL text is analyzed locally by the model.'}</div>}{error&&<div className="error-box"><ShieldAlert size={18}/><span>{error}</span></div>}{result&&<section className={`result-card ${result.probability_phishing >= 0.4 && result.probability_phishing <= 0.6 ? 'uncertain' : result.label?'danger':'safe'}`}><div className="result-head"><div className="result-icon">{result.probability_phishing >= 0.4 && result.probability_phishing <= 0.6?<Info/>:result.label?<ShieldAlert/>:<ShieldCheck/>}</div><div><div className="eyebrow">MODEL ASSESSMENT</div><h2>{result.probability_phishing >= 0.4 && result.probability_phishing <= 0.6?'Uncertain — review this URL':result.prediction==='phishing'?'Potential phishing':'Likely legitimate'}</h2></div><span className={`risk ${result.risk_level}`}>{result.risk_level} risk</span></div><div className="prob-label"><span>Phishing probability</span><b>{(result.probability_phishing*100).toFixed(1)}%</b></div><div className="meter"><i style={{width:`${result.probability_phishing*100}%`}}/></div><div className="signals"><b>Why this score?</b><ul>{result.top_signals.map((s,i)=><li key={i}>{s}</li>)}</ul></div>{result.reputation_check&&<div className="reputation-note">{reputationMessage(result.reputation_check)}</div>}{result.model_probability_phishing!==undefined&&Math.abs(result.model_probability_phishing-result.probability_phishing)>0.01&&<div className="model-score">Local URL-text model score: {(result.model_probability_phishing*100).toFixed(1)}%</div>}<div className="result-foot">Model {result.model_version} · Feature impacts are one-at-a-time estimates, not proof.</div></section>}</section>}
      {page==='about' && <section className="about-page"><div className="eyebrow"><Info size={15}/> ABOUT THE MODEL</div><h1>What’s behind<br/><em>the signal.</em></h1><p className="lede">A transparent, classroom-built URL classifier designed to demonstrate an end-to-end machine learning workflow.</p><div className="about-grid"><article><h3>Input features</h3><p>URL and hostname length, character counts and ratios, entropy, subdomains, IP host, HTTPS, suspicious keywords, brand placement, punycode, percent encoding, path depth and file extension.</p></article><article><h3>Model & metrics</h3><p>Model name, version and held-out metrics are written by the training run to <code>models/metrics.json</code>. Train on the documented dataset to populate actual results; no metrics are prefilled.</p><a href={`${API}/health`} target="_blank" rel="noreferrer">Check API status <ArrowRight size={14}/></a></article><article><h3>Limitations</h3><p>Attackers change URL patterns. A phishing page can use a clean URL, and legitimate sites may look unusual. This model does not inspect page content or verify ownership.</p></article><article><h3>Responsible use</h3><p>Use as one layer alongside browser protections, allowlists, reporting and human review. Avoid automatically blocking based only on this educational model.</p></article></div></section>}
    </main><footer><span>PHISHGUARD AI <span className="muted">· CSE305 ML Fundamentals</span></span><span>URL text analysis · no page visits</span></footer>
  </div>
}
createRoot(document.getElementById('root')).render(<App/>);
