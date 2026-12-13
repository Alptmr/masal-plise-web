// Google-Kalender über ein Dienstkonto (Service Account).
// Einrichtung: siehe docs/kalender.md. Benötigte Cloudflare-Variablen:
//   GCAL_SA_JSON  – JSON-Schlüssel des Dienstkontos (als Secret)
//   GCAL_ID       – Kalender-ID (z. B. die E-Mail-Adresse des Kalenders)
const TOKEN_URL = 'https://oauth2.googleapis.com/token';
const API = 'https://www.googleapis.com/calendar/v3';
const TZ = 'Europe/Berlin';

const b64url = buf => btoa(String.fromCharCode(...new Uint8Array(buf))).replace(/=+$/, '').replace(/\+/g, '-').replace(/\//g, '_');
const b64urlStr = s => b64url(new TextEncoder().encode(s));

async function accessToken(env) {
 const sa = JSON.parse(env.GCAL_SA_JSON), now = Math.floor(Date.now() / 1000);
 const head = b64urlStr(JSON.stringify({alg: 'RS256', typ: 'JWT'}));
 const claim = b64urlStr(JSON.stringify({iss: sa.client_email, scope: 'https://www.googleapis.com/auth/calendar', aud: TOKEN_URL, iat: now, exp: now + 3600}));
 const pem = sa.private_key.replace(/-----[^-]+-----/g, '').replace(/\s+/g, '');
 const der = Uint8Array.from(atob(pem), c => c.charCodeAt(0));
 const key = await crypto.subtle.importKey('pkcs8', der, {name: 'RSASSA-PKCS1-v1_5', hash: 'SHA-256'}, false, ['sign']);
 const sig = await crypto.subtle.sign('RSASSA-PKCS1-v1_5', key, new TextEncoder().encode(`${head}.${claim}`));
 const r = await fetch(TOKEN_URL, {method: 'POST', headers: {'content-type': 'application/x-www-form-urlencoded'},
  body: new URLSearchParams({grant_type: 'urn:ietf:params:oauth:grant-type:jwt-bearer', assertion: `${head}.${claim}.${b64url(sig)}`})});
 if (!r.ok) throw new Error('Google-Anmeldung fehlgeschlagen: ' + r.status);
 return (await r.json()).access_token;
}

// Datum + Minuten in Berliner Ortszeit
function local(iso) {
 const p = Object.fromEntries(new Intl.DateTimeFormat('en-CA', {timeZone: TZ, year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hourCycle: 'h23'})
  .formatToParts(new Date(iso)).map(x => [x.type, x.value]));
 return {day: `${p.year}-${p.month}-${p.day}`, min: +p.hour * 60 + +p.minute};
}
export const todayBerlin = () => new Intl.DateTimeFormat('en-CA', {timeZone: TZ}).format(new Date());

// Termine der nächsten Tage als [{day, start, end, plz}]
export async function listEvents(env, plzOf, days) {
 const tok = await accessToken(env), from = new Date(), to = new Date(Date.now() + (days + 1) * 864e5);
 const q = new URLSearchParams({timeMin: from.toISOString(), timeMax: to.toISOString(), singleEvents: 'true', orderBy: 'startTime', maxResults: '250'});
 const r = await fetch(`${API}/calendars/${encodeURIComponent(env.GCAL_ID)}/events?${q}`, {headers: {authorization: 'Bearer ' + tok}});
 if (!r.ok) throw new Error('Kalender nicht lesbar: ' + r.status);
 const out = [];
 for (const e of (await r.json()).items || []) {
  if (e.status === 'cancelled' || e.transparency === 'transparent') continue;
  if (e.start.date) { // ganztägig: Tag komplett belegt
   out.push({day: e.start.date, start: 0, end: 24 * 60, plz: null}); continue;
  }
  const a = local(e.start.dateTime), b = local(e.end.dateTime);
  out.push({day: a.day, start: a.min, end: a.day === b.day ? b.min : 24 * 60, plz: plzOf(e.location) || plzOf(e.summary)});
 }
 return out;
}

export async function insertEvent(env, {day, start, dur, summary, location, description}) {
 const tok = await accessToken(env), t = m => `${day}T${String(Math.floor(m / 60)).padStart(2, '0')}:${String(m % 60).padStart(2, '0')}:00`;
 const r = await fetch(`${API}/calendars/${encodeURIComponent(env.GCAL_ID)}/events`, {method: 'POST',
  headers: {authorization: 'Bearer ' + tok, 'content-type': 'application/json'},
  body: JSON.stringify({summary, location, description, start: {dateTime: t(start), timeZone: TZ}, end: {dateTime: t(start + dur), timeZone: TZ}})});
 if (!r.ok) throw new Error('Termin konnte nicht eingetragen werden: ' + r.status);
 return (await r.json()).id;
}
