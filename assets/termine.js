// Terminvorschläge für Aufmaß vor Ort und Video-Aufmaß.
// Wird im Browser (Demo) und in der Cloudflare-Funktion (echter Google-Kalender) gleich verwendet.
// Alle Zeiten in Minuten ab Mitternacht, Ortszeit Europe/Berlin; Tage als 'YYYY-MM-DD'.

export const CFG = {
 days: 14,                 // so weit im Voraus werden Termine angeboten
 hours: {1: [8, 18], 2: [8, 18], 3: [8, 18], 4: [8, 18], 5: [8, 18], 6: [9, 14]}, // Mo–Sa, So frei
 aufmassMin: 45,           // Dauer Aufmaß vor Ort
 windowMin: 120,           // Kunde bekommt ein Zeitfenster (z. B. 08:00–10:00), Anruf 30 Min. vor Ankunft
 nearGapMin: 60,           // „direkt davor/danach“: höchstens so viel Leerlauf zum Nachbartermin
 videoMin: 15,             // Dauer Video-Aufmaß
 nearKm: 20,               // „in der Nähe“: bis zu dieser Entfernung zu einem bestehenden Termin
 kmh: 45,                  // Durchschnittstempo für die Fahrzeit
 bufferMin: 10,            // Puffer zusätzlich zur Fahrzeit
 home: '44651',            // Abfahrt: Lager Herne
 maxDays: 6,               // so viele Tage zeigen wir dem Kunden
};

export function parsePlz(text) {
 const m = {}; String(text).split(';').forEach(x => { const [k, a, b] = x.split(','); if (k) m[k] = [+a, +b]; }); return m;
}
// Straßen-km grob: Luftlinie × 1,3
export function km(plzMap, a, b) {
 const A = plzMap[a], B = plzMap[b]; if (!A || !B) return null;
 const r = Math.PI / 180, dl = (B[0] - A[0]) * r, dg = (B[1] - A[1]) * r;
 const h = Math.sin(dl / 2) ** 2 + Math.cos(A[0] * r) * Math.cos(B[0] * r) * Math.sin(dg / 2) ** 2;
 return Math.round(2 * 6371 * Math.asin(Math.sqrt(h)) * 1.3);
}
const drive = k => Math.round((k == null ? 30 : k) / CFG.kmh * 60) + CFG.bufferMin;
export const plzOf = s => { const m = String(s || '').match(/\b(\d{5})\b/); return m ? m[1] : null; };
export const hm = m => `${String(Math.floor(m / 60)).padStart(2, '0')}:${String(m % 60).padStart(2, '0')}`;
const dow = d => new Date(d + 'T12:00:00Z').getUTCDay();
export function nextDays(today, n) { const out = []; const t = new Date(today + 'T12:00:00Z'); for (let i = 1; i <= n; i++) { const x = new Date(t.getTime() + i * 864e5); out.push(x.toISOString().slice(0, 10)); } return out; }

// events: [{day, start, end, plz}] (Minuten); type: 'aufmass' | 'video'
export function suggest({events, plzMap, plz, type, today}) {
 const days = nextDays(today, CFG.days).filter(d => CFG.hours[dow(d)]);
 const out = [];
 for (const day of days) {
  const [h0, h1] = CFG.hours[dow(day)], open = h0 * 60, close = h1 * 60;
  const ev = events.filter(e => e.day === day).sort((a, b) => a.start - b.start);
  // belegte Zeiten inkl. Fahrt zu/von jedem Vor-Ort-Termin
  const busy = ev.map(e => [e.start - (e.plz ? drive(null) : 0), e.end + (e.plz ? drive(null) : 0)]);
  const free = (s, e, list = busy) => s >= open && e <= close && !list.some(([a, b]) => s < b && e > a);
  if (type === 'video') {
   const strict = ev.map(e => [e.start - (e.plz ? 30 : 0), e.end + (e.plz ? 30 : 0)]);
   const slots = [];
   for (let s = open; s + CFG.videoMin <= close; s += 15) if (free(s, s + CFG.videoMin, strict)) slots.push(s);
   if (slots.length) out.push({day, slots: thin(slots, 8), tag: null});
  } else {
   const D = CFG.aufmassMin, W = CFG.windowMin, wins = [];
   for (let w = open; w + W <= close; w += W) wins.push(w);
   // Besuch (45 Min.) irgendwo im Fenster möglich? cond(s) = zusätzliche Bedingung
   const fits = (w, cond, list) => { for (let s = w; s + D <= w + W; s += 15) if (free(s, s + D, list) && cond(s)) return true; return false; };
   const near = ev.map(e => ({e, k: e.plz ? km(plzMap, e.plz, plz) : null})).filter(x => x.k != null && x.k <= CFG.nearKm);
   if (near.length) {
    const nk = Math.min(...near.map(x => x.k)), list = ev.map(x => [x.start, x.end]);
    const ok = wins.filter(w => fits(w, s => near.some(({e, k}) => { const t = drive(k); return (s >= e.end + t && s - e.end - t <= CFG.nearGapMin) || (s + D + t <= e.start && e.start - s - D - t <= CFG.nearGapMin); })
     && ev.every(x => s >= x.end + drive(x.plz ? km(plzMap, x.plz, plz) : null) || s + D + drive(x.plz ? km(plzMap, x.plz, plz) : null) <= x.start), list));
    if (ok.length) out.push({day, slots: ok, tag: 'near', km: nk, len: W});
   } else if (!ev.length) { // ganz freier Tag: Anfahrt vom Lager
    const t = drive(km(plzMap, CFG.home, plz)), ok = wins.filter(w => fits(w, s => s >= open + t, []));
    if (ok.length) out.push({day, slots: ok, tag: 'free', len: W});
   }
  }
 }
 if (type === 'video') return out.slice(0, CFG.maxDays);
 // zuerst Tage mit Terminen in der Nähe, dann freie Tage – jeweils chronologisch
 return out.filter(d => d.tag === 'near').concat(out.filter(d => d.tag === 'free')).slice(0, CFG.maxDays).sort((a, b) => a.day < b.day ? -1 : 1);
}
const round15 = m => Math.ceil(m / 15) * 15;
const thin = (a, n) => a.length <= n ? a : Array.from({length: n}, (_, i) => a[Math.round(i * (a.length - 1) / (n - 1))]);

// Prüft vor dem Buchen, ob ein gewählter Termin (noch) angeboten wird
export function isOffered(list, day, start) { return list.some(d => d.day === day && d.slots.includes(start)); }
