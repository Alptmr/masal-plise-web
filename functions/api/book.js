// POST /api/book  {type, plz, day, start, name, street, city, phone, email, note}
// Prüft, ob der Termin noch frei ist, und trägt ihn in den Google-Kalender ein.
import {CFG, suggest, isOffered, plzOf} from '../../assets/termine.js';
import {listEvents, insertEvent, todayBerlin} from '../_lib/gcal.js';
import {loadPlz} from './slots.js';

const clean = (v, n = 200) => String(v || '').replace(/[\u0000-\u001f]/g, ' ').trim().slice(0, n);

export async function onRequestPost({request, env}) {
 let b; try { b = await request.json(); } catch (e) { return Response.json({error: 'Ungültige Anfrage'}, {status: 400}); }
 const type = b.type === 'video' ? 'video' : 'aufmass', plz = clean(b.plz, 5), day = clean(b.day, 10), start = +b.start;
 if (!/^\d{4}-\d{2}-\d{2}$/.test(day) || !Number.isInteger(start) || !clean(b.name) || !clean(b.phone)) return Response.json({error: 'Angaben unvollständig'}, {status: 400});
 if (type === 'aufmass' && !/^\d{5}$/.test(plz)) return Response.json({error: 'PLZ fehlt'}, {status: 400});
 try {
  const [events, plzMap] = await Promise.all([listEvents(env, plzOf, CFG.days), loadPlz(request)]);
  const list = suggest({events, plzMap, plz: plz || CFG.home, type, today: todayBerlin()});
  if (!isOffered(list, day, start)) return Response.json({error: 'Dieser Termin ist leider nicht mehr frei.', days: list}, {status: 409});
  const name = clean(b.name), addr = type === 'aufmass' ? `${clean(b.street)}, ${plz} ${clean(b.city)}` : '';
  const id = await insertEvent(env, {day, start, dur: type === 'video' ? CFG.videoMin : CFG.windowMin,
   summary: `${type === 'video' ? 'Video-Aufmaß' : 'Aufmaß (Zeitfenster)'} – ${name}`, location: addr,
   description: `${type === 'video' ? '' : 'Kunde ca. 30 Min. vor Ankunft anrufen!\n'}Telefon: ${clean(b.phone)}\nE-Mail: ${clean(b.email)}\n${clean(b.note, 1000)}\n\nGebucht über die Website.`});
  return Response.json({ok: true, id});
 } catch (e) {
  return Response.json({error: String(e.message || e)}, {status: 502});
 }
}
