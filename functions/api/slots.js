// GET /api/slots?type=aufmass|video&plz=44135  →  {days:[{day, slots:[Minuten], tag, km}]}
import {CFG, suggest, parsePlz, plzOf} from '../../assets/termine.js';
import {listEvents, todayBerlin} from '../_lib/gcal.js';

export async function loadPlz(request) {
 const r = await fetch(new URL('/vendor/plz-nrw.txt', request.url)); return parsePlz(await r.text());
}

export async function onRequestGet({request, env}) {
 const u = new URL(request.url), type = u.searchParams.get('type') === 'video' ? 'video' : 'aufmass', plz = u.searchParams.get('plz') || '';
 if (type === 'aufmass' && !/^\d{5}$/.test(plz)) return Response.json({error: 'PLZ fehlt'}, {status: 400});
 try {
  const [events, plzMap] = await Promise.all([listEvents(env, plzOf, CFG.days), loadPlz(request)]);
  const days = suggest({events, plzMap, plz: plz || CFG.home, type, today: todayBerlin()});
  return Response.json({days}, {headers: {'cache-control': 'no-store'}});
 } catch (e) {
  return Response.json({error: String(e.message || e)}, {status: 502});
 }
}
