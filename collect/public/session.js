/* lexic.live session: the personal token link IS the login.
   Every page loads this; it finds the token (?k= in the URL, then #k=, then this device's storage),
   asks upload.php who that is, and exposes:
     Session.token            the token or ""
     Session.whoami(fresh)    -> Promise<{ok, tag, group, can_invite, have, report, last_upload, report_at, …}>  (cached per page load unless fresh)
     Session.signIn(text)     accepts a pasted link, "?k=…", or the bare code; stores it and reloads
     Session.signOut()        forgets this device
     Session.lang / setLang   "en" | "es", shared with the recorder
     Session.url(path)        path with ?k= appended
     Session.progress(me)     {parts, talks, complete} from whoami().have; complete = all five story parts and the three talks
     Session.processing(me)   a report is due: the five story parts are in (that is what a report needs; talks are optional) and
                              there is no report yet, or it is older than the newest recording (a re-recorder has an old one)
*/
const Session = (() => {
  const API = "/collect/upload.php";
  const read = k => { try { return localStorage.getItem(k) || ""; } catch (e) { return ""; } };
  const write = (k, v) => { try { v === null ? localStorage.removeItem(k) : localStorage.setItem(k, v); } catch (e) {} };
  const fromText = t => { const m = String(t || "").match(/(?:[?&#]k=)?([A-Za-z0-9_-]{8,})\s*$/); return m ? m[1] : ""; };
  let token = new URLSearchParams(location.search).get("k") || new URLSearchParams(location.hash.replace(/^#/, "")).get("k") || "";
  if (token) write("collect_k", token); else token = read("collect_k");
  let me = null;   // the promise, so the header and the page share one fetch
  const ask = async () => {
    if (!token) return { ok: false, error: "no token" };
    let j; try { const r = await fetch(API + "?k=" + encodeURIComponent(token), { cache: "no-store" }); j = await r.json(); }
    catch (e) { j = { ok: false, error: "network" }; }
    if (!j.ok && j.error !== "network") { write("collect_k", null); token = ""; }   // a dead link is forgotten
    return j;
  };
  const whoami = fresh => (!fresh && me) || (me = ask());
  const signIn = text => { const k = fromText(text); if (!k) return false; write("collect_k", k); location.href = location.pathname + "?k=" + encodeURIComponent(k); return true; };
  const signOut = () => { write("collect_k", null); write("collect_lang", null); location.href = location.pathname; };
  const lang = read("collect_lang") || ((navigator.language || "en").toLowerCase().startsWith("es") ? "es" : "en");
  const setLang = l => { write("collect_lang", l); };
  const url = path => path + (path.includes("?") ? "&" : "?") + "k=" + encodeURIComponent(token);
  const progress = me => { const h = (me && me.have) || {};
    const parts = Math.min(5, [1, 2, 3, 4, 5].filter(n => h["passage_p" + n]).length + (h.passage ? 5 : 0)), talks = Object.keys(h).filter(k => k.startsWith("talk_")).length;
    return { parts, talks, complete: parts >= 5 && talks >= 3 }; };
  const processing = me => !!(me && me.ok && me.last_upload) && progress(me).parts >= 5 && (!me.report_at || Date.parse(me.report_at) < Date.parse(me.last_upload));
  return { get token() { return token; }, whoami, signIn, signOut, lang, setLang, url, progress, processing, API };
})();
