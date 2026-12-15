/* lexic.live shared page helpers (TASKS 30). Load after /collect/session.js.

     Site.lang                 "en" | "es": ?lang= in the URL wins (and is remembered), else the device's choice
     Site.i18n({en:{…}, es:{…}}) -> t(key, ...args); a value may be a function of args; missing Spanish falls back to
                               English. t.apply(root) fills [data-t] (as text) and [data-th] (as HTML: our own strings,
                               never data) and sets <html lang>.
     Site.header({page, onLang, extra}) renders the shared header as the first child of <main> (or <body>): brand, links
                               (Your analysis / Your reading appear once they exist for the signed-in person), and the
                               EN/ES switch. Without onLang, switching language reloads the page; with it, the page
                               re-renders itself (the recorder does, so an open recording is not lost). extra: page links
                               after the site's, [{id, href, en, es}]; the page may hide them by id.
                               While Session.processing(me), Analysis shows (even before a first report) as "Analysis ·
                               processing…", and whoami is re-asked every 30 s until it is "Analysis · ready"; each answer is
                               sent to the page as a "site:me" event (detail: the whoami) for pages that show the wait too.
     Site.syncLang(l)           for a page that picks the language itself: updates the header and the stored choice.
*/
const Site = (() => {
  const Q = new URLSearchParams(location.search);
  let lang = Q.get("lang");
  if (lang === "en" || lang === "es") Session.setLang(lang); else lang = Session.lang;

  function i18n(dict) {
    const t = (k, ...a) => {
      const v = dict[lang] && dict[lang][k] != null ? dict[lang][k] : dict.en && dict.en[k];
      return typeof v === "function" ? v(...a) : v != null ? v : k;
    };
    const has = k => (dict[lang] && dict[lang][k] != null) || (dict.en && dict.en[k] != null);
    t.apply = (root = document) => {      // a key in neither language leaves the page's own (English) text in place
      root.querySelectorAll("[data-t]").forEach(el => { if (has(el.dataset.t)) el.textContent = t(el.dataset.t); });
      root.querySelectorAll("[data-th]").forEach(el => { if (has(el.dataset.th)) el.innerHTML = t(el.dataset.th); });
      document.documentElement.lang = lang;
    };
    return t;
  }

  const L = {
    en: { home: "Home", record: "Record", report: "Analysis", inspect: "Reading", vowels: "Vowels", drill: "Drill", proc: "processing…", ready: "ready" },
    es: { home: "Inicio", record: "Grabar", report: "Análisis", inspect: "Lectura", vowels: "Vocales", drill: "Práctica", proc: "procesando…", ready: "listo" },
  };
  // [key, path, needs a sign-in, shown only when this is true of whoami() (always on its own page)]
  const NAV = [["home", "/", false], ["record", "/collect/", true, me => !Session.progress(me).complete],   // a finished recording needs no menu entry; home keeps a small re-record link
               ["report", Session.API + "?report=1", true, me => me.report], ["inspect", "/collect/inspect.html", true, me => me.inspect],
               ["vowels", "/collect/vowels.html", false], ["drill", "/drill/", true]];

  let relabel = null, wait = "";   // wait: "proc" | "ready" | "" (the Analysis link's marker)
  function header(opts = {}) {
    const host = document.querySelector("main") || document.body;
    const h = document.createElement("header"); h.className = "site-head";
    const brand = document.createElement("a"); brand.className = "brand"; brand.textContent = "lexic.live"; brand.href = Session.token ? Session.url("/") : "/";
    const nav = document.createElement("nav"); nav.setAttribute("aria-label", "site");
    const seg = document.createElement("span"); seg.className = "seg"; seg.setAttribute("role", "group"); seg.setAttribute("aria-label", "language");
    const links = {};
    for (const [key, path, signed, needs] of NAV) {
      if (signed && !Session.token) continue;
      const a = document.createElement("a"); a.href = signed ? Session.url(path) : path; a.dataset.k = key;
      if (key === opts.page) { a.className = "here"; a.setAttribute("aria-current", "page"); }
      if (needs && key !== opts.page) a.hidden = true;
      links[key] = a; nav.append(a);
    }
    for (const x of opts.extra || []) { const a = document.createElement("a"); a.href = x.href; a.id = x.id; a.dataset.en = x.en; a.dataset.es = x.es || x.en; nav.append(a); }
    const label = () => { for (const k in links) links[k].textContent = L[lang][k] + (k === "report" && wait ? " · " + L[lang][wait] : ""); nav.querySelectorAll("a[data-en]").forEach(a => { a.textContent = a.dataset[lang]; }); seg.querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.l === lang)); };
    for (const [l, name] of [["en", "English"], ["es", "Español"]]) {
      const b = document.createElement("button"); b.type = "button"; b.dataset.l = l; b.textContent = name; seg.append(b);
      b.onclick = () => {
        if (l === lang) return;
        Session.setLang(l); lang = l;
        if (opts.onLang) { label(); opts.onLang(l); return; }
        const q = new URLSearchParams(location.search); q.delete("lang"); const s = q.toString();
        location.href = location.pathname + (s ? "?" + s : "") + location.hash;
      };
    }
    h.append(brand, nav, seg); host.prepend(h); label(); relabel = label;
    if (Session.token) Session.whoami().then(me => {
      if (!me || !me.ok) return;
      for (const [key, , , needs] of NAV) if (needs && links[key] && needs(me)) links[key].hidden = false;
      if (!Session.processing(me)) return;
      const mark = me => { wait = Session.processing(me) ? "proc" : "ready"; links.report.hidden = false; label();   // no report yet: home has the wait
        links.report.href = Session.url(me.report ? Session.API + "?report=1" : "/"); };
      mark(me);
      const poll = setInterval(async () => {   // until the report is newer than the recording
        const j = await Session.whoami(true); if (!j || !j.ok) return;
        mark(j); dispatchEvent(new CustomEvent("site:me", { detail: j })); if (wait === "ready") clearInterval(poll);
      }, 30000);
    });
    return h;
  }

  // a page that chooses the language itself (the recorder, for its Spanish-learner group) keeps the header in step
  const syncLang = l => { if (l !== "en" && l !== "es") return; lang = l; Session.setLang(l); if (relabel) relabel(); };
  return { get lang() { return lang; }, i18n, header, syncLang };
})();
