"use strict";
// Light / dark theme, with an automatic mode that follows sunrise and sunset at the viewer's location.
// Loaded in <head> so the theme is set before the page paints. app.js listens for "studio-theme".
(function () {
  // Representative city per time zone (lat, lon, Chinese name, English name). A page served over plain http on a LAN cannot use the
  // browser's geolocation, so the time zone is the default way to place the viewer; "locate()" refines it when allowed.
  const ZONES = {
    "Asia/Shanghai": [31.23, 121.47, "上海", "Shanghai"], "Asia/Chongqing": [29.56, 106.55, "重庆", "Chongqing"], "Asia/Harbin": [45.8, 126.53, "哈尔滨", "Harbin"],
    "Asia/Urumqi": [43.83, 87.62, "乌鲁木齐", "Urumqi"], "Asia/Hong_Kong": [22.32, 114.17, "香港", "Hong Kong"], "Asia/Macau": [22.2, 113.55, "澳门", "Macau"],
    "Asia/Taipei": [25.03, 121.56, "台北", "Taipei"], "Asia/Tokyo": [35.68, 139.69, "东京", "Tokyo"], "Asia/Seoul": [37.57, 126.98, "首尔", "Seoul"],
    "Asia/Singapore": [1.35, 103.82, "新加坡", "Singapore"], "Asia/Kuala_Lumpur": [3.14, 101.69, "吉隆坡", "Kuala Lumpur"], "Asia/Bangkok": [13.75, 100.5, "曼谷", "Bangkok"],
    "Asia/Jakarta": [-6.2, 106.85, "雅加达", "Jakarta"], "Asia/Manila": [14.6, 120.98, "马尼拉", "Manila"], "Asia/Ho_Chi_Minh": [10.82, 106.63, "胡志明市", "Ho Chi Minh City"],
    "Asia/Kolkata": [28.61, 77.21, "新德里", "New Delhi"], "Asia/Calcutta": [28.61, 77.21, "新德里", "New Delhi"], "Asia/Dubai": [25.2, 55.27, "迪拜", "Dubai"],
    "Australia/Sydney": [-33.87, 151.21, "悉尼", "Sydney"], "Australia/Melbourne": [-37.81, 144.96, "墨尔本", "Melbourne"],
    "Australia/Brisbane": [-27.47, 153.03, "布里斯班", "Brisbane"], "Australia/Perth": [-31.95, 115.86, "珀斯", "Perth"],
    "Australia/Adelaide": [-34.93, 138.6, "阿德莱德", "Adelaide"], "Australia/Hobart": [-42.88, 147.33, "霍巴特", "Hobart"],
    "Australia/Darwin": [-12.46, 130.84, "达尔文", "Darwin"], "Pacific/Auckland": [-36.85, 174.76, "奥克兰", "Auckland"],
    "Europe/London": [51.51, -0.13, "伦敦", "London"], "Europe/Paris": [48.86, 2.35, "巴黎", "Paris"], "Europe/Berlin": [52.52, 13.4, "柏林", "Berlin"],
    "Europe/Madrid": [40.42, -3.7, "马德里", "Madrid"], "Europe/Rome": [41.9, 12.5, "罗马", "Rome"], "Europe/Amsterdam": [52.37, 4.9, "阿姆斯特丹", "Amsterdam"],
    "Europe/Zurich": [47.37, 8.54, "苏黎世", "Zurich"], "Europe/Stockholm": [59.33, 18.07, "斯德哥尔摩", "Stockholm"], "Europe/Moscow": [55.76, 37.62, "莫斯科", "Moscow"],
    "America/New_York": [40.71, -74.01, "纽约", "New York"], "America/Toronto": [43.65, -79.38, "多伦多", "Toronto"], "America/Chicago": [41.88, -87.63, "芝加哥", "Chicago"],
    "America/Denver": [39.74, -104.99, "丹佛", "Denver"], "America/Los_Angeles": [34.05, -118.24, "洛杉矶", "Los Angeles"],
    "America/Vancouver": [49.28, -123.12, "温哥华", "Vancouver"], "America/Sao_Paulo": [-23.55, -46.63, "圣保罗", "São Paulo"],
  };

  // Sunrise / sunset (standard solar position formulas; a few minutes of error is fine for a theme switch).
  const rad = Math.PI / 180, dayMs = 864e5, J1970 = 2440588, J2000 = 2451545, J0 = 0.0009, obliquity = rad * 23.4397;
  const toDays = d => d.valueOf() / dayMs - 0.5 + J1970 - J2000;
  const fromJulian = j => new Date((j + 0.5 - J1970) * dayMs);
  function sunTimes(date, lat, lon) {
    const lw = rad * -lon, phi = rad * lat, d = toDays(date);
    const n = Math.round(d - J0 - lw / (2 * Math.PI));
    const ds = J0 + lw / (2 * Math.PI) + n;
    const M = rad * (357.5291 + 0.98560028 * ds);
    const C = rad * (1.9148 * Math.sin(M) + 0.02 * Math.sin(2 * M) + 0.0003 * Math.sin(3 * M));
    const L = M + C + rad * 102.9372 + Math.PI;
    const dec = Math.asin(Math.sin(obliquity) * Math.sin(L));
    const transit = j => J2000 + j + 0.0053 * Math.sin(M) - 0.0069 * Math.sin(2 * L);
    const noon = transit(ds);
    const cosH = (Math.sin(rad * -0.833) - Math.sin(phi) * Math.sin(dec)) / (Math.cos(phi) * Math.cos(dec));
    if (cosH < -1) return { polar: "day" };
    if (cosH > 1) return { polar: "night" };
    const set = transit(J0 + (Math.acos(cosH) + lw) / (2 * Math.PI) + n);
    return { rise: fromJulian(noon - (set - noon)), set: fromJulian(set) };
  }

  const store = {
    get(k, d) { try { const v = localStorage.getItem(k); return v === null ? d : JSON.parse(v); } catch { return d; } },
    set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode */ } },
  };

  function place() {
    const saved = store.get("studio-geo", null);
    if (saved) return saved;
    let tz = "";
    try { tz = Intl.DateTimeFormat().resolvedOptions().timeZone || ""; } catch { /* old browser */ }
    if (ZONES[tz]) return { lat: ZONES[tz][0], lon: ZONES[tz][1], names: { zh: ZONES[tz][2], en: ZONES[tz][3] }, source: "zone" };
    return { lat: 30, lon: -new Date().getTimezoneOffset() / 4, source: "offset" };
  }

  let mode = store.get("studio-theme", "auto"), timer = null;
  // ?theme=auto|light|dark in the address picks (and remembers) a mode
  const asked = new URLSearchParams(location.search).get("theme");
  if (["auto", "light", "dark"].includes(asked)) { mode = asked; store.set("studio-theme", asked); }
  const state = { mode, effective: "dark", place: null, next: null, nextKind: "" };

  function decide(now = new Date()) {
    const p = place();
    state.place = p;
    if (mode !== "auto") { state.next = null; return mode; }
    const today = sunTimes(now, p.lat, p.lon);
    if (today.polar) { state.next = null; return today.polar === "day" ? "light" : "dark"; }
    if (now < today.rise) { state.next = today.rise; state.nextKind = "rise"; return "dark"; }
    if (now < today.set) { state.next = today.set; state.nextKind = "set"; return "light"; }
    const tomorrow = sunTimes(new Date(now.valueOf() + dayMs), p.lat, p.lon);
    state.next = tomorrow.rise || null; state.nextKind = "rise";
    return "dark";
  }

  function apply() {
    const eff = decide();
    const changed = eff !== state.effective || document.documentElement.dataset.theme !== eff;
    state.mode = mode; state.effective = eff;
    document.documentElement.dataset.theme = eff;
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.content = eff === "light" ? "#f5f7fa" : "#0b1016";
    clearTimeout(timer);
    if (mode === "auto") {
      // wake at the next sunrise / sunset, and at least every 10 minutes (laptops sleep; clocks jump)
      const wait = state.next ? Math.min(state.next - Date.now() + 1000, 10 * 60 * 1000) : 10 * 60 * 1000;
      timer = setTimeout(apply, Math.max(wait, 5000));
    }
    window.dispatchEvent(new CustomEvent("studio-theme", { detail: { changed } }));
  }

  window.studioTheme = {
    state,
    setMode(m) { mode = m; store.set("studio-theme", m); apply(); },
    // Ask the browser for the real position. Browsers only allow this on https or localhost.
    locate() {
      return new Promise((resolve, reject) => {
        // errors carry a code; the page words them in its language
        if (!window.isSecureContext || !navigator.geolocation) return reject(Object.assign(new Error("insecure"), { code: "insecure" }));
        navigator.geolocation.getCurrentPosition(pos => {
          store.set("studio-geo", { lat: pos.coords.latitude, lon: pos.coords.longitude, source: "geo" });
          apply(); resolve();
        }, err => reject(Object.assign(new Error(err.message), { code: "failed" })), { timeout: 10000, maximumAge: 864e5 });
      });
    },
    forget() { try { localStorage.removeItem("studio-geo"); } catch { /* ignore */ } apply(); },
  };
  document.addEventListener("visibilitychange", () => { if (!document.hidden) apply(); });
  apply();
})();
