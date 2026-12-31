/* Service worker: keeps the big, unchanging files on the device so a repeat visit downloads almost nothing.
   - model, runtime, gallery index and photos: taken from the device if present (their addresses change when a new
     version is built, so a kept copy is never out of date)
   - the page itself (HTML, scripts, styles, lists): asked from the network first so updates show at once, with the
     kept copy as a fall-back when offline
   It only handles GET requests to this site. Nothing is ever sent anywhere by it. */
const CACHE = "sheltertwin-v1";
const KEEP = /\/(vendor\/|model\/|gallery\/[^/]+\.bin$|gallery\/photos\/)/;

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));

self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  if (KEEP.test(url.pathname)) {
    e.respondWith(caches.open(CACHE).then(async (cache) => {
      const hit = await cache.match(req);
      if (hit) return hit;
      const res = await fetch(req);
      if (res.ok && res.status === 200) {
        for (const old of await cache.keys()) {            // drop older versions of the same file
          if (new URL(old.url).pathname === url.pathname && old.url !== req.url) await cache.delete(old);
        }
        cache.put(req, res.clone()).catch(() => {});       // storage full: carry on without keeping it
      }
      return res;
    }));
  } else {
    e.respondWith(fetch(req).then((res) => {
      if (res.ok && res.status === 200) caches.open(CACHE).then((c) => c.put(req, res.clone())).catch(() => {});
      return res;
    }).catch(() => caches.match(req).then((hit) => hit || Response.error())));
  }
});
