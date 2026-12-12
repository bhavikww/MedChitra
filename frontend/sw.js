const CACHE_NAME = "medchitra-shell-v3";
const SHELL_URLS = [
  "/",
  "/index.html",
  "/manifest.json",
  "/icon.svg",
  "/assets/bg-morning.jpg",
  "/assets/bg-afternoon.jpg",
  "/assets/bg-evening.jpg",
  "/assets/bg-night.jpg"
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(SHELL_URLS)).catch(() => {})
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);

  // Never cache live SSE streams or restricted pharmacist portal routes
  if (
    url.pathname.endsWith("/events") ||
    url.pathname.startsWith("/api/pharmacist/") ||
    url.pathname.startsWith("/api/requests/") ||
    url.pathname === "/pharmacist.html"
  ) {
    return;
  }

  // Network-first for patient plan & voice audio, falling back to cache when offline
  if (url.pathname.startsWith("/api/")) {
    event.respondWith(
      fetch(req)
        .then((res) => {
          if (res.ok) {
            const copy = res.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(req, copy));
          }
          return res;
        })
        .catch(() => caches.match(req))
    );
    return;
  }

  // Cache-first for patient app shell
  event.respondWith(
    caches.match(req).then((cached) => {
      if (cached) return cached;
      return fetch(req).then((res) => {
        if (res.ok) {
          const copy = res.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(req, copy));
        }
        return res;
      });
    })
  );
});
