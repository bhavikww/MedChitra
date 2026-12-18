const CACHE_NAME = "medchitra-shell-v4";
const SHELL_URLS = [
  "/",
  "/index.html",
  "/manifest.json",
  "/icon.svg",
  "/assets/medchitra-icon-192.png",
  "/assets/medchitra-icon-512.png",
  "/assets/medchitra-icon-180.png",
  "/assets/medchitra-brand-card.png",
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

self.addEventListener("push", (event) => {
  let data = { title: "MedChitra Dose Reminder", body: "Time to take your scheduled medicine.", plan_id: "" };
  try {
    if (event.data) {
      data = Object.assign(data, event.data.json());
    }
  } catch (e) {
    if (event.data) data.body = event.data.text();
  }
  event.waitUntil(
    self.registration.showNotification(data.title || "MedChitra Reminder", {
      body: data.body || "Open MedChitra to hear your voice cue.",
      icon: "/assets/medchitra-icon-192.png",
      badge: "/assets/medchitra-icon-192.png",
      vibrate: [250, 100, 250],
      data: { url: data.plan_id ? `/?plan=${encodeURIComponent(data.plan_id)}&tab=patient` : "/" },
    })
  );
});

self.addEventListener("notificationclick", (event) => {
  event.notification.close();
  const targetUrl = (event.notification.data && event.notification.data.url) || "/";
  event.waitUntil(
    self.clients.matchAll({ type: "window", includeUncontrolled: true }).then((clients) => {
      for (const client of clients) {
        if ("focus" in client) return client.focus();
      }
      if (self.clients.openWindow) return self.clients.openWindow(targetUrl);
    })
  );
});
