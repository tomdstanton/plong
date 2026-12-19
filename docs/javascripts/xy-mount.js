(() => {
  const views = new Map();

  function decodeBase64(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i += 1) {
      bytes[i] = bin.charCodeAt(i);
    }
    return bytes.buffer;
  }

  function syncCharts() {
    for (const [el, view] of views) {
      if (!el.isConnected) {
        try {
          view.destroy();
        } catch (_) {
          // Ignore teardown errors when DOM node was already removed.
        }
        views.delete(el);
      }
    }
    if (!window.xy || typeof window.xy.renderStandalone !== "function") {
      return;
    }
    for (const el of document.querySelectorAll(".plong-xy-chart[data-xy-spec]")) {
      if (views.has(el)) {
        continue;
      }
      const spec = JSON.parse(el.getAttribute("data-xy-spec") || "{}");
      const blob = decodeBase64(el.getAttribute("data-xy-blob") || "");
      views.set(el, window.xy.renderStandalone(el, spec, blob));
    }
  }

  window.__plongSyncXyCharts = syncCharts;
  syncCharts();
  if (typeof document$ !== "undefined") {
    document$.subscribe(syncCharts);
  }
})();
