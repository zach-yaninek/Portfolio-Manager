async function handle(res) {
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail ?? detail; } catch { /* keep statusText */ }
    throw new Error(detail);
  }
  return res.json();
}

export const get = (path) => fetch(path).then(handle);

export const post = (path, body) =>
  fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }).then(handle);

export const put = (path, body) =>
  fetch(path, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }).then(handle);

export const upload = (path, file) => {
  const form = new FormData();
  form.append("file", file);
  return fetch(path, { method: "POST", body: form }).then(handle);
};

export const fmtUsd = (x, digits = 2) =>
  x == null || Number.isNaN(x)
    ? "—"
    : x.toLocaleString("en-US", {
        style: "currency", currency: "USD",
        minimumFractionDigits: digits, maximumFractionDigits: digits,
      });

export const fmtPct = (x, digits = 1) =>
  x == null || Number.isNaN(x) ? "—" : `${(x * 100).toFixed(digits)}%`;

export const fmtNum = (x, digits = 2) =>
  x == null || Number.isNaN(x) ? "—" : x.toFixed(digits);

export const fmtDateTime = (iso) => {
  const d = new Date(iso);
  return Number.isNaN(d.getTime())
    ? "—"
    : d.toLocaleString("en-US", {
        month: "short", day: "numeric",
        hour: "numeric", minute: "2-digit",
      });
};
