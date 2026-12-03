// FastAPI serves the deployed UI and API together. VS Code Live Server uses
// ports 5500-5599 and needs to call the local backend on a separate origin.
export function resolveApiBase(location, configured = '') {
  if (configured.trim()) return configured.trim().replace(/\/+$/, '');
  const loopback = ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname);
  if (loopback && location.protocol === 'http:' && /^55\d{2}$/.test(location.port)) {
    return `http://${location.hostname}:8000`;
  }
  return '';
}
