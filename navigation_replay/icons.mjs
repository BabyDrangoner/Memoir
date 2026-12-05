// Shared 24px interface symbols.
const paths = {
  upload: 'M12 15V3m-5 5 5-5 5 5M4 14v5a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-5',
  route: 'M6 6h10a4 4 0 0 1 0 8H8a3 3 0 1 0 0 6h10M6 6a2 2 0 1 1-4 0 2 2 0 0 1 4 0',
  down: 'm6 9 6 6 6-6', plus: 'M12 5v14M5 12h14', minus: 'M5 12h14',
  fit: 'M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5',
  timeline: 'M3 7h18M3 17h18M8 4v6m8 4v6',
  prev: 'M5 5v14m13-14L8 12l10 7z', next: 'M19 5v14M6 5l10 7-10 7z',
  play: 'm7 4 13 8-13 8z', pause: 'M7 5h3v14H7zM14 5h3v14h-3z',
  speed: 'M4 17a9 9 0 1 1 16 0M12 14l4-5M6 18h12',
  text: 'M4 5h16v11H9l-5 4zm4 4h8m-8 3h5',
  list: 'M8 5h12M8 12h12M8 19h12M3 5h.1M3 12h.1M3 19h.1',
  image: 'M3 4h18v16H3zM3 16l5-5 4 4 3-3 6 6M15 8h.1',
  filter: 'M3 5h18l-7 8v5l-4 2v-7z',
  flag: 'M5 21V4m0 1c5-4 8 4 15 0v9c-7 4-10-4-15 0',
  plan: 'M3 4h18v16H3zM10 4v7H3m7 3v6m0-10h11m-5 0v5',
  folder: 'M3 7V5h6l2 2h10v12H3z',
  reset: 'M4 9a8 8 0 1 1-1 7m1-12v6h6',
  close: 'm6 6 12 12m0-12L6 18',
};
export function icon(name) {
  const fill = ['play','pause'].includes(name) ? 'currentColor' : 'none';
  return '<svg aria-hidden="true" viewBox="0 0 24 24" fill="' + fill + '" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><path d="' + paths[name] + '"/></svg>';
}
