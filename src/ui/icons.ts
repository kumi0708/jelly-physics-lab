import type { ModeId } from '../physics/types';

const P: Record<ModeId, string> = {
  floor: '<path d="M2 20h20"/><path d="M3.5 20c0-6 1-9 3.8-9s3.8 3 3.8 9M13 20c0-6 1-9 3.8-9s3.8 3 3.8 9"/>',
  cloth: '<path d="M2 20c2-1 2.300-9 5.500-9 2.500 0 2.500 3 4.500 3s2-3 4.500-3c3.200 0 3.500 8 5.500 9"/><path d="M7.500 11v3M16.500 11v3M12 14v3"/>',
  drop: '<path d="M3.500 10c0-4 1-6 3.500-6s3.500 2 3.500 6zM13.500 10c0-4 1-6 3.500-6s3.500 2 3.500 6z"/><path d="M7 13v4m-1.500-1.500L7 17l1.500-1.500M17 13v4m-1.500-1.500L17 17l1.500-1.500M2 21h20"/>',
  collide: '<path d="M1 12h4m-1.500-1.500L5 12l-1.500 1.500M23 12h-4m1.500-1.500L19 12l1.500 1.500"/><circle cx="9.200" cy="12" r="2.800"/><circle cx="14.800" cy="12" r="2.800"/><path d="M12 5v2M12 17v2"/>',
  compress: '<path d="M3 6h18M3 19h18M12 1.500V5"/><path d="M5 19c-1.500-5-1-9 2-9h.500c3 0 3.500 4 2 9M14.500 19c-1.500-5-1-9 2-9h.500c3 0 3.500 4 2 9"/>',
  net: '<path d="M2 7c4 7 16 7 20 0M5 10.500l3-3.500M8.500 12L12 7M12 12.300L16 7M15.500 12L19.500 7M5 7l4 5M9 7l4.500 5.300M13 7l4 4M2 7h20M2 7v13M22 7v13"/>',
  vibrate: '<path d="M4 18h16M7 18c0-6 1.500-9 5-9s5 3 5 9M2 9c1.500 1.500 1.500 3 0 4.500M22 9c-1.500 1.500-1.500 3 0 4.500M12 21v-3"/>',
  pull: '<path d="M4 21h16M8.500 5h7M12 5V1M10.700 2.200L12 1l1.300 1.200M9 5c0 5 1.500 5 1.500 8S7 17 7 21M15 5c0 5-1.500 5-1.500 8S17 17 17 21"/>',
  hang: '<path d="M2 3h20M7.500 3v6M16.500 3v6"/><path d="M7.500 9c-2 2-3.500 4-3.500 6.500a3.500 3.500 0 007 0C11 13 9.500 11 7.500 9zM16.500 9c-2 2-3.500 4-3.500 6.500a3.500 3.500 0 007 0c0-2.500-1.500-4.500-3.500-6.500z"/>',
  slope: '<path d="M2 20h20L2 8z"/><path d="M7.500 10.500l1.700-4.200 4.600 2.700-1.800 4.200"/>',
  rotate: '<ellipse cx="12" cy="15.500" rx="10" ry="4.500"/><path d="M5 14c0-5 .500-7 2.500-7S10 9 10 14M14 14c0-5 .500-7 2.500-7s2.500 2 2.500 7M10 21.500l2.500-1.500-2.500-1.500"/>',
};
export const icon = (m: ModeId) => `<svg viewBox="0 0 24 24" aria-hidden="true">${P[m]}</svg>`;

const U = {
  play: '<path d="M7 4.500v15l12-7.500z" fill="currentColor"/>', pause: '<path d="M7 5v14M17 5v14" stroke-width="3.500"/>',
  step: '<path d="M5 5v14l9-7z" fill="currentColor"/><path d="M18 5v14" stroke-width="3"/>', reset: '<path d="M4 5v5h5M4.500 10a8 8 0 111 6"/>',
  camera: '<circle cx="12" cy="12" r="3"/><path d="M12 2v4M12 18v4M2 12h4M18 12h4"/>', full: '<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/>',
  hide: '<path d="M2 12s4-6.500 10-6.500S22 12 22 12s-4 6.500-10 6.500S2 12 2 12zM4 4l16 16"/>', rec: '<circle cx="12" cy="12" r="6" fill="currentColor"/>', orbit: '<path d="M20 8.500C18.500 6.500 15.500 5.500 12 5.500c-5 0-9 2.200-9 5.500s4 5.500 9 5.500h1"/><path d="M10.500 13.500l3 3-3 3M21 4v5h-5"/>',
};
export const ui = (k: keyof typeof U) => `<svg viewBox="0 0 24 24" aria-hidden="true">${U[k]}</svg>`;
