/** フレームワークを使わない最小の DOM ヘルパー */
export type Child = Node | string | null | undefined | false;

export function h<K extends keyof HTMLElementTagNameMap>(tag: K, props: Record<string, unknown> = {}, ...kids: Child[]): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v === undefined || v === false || v === null) continue;
    if (k.startsWith('on')) e.addEventListener(k.slice(2), v as EventListener);
    else if (k === 'class') e.className = String(v);
    else if (k === 'html') e.innerHTML = String(v);
    else e.setAttribute(k, v === true ? '' : String(v));
  }
  for (const c of kids) if (c) e.append(c);
  return e;
}

export interface Slider { el: HTMLElement; set(v: number): void }

export function slider(o: { label: string; min: number; max: number; step: number; value: number; fmt?: (v: number) => string; onInput: (v: number) => void }): Slider {
  const fmt = o.fmt ?? ((v: number) => String(v));
  const out = h('output', { class: 'val' });
  const input = h('input', { type: 'range', min: o.min, max: o.max, step: o.step, 'aria-label': o.label });
  const paint = (v: number) => { out.textContent = fmt(v); input.style.setProperty('--p', `${((v - o.min) / (o.max - o.min)) * 100}%`); };
  input.addEventListener('input', () => { const v = Number(input.value); paint(v); o.onInput(v); });
  const set = (v: number) => { input.value = String(v); paint(v); };
  set(o.value);
  return { el: h('label', { class: 'row' }, h('span', { class: 'lab' }, o.label), out, input), set };
}

export function choice(o: { label?: string; options: [string, string][]; value: string; onPick: (v: string) => void; class?: string }): { el: HTMLElement; set(v: string): void } {
  const btns = o.options.map(([v, t]) => h('button', { type: 'button', 'data-v': v, onclick: () => { set(v); o.onPick(v); } }, t));
  const set = (v: string) => btns.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === v)));
  set(o.value);
  const group = h('div', { class: `choice ${o.class ?? ''}`, role: 'group', 'aria-label': o.label }, ...btns);
  return { el: o.label ? h('div', { class: 'field' }, h('span', { class: 'lab' }, o.label), group) : group, set };
}

export function toggle(label: string, on: boolean, fn: (v: boolean) => void, title?: string): { el: HTMLButtonElement; set(v: boolean): void } {
  const el = h('button', { type: 'button', class: 'btn tog', 'aria-pressed': String(on), title, onclick: () => { const v = el.getAttribute('aria-pressed') !== 'true'; set(v); fn(v); } }, label);
  const set = (v: boolean) => el.setAttribute('aria-pressed', String(v));
  return { el, set };
}

/** 色見本のボタンと、自由に選べるカラーピッカーを並べたもの */
export function swatches(o: { colors: string[]; value: string; name: string; onPick: (c: string) => void }): { el: HTMLElement; set(c: string): void } {
  const free = h('input', { type: 'color', 'aria-label': `${o.name}を自由に選ぶ`, oninput: () => { set(free.value); o.onPick(free.value); } });
  const btns = o.colors.map((c) => h('button', { type: 'button', class: 'sw', style: `--c:${c}`, 'data-c': c, 'aria-label': `色 ${c}`, onclick: () => { set(c); o.onPick(c); } }));
  const set = (c: string) => { free.value = c; btns.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.c === c))); };
  set(o.value);
  return { el: h('div', { class: 'sws', role: 'group', 'aria-label': o.name }, ...btns, h('label', { class: 'pick', title: '自由に選ぶ' }, free)), set };
}
