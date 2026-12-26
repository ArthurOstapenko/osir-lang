{
  const { raiz, indice: rutaIndice } = document.currentScript.dataset;
  const T = {
    es: { copiar: 'Copiar', copiado: 'Copiado', noCopia: 'No se pudo', sinIndice: 'No se ha podido cargar el índice.', ficha: 'Ficha del código', nada: t => `Nada para «${t}».`, errores: 'docs/errores.html', consejos: 'docs/consejos.html' },
    en: { copiar: 'Copy', copiado: 'Copied', noCopia: 'Could not copy', sinIndice: 'The index could not be loaded.', ficha: 'Code entry', nada: t => `Nothing for “${t}”.`, errores: 'en/docs/errors.html', consejos: 'en/docs/advice.html' },
  }[document.documentElement.lang];

  const menu = document.querySelector('.menu');
  const cierraMenu = () => menu.setAttribute('aria-expanded', 'false');
  menu.onclick = () => menu.setAttribute('aria-expanded', menu.getAttribute('aria-expanded') !== 'true');
  document.addEventListener('click', e => { if (!menu.contains(e.target)) cierraMenu(); });
  document.addEventListener('focusin', e => { if (!e.target.closest('.menu, #principal')) cierraMenu(); });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && menu.getAttribute('aria-expanded') === 'true') { cierraMenu(); menu.focus(); }
  });

  const tema = document.querySelector('.tema'), sistema = matchMedia('(prefers-color-scheme: dark)');
  const raizHtml = document.documentElement;
  const oscuro = () => (raizHtml.style.colorScheme || (sistema.matches ? 'dark' : 'light')) === 'dark';
  const indicaTema = () => tema.setAttribute('aria-pressed', oscuro());
  indicaTema();
  sistema.addEventListener('change', indicaTema);
  tema.onclick = () => {
    raizHtml.style.colorScheme = oscuro() ? 'light' : 'dark';
    try { localStorage.setItem('osir-tema', raizHtml.style.colorScheme); } catch {}
    indicaTema();
  };

  // El recorrido depende del tamaño real de la ilustración. Al volver arriba
  // se recupera el despiece, sin capturar el desplazamiento de la página.
  const placa = document.querySelector('.placa');
  if (placa) {
    const reducir = matchMedia('(prefers-reduced-motion: reduce)');
    let cuadro = 0, inicio, recorrido, anterior;
    function ensambla() {
      cuadro = 0;
      const t = reducir.matches ? 0 : Math.max(0, Math.min(1, (scrollY - inicio) / recorrido));
      if (t === anterior) return;
      anterior = t;
      placa.style.setProperty('--union', t * t * (3 - 2 * t));
    }
    function mide() {
      const rect = placa.getBoundingClientRect();
      inicio = Math.max(0, rect.top + scrollY + rect.height - innerHeight);
      recorrido = rect.height * .42;
      ensambla();
    }
    addEventListener('scroll', () => { cuadro ||= requestAnimationFrame(ensambla); }, { passive: true });
    addEventListener('resize', mide);
    reducir.addEventListener('change', ensambla);
    mide();
  }

  // En pantallas táctiles se enchufa el cable cuando la tarjeta entra en la vista.
  const conector = document.querySelector('.enchufa')?.closest('svg');
  if (conector && matchMedia('(hover: none)').matches) {
    new IntersectionObserver(([entrada]) => {
      conector.classList.toggle('conectado', entrada.intersectionRatio >= .75);
    }, { threshold: .75 }).observe(conector);
  }

  // Copiar el código
  for (const f of document.querySelectorAll('figure.codigo:not(.salida)')) {
    if (f.closest('.caso') || !navigator.clipboard) continue;
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'copia'; b.textContent = T.copiar;
    b.onclick = async () => {
      try { await navigator.clipboard.writeText(f.querySelector('pre').textContent + '\n'); b.textContent = T.copiado; }
      catch { b.textContent = T.noCopia; }
      setTimeout(() => { b.textContent = T.copiar; }, 1600);
    };
    f.append(b);
  }

  // El gráfico cuenta números procesados, no tiempo de ejecución. El primer
  // recorrido empieza al verlo. Se puede inspeccionar cada paso con el teclado.
  function preparaSuma(panel) {
    const reducir = matchMedia('(prefers-reduced-motion: reduce)');
    const caso = panel.closest('[data-caso]');
    const control = panel.querySelector('.control-suma');
    const paso = panel.querySelector('input');
    const cantidad = panel.querySelector('.lectura b');
    const numero = panel.querySelector('.numero-paso');
    const fin = Number(paso.max);
    let actual = fin, reproduciendo = false, visible = false, reloj;
    const porPaso = () => caso.dataset.caso === 'estricta' ? 1 : 32;

    function muestra(n, animar) {
      clearTimeout(reloj);
      actual = n;
      reproduciendo = animar && n < fin;
      const estado = reproduciendo ? 'pausa' : n === fin ? 'repite' : 'continua';
      panel.dataset.estado = estado;
      panel.toggleAttribute('data-inicio', n === 0);
      panel.style.setProperty('--avance', n / fin);
      paso.value = n;
      numero.textContent = n;
      cantidad.textContent = n * porPaso();
      control.querySelector('span').textContent = control.dataset[estado];
      paso.setAttribute('aria-valuetext', panel.querySelector('.lectura').textContent);
      if (visible && reproduciendo) reloj = setTimeout(() => muestra(actual + 1, true), 270);
    }
    function reinicia() {
      muestra(reducir.matches ? fin : 0, !reducir.matches);
    }
    control.onclick = () => muestra(actual === fin ? 0 : actual, !reproduciendo);
    paso.oninput = () => muestra(Number(paso.value), false);
    reducir.addEventListener('change', reinicia);
    panel.querySelector('.mandos-suma').hidden = false;
    reinicia();
    new IntersectionObserver(([entrada]) => {
      visible = entrada.intersectionRatio >= .4;
      muestra(actual, reproduciendo);
    }, { threshold: .4 }).observe(panel);
    return reinicia;
  }

  const sumas = [...document.querySelectorAll('.reproductor')].map(preparaSuma);
  const botones = [...document.querySelectorAll('.permisos button')];
  for (const b of botones) b.onclick = () => {
    for (const x of botones) x.setAttribute('aria-pressed', x === b);
    for (const x of document.querySelectorAll('[data-de]')) x.hidden = x.dataset.de !== b.dataset.caso;
    for (const c of document.querySelectorAll('.muestra, .registros')) c.dataset.caso = b.dataset.caso;
    for (const inicia of sumas) inicia();
  };

  // El ejemplo de Studio: apagar un canal y ver la otra respuesta. Las dos vienen ya escritas en la página.
  for (const b of document.querySelectorAll('.apaga')) b.onclick = () => {
    const apagado = b.getAttribute('aria-pressed') !== 'true';
    b.setAttribute('aria-pressed', apagado);
    b.closest('.laboratorio').dataset.canal = apagado ? 'sin' : 'con';
  };

  // Al cambiar de idioma se sigue en la misma sección
  for (const a of document.querySelectorAll('.idiomas a')) a.addEventListener('click', () => { a.hash = location.hash; });

  // Marcar en «En esta página» la sección que se está leyendo
  const enlaces = new Map([...document.querySelectorAll('.contenido a')].map(a => [decodeURIComponent(a.hash.slice(1)), a]));
  if (enlaces.size) {
    const titulos = [...enlaces.keys()].map(id => document.getElementById(id)).filter(Boolean);
    let pedido = 0;
    const marca = () => {
      pedido = 0;
      const y = titulos.findLast(t => t.getBoundingClientRect().top < 120) ?? titulos[0];
      for (const [id, a] of enlaces) a.toggleAttribute('data-aqui', id === y.id);
    };
    addEventListener('scroll', () => { pedido ||= requestAnimationFrame(marca); }, { passive: true });
    marca();
  }
  document.querySelector('.lateral [aria-current]')?.scrollIntoView({ block: 'nearest' });
  if (!location.hash) scrollTo(0, 0);

  // Buscador. El índice se carga la primera vez que se abre.
  const dialogo = document.querySelector('.buscador'), campo = dialogo.querySelector('input'), lista = dialogo.querySelector('ol');
  const sinTildes = s => s.normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase();
  let indice, elegido = 0;
  const carga = () => indice ? Promise.resolve() : new Promise((bien, mal) => {
    const s = document.createElement('script');
    s.src = rutaIndice;
    s.onload = () => { indice = window.INDICE.map(([p, t, u, x]) => ({ p, t, u, x, np: sinTildes(p), nt: sinTildes(t), nx: sinTildes(x) })); bien(); };
    s.onerror = mal;
    document.head.append(s);
  });
  const abre = async () => {
    dialogo.showModal(); campo.select();
    try { await carga(); busca(); } catch { aviso(T.sinIndice); }
  };
  const aviso = texto => { const li = document.createElement('li'); li.className = 'nada'; li.textContent = texto; lista.replaceChildren(li); };
  const elige = n => {
    const a = [...lista.querySelectorAll('a')];
    if (!a.length) return;
    elegido = (n + a.length) % a.length;
    a.forEach((x, k) => x.toggleAttribute('data-elegido', k === elegido));
    a[elegido].scrollIntoView({ block: 'nearest' });
  };
  function busca() {
    const texto = campo.value.trim(), palabras = sinTildes(texto).split(/\s+/).filter(Boolean);
    if (!palabras.length || !indice) return lista.replaceChildren();
    const hallados = [];
    // Un código de error va directo a su ficha.
    const c = /^([ewia])\d{3}$/i.exec(texto);
    if (c) hallados.push({ v: 1e4, e: { p: T.ficha, t: texto.toUpperCase(), u: `${/a/i.test(c[1]) ? T.consejos : T.errores}#${texto.toUpperCase()}`, x: '' } });
    for (const e of indice) {
      let v = 0;
      for (const q of palabras) {
        const n = (e.nt === q ? 60 : e.nt.startsWith(q) ? 40 : e.nt.includes(q) ? 25 : 0) + (e.np.includes(q) ? (e.t ? 6 : 45) : 0) + (e.nx.includes(q) ? 4 : 0);
        if (!n) { v = 0; break; }
        v += n;
      }
      if (v) hallados.push({ v: v + (/^(en\/)?tutorial/.test(e.u) ? 3 : 0), e });
    }
    if (!hallados.length) return aviso(T.nada(texto));
    hallados.sort((a, b) => b.v - a.v);
    lista.replaceChildren(...hallados.slice(0, 14).map(({ e }) => {
      const li = document.createElement('li'), a = document.createElement('a'), t = document.createElement('b'), s = document.createElement('span'), x = document.createElement('small');
      a.href = raiz + e.u; t.textContent = e.t || e.p; s.textContent = e.t ? e.p : '';
      const k = sinTildes(e.x).indexOf(palabras[0]);
      x.textContent = e.x ? (k > 60 ? '…' : '') + e.x.slice(Math.max(0, k - 50), Math.max(0, k - 50) + 130) : '';
      a.append(t, s, x); a.onclick = () => dialogo.close(); li.append(a);
      return li;
    }));
    elige(0);
  }
  campo.oninput = busca;
  campo.onkeydown = e => {
    if (e.key === 'Escape') { e.preventDefault(); dialogo.close(); return; }
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); elige(elegido + (e.key === 'ArrowDown' ? 1 : -1)); }
    if (e.key === 'Enter') { e.preventDefault(); lista.querySelector('[data-elegido]')?.click(); }
  };
  dialogo.onclick = e => { if (e.target === dialogo) dialogo.close(); };
  for (const b of document.querySelectorAll('.abre-buscador, .busqueda-grande')) b.onclick = abre;
  addEventListener('keydown', e => {
    if (dialogo.open || e.target.closest?.('input,textarea,select')) return;
    if ((e.key === '/' && !e.metaKey && !e.ctrlKey) || (e.key.toLowerCase() === 'k' && (e.metaKey || e.ctrlKey))) { e.preventDefault(); abre(); }
  });
}
