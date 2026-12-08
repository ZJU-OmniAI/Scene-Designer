/* A quiet, elastic point field. Positions always return to a page-anchored grid. */
(() => {
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const mouse = matchMedia('(hover: hover) and (pointer: fine)');
  const pointer = { x: -1000, y: -1000, active: false };
  const spacing = 23, radius = 290;
  const colors = ['65,107,83', '117,139,100', '159,130,80'];
  let width = innerWidth, height = innerHeight, frame = 0, last = 0;
  let settleUntil = 0;
  const fields = [...document.querySelectorAll('main > section')].map(host => {
    const canvas = document.createElement('canvas');
    canvas.className = 'interactive-dot-field';
    canvas.width = canvas.height = 0;
    canvas.setAttribute('aria-hidden', 'true');
    host.classList.add('has-dot-field');
    host.prepend(canvas);
    return { host, canvas, ctx: canvas.getContext('2d'), visible: false, dots: [] };
  }).filter(field => field.ctx);

  function allocate(field) {
    const dpr = Math.min(devicePixelRatio || 1, 1.5);
    field.canvas.width = Math.round(width * dpr);
    field.canvas.height = Math.round(height * dpr);
    field.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    field.dots = [];
    for (let y = -spacing; y < height + spacing; y += spacing) {
      for (let x = -spacing; x < width + spacing; x += spacing) {
        field.dots.push({ x, y, dx: 0, dy: 0, color: Math.abs(Math.round(x / spacing + y / spacing * 7)) % 13 === 0 ? 2 : 0 });
      }
    }
  }
  function wake() {
    if (!document.hidden && !frame) frame = requestAnimationFrame(draw);
  }
  function draw(now) {
    frame = 0;
    const ease = 1 - Math.exp(-Math.min(now - last || 16, 50) / 105);
    last = now;
    const interactive = mouse.matches && !reduced.matches && pointer.active;
    for (const field of fields) {
      if (!field.visible) continue;
      if (!field.canvas.width) allocate(field);
      const {ctx, canvas, host, dots} = field;
      const rect = host.getBoundingClientRect();
      const top = Math.max(0, rect.top), bottom = Math.min(height, rect.bottom);
      const clip = `inset(${Math.max(0, top)}px 0 ${Math.max(0, height - bottom)}px 0)`;
      if (canvas.style.clipPath !== clip) canvas.style.clipPath = clip;
      ctx.clearRect(0, 0, width, height);
      if (bottom <= top) continue;
      const offsetY = scrollY % spacing;
      const batches = colors.map(() => new Path2D());
      for (const dot of dots) {
        const y = dot.y - offsetY;
        const vx = pointer.x - dot.x, vy = pointer.y - y;
        const distance = Math.hypot(vx, vy);
        const influence = interactive ? Math.max(0, 1 - distance / radius) : 0;
        const pull = Math.min(distance * .75, 48 * influence ** 1.6);
        const targetX = distance ? vx / distance * pull : 0;
        const targetY = distance ? vy / distance * pull : 0;
        dot.dx += (targetX - dot.dx) * ease;
        dot.dy += (targetY - dot.dy) * ease;
        const x = dot.x + dot.dx, py = y + dot.dy;
        if (py < top - 4 || py > bottom + 4) continue;
        if (influence > .025) {
          const strength = influence * influence;
          ctx.beginPath();
          ctx.arc(x, py, .85 + strength * 2.05, 0, Math.PI * 2);
          ctx.fillStyle = `rgba(${colors[dot.color]},${.14 + strength * .43})`;
          ctx.fill();
        } else {
          batches[dot.color].moveTo(x + .85, py);
          batches[dot.color].arc(x, py, .85, 0, Math.PI * 2);
        }
      }
      batches.forEach((path, i) => {ctx.fillStyle = `rgba(${colors[i]},.14)`;ctx.fill(path);});
      if (interactive) {
        const glow = ctx.createRadialGradient(pointer.x, pointer.y, 0, pointer.x, pointer.y, radius * .7);
        glow.addColorStop(0, 'rgba(111,151,98,.065)');
        glow.addColorStop(1, 'rgba(111,151,98,0)');
        ctx.fillStyle = glow;ctx.fillRect(0, top, width, bottom - top);
      }
    }
    // No perpetual idle animation; settle the elastic offsets, then stop drawing.
    if (!document.hidden && now < settleUntil) frame = requestAnimationFrame(draw);
  }
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      const field = fields.find(f => f.host === entry.target);
      field.visible = entry.isIntersecting;
      if (!field.visible) {field.canvas.width = field.canvas.height = 0;field.dots = [];}
    }
    wake();
  });
  fields.forEach(field => observer.observe(field.host));
  addEventListener('pointermove', event => {
    if (event.pointerType !== 'mouse' || !mouse.matches || reduced.matches) return;
    pointer.x = event.clientX;pointer.y = event.clientY;pointer.active = true;
    settleUntil = performance.now() + 850;wake();
  }, {passive: true});
  function release() {pointer.active = false;settleUntil = performance.now() + 850;wake();}
  document.addEventListener('pointerleave', release);
  addEventListener('blur', release);
  addEventListener('scroll', () => {settleUntil = performance.now() + 180;wake();}, {passive: true});
  addEventListener('resize', () => {
    width = innerWidth;height = innerHeight;
    fields.forEach(field => {field.canvas.width = field.canvas.height = 0;});
    wake();
  }, {passive: true});
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {cancelAnimationFrame(frame);frame = 0;pointer.active = false;}
    else wake();
  });
  reduced.addEventListener('change', release);
  mouse.addEventListener('change', release);
})();
