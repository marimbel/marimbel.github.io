// Footer year
document.getElementById("year").textContent = new Date().getFullYear();

// Project filters
(function () {
  var buttons = document.querySelectorAll(".filters button");
  var projects = document.querySelectorAll(".project");
  buttons.forEach(function (b) {
    b.addEventListener("click", function () {
      var f = b.dataset.f;
      buttons.forEach(function (x) { var on = x === b; x.classList.toggle("on", on); x.setAttribute("aria-pressed", on); });
      projects.forEach(function (p) {
        p.hidden = f !== "all" && p.dataset.areas.split(" ").indexOf(f) < 0;
      });
    });
  });
})();

// Hero swarm: a small boids simulation (separation, alignment, cohesion)
// with faint links between near neighbours, like a communication graph.
(function () {
  var canvas = document.getElementById("swarm");
  if (!canvas || !canvas.getContext) return;
  var ctx = canvas.getContext("2d");
  var reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  var colors = ["#46e6c8", "#8b7cff", "#ffb547", "#ff6fae"];
  var W, H, dpr, boids = [], mouse = { x: -1e4, y: -1e4 };
  var VIEW = 70, SEP = 26, LINK = 60, MAXV = 2.2;

  function resize() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    W = canvas.clientWidth; H = canvas.clientHeight;
    canvas.width = W * dpr; canvas.height = H * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    var n = Math.round(Math.min(140, Math.max(40, W * H / 9000)));
    while (boids.length < n) boids.push({
      x: Math.random() * W, y: Math.random() * H,
      vx: Math.random() * 2 - 1, vy: Math.random() * 2 - 1,
      c: colors[(Math.random() * colors.length) | 0]
    });
    boids.length = n;
  }

  function step() {
    for (var i = 0; i < boids.length; i++) {
      var b = boids[i], ax = 0, ay = 0, cx = 0, cy = 0, sx = 0, sy = 0, k = 0;
      for (var j = 0; j < boids.length; j++) {
        if (i === j) continue;
        var o = boids[j], dx = o.x - b.x, dy = o.y - b.y, d2 = dx * dx + dy * dy;
        if (d2 < VIEW * VIEW) {
          ax += o.vx; ay += o.vy; cx += o.x; cy += o.y; k++;
          if (d2 < SEP * SEP && d2 > 0) { sx -= dx / d2; sy -= dy / d2; }
        }
      }
      if (k) {
        b.vx += (ax / k - b.vx) * 0.05 + (cx / k - b.x) * 0.0008;
        b.vy += (ay / k - b.vy) * 0.05 + (cy / k - b.y) * 0.0008;
      }
      b.vx += sx * 1.4; b.vy += sy * 1.4;
      // Cursor acts as a predator the swarm avoids.
      var mx = b.x - mouse.x, my = b.y - mouse.y, m2 = mx * mx + my * my;
      if (m2 < 120 * 120) { b.vx += mx / m2 * 6; b.vy += my / m2 * 6; }
      var v = Math.hypot(b.vx, b.vy);
      if (v > MAXV) { b.vx *= MAXV / v; b.vy *= MAXV / v; }
      if (v < 0.6) { b.vx *= 1.1; b.vy *= 1.1; }
      b.x += b.vx; b.y += b.vy;
      if (b.x < -10) b.x = W + 10; else if (b.x > W + 10) b.x = -10;
      if (b.y < -10) b.y = H + 10; else if (b.y > H + 10) b.y = -10;
    }
  }

  function draw() {
    ctx.clearRect(0, 0, W, H);
    ctx.lineWidth = 1;
    for (var i = 0; i < boids.length; i++) {
      for (var j = i + 1; j < boids.length; j++) {
        var dx = boids[j].x - boids[i].x, dy = boids[j].y - boids[i].y, d2 = dx * dx + dy * dy;
        if (d2 < LINK * LINK) {
          ctx.strokeStyle = "rgba(139,124,255," + (0.22 * (1 - Math.sqrt(d2) / LINK)).toFixed(3) + ")";
          ctx.beginPath(); ctx.moveTo(boids[i].x, boids[i].y); ctx.lineTo(boids[j].x, boids[j].y); ctx.stroke();
        }
      }
    }
    for (var n = 0; n < boids.length; n++) {
      var b = boids[n], a = Math.atan2(b.vy, b.vx);
      ctx.save(); ctx.translate(b.x, b.y); ctx.rotate(a);
      ctx.fillStyle = b.c; ctx.globalAlpha = 0.85;
      ctx.beginPath(); ctx.moveTo(6, 0); ctx.lineTo(-4, 3.2); ctx.lineTo(-4, -3.2); ctx.closePath(); ctx.fill();
      ctx.restore();
    }
  }

  var running = true, visible = true;
  function loop() {
    if (running && visible) { step(); draw(); }
    requestAnimationFrame(loop);
  }

  resize();
  window.addEventListener("resize", resize);
  canvas.parentElement.addEventListener("pointermove", function (e) {
    var r = canvas.getBoundingClientRect(); mouse.x = e.clientX - r.left; mouse.y = e.clientY - r.top;
  });
  canvas.parentElement.addEventListener("pointerleave", function () { mouse.x = mouse.y = -1e4; });
  document.addEventListener("visibilitychange", function () { running = !document.hidden; });
  if ("IntersectionObserver" in window) {
    new IntersectionObserver(function (es) { visible = es[0].isIntersecting; }).observe(canvas);
  }

  if (reduced) {
    // Settle the swarm into a formation, draw one still frame, and stop.
    for (var s = 0; s < 200; s++) step();
    draw();
  } else {
    loop();
  }
})();
