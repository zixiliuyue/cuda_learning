/* ============================================================================
 * CUDA & AI Infra 交互式幻灯片共享播放引擎 (slides-kit)
 *
 * 为什么抽离共享脚本：
 *   - 统一负责顶栏/进度条/页码圆点生成、键盘导航、Hash 深链定位（#slide=N）、
 *     主题切换以及门户 iframe 嵌入时的 Esc 关闭通信。
 *   - 各天 *_slides.html 只需声明 <main class="stage"> 与专属交互脚本，
 *     同时完全兼容已有自带 .topbar/.bottombar 的页面（不重复注入）。
 * ============================================================================ */
(function () {
  const THEME_KEY = 'cuda_slides_theme';

  // 检测是否运行在门户 iframe 中，以便隐藏重复的“返回门户”按钮并转发 Esc 键
  if (window.self !== window.top) {
    document.body.classList.add('in-iframe');
  }

  // 从 body dataset 读取元信息，支持声明式零样板顶栏注入
  const ds = document.body.dataset;
  const badgeText = ds.badge || 'CUDA SLIDES';
  const headerTitle = ds.title || document.title;
  const portalHref = ds.portal || '../../docs/index.html#curriculum';

  if (!document.querySelector('.topbar')) {
    const topbar = document.createElement('header');
    topbar.className = 'topbar';
    topbar.innerHTML = `
      <div class="brand">
        <span class="brand-badge"></span>
        <span class="brand-title-text"></span>
      </div>
      <div class="nav-controls">
        <a class="btn portal-back-link" title="返回全仓文档门户">← 门户</a>
        <button class="btn" id="themeToggleBtn" type="button" title="切换深蓝 / 暖纸主题">◐ 主题</button>
        <button class="btn" id="prevBtn" type="button">← 上一页</button>
        <span id="pageCounter" class="mono" style="min-width:52px;text-align:center;">1 / 1</span>
        <button class="btn" id="nextBtn" type="button">下一页 →</button>
        <button class="btn" id="fsBtn" type="button" title="全屏切换 (F)">⛶ 全屏</button>
      </div>
    `;
    topbar.querySelector('.brand-badge').textContent = badgeText;
    topbar.querySelector('.brand-title-text').textContent = headerTitle;
    topbar.querySelector('.portal-back-link').setAttribute('href', portalHref);
    document.body.prepend(topbar);
  }

  if (!document.getElementById('progressLine')) {
    const prog = document.createElement('div');
    prog.className = 'progress-line';
    prog.id = 'progressLine';
    document.body.prepend(prog);
  }

  if (!document.querySelector('.bottombar')) {
    const footer = document.createElement('footer');
    footer.className = 'bottombar';
    footer.innerHTML = `
      <div class="bottombar-hint">快捷键：<kbd>←</kbd> <kbd>→</kbd> / <kbd>Space</kbd> 翻页 · <kbd>F</kbd> 全屏 · 点击圆点直达</div>
      <div class="dots" id="slideDots"></div>
      <div id="slideTitleHint"></div>
    `;
    document.body.appendChild(footer);
  }

  // 初始化主题（可通过 URL ?theme=paper|dark 或 localStorage 记住）
  function initTheme() {
    const params = new URLSearchParams(location.search);
    const paramTheme = params.get('theme');
    let saved = 'dark';
    try {
      saved = localStorage.getItem(THEME_KEY) || 'dark';
    } catch (_) {}
    const active = paramTheme === 'paper' || paramTheme === 'dark' ? paramTheme : saved;
    applySlideTheme(active, false);
  }

  function applySlideTheme(theme, persist = true) {
    document.documentElement.setAttribute('data-slide-theme', theme);
    if (persist) {
      try { localStorage.setItem(THEME_KEY, theme); } catch (_) {}
    }
    const btn = document.getElementById('themeToggleBtn');
    if (btn) {
      btn.textContent = theme === 'paper' ? '◐ 深蓝' : '◐ 暖纸';
    }
  }

  const themeBtn = document.getElementById('themeToggleBtn');
  if (themeBtn) {
    themeBtn.addEventListener('click', () => {
      const cur = document.documentElement.getAttribute('data-slide-theme') || 'dark';
      applySlideTheme(cur === 'paper' ? 'dark' : 'paper');
    });
  }
  initTheme();

  const slides = Array.from(document.querySelectorAll('.slide'));
  const dotsWrap = document.getElementById('slideDots');
  const pageCounter = document.getElementById('pageCounter');
  const progressLine = document.getElementById('progressLine');
  const titleHint = document.getElementById('slideTitleHint');
  const prevBtn = document.getElementById('prevBtn');
  const nextBtn = document.getElementById('nextBtn');
  const fsBtn = document.getElementById('fsBtn');

  let currentSlide = 0;

  // 若 HTML 内静态写定了某个 .slide.active，先归一到 0 再根据 hash 切换
  if (dotsWrap) {
    dotsWrap.innerHTML = '';
    slides.forEach((s, i) => {
      const dot = document.createElement('div');
      dot.className = 'sdot';
      dot.title = `${i + 1}. ${s.dataset.title || `Slide ${i + 1}`}`;
      dot.addEventListener('click', () => goToSlide(i));
      dotsWrap.appendChild(dot);
    });
  }

  function goToSlide(idx, updateHash = true) {
    if (!slides.length || idx < 0 || idx >= slides.length) return;
    slides.forEach((s, i) => s.classList.toggle('active', i === idx));
    if (dotsWrap) {
      Array.from(dotsWrap.children).forEach((d, i) => d.classList.toggle('active', i === idx));
    }
    currentSlide = idx;
    if (pageCounter) pageCounter.textContent = `${currentSlide + 1} / ${slides.length}`;
    if (progressLine) progressLine.style.width = `${((currentSlide + 1) / slides.length) * 100}%`;
    if (titleHint) titleHint.textContent = slides[currentSlide].dataset.title || '';
    if (prevBtn) prevBtn.disabled = currentSlide === 0;
    if (nextBtn) nextBtn.disabled = currentSlide === slides.length - 1;

    if (updateHash) {
      try {
        history.replaceState(null, '', `#slide=${currentSlide + 1}`);
      } catch (_) {}
    }

    // 派发自定义事件，便于各页面按需触发入场重置或统计
    document.dispatchEvent(new CustomEvent('slidechange', {
      detail: { index: currentSlide, slide: slides[currentSlide] },
    }));
  }

  function toggleFullscreen() {
    if (!document.fullscreenElement) {
      document.documentElement.requestFullscreen?.();
    } else {
      document.exitFullscreen?.();
    }
  }

  if (prevBtn) prevBtn.addEventListener('click', () => goToSlide(currentSlide - 1));
  if (nextBtn) nextBtn.addEventListener('click', () => goToSlide(currentSlide + 1));
  if (fsBtn) fsBtn.addEventListener('click', toggleFullscreen);

  document.addEventListener('keydown', (e) => {
    const activeTag = document.activeElement ? document.activeElement.tagName : '';
    if (/INPUT|TEXTAREA|SELECT/.test(activeTag)) return;

    if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') {
      e.preventDefault();
      goToSlide(currentSlide + 1);
    } else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {
      e.preventDefault();
      goToSlide(currentSlide - 1);
    } else if (e.key === 'Home') {
      e.preventDefault();
      goToSlide(0);
    } else if (e.key === 'End') {
      e.preventDefault();
      goToSlide(slides.length - 1);
    } else if (e.key.toLowerCase() === 'f') {
      toggleFullscreen();
    } else if (e.key === 'Escape' && window.self !== window.top) {
      // 通知父窗口（docs/index.html 弹窗预览）关闭幻灯片弹窗
      window.parent.postMessage({ type: 'cuda-slides-escape' }, '*');
    }
  });

  // 支持 #slide=N 深链接直达指定页面
  const m = location.hash.match(/slide=(\d+)/i);
  const startIdx = m ? Math.max(0, Math.min(slides.length - 1, Number(m[1]) - 1)) : 0;
  goToSlide(startIdx, false);

  window.SlidesKit = {
    goToSlide,
    next: () => goToSlide(currentSlide + 1),
    prev: () => goToSlide(currentSlide - 1),
    getCurrentIndex: () => currentSlide,
    getCount: () => slides.length,
  };
  window.goToSlide = goToSlide;
})();
