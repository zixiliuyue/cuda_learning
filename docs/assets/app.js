/* ============================================================================
   CUDA & AI Infra Monorepo Portal — Interactive Application Logic
   Zero-CORS local file:// compatible (reads window.REPO_CATALOG)
   ============================================================================ */
(function () {
  'use strict';

  const DATA = window.REPO_CATALOG;
  const GUIDES = window.REPO_GUIDES || {};
  if (!DATA) {
    document.getElementById('viewContainer').innerHTML =
      '<div class="empty-state"><h3>未加载到元数据 (docs/data/catalog.js)</h3><p>请在仓库根目录运行：<code>python scripts/sync_docs_catalog.py</code></p></div>';
    return;
  }

  const STORAGE_KEYS = {
    theme: 'cuda_portal_theme_v2',
    doneDays: 'cuda_portal_done_days_v2',
    doneChecks: 'cuda_portal_done_checks_v2',
  };

  function loadStore(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch (_) {
      return fallback;
    }
  }

  function saveStore(key, val) {
    try {
      localStorage.setItem(key, JSON.stringify(val));
    } catch (_) {
      /* ignore restricted storage */
    }
  }

  const state = {
    view: 'overview',
    theme: (function () {
      try {
        return localStorage.getItem(STORAGE_KEYS.theme) || 'paper';
      } catch (_) {
        return 'paper';
      }
    })(),
    doneDays: new Set(loadStore(STORAGE_KEYS.doneDays, [])),
    doneChecks: new Set(loadStore(STORAGE_KEYS.doneChecks, [])),
    collapsedStages: new Set(),
    // Curriculum filters
    cSearch: '',
    cPart: 'all',
    cTrack: 'all',
    cLang: 'all',
    cGpu: 'all',
    cStatus: 'all',
    // QingTian filter
    qtSearch: '',
    // Speed-Demon active repo
    sdRepo: 'cuda',
    // Toolkit subtab & pitfall filters
    tkTab: 'pitfalls',
    pfCategory: 'all',
    pfSearch: '',
    // Gallery filters & offline guide reader
    galTab: 'all',
    galSearch: '',
    activeGuide: 'docs/guides/CURRICULUM_01_40.md',
    // Drawer, Visual modal & Command palette
    drawerDay: null,
    visualOpen: false,
    cmdOpen: false,
    cmdIndex: 0,
    cmdMatches: [],
  };

  const VIEW_COORDS = {
    overview: 'SEC 01 // PANORAMA OVERVIEW',
    curriculum: 'SEC 02 // CUDA & AI INFRA 94 DAYS',
    labs: 'SEC 02B // WSL2 RTX 5060 TI LABS',
    gallery: 'SEC 03 // VISUAL SLIDES & DIAGRAMS',
    qingtian: 'SEC 04 // QINGTIAN GPU PLATFORM',
    speeddemon: 'SEC 05 // SPEED-DEMON TRILOGY',
    toolkit: 'SEC 06 // TOOLKIT · PITFALLS · OPS',
    guide: 'SEC 07 // OFFLINE DOC READER',
  };

  function esc(str) {
    return String(str == null ? '' : str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  let toastTimer = null;
  function showToast(msg) {
    const el = document.getElementById('toast');
    el.textContent = msg;
    el.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove('show'), 2200);
  }

  function copyText(text, label) {
    const finish = () => showToast(label ? `已复制 ${label}` : '已复制到剪贴板');
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(finish).catch(() => fallbackCopy(text, finish));
    } else {
      fallbackCopy(text, finish);
    }
  }

  function fallbackCopy(text, cb) {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand('copy'); } catch (_) {}
    document.body.removeChild(ta);
    cb();
  }

  function persistProgress() {
    saveStore(STORAGE_KEYS.doneDays, Array.from(state.doneDays));
    saveStore(STORAGE_KEYS.doneChecks, Array.from(state.doneChecks));
    updateSidebarProgress();
  }

  function updateSidebarProgress() {
    const total = DATA.stats.totalDays;
    const done = state.doneDays.size;
    const pct = total ? Math.round((done / total) * 100) : 0;
    document.getElementById('sidebarProgressText').textContent = `${done} / ${total} (${pct}%)`;
    document.getElementById('sidebarProgressFill').style.width = `${pct}%`;
  }

  /* ---------- Theme Management ---------- */
  function applyTheme(theme) {
    const valid = ['paper', 'bento', 'blueprint'].includes(theme) ? theme : 'paper';
    state.theme = valid;
    document.documentElement.setAttribute('data-theme', valid);
    try { localStorage.setItem(STORAGE_KEYS.theme, valid); } catch (_) {}
    document.querySelectorAll('[data-theme-set]').forEach((btn) => {
      btn.classList.toggle('active', btn.getAttribute('data-theme-set') === valid);
    });
    renderMermaidInView();
  }

  /* ---------- Mermaid Offline Rendering ---------- */
  let mermaidCounter = 0;
  function renderMermaidInView() {
    if (!window.mermaid) return;
    const boxes = document.querySelectorAll('.mermaid-host[data-graph]');
    if (!boxes.length) return;
    const isDark = state.theme === 'blueprint';
    try {
      window.mermaid.initialize({
        startOnLoad: false,
        securityLevel: 'loose',
        theme: isDark ? 'dark' : 'base',
        themeVariables: isDark
          ? {
              background: '#111c30',
              primaryColor: '#192a47',
              primaryTextColor: '#e7effb',
              primaryBorderColor: '#38bdf8',
              lineColor: '#60a5fa',
              secondaryColor: '#16243d',
              tertiaryColor: '#0f1b30',
              fontFamily: 'Outfit, Microsoft YaHei, sans-serif',
            }
          : {
              background: '#ffffff',
              primaryColor: state.theme === 'paper' ? '#f3efe6' : '#eff4ff',
              primaryTextColor: '#16181d',
              primaryBorderColor: state.theme === 'paper' ? '#0f7654' : '#2563eb',
              lineColor: '#64748b',
              secondaryColor: '#f8fafc',
              tertiaryColor: '#f1f5f9',
              fontFamily: 'Outfit, Microsoft YaHei, sans-serif',
            },
      });
    } catch (_) {
      return;
    }

    boxes.forEach((box) => {
      const code = box.getAttribute('data-graph');
      const id = `mmd_${++mermaidCounter}`;
      try {
        const res = window.mermaid.render(id, code);
        if (res && typeof res.then === 'function') {
          res.then(({ svg }) => { box.innerHTML = svg; }).catch(() => {
            box.innerHTML = `<pre class="cheat-pre">${esc(code)}</pre>`;
          });
        } else if (typeof res === 'string') {
          box.innerHTML = res;
        }
      } catch (_) {
        box.innerHTML = `<pre class="cheat-pre">${esc(code)}</pre>`;
      }
    });
  }

  /* ---------- Navigation ---------- */
  function setView(viewName, opts) {
    if (!VIEW_COORDS[viewName]) viewName = 'overview';
    state.view = viewName;
    if (opts && opts.track) {
      state.cTrack = opts.track;
      state.cPart = 'all';
    }
    if (opts && opts.tkTab) {
      state.tkTab = opts.tkTab;
    }
    if (opts && opts.sdRepo) {
      state.sdRepo = opts.sdRepo;
    }
    if (opts && opts.guidePath) {
      state.activeGuide = opts.guidePath;
    }
    document.querySelectorAll('.nav-item[data-view]').forEach((el) => {
      el.classList.toggle('active', el.getAttribute('data-view') === viewName);
    });
    document.querySelectorAll('.sidebar-guide-link[data-open-guide]').forEach((el) => {
      el.classList.toggle('active', viewName === 'guide' && el.getAttribute('data-open-guide') === state.activeGuide);
    });
    document.getElementById('viewCoord').textContent = VIEW_COORDS[viewName];
    document.getElementById('sidebar').classList.remove('open');
    if (location.hash !== `#${viewName}`) {
      try { history.replaceState(null, '', `#${viewName}`); } catch (_) {}
    }
    renderActiveView();
    window.scrollTo({ top: 0, behavior: 'instant' });
  }

  /* ---------- View 1: Overview ---------- */
  function renderOverview() {
    const s = DATA.stats;
    const m = DATA.meta;
    const overviewGraph = `flowchart LR
  P1["第一篇 · CUDA 通用基础<br/>Day 01-40 · 40 .cu + 40 .py"] --> P2["第二篇 · AI Infra 专精<br/>Day 41-90 · Triton / LLM / 分布式"]
  P2 --> P3["第三篇 · 现代硬件补强<br/>Day 91-94 · WMMA / Graph / PagedAttn"]
  P1 --> SD["Speed-Demon 三部曲<br/>CUDA / Python / Go 性能专题"]
  P2 --> QT["QingTian 算力调度平台<br/>Go 1.26 + Vue3 + K8s Operator"]
  P3 --> TK["工程验证闭环<br/>common 算子库 · build_all · 38 Tests · CI"]`;

    return `
      <section class="panel hero-panel">
        <div>
          <div class="hero-eyebrow">ALL-IN-ONE MONOREPO · SYNCED ${esc(m.generatedDate)}</div>
          <h1>CUDA &amp; AI Infra<br>全仓工程知识库</h1>
          <p class="hero-desc">整合 <strong>${s.totalDays} 天</strong> GPU 并行与大模型基础设施课程、<strong>QingTian</strong> 生产级算力调度平台、<strong>Speed-Demon</strong> 三语言性能调优指南以及自动化编译测试闭环。</p>
          <div class="env-chips">
            <span class="env-chip">${esc(m.targetHardware)}</span>
            <span class="env-chip">${esc(m.cudaSupport)}</span>
            <span class="env-chip">${esc(m.platforms)}</span>
          </div>
        </div>
        <div class="kpi-grid">
          <div class="kpi-box"><div class="kpi-val">${s.totalDays}</div><div class="kpi-lbl">CURRICULUM DAYS</div></div>
          <div class="kpi-box"><div class="kpi-val">${s.totalStages}</div><div class="kpi-lbl">STAGES</div></div>
          <div class="kpi-box"><div class="kpi-val">${s.cudaDays}/${s.pythonDays}</div><div class="kpi-lbl">CU / PY DAYS</div></div>
          <div class="kpi-box"><div class="kpi-val">${s.qingtianModules}</div><div class="kpi-lbl">QINGTIAN MODS</div></div>
          <div class="kpi-box"><div class="kpi-val">${s.speedDemonFiles}</div><div class="kpi-lbl">SPEED-DEMON FILES</div></div>
          <div class="kpi-box"><div class="kpi-val">${s.testCases}</div><div class="kpi-lbl">PYTEST CASES</div></div>
        </div>
      </section>

      <div class="section-bar">
        <div>
          <h2><span class="sec-tag">01</span> 四大核心板块</h2>
          <p class="section-sub">点击任一卡片直接进入对应工作区，支持本地离线检索与命令复制。</p>
        </div>
      </div>
      <section class="pillars-grid">
        <div class="pillar-card" style="--pc:var(--c-cuda);--pbg:var(--c-cuda-bg)" data-goto="curriculum">
          <div class="pillar-top"><span class="pillar-code">CURRICULUM</span><span class="pillar-metric">${s.totalDays} Days · ${s.totalStages} Stages</span></div>
          <h3>CUDA &amp; AI Infra 94 天体系</h3>
          <p>覆盖 Day 1–40 通用 CUDA、Day 41–90 Triton/LLM推理/量化部署/分布式训练、Day 91–94 现代硬件指令与原生 PagedAttention，配齐 <strong>${s.topicDocs || 0} 篇</strong>深度专题与 <strong>${(s.slidesCount || 0) + (s.diagramsCount || 0)} 份</strong>图解/交互演示。</p>
          <div class="pillar-cta">进入 94 天路线图 →</div>
        </div>
        <div class="pillar-card" style="--pc:var(--c-qt);--pbg:var(--c-qt-bg)" data-goto="qingtian">
          <div class="pillar-top"><span class="pillar-code">PLATFORM</span><span class="pillar-metric">${s.qingtianModules} Go包 · ${s.qingtianViews} 视图</span></div>
          <h3>QingTian 算力调度平台</h3>
          <p>Go ${esc(DATA.qingtian.goVersion)} + Vue3/Arco 控制面与数据面分离，含两阶段调度、防超卖账本、K8s Operator、DAG 工作流与计量。</p>
          <div class="pillar-cta">查看架构与模块 →</div>
        </div>
        <div class="pillar-card" style="--pc:var(--c-sd);--pbg:var(--c-sd-bg)" data-goto="speeddemon">
          <div class="pillar-top"><span class="pillar-code">PERFORMANCE</span><span class="pillar-metric">3 语言 · ${s.speedDemonFiles} 文件</span></div>
          <h3>Speed-Demon 性能三部曲</h3>
          <p>CUDA / Python / Go 三套独立性能调优体系，内置基准测试、反模式警报库、排障决策树与大厂面试真题。</p>
          <div class="pillar-cta">浏览三语言专题 →</div>
        </div>
        <div class="pillar-card" style="--pc:var(--c-ops);--pbg:var(--c-ops-bg)" data-goto="toolkit">
          <div class="pillar-top"><span class="pillar-code">TOOLKIT</span><span class="pillar-metric">${s.pitfallCount} 坑 · ${s.commonKernels} 算子 · CI</span></div>
          <h3>工具箱、速查与工程验收</h3>
          <p>common/ 高频融合算子库、22 条踩坑检索、CUDA API 速查、14 阶段可勾选自检清单及编译/CI 合规体系。</p>
          <div class="pillar-cta">打开工程工具箱 →</div>
        </div>
      </section>
      ${DATA.wsl2Labs && DATA.wsl2Labs.topics ? `
        <div class="part-banner" style="margin-top:14px;cursor:pointer;" data-goto="labs">
          <div>
            <h3>Win10 WSL2 (Ubuntu 24.04) + RTX 5060 Ti 16GB 周末实战专题 <span class="mono" style="color:var(--accent);font-size:0.84rem;">${DATA.wsl2Labs.topics.length} TOPICS · ${s.wsl2LabScripts || 0} SCRIPTS</span></h3>
            <p>双微调独立成章（文本 Full SFT/QLoRA/DPO/GRPO/VLM + 生图 SD1.5/SDXL/FLUX LoRA），含 Mini-GPT+Triton、Whisper+SpeechT5 语音与 ResNet/ViT/YOLO。</p>
          </div>
          <span class="tag-chip">进入 5060 Ti 实战 →</span>
        </div>
      ` : ''}

      <div class="section-bar">
        <div>
          <h2><span class="sec-tag">02</span> 按岗位目标切入学习路径</h2>
          <p class="section-sub">点击任意路线，自动跳转到 94 天课程并筛选高亮对应阶段。</p>
        </div>
      </div>
      <section class="tracks-grid">
        ${DATA.tracks.map((t) => {
          const cnt = DATA.days.filter((d) => d.tracks.includes(t.id)).length;
          return `
            <div class="track-card" data-jump-track="${esc(t.id)}">
              <div class="track-title"><span>${esc(t.name)}</span><span class="tag-chip">${cnt} 天</span></div>
              <p class="track-desc">${esc(t.desc)}</p>
              <div class="track-extra">${esc(t.extra)} →</div>
            </div>
          `;
        }).join('')}
      </section>

      <div class="section-bar">
        <div>
          <h2><span class="sec-tag">03</span> 全仓演进与能力拓扑图</h2>
          <p class="section-sub">本地离线 Mermaid 渲染，切换主题自动适配深浅配色。</p>
        </div>
      </div>
      <div class="mermaid-box mermaid-host" data-graph="${esc(overviewGraph)}"></div>

      <div class="section-bar">
        <div>
          <h2><span class="sec-tag">04</span> CI 门禁与本地维护命令</h2>
          <p class="section-sub">所有页面指标由 scripts/sync_docs_catalog.py 自动扫描生成，杜绝文档漂移。</p>
        </div>
      </div>
      <section class="cards-2">
        <div class="panel">
          <div class="drawer-sec-title">GitHub Actions CI 流水线</div>
          <ul class="obj-list">
            ${m.ciJobs.map((j) => `<li>${esc(j)}</li>`).join('')}
          </ul>
          <div style="margin-top:12px;">
            <a class="btn" href="../.github/workflows/ci.yml" target="_blank">查看 .github/workflows/ci.yml</a>
          </div>
        </div>
        <div class="panel" style="display:flex;flex-direction:column;gap:10px;">
          <div class="drawer-sec-title">常用验收与同步命令</div>
          ${renderCmdItem('刷新全仓文档元数据（防漂移）', 'python scripts/sync_docs_catalog.py')}
          ${renderCmdItem('CUDA C++ 并发编译验收', 'python build_all.py')}
          ${renderCmdItem('运行全部 Python 单元测试', 'python -m pytest tests/ -v')}
        </div>
      </section>
    `;
  }

  /* ---------- View 2: Curriculum (94 Days) ---------- */
  function getFilteredDays() {
    const q = state.cSearch.trim().toLowerCase();
    return DATA.days.filter((d) => {
      if (state.cPart !== 'all' && String(d.part) !== state.cPart) return false;
      if (state.cTrack !== 'all' && !d.tracks.includes(state.cTrack)) return false;
      if (state.cLang === 'cuda' && !d.hasCuda) return false;
      if (state.cLang === 'py-only' && d.hasCuda) return false;
      if (state.cLang === 'anchor' && !(d.topicDoc && d.topicDoc.isAnchor)) return false;
      if (state.cLang === 'visual' && !((d.slides && d.slides.length) || (d.diagrams && d.diagrams.length))) return false;
      if (state.cGpu !== 'all' && d.gpuReq !== state.cGpu) return false;
      const isDone = state.doneDays.has(d.day);
      if (state.cStatus === 'done' && !isDone) return false;
      if (state.cStatus === 'todo' && isDone) return false;
      if (q) {
        const tdText = d.topicDoc ? `${d.topicDoc.title} ${d.topicDoc.name}` : '';
        const visText = []
          .concat((d.slides || []).map((s) => `${s.title} ${(s.sections || []).join(' ')}`))
          .concat((d.diagrams || []).map((g) => g.title))
          .join(' ');
        const hay = `${d.code} ${d.dir} ${d.title} ${d.summary} ${d.objectives.join(' ')} ${tdText} ${visText}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }

  function renderCurriculum() {
    const filtered = getFilteredDays();
    const byStage = new Map();
    filtered.forEach((d) => {
      if (!byStage.has(d.stage)) byStage.set(d.stage, []);
      byStage.get(d.stage).push(d);
    });

    let bodyHtml = '';
    if (!filtered.length) {
      bodyHtml = '<div class="empty-state"><h3>没有匹配的课程</h3><p>试试清空搜索词或切换上方筛选条件。</p></div>';
    } else {
      DATA.parts.forEach((part) => {
        const partStages = DATA.stages.filter((st) => st.part === part.id && byStage.has(st.id));
        if (!partStages.length) return;
        bodyHtml += `
          <div class="part-banner">
            <div>
              <h3>${esc(part.name)} <span class="mono" style="color:var(--accent);font-size:0.84rem;">${esc(part.range)}</span></h3>
              <p>${esc(part.desc)}</p>
            </div>
            <span class="tag-chip">${partStages.reduce((acc, s) => acc + byStage.get(s.id).length, 0)} 天匹配</span>
          </div>
        `;
        partStages.forEach((st) => {
          const days = byStage.get(st.id);
          const doneInStage = days.filter((d) => state.doneDays.has(d.day)).length;
          const collapsed = state.collapsedStages.has(st.id);
          bodyHtml += `
            <section class="stage-block ${collapsed ? 'collapsed' : ''}" data-stage-id="${st.id}">
              <div class="stage-header" data-toggle-stage="${st.id}">
                <div class="stage-header-left">
                  <span class="stage-num">STAGE ${String(st.id).padStart(2, '0')}</span>
                  <span class="stage-name">${esc(st.name)}</span>
                  <span class="stage-range">Day ${st.days[0]}–${st.days[1]}</span>
                  <span class="stage-tag">${esc(st.tag)}</span>
                </div>
                <div class="stage-header-right">
                  <span class="stage-count">${doneInStage}/${days.length} 已学</span>
                  <span class="mono">${collapsed ? '▸' : '▾'}</span>
                </div>
              </div>
              <div class="day-grid">
                ${days.map((d) => {
                  const done = state.doneDays.has(d.day);
                  return `
                    <article class="day-card ${done ? 'done' : ''}" data-open-day="${d.day}">
                      <div class="day-card-top">
                        <span class="day-code">${esc(d.code)}</span>
                        <button class="done-check" data-toggle-done="${d.day}" type="button" title="标记已学习">${done ? '✓' : ''}</button>
                      </div>
                      <div class="day-title">${esc(d.title)}</div>
                      <div class="day-summary">${esc(d.summary)}</div>
                      <div class="badge-row">
                        ${d.hasCuda ? '<span class="tag-chip cuda">CUDA .cu</span>' : ''}
                        ${d.hasPython ? '<span class="tag-chip py">Python</span>' : ''}
                        ${d.slides && d.slides.length ? `<span class="tag-chip slides" title="${esc(d.slides[0].title)}">交互演示 (${d.slides[0].slideCount}页)</span>` : ''}
                        ${d.diagrams && d.diagrams.length ? `<span class="tag-chip diagram">架构图 ×${d.diagrams.length}</span>` : ''}
                        ${d.topicDoc ? (d.topicDoc.isAnchor
                          ? `<span class="tag-chip anchor" title="${esc(d.topicDoc.title)}">★ 核心专题</span>`
                          : `<span class="tag-chip topic" title="${esc(d.topicDoc.title)}">进阶专题</span>`) : ''}
                        ${d.gpuReq === 'multi' ? '<span class="tag-chip multi">多卡/模拟</span>' : ''}
                      </div>
                    </article>
                  `;
                }).join('')}
              </div>
            </section>
          `;
        });
      });
    }

    return `
      <div class="filter-bar">
        <div class="filter-row">
          <input class="search-input" id="cSearchInput" type="text" placeholder="搜索 Day 编号、主题、算子名（如 Flash、Triton、WMMA、KV Cache）…" value="${esc(state.cSearch)}">
          <select class="filter-select" id="cTrackSelect" aria-label="按岗位路线筛选">
            <option value="all" ${state.cTrack === 'all' ? 'selected' : ''}>全部岗位路线</option>
            ${DATA.tracks.map((t) => `<option value="${esc(t.id)}" ${state.cTrack === t.id ? 'selected' : ''}>${esc(t.name)}</option>`).join('')}
          </select>
          <select class="filter-select" id="cGpuSelect" aria-label="按硬件需求筛选">
            <option value="all" ${state.cGpu === 'all' ? 'selected' : ''}>全部硬件需求</option>
            <option value="single" ${state.cGpu === 'single' ? 'selected' : ''}>单卡可跑</option>
            <option value="multi" ${state.cGpu === 'multi' ? 'selected' : ''}>多卡/单机模拟</option>
            <option value="theory" ${state.cGpu === 'theory' ? 'selected' : ''}>原理与工程化</option>
          </select>
          <select class="filter-select" id="cStatusSelect" aria-label="按学习状态筛选">
            <option value="all" ${state.cStatus === 'all' ? 'selected' : ''}>全部状态</option>
            <option value="todo" ${state.cStatus === 'todo' ? 'selected' : ''}>未完成</option>
            <option value="done" ${state.cStatus === 'done' ? 'selected' : ''}>已完成</option>
          </select>
        </div>
        <div class="filter-row">
          <div class="pill-group" role="group" aria-label="按篇章筛选">
            <button class="pill-btn ${state.cPart === 'all' ? 'active' : ''}" data-cpart="all" type="button">全部 ${DATA.stats.totalDays}</button>
            <button class="pill-btn ${state.cPart === '1' ? 'active' : ''}" data-cpart="1" type="button">第一篇 · 01–40</button>
            <button class="pill-btn ${state.cPart === '2' ? 'active' : ''}" data-cpart="2" type="button">第二篇 · 41–90</button>
            <button class="pill-btn ${state.cPart === '3' ? 'active' : ''}" data-cpart="3" type="button">第三篇 · 91–94</button>
          </div>
          <div class="pill-group" role="group" aria-label="按语言筛选">
            <button class="pill-btn ${state.cLang === 'all' ? 'active' : ''}" data-clang="all" type="button">双语言</button>
            <button class="pill-btn ${state.cLang === 'cuda' ? 'active' : ''}" data-clang="cuda" type="button">含原生 .cu (${DATA.stats.cudaDays})</button>
            <button class="pill-btn ${state.cLang === 'py-only' ? 'active' : ''}" data-clang="py-only" type="button">纯 Python (${DATA.stats.totalDays - DATA.stats.cudaDays})</button>
            <button class="pill-btn ${state.cLang === 'anchor' ? 'active' : ''}" data-clang="anchor" type="button">★ 核心长专题 (${DATA.stats.anchorDocs || 0})</button>
            <button class="pill-btn ${state.cLang === 'visual' ? 'active' : ''}" data-clang="visual" type="button">图解/演示 (${DATA.days.filter((x) => (x.slides && x.slides.length) || (x.diagrams && x.diagrams.length)).length})</button>
          </div>
          <span class="filter-meta">显示 ${filtered.length} / ${DATA.stats.totalDays} 天</span>
          ${(state.cSearch || state.cPart !== 'all' || state.cTrack !== 'all' || state.cLang !== 'all' || state.cGpu !== 'all' || state.cStatus !== 'all')
            ? '<button class="tiny-btn" id="resetFiltersBtn" type="button" style="flex:0;">重置筛选</button>' : ''}
        </div>
      </div>
      <div id="curriculumList">${bodyHtml}</div>
    `;
  }

  /* ---------- View 2B: WSL2 RTX 5060 Ti Weekend Labs ---------- */
  function renderWsl2Labs() {
    const labs = DATA.wsl2Labs;
    if (!labs || !labs.topics) {
      return '<div class="empty-state"><h3>未扫描到 wsl2_5060ti_labs 元数据</h3><p>请运行 <code>python scripts/sync_docs_catalog.py</code> 同步。</p></div>';
    }
    return `
      <section class="panel hero-panel">
        <div>
          <div class="hero-eyebrow">WIN10 WSL2 UBUNTU 24.04 · BLACKWELL sm_120 · 16GB VRAM</div>
          <h1>${esc(labs.name)}</h1>
          <p class="hero-desc">所有项目均按 16GB 显存安全线调优，同时提供 <strong>30 秒离线 --smoke-test 闭环</strong>与真实权重/数据集实战命令，适合周末系统练手。</p>
          <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:12px;">
            <button class="btn btn-primary" type="button" data-open-guide="${esc(labs.readme)}">阅读完整搭建与练手手册 →</button>
            <button class="btn" type="button" data-open-guide="wsl2_5060ti_labs/01_llm_text_finetune/llamafactory/README.md">LLaMA-Factory 配置指南</button>
          </div>
        </div>
        <div class="panel" style="display:flex;flex-direction:column;gap:9px;margin:0;min-width:0;">
          <div class="drawer-sec-title">WSL2 环境构建与一键验收</div>
          ${(labs.commands || []).map((c) => renderCmdItem(c.label, c.cmd)).join('')}
        </div>
      </section>

      <div class="section-bar">
        <div>
          <h2><span class="sec-tag">5 LABS</span> 五大周末练手专题（文本与生图双微调独立）</h2>
          <p class="section-sub">点击“阅读指南”在门户内离线查看显存档位表与详细命令，或一键复制冒烟命令行。</p>
        </div>
      </div>
      <section class="module-grid" style="grid-template-columns:repeat(auto-fill,minmax(420px,1fr));">
        ${labs.topics.map((tp) => `
          <article class="mod-card" style="display:flex;flex-direction:column;gap:10px;min-width:0;">
            <div class="mod-head">
              <span class="tag-chip">${esc(tp.badge)}</span>
              <span class="mono" style="font-size:0.74rem;color:var(--muted);">${tp.scripts.length} 脚本 · ${tp.configs.length} 配置/数据</span>
            </div>
            <div style="font-weight:700;font-size:0.98rem;color:var(--ink);">${esc(tp.title)}</div>
            <div class="mod-desc">${esc(tp.summary)}</div>
            <div class="file-chip-list">
              ${tp.scripts.concat(tp.configs).slice(0, 8).map((f) => `<a class="file-chip" href="../${esc(tp.dir)}/${esc(f)}" target="_blank">${esc(f.split('/').pop())}</a>`).join('')}
            </div>
            ${tp.quickCmd ? renderCmdItem('离线冒烟闭环命令', tp.quickCmd) : ''}
            <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;margin-top:auto;padding-top:4px;">
              <span class="mod-path" style="margin:0;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${esc(tp.dir)}">${esc(tp.dir)}</span>
              <button class="btn" style="flex-shrink:0;white-space:nowrap;" type="button" data-open-guide="${esc(tp.readme)}">阅读指南 →</button>
            </div>
          </article>
        `).join('')}
      </section>
    `;
  }

  /* ---------- View 3: QingTian Platform ---------- */
  function renderQingTian() {
    const qt = DATA.qingtian;
    const q = state.qtSearch.trim().toLowerCase();
    const mods = qt.internals.filter((m) => !q || `${m.name} ${m.desc}`.toLowerCase().includes(q));
    const qtGraph = `flowchart TB
  UI["Vue3 + Arco 控制台<br/>12 视图 · Vue Flow · i18n"] --> API["cmd/apiserver<br/>JWT · RBAC · OIDC SSO"]
  API --> DB[("MongoDB<br/>元数据真相源")]
  API --> REDIS[("Redis<br/>队列 · 锁 · 心跳")]
  API --> MINIO[("MinIO<br/>数据集 · 产物")]
  REDIS --> SCH["cmd/scheduler<br/>Filter + Score · 分片调度"]
  SCH --> LEDGER["internal/ledger<br/>GPU 账本原子扣减防超卖"]
  SCH --> NSQ["NSQ 消息队列"]
  NSQ --> AGENT["cmd/agent<br/>GPU 节点数据面 · 日志流 · Web Terminal"]
  API --> OP["cmd/operator<br/>K8s CRD + Volcano 批调度"]`;

    return `
      <section class="panel hero-panel">
        <div>
          <div class="hero-eyebrow" style="color:var(--c-qt);background:var(--c-qt-bg);">PRODUCTION GPU SCHEDULER · GO ${esc(qt.goVersion)}</div>
          <h1>${esc(qt.name)}</h1>
          <p class="hero-desc">面向多 GPU 节点集群的算力纳管、两阶段任务调度、资源隔离、DAG 工作流编排与可观测一体化平台，控制面与数据面彻底解耦。</p>
          <div class="env-chips">
            ${qt.cmds.map((c) => `<span class="env-chip">cmd/${esc(c)}</span>`).join('')}
            <span class="env-chip">${qt.directGoDeps} 直接 Go 依赖</span>
            <a class="btn" href="../QingTian/README.md" target="_blank">打开 QingTian/README.md</a>
          </div>
        </div>
        <div style="display:flex;flex-direction:column;gap:8px;">
          ${qt.stack.map((st) => `
            <div class="kpi-box" style="padding:10px 13px;">
              <div class="kpi-lbl" style="margin-top:0;margin-bottom:2px;">${esc(st.layer)}</div>
              <div style="font-size:0.83rem;font-weight:700;">${esc(st.tech)}</div>
            </div>
          `).join('')}
        </div>
      </section>

      <div class="section-bar">
        <div>
          <h2><span class="sec-tag">ARCH</span> 系统架构与控制闭环</h2>
          <p class="section-sub">控制面无状态水平扩展，数据面 Agent 与 K8s Operator 双通道落地执行。</p>
        </div>
      </div>
      <div class="mermaid-box mermaid-host" data-graph="${esc(qtGraph)}"></div>

      <div class="section-bar">
        <div>
          <h2><span class="sec-tag">CORE</span> 六大核心能力</h2>
        </div>
      </div>
      <section class="cards-3">
        ${qt.highlights.map((h) => `
          <div class="panel" style="padding:16px 18px;">
            <div style="font-weight:700;margin-bottom:5px;color:var(--c-qt);">${esc(h.title)}</div>
            <div style="font-size:0.83rem;color:var(--muted);">${esc(h.desc)}</div>
          </div>
        `).join('')}
      </section>

      <div class="section-bar">
        <div>
          <h2><span class="sec-tag">INTERNAL</span> 后端模块地图 (${mods.length}/${qt.internals.length})</h2>
          <p class="section-sub">来自 QingTian/internal/ 实时目录扫描。</p>
        </div>
        <input class="search-input" id="qtSearchInput" style="max-width:300px;" type="text" placeholder="过滤后端模块（如 ledger / operator）…" value="${esc(state.qtSearch)}">
      </div>
      <section class="module-grid">
        ${mods.map((m) => `
          <div class="mod-card">
            <div class="mod-head">
              <span class="mod-name">${esc(m.name)}</span>
              <span class="tag-chip">${m.files} .go</span>
            </div>
            <div class="mod-desc">${esc(m.desc)}</div>
            <div class="mod-path">${esc(m.path)}</div>
          </div>
        `).join('')}
      </section>

      <div class="section-bar">
        <div>
          <h2><span class="sec-tag">WEB &amp; DOCS</span> 前端控制台 (${qt.views.length} 视图) 与设计文档</h2>
        </div>
      </div>
      <section class="cards-2">
        <div class="panel">
          <div class="drawer-sec-title">QingTian/web/src/views</div>
          <div class="module-grid" style="grid-template-columns:repeat(auto-fill,minmax(195px,1fr));">
            ${qt.views.map((v) => `
              <div class="mod-card" style="padding:10px 12px;">
                <div class="mod-name" style="font-size:0.8rem;">${esc(v.name)}</div>
                <div class="mod-desc" style="font-size:0.75rem;">${esc(v.desc)}</div>
              </div>
            `).join('')}
          </div>
        </div>
        <div style="display:flex;flex-direction:column;gap:14px;">
          <div class="panel">
            <div class="drawer-sec-title">QingTian 专项设计文档 (${qt.docs.length})</div>
            <div style="display:flex;flex-direction:column;gap:7px;">
              ${qt.docs.map((d) => `
                <a class="mod-card" style="padding:10px 12px;text-decoration:none;" href="../${esc(d.path)}" target="_blank">
                  <div class="mod-head">
                    <span style="font-weight:700;font-size:0.86rem;color:var(--ink);">${esc(d.title)}</span>
                    <span class="mono" style="font-size:0.7rem;color:var(--accent);">打开 ↗</span>
                  </div>
                  <div class="mod-path" style="margin-top:0;">${esc(d.path)}</div>
                </a>
              `).join('')}
            </div>
          </div>
          <div class="panel" style="display:flex;flex-direction:column;gap:9px;">
            <div class="drawer-sec-title">常用开发与验证命令</div>
            ${qt.commands.map((c) => renderCmdItem(c.label, c.cmd)).join('')}
          </div>
        </div>
      </section>
    `;
  }

  /* ---------- View 4: Speed-Demon Trilogy ---------- */
  function renderSpeedDemon() {
    const active = DATA.speedDemon.find((p) => p.id === state.sdRepo) || DATA.speedDemon[0];
    return `
      <section class="cards-3" style="margin-bottom:20px;">
        ${DATA.speedDemon.map((p) => {
          const isAct = p.id === active.id;
          return `
            <div class="pillar-card" style="--pc:${isAct ? 'var(--c-sd)' : 'var(--border-strong)'};--pbg:var(--c-sd-bg);${isAct ? 'border-color:var(--c-sd);box-shadow:var(--shadow-md);' : ''}" data-sd-repo="${esc(p.id)}">
              <div class="pillar-top">
                <span class="pillar-code" style="color:var(--c-sd);background:var(--c-sd-bg);">${esc(p.lang)}</span>
                <span class="pillar-metric">${p.chapterCount} 模块 · ${p.totalFiles} 文件</span>
              </div>
              <h3>${esc(p.title)}</h3>
              <p>${esc(p.desc)}</p>
              <div class="pillar-cta" style="color:var(--c-sd);">${isAct ? '当前展开中 ●' : '点击切换展开 →'}</div>
            </div>
          `;
        }).join('')}
      </section>

      <section class="panel" style="margin-bottom:18px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:14px;">
        <div>
          <div class="hero-eyebrow" style="color:var(--c-sd);background:var(--c-sd-bg);margin-bottom:6px;">${esc(active.lang)} · ${active.chapterCount} CHAPTERS · ${active.totalMd} MD DOCS</div>
          <h2 style="margin:0;font-family:var(--font-display);font-weight:500;">${esc(active.title)} — ${esc(active.subtitle)}</h2>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <a class="btn btn-primary" href="../${esc(active.readme)}" target="_blank">打开 ${esc(active.readme)} ↗</a>
          <button class="btn" data-copy-text="${esc(active.dir)}" data-copy-label="目录名" type="button">复制目录路径</button>
        </div>
      </section>

      <section class="module-grid" style="grid-template-columns:repeat(auto-fill,minmax(290px,1fr));">
        ${active.chapters.map((ch) => `
          <div class="mod-card">
            <div class="mod-head">
              <span class="mod-name">${esc(ch.dir)}</span>
              <span class="tag-chip">${ch.mdCount} 文档 · ${ch.codeCount} 代码</span>
            </div>
            <div style="font-weight:700;font-size:0.9rem;">${esc(ch.label)}</div>
            <div class="file-chip-list" style="margin-top:6px;">
              ${ch.samples.length
                ? ch.samples.map((sf) => `<a class="file-chip" href="../${esc(active.dir)}/${esc(sf)}" target="_blank">${esc(sf.split('/').pop())}</a>`).join('')
                : '<span class="mod-desc">目录占位（待补充文件）</span>'}
            </div>
            <div class="mod-path">${esc(ch.path)}</div>
          </div>
        `).join('')}
      </section>
    `;
  }

  /* ---------- View 5: Toolkit, Pitfalls, Cheatsheet, Checklists ---------- */
  function renderToolkit() {
    const tabs = [
      { id: 'pitfalls', label: `常见踩坑检索 (${DATA.pitfalls.length})` },
      { id: 'cheatsheet', label: `CUDA API 速查 (${DATA.cheatsheet.length})` },
      { id: 'checklists', label: `14 阶段自检清单 (${DATA.checklists.length})` },
      { id: 'infra', label: '算子库 · 测试 · 合规文档' },
    ];

    let inner = '';
    if (state.tkTab === 'pitfalls') {
      const cats = Array.from(new Set(DATA.pitfalls.map((p) => p.category)));
      const q = state.pfSearch.trim().toLowerCase();
      const list = DATA.pitfalls.filter((p) => {
        if (state.pfCategory !== 'all' && p.category !== state.pfCategory) return false;
        if (q && !`${p.id} ${p.title} ${p.problem} ${p.cause} ${p.solution} ${p.category}`.toLowerCase().includes(q)) return false;
        return true;
      });
      inner = `
        <div class="filter-bar">
          <div class="filter-row">
            <input class="search-input" id="pfSearchInput" type="text" placeholder="按报错关键字检索（如 cl.exe / C4819 / sm_50 / syncthreads / bank / OOM）…" value="${esc(state.pfSearch)}">
            <span class="filter-meta">${list.length} / ${DATA.pitfalls.length} 条</span>
            <a class="btn" href="./guides/COMMON_PITFALLS.md" target="_blank">完整原文档 ↗</a>
          </div>
          <div class="pill-group">
            <button class="pill-btn ${state.pfCategory === 'all' ? 'active' : ''}" data-pf-cat="all" type="button">全部类别</button>
            ${cats.map((c) => `<button class="pill-btn ${state.pfCategory === c ? 'active' : ''}" data-pf-cat="${esc(c)}" type="button">${esc(c)}</button>`).join('')}
          </div>
        </div>
        ${list.map((p) => `
          <article class="pitfall-card">
            <div class="pitfall-head">
              <div class="pitfall-title"><span class="mono" style="color:var(--c-sd);margin-right:6px;">#${esc(p.id)}</span>${esc(p.title)}</div>
              <span class="tag-chip">${esc(p.category)}</span>
            </div>
            <dl class="pitfall-dl">
              ${p.problem ? `<dt>问题现象</dt><dd>${esc(p.problem)}</dd>` : ''}
              ${p.cause ? `<dt>根本原因</dt><dd>${esc(p.cause)}</dd>` : ''}
              ${p.solution ? `<dt>解决方案</dt><dd>${esc(p.solution)}</dd>` : ''}
              ${p.ref ? `<dt>参考位置</dt><dd class="mono" style="font-size:0.76rem;">${esc(p.ref)}</dd>` : ''}
            </dl>
          </article>
        `).join('') || '<div class="empty-state">没有匹配的踩坑条目。</div>'}
      `;
    } else if (state.tkTab === 'cheatsheet') {
      inner = `
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;flex-wrap:wrap;gap:10px;">
          <div class="section-sub" style="margin:0;">提炼自 docs/guides/CHEATSHEET.md，覆盖 CUDA 12.8~13.x 高频语法与原语。</div>
          <a class="btn" href="./guides/CHEATSHEET.md" target="_blank">打开完整 CHEATSHEET.md ↗</a>
        </div>
        <div class="cheat-grid">
          ${DATA.cheatsheet.map((sec) => `
            <div class="cheat-card">
              <h4>${esc(sec.title)}</h4>
              ${sec.table.length > 1 ? `
                <table class="mini-table">
                  <thead><tr>${sec.table[0].map((h) => `<th>${esc(h)}</th>`).join('')}</tr></thead>
                  <tbody>${sec.table.slice(1).map((r) => `<tr>${r.map((c) => `<td>${esc(c)}</td>`).join('')}</tr>`).join('')}</tbody>
                </table>
              ` : ''}
              ${sec.snippets.map((sn) => `<pre class="cheat-pre">${esc(sn)}</pre>`).join('')}
            </div>
          `).join('')}
        </div>
      `;
    } else if (state.tkTab === 'checklists') {
      const totalItems = DATA.checklists.reduce((a, g) => a + g.items.length, 0);
      const checkedCount = state.doneChecks.size;
      inner = `
        <div class="panel" style="margin-bottom:16px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
          <div>
            <strong>14 阶段能力自检进度：${checkedCount} / ${totalItems}</strong>
            <span class="section-sub" style="margin-left:10px;">勾选状态自动保存在本地浏览器 localStorage</span>
          </div>
          <a class="btn" href="./guides/STAGE_CHECKLISTS.md" target="_blank">打开 STAGE_CHECKLISTS.md ↗</a>
        </div>
        <div class="cards-2">
          ${DATA.checklists.map((g) => `
            <div class="panel">
              <div style="font-weight:700;font-size:0.98rem;margin-bottom:10px;color:var(--accent);">${esc(g.title)}</div>
              <div>
                ${g.items.map((item, idx) => {
                  const cid = `s${g.stageId}_${idx}`;
                  const checked = state.doneChecks.has(cid);
                  return `
                    <label class="check-item ${checked ? 'checked' : ''}">
                      <input type="checkbox" data-check-id="${cid}" ${checked ? 'checked' : ''}>
                      <span>${esc(item)}</span>
                    </label>
                  `;
                }).join('')}
              </div>
              ${g.criteria ? `<div class="criteria-box"><strong>通过标准：</strong>${esc(g.criteria)}</div>` : ''}
            </div>
          `).join('')}
        </div>
      `;
    } else {
      inner = `
        <div class="cards-2">
          <div class="panel">
            <div class="drawer-sec-title">common/ 公共头文件与高频融合算子</div>
            <div style="display:flex;flex-direction:column;gap:8px;">
              ${DATA.common.headers.concat(DATA.common.kernels).map((item) => `
                <a class="mod-card" style="padding:10px 12px;text-decoration:none;" href="../${esc(item.path)}" target="_blank">
                  <div class="mod-head">
                    <span class="mod-name">${esc(item.name)}</span>
                    <span class="tag-chip">${item.name.endsWith('.cuh') ? 'Kernel' : item.name.endsWith('.cu') ? 'Demo' : 'Header'}</span>
                  </div>
                  <div class="mod-desc">${esc(item.desc)}</div>
                </a>
              `).join('')}
            </div>
          </div>

          <div style="display:flex;flex-direction:column;gap:14px;">
          <div class="panel">
            <div class="drawer-sec-title">docs/ 收口文档与合规资产 (${DATA.guides.length})</div>
            <div style="display:flex;flex-direction:column;gap:8px;">
              ${DATA.guides.map((g) => `
                <button class="mod-card" style="padding:10px 12px;text-align:left;cursor:pointer;width:100%;" data-open-guide="${esc(g.path)}" type="button">
                  <div class="mod-head">
                    <span style="font-weight:700;font-size:0.86rem;color:var(--ink);">${esc(g.name)}</span>
                    <span class="mono" style="font-size:0.7rem;color:var(--accent);">阅读图文 →</span>
                  </div>
                  <div class="mod-desc">${esc(g.desc)}</div>
                  <div class="mod-path" style="margin-top:0;">${esc(g.path)}</div>
                </button>
              `).join('')}
            </div>
          </div>

            <div class="panel">
              <div class="drawer-sec-title">Python 单元测试套件 (${DATA.tests.fileCount} 文件 · ${DATA.tests.caseCount} 用例)</div>
              <div class="file-chip-list">
                ${DATA.tests.files.map((tf) => `<a class="file-chip" href="../${esc(tf.path)}" target="_blank">${esc(tf.name)} (${tf.cases})</a>`).join('')}
              </div>
            </div>
          </div>
        </div>
      `;
    }

    return `
      <div class="sub-tabs" role="tablist">
        ${tabs.map((t) => `<button class="sub-tab ${state.tkTab === t.id ? 'active' : ''}" data-tk-tab="${t.id}" type="button">${esc(t.label)}</button>`).join('')}
      </div>
      ${inner}
    `;
  }

  function renderCmdItem(label, cmd) {
    return `
      <div>
        <div class="cmd-label">${esc(label)}</div>
        <div class="cmd-box">
          <code>${esc(cmd)}</code>
          <button class="copy-btn" type="button" data-copy-text="${esc(cmd)}" data-copy-label="命令">复制</button>
        </div>
      </div>
    `;
  }

  /* ---------- Path & Offline Markdown Renderer ---------- */
  // 将相对链接基于当前文档所在目录归一为仓库根相对路径，使指南内图片/幻灯片在 file:// 门户中正常定位
  function resolveRepoPath(baseDir, rawUrl) {
    if (!rawUrl || /^(https?:|mailto:|#)/i.test(rawUrl)) return rawUrl;
    const [pathOnly, hashPart] = rawUrl.split('#');
    const stack = baseDir ? baseDir.split('/').filter(Boolean) : [];
    pathOnly.split('/').forEach((seg) => {
      if (!seg || seg === '.') return;
      if (seg === '..') stack.pop();
      else stack.push(seg);
    });
    return stack.join('/') + (hashPart ? `#${hashPart}` : '');
  }

  function renderInlineMd(raw, baseDir) {
    // 先隔离行内代码，避免代码片段中的 * 或 [] 被当作 Markdown 语法误解析
    const codeTokens = [];
    let s = String(raw).replace(/`([^`]+)`/g, (_, code) => {
      const idx = codeTokens.length;
      codeTokens.push(`<code>${esc(code)}</code>`);
      return `\u0000CODE${idx}\u0000`;
    });
    s = esc(s);
    // 图片语法 ![alt](src)
    s = s.replace(/!\[([^\]]*)\]\(([^)\s]+)\)/g, (_, alt, url) => {
      const resolved = resolveRepoPath(baseDir, url);
      const src = /^(https?:)/i.test(resolved) ? resolved : `../${resolved}`;
      return `<figure class="md-figure"><img src="${esc(src)}" alt="${alt}" data-open-diagram="${esc(resolved)}" data-diagram-title="${alt}"><figcaption>${alt || esc(resolved)}</figcaption></figure>`;
    });
    // 超链接语法 [label](url)
    s = s.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, label, url) => {
      const resolved = resolveRepoPath(baseDir, url);
      if (/^(https?:)/i.test(resolved)) {
        return `<a href="${esc(resolved)}" target="_blank" rel="noopener noreferrer">${label} ↗</a>`;
      }
      const cleanPath = resolved.split('#')[0];
      if (/_slides\.html$/i.test(cleanPath)) {
        return `<a href="../${esc(resolved)}" data-open-slide="${esc(resolved)}" data-slide-title="${label}">${label} ▶</a>`;
      }
      if (GUIDES[cleanPath]) {
        return `<a href="#guide" data-open-guide="${esc(cleanPath)}">${label}</a>`;
      }
      return `<a href="../${esc(resolved)}" target="_blank">${label}</a>`;
    });
    s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    s = s.replace(/\*([^*]+)\*/g, '<em>$1</em>');
    return s.replace(/\u0000CODE(\d+)\u0000/g, (_, i) => codeTokens[Number(i)]);
  }

  function renderMarkdownToHtml(md, baseDir) {
    const codeBlocks = [];
    // 提取围栏代码块与 Mermaid 图块，避免内部符号干扰后续块级排版
    const stripped = String(md || '').replace(/\r\n/g, '\n').replace(/```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
      const idx = codeBlocks.length;
      const clean = code.replace(/\n$/, '');
      if (lang.toLowerCase() === 'mermaid') {
        codeBlocks.push(`<div class="mermaid-box mermaid-host" data-graph="${esc(clean)}"></div>`);
      } else {
        codeBlocks.push(`<pre><code>${esc(clean)}</code></pre>`);
      }
      return `\n\u0000BLOCK${idx}\u0000\n`;
    });

    const lines = stripped.split('\n');
    const out = [];
    let i = 0;

    function isTableSep(ln) {
      return /^\|?[\s:-]+\|[\s|:-]*$/.test(ln.trim());
    }

    while (i < lines.length) {
      const line = lines[i];
      const trimmed = line.trim();
      if (!trimmed) { i++; continue; }

      const blockMatch = trimmed.match(/^\u0000BLOCK(\d+)\u0000$/);
      if (blockMatch) {
        out.push(codeBlocks[Number(blockMatch[1])]);
        i++;
        continue;
      }
      if (/^---+$/.test(trimmed)) {
        out.push('<hr>');
        i++;
        continue;
      }
      const hm = line.match(/^(#{1,4})\s+(.+)$/);
      if (hm) {
        const lvl = hm[1].length;
        out.push(`<h${lvl}>${renderInlineMd(hm[2], baseDir)}</h${lvl}>`);
        i++;
        continue;
      }
      if (trimmed.startsWith('>')) {
        const qLines = [];
        while (i < lines.length && lines[i].trim().startsWith('>')) {
          qLines.push(lines[i].trim().replace(/^>\s?/, ''));
          i++;
        }
        out.push(`<blockquote>${qLines.map((ql) => `<p>${renderInlineMd(ql, baseDir)}</p>`).join('')}</blockquote>`);
        continue;
      }
      // 表格解析
      if (trimmed.includes('|') && i + 1 < lines.length && isTableSep(lines[i + 1])) {
        const splitCells = (ln) => ln.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim());
        const headers = splitCells(line);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].trim().includes('|') && !/^\s*$/.test(lines[i])) {
          rows.push(splitCells(lines[i]));
          i++;
        }
        out.push(`<table><thead><tr>${headers.map((h) => `<th>${renderInlineMd(h, baseDir)}</th>`).join('')}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${renderInlineMd(c, baseDir)}</td>`).join('')}</tr>`).join('')}</tbody></table>`);
        continue;
      }
      // 无序 / 有序列表
      if (/^\s*[-*]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
          items.push(`<li>${renderInlineMd(lines[i].replace(/^\s*[-*]\s+/, ''), baseDir)}</li>`);
          i++;
        }
        out.push(`<ul>${items.join('')}</ul>`);
        continue;
      }
      if (/^\s*\d+\.\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          items.push(`<li>${renderInlineMd(lines[i].replace(/^\s*\d+\.\s+/, ''), baseDir)}</li>`);
          i++;
        }
        out.push(`<ol>${items.join('')}</ol>`);
        continue;
      }

      // 普通段落（若包含独立 figure 标签则直接输出，避免 <p> 套 <figure>）
      const pLines = [];
      while (i < lines.length && lines[i].trim() && !/^(#{1,4}\s|>|---+|\s*[-*]\s+|\s*\d+\.\s+|\u0000BLOCK)/.test(lines[i].trim())) {
        if (lines[i].trim().includes('|') && i + 1 < lines.length && isTableSep(lines[i + 1])) break;
        pLines.push(lines[i].trim());
        i++;
      }
      const renderedP = renderInlineMd(pLines.join(' '), baseDir);
      if (renderedP.startsWith('<figure') && renderedP.endsWith('</figure>')) out.push(renderedP);
      else out.push(`<p>${renderedP}</p>`);
    }
    return out.join('\n');
  }

  /* ---------- Visual Preview Modal (Slides iframe / Diagram Lightbox) ---------- */
  // 在门户弹窗中打开交互式幻灯片：同步当前门户明暗主题并支持 #slide=N 直达指定页
  function openVisualSlide(relPath, title, slideIndex) {
    const [cleanPath, rawHash] = String(relPath).split('#');
    const slideTheme = state.theme === 'blueprint' ? 'dark' : 'paper';
    const hash = slideIndex ? `#slide=${slideIndex}` : (rawHash ? `#${rawHash}` : '');
    const url = `../${cleanPath}?theme=${slideTheme}${hash}`;
    document.getElementById('visualModalCoord').textContent = 'INTERACTIVE SLIDES';
    document.getElementById('visualModalTitle').textContent = title || cleanPath;
    const ext = document.getElementById('visualModalExternal');
    ext.href = `../${cleanPath}${hash}`;
    document.getElementById('visualModalBody').innerHTML =
      `<iframe class="visual-iframe" src="${esc(url)}" title="${esc(title || cleanPath)}"></iframe>`;
    state.visualOpen = true;
    document.getElementById('visualBackdrop').hidden = false;
  }

  // 在门户灯箱中放大查看静态 SVG/PNG 架构图
  function openVisualDiagram(relPath, title) {
    const cleanPath = String(relPath).split('#')[0];
    document.getElementById('visualModalCoord').textContent = 'ARCHITECTURE DIAGRAM';
    document.getElementById('visualModalTitle').textContent = title || cleanPath;
    const ext = document.getElementById('visualModalExternal');
    ext.href = `../${cleanPath}`;
    document.getElementById('visualModalBody').innerHTML =
      `<img class="visual-lightbox-img" src="../${esc(cleanPath)}" alt="${esc(title || cleanPath)}">`;
    state.visualOpen = true;
    document.getElementById('visualBackdrop').hidden = false;
  }

  // 关闭预览弹窗时清空 iframe DOM，立即释放动画定时器
  function closeVisualModal() {
    state.visualOpen = false;
    document.getElementById('visualBackdrop').hidden = true;
    document.getElementById('visualModalBody').innerHTML = '';
  }

  /* ---------- View 6: Visual Gallery ---------- */
  // 集中平铺全仓交互式幻灯片与静态 SVG 架构图，支持按关键词和类型过滤
  function renderGallery() {
    const slidesItems = [];
    const diagItems = [];
    DATA.days.forEach((d) => {
      (d.slides || []).forEach((s) => slidesItems.push({ day: d, item: s }));
      (d.diagrams || []).forEach((g) => diagItems.push({ day: d, item: g }));
    });
    const q = state.galSearch.trim().toLowerCase();
    const matchQ = (day, title, extra) => !q || `${day.code} ${day.dir} ${day.title} ${title} ${extra}`.toLowerCase().includes(q);
    const fSlides = slidesItems.filter(({ day, item }) => matchQ(day, item.title, (item.sections || []).join(' ')));
    const fDiags = diagItems.filter(({ day, item }) => matchQ(day, item.title, item.name));

    const showSlides = state.galTab === 'all' || state.galTab === 'slides';
    const showDiags = state.galTab === 'all' || state.galTab === 'diagrams';

    return `
      <div class="filter-bar">
        <div class="filter-row">
          <input class="search-input" id="galSearchInput" type="text" placeholder="检索图解与交互演示（如 Bank Conflict、PagedAttention、FlashAttention、Ring AllReduce）…" value="${esc(state.galSearch)}">
          <div class="pill-group">
            <button class="pill-btn ${state.galTab === 'all' ? 'active' : ''}" data-gal-tab="all" type="button">全部 (${slidesItems.length + diagItems.length})</button>
            <button class="pill-btn ${state.galTab === 'slides' ? 'active' : ''}" data-gal-tab="slides" type="button">交互式 Slides (${slidesItems.length})</button>
            <button class="pill-btn ${state.galTab === 'diagrams' ? 'active' : ''}" data-gal-tab="diagrams" type="button">静态 SVG 架构图 (${diagItems.length})</button>
          </div>
        </div>
      </div>

      ${showSlides ? `
        <div class="section-bar">
          <div>
            <h2><span class="sec-tag">SLIDES</span> 交互式动画演示 (${fSlides.length})</h2>
            <p class="section-sub">点击“门户预览”直接在窗口内交互演示，或点击页码直达指定动画页。</p>
          </div>
        </div>
        ${fSlides.length ? `
          <section class="gallery-grid">
            ${fSlides.map(({ day, item }) => `
              <article class="visual-card">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
                  <span class="day-code">${esc(day.code)}</span>
                  <span class="tag-chip slides">${item.slideCount} 页交互演示</span>
                </div>
                <div style="font-weight:700;font-size:0.95rem;">${esc(item.title)}</div>
                <div class="slide-page-pills">
                  ${(item.sections || []).map((sec, idx) => `
                    <button class="slide-page-pill" type="button" data-open-slide="${esc(item.path)}" data-slide-title="${esc(item.title)}" data-slide-idx="${idx + 1}">${idx + 1}. ${esc(sec)}</button>
                  `).join('')}
                </div>
                <div style="display:flex;gap:8px;margin-top:auto;padding-top:4px;">
                  <button class="btn btn-primary" type="button" data-open-slide="${esc(item.path)}" data-slide-title="${esc(item.title)}">▶ 门户预览</button>
                  <button class="btn" type="button" data-open-day="${day.day}">所属课程</button>
                </div>
              </article>
            `).join('')}
          </section>
        ` : '<div class="empty-state">没有匹配的交互式演示页。</div>'}
      ` : ''}

      ${showDiags ? `
        <div class="section-bar" style="margin-top:22px;">
          <div>
            <h2><span class="sec-tag">DIAGRAMS</span> 静态架构与数据流图 (${fDiags.length})</h2>
            <p class="section-sub">所有 SVG 均已支持在 Markdown 文档（GitHub / IDE / 离线阅读器）中直接图文混排。</p>
          </div>
        </div>
        ${fDiags.length ? `
          <section class="gallery-grid">
            ${fDiags.map(({ day, item }) => `
              <article class="visual-card">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
                  <span class="day-code">${esc(day.code)}</span>
                  <span class="tag-chip diagram">${esc(item.ext.toUpperCase())}</span>
                </div>
                <button class="visual-thumb-card" style="padding:0;border:none;background:transparent;" type="button" data-open-diagram="${esc(item.path)}" data-diagram-title="${esc(item.title)}">
                  <div class="visual-thumb-frame" style="width:100%;">
                    <img src="../${esc(item.path)}" alt="${esc(item.title)}">
                  </div>
                </button>
                <div style="font-weight:700;font-size:0.9rem;">${esc(item.title)}</div>
                <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-top:auto;">
                  <span class="mono" style="font-size:0.7rem;color:var(--muted);overflow:hidden;text-overflow:ellipsis;">${esc(item.path)}</span>
                  <button class="btn" type="button" data-open-day="${day.day}">课程</button>
                </div>
              </article>
            `).join('')}
          </section>
        ` : '<div class="empty-state">没有匹配的架构图。</div>'}
      ` : ''}
    `;
  }

  /* ---------- View 7: Offline Markdown Guide Reader ---------- */
  function renderGuideReader() {
    const doc = GUIDES[state.activeGuide];
    if (!doc) {
      return `
        <div class="empty-state">
          <h3>离线文档包未加载或路径不存在</h3>
          <p>请运行 <code>python scripts/sync_docs_catalog.py</code> 生成 <code>docs/data/guides_bundle.js</code>。</p>
        </div>
      `;
    }
    const baseDir = doc.path.includes('/') ? doc.path.slice(0, doc.path.lastIndexOf('/')) : '';
    return `
      <div class="md-doc-head">
        <div>
          <div class="mono drawer-coord">${esc(doc.path)}</div>
          <h2 style="margin:4px 0 0;font-size:1.18rem;">${esc(doc.title)}</h2>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <a class="btn" href="../${esc(doc.path)}" target="_blank">打开原 Markdown ↗</a>
        </div>
      </div>
      <article class="md-doc-body">
        ${renderMarkdownToHtml(doc.markdown, baseDir)}
      </article>
    `;
  }

  /* ---------- Detail Drawer for Day ---------- */
  function openDayDrawer(dayNum) {
    const d = DATA.days.find((x) => x.day === dayNum);
    if (!d) return;
    state.drawerDay = dayNum;
    const stage = DATA.stages.find((s) => s.id === d.stage);
    const done = state.doneDays.has(d.day);

    document.getElementById('drawerCoord').textContent =
      `${d.code} // STAGE ${String(d.stage).padStart(2, '0')} · ${stage ? stage.name : ''}`;
    document.getElementById('drawerTitle').textContent = d.title;

    const hasVisuals = (d.slides && d.slides.length) || (d.diagrams && d.diagrams.length);
    document.getElementById('drawerBody').innerHTML = `
      <div class="badge-row">
        ${d.hasCuda ? '<span class="tag-chip cuda">CUDA C++ (.cu)</span>' : ''}
        ${d.hasPython ? '<span class="tag-chip py">Python / Triton</span>' : ''}
        ${d.hasNmake ? '<span class="tag-chip">支持 NMake</span>' : ''}
        <span class="tag-chip">${d.gpuReq === 'multi' ? '多卡 / 单机模拟' : d.gpuReq === 'theory' ? '原理 / 工程化' : '单卡可运行'}</span>
      </div>

      ${d.summary ? `<p style="margin:0;font-size:0.88rem;color:var(--ink-2);">${esc(d.summary)}</p>` : ''}

      ${hasVisuals ? `
        <div>
          <div class="drawer-sec-title">图解与交互演示</div>
          <div class="drawer-visual-list">
            ${(d.slides || []).map((s) => `
              <div class="drawer-slide-card">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
                  <strong style="font-size:0.88rem;">${esc(s.title)}</strong>
                  <span class="tag-chip slides">${s.slideCount} 页</span>
                </div>
                ${(s.sections && s.sections.length) ? `
                  <div class="slide-page-pills">
                    ${s.sections.map((sec, idx) => `
                      <button class="slide-page-pill" type="button" data-open-slide="${esc(s.path)}" data-slide-title="${esc(s.title)}" data-slide-idx="${idx + 1}">${idx + 1}. ${esc(sec)}</button>
                    `).join('')}
                  </div>
                ` : ''}
                <div style="display:flex;gap:8px;flex-wrap:wrap;">
                  <button class="btn btn-primary" type="button" data-open-slide="${esc(s.path)}" data-slide-title="${esc(s.title)}">▶ 门户内交互预览</button>
                  <a class="btn" href="../${esc(s.path)}" target="_blank">全屏打开 ↗</a>
                </div>
              </div>
            `).join('')}
            ${(d.diagrams && d.diagrams.length) ? `
              <div class="drawer-diagram-grid">
                ${d.diagrams.map((g) => `
                  <button class="visual-thumb-card" type="button" data-open-diagram="${esc(g.path)}" data-diagram-title="${esc(g.title)}">
                    <div class="visual-thumb-frame">
                      <img src="../${esc(g.path)}" alt="${esc(g.title)}">
                    </div>
                    <div class="visual-thumb-title">${esc(g.title)}</div>
                  </button>
                `).join('')}
              </div>
            ` : ''}
          </div>
        </div>
      ` : ''}

      ${d.topicDoc ? `
        <div class="topic-callout ${d.topicDoc.isAnchor ? 'anchor' : ''}">
          <div class="drawer-sec-title" style="margin-bottom:0;">${d.topicDoc.isAnchor ? '★ 核心深度专题' : '配套进阶专题'}</div>
          <div class="topic-callout-title">${esc(d.topicDoc.title)}</div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;">
            <a class="btn btn-primary" href="../${esc(d.topicDoc.path)}" target="_blank">阅读深度专题 ↗</a>
            <button class="btn" data-copy-text="${esc(d.topicDoc.path)}" data-copy-label="专题路径" type="button">复制路径</button>
          </div>
        </div>
      ` : ''}

      ${d.objectives.length ? `
        <div>
          <div class="drawer-sec-title">学习目标</div>
          <ul class="obj-list">${d.objectives.map((o) => `<li>${esc(o)}</li>`).join('')}</ul>
        </div>
      ` : ''}

      ${d.commands.length ? `
        <div style="display:flex;flex-direction:column;gap:9px;">
          <div class="drawer-sec-title">一键编译 / 运行命令</div>
          ${d.commands.map((c) => renderCmdItem(c.label, c.cmd)).join('')}
        </div>
      ` : ''}

      <div>
        <div class="drawer-sec-title">目录文件 (${esc(d.dir)}/)</div>
        <div class="file-chip-list">
          ${d.files.map((f) => `<a class="file-chip" href="../${esc(d.dir)}/${esc(f)}" target="_blank">${esc(f)}</a>`).join('')}
        </div>
      </div>
    `;

    const prev = DATA.days.find((x) => x.day === dayNum - 1);
    const next = DATA.days.find((x) => x.day === dayNum + 1);
    document.getElementById('drawerFooter').innerHTML = `
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button class="btn ${done ? '' : 'btn-primary'}" id="drawerToggleDoneBtn" type="button">${done ? '✓ 已完成（取消）' : '标记为已学完'}</button>
        <a class="btn" href="../${esc(d.dir)}/README.md" target="_blank">打开 README ↗</a>
        <button class="btn" data-copy-text="${esc(d.dir)}" data-copy-label="目录名" type="button">复制目录</button>
      </div>
      <div style="display:flex;gap:6px;">
        <button class="btn" id="drawerPrevBtn" type="button" ${prev ? '' : 'disabled'}>← 上一天</button>
        <button class="btn" id="drawerNextBtn" type="button" ${next ? '' : 'disabled'}>下一天 →</button>
      </div>
    `;

    document.getElementById('drawerToggleDoneBtn').onclick = () => {
      toggleDayDone(dayNum);
      openDayDrawer(dayNum);
    };
    if (prev) document.getElementById('drawerPrevBtn').onclick = () => openDayDrawer(prev.day);
    if (next) document.getElementById('drawerNextBtn').onclick = () => openDayDrawer(next.day);

    document.getElementById('drawerBackdrop').hidden = false;
    const drawer = document.getElementById('detailDrawer');
    drawer.classList.add('open');
    drawer.setAttribute('aria-hidden', 'false');
  }

  function closeDrawer() {
    state.drawerDay = null;
    document.getElementById('drawerBackdrop').hidden = true;
    const drawer = document.getElementById('detailDrawer');
    drawer.classList.remove('open');
    drawer.setAttribute('aria-hidden', 'true');
  }

  function toggleDayDone(dayNum) {
    if (state.doneDays.has(dayNum)) state.doneDays.delete(dayNum);
    else state.doneDays.add(dayNum);
    persistProgress();
    if (state.view === 'curriculum') renderActiveView();
  }

  /* ---------- Global Command Palette (Ctrl+K) ---------- */
  const SEARCH_INDEX = (function buildIndex() {
    const idx = [];
    DATA.days.forEach((d) => {
      const tdText = d.topicDoc ? ` ${d.topicDoc.title} ${d.topicDoc.name}` : '';
      idx.push({
        type: 'DAY',
        title: `${d.code} · ${d.title}`,
        sub: `${d.dir} — ${d.summary}`,
        search: `${d.code} ${d.dir} ${d.title} ${d.summary} ${d.objectives.join(' ')}${tdText}`.toLowerCase(),
        action: () => { setView('curriculum'); openDayDrawer(d.day); },
      });
      if (d.topicDoc) {
        idx.push({
          type: d.topicDoc.isAnchor ? 'CORE-DOC' : 'TOPIC',
          title: `${d.code} 专题 · ${d.topicDoc.title}`,
          sub: d.topicDoc.path,
          search: `专题 topic ${d.code} ${d.dir} ${d.topicDoc.title} ${d.topicDoc.name}`.toLowerCase(),
          action: () => { setView('curriculum'); openDayDrawer(d.day); },
        });
      }
      (d.slides || []).forEach((s) => {
        idx.push({
          type: 'SLIDES',
          title: `${d.code} 交互演示 · ${s.title}`,
          sub: `${s.slideCount} 页：${(s.sections || []).join(' / ')}`,
          search: `slides ppt 动画 演示 ${d.code} ${d.dir} ${s.title} ${(s.sections || []).join(' ')}`.toLowerCase(),
          action: () => { openVisualSlide(s.path, s.title); },
        });
      });
      (d.diagrams || []).forEach((g) => {
        idx.push({
          type: 'DIAGRAM',
          title: `${d.code} 架构图 · ${g.title}`,
          sub: g.path,
          search: `svg 图解 架构图 diagram ${d.code} ${d.dir} ${g.title} ${g.name}`.toLowerCase(),
          action: () => { openVisualDiagram(g.path, g.title); },
        });
      });
    });
    DATA.qingtian.internals.forEach((m) => {
      idx.push({
        type: 'QINGTIAN',
        title: `QingTian / internal/${m.name}`,
        sub: m.desc,
        search: `qingtian ${m.name} ${m.desc}`.toLowerCase(),
        action: () => { state.qtSearch = m.name; setView('qingtian'); },
      });
    });
    DATA.speedDemon.forEach((sd) => {
      sd.chapters.forEach((ch) => {
        idx.push({
          type: 'SPEED',
          title: `${sd.title} / ${ch.dir} (${ch.label})`,
          sub: ch.samples.join(' · ') || ch.path,
          search: `speed-demon ${sd.lang} ${sd.title} ${ch.dir} ${ch.label} ${ch.samples.join(' ')}`.toLowerCase(),
          action: () => { setView('speeddemon', { sdRepo: sd.id }); },
        });
      });
    });
    DATA.pitfalls.forEach((p) => {
      idx.push({
        type: 'PITFALL',
        title: `踩坑 #${p.id} · ${p.title}`,
        sub: `[${p.category}] ${p.problem}`,
        search: `pitfall 踩坑 ${p.id} ${p.title} ${p.category} ${p.problem} ${p.cause} ${p.solution}`.toLowerCase(),
        action: () => { state.pfSearch = p.title; state.pfCategory = 'all'; setView('toolkit', { tkTab: 'pitfalls' }); },
      });
    });
    DATA.guides.forEach((g) => {
      idx.push({
        type: 'GUIDE',
        title: g.name,
        sub: `${g.path} — ${g.desc}`,
        search: `guide 文档 ${g.name} ${g.path} ${g.desc}`.toLowerCase(),
        action: () => { setView('guide', { guidePath: g.path }); },
      });
    });
    if (DATA.wsl2Labs && DATA.wsl2Labs.topics) {
      DATA.wsl2Labs.topics.forEach((tp) => {
        idx.push({
          type: 'WSL2-LAB',
          title: `${tp.badge} · ${tp.title}`,
          sub: `${tp.dir} — ${tp.summary}`,
          search: `wsl2 5060ti ${tp.id} ${tp.badge} ${tp.title} ${tp.summary} ${tp.scripts.join(' ')} ${tp.configs.join(' ')}`.toLowerCase(),
          action: () => { setView('labs'); },
        });
      });
    }
    return idx;
  })();

  function openCmd() {
    state.cmdOpen = true;
    state.cmdIndex = 0;
    document.getElementById('cmdBackdrop').hidden = false;
    const inp = document.getElementById('cmdInput');
    inp.value = '';
    updateCmdResults('');
    setTimeout(() => inp.focus(), 10);
  }

  function closeCmd() {
    state.cmdOpen = false;
    document.getElementById('cmdBackdrop').hidden = true;
  }

  function updateCmdResults(query) {
    const q = query.trim().toLowerCase();
    const terms = q ? q.split(/\s+/) : [];
    const matches = terms.length
      ? SEARCH_INDEX.filter((it) => terms.every((t) => it.search.includes(t))).slice(0, 30)
      : SEARCH_INDEX.slice(0, 14);
    state.cmdMatches = matches;
    state.cmdIndex = 0;
    document.getElementById('cmdCount').textContent = `${matches.length} 条结果`;
    const listEl = document.getElementById('cmdResults');
    if (!matches.length) {
      listEl.innerHTML = '<div class="empty-state" style="padding:24px;">未找到匹配项，试试别的关键词。</div>';
      return;
    }
    listEl.innerHTML = matches.map((m, i) => `
      <button class="cmd-item ${i === 0 ? 'selected' : ''}" data-cmd-idx="${i}" type="button">
        <div style="min-width:0;">
          <div class="cmd-item-title">${esc(m.title)}</div>
          <div class="cmd-item-sub">${esc(m.sub)}</div>
        </div>
        <span class="tag-chip">${esc(m.type)}</span>
      </button>
    `).join('');
  }

  function highlightCmdSelection() {
    document.querySelectorAll('#cmdResults .cmd-item').forEach((el, i) => {
      const sel = i === state.cmdIndex;
      el.classList.toggle('selected', sel);
      if (sel) el.scrollIntoView({ block: 'nearest' });
    });
  }

  /* ---------- Render & Bindings ---------- */
  function renderActiveView() {
    const host = document.getElementById('viewContainer');
    if (state.view === 'overview') host.innerHTML = renderOverview();
    else if (state.view === 'curriculum') host.innerHTML = renderCurriculum();
    else if (state.view === 'labs') host.innerHTML = renderWsl2Labs();
    else if (state.view === 'gallery') host.innerHTML = renderGallery();
    else if (state.view === 'qingtian') host.innerHTML = renderQingTian();
    else if (state.view === 'speeddemon') host.innerHTML = renderSpeedDemon();
    else if (state.view === 'toolkit') host.innerHTML = renderToolkit();
    else if (state.view === 'guide') host.innerHTML = renderGuideReader();
    bindViewEvents();
    renderMermaidInView();
  }

  function bindViewEvents() {
    const cSearch = document.getElementById('cSearchInput');
    if (cSearch) {
      cSearch.addEventListener('input', (e) => {
        state.cSearch = e.target.value;
        const pos = e.target.selectionStart;
        renderActiveView();
        const el = document.getElementById('cSearchInput');
        if (el) { el.focus(); el.setSelectionRange(pos, pos); }
      });
    }
    const cTrack = document.getElementById('cTrackSelect');
    if (cTrack) cTrack.addEventListener('change', (e) => { state.cTrack = e.target.value; renderActiveView(); });
    const cGpu = document.getElementById('cGpuSelect');
    if (cGpu) cGpu.addEventListener('change', (e) => { state.cGpu = e.target.value; renderActiveView(); });
    const cStatus = document.getElementById('cStatusSelect');
    if (cStatus) cStatus.addEventListener('change', (e) => { state.cStatus = e.target.value; renderActiveView(); });

    const resetBtn = document.getElementById('resetFiltersBtn');
    if (resetBtn) {
      resetBtn.onclick = () => {
        state.cSearch = ''; state.cPart = 'all'; state.cTrack = 'all';
        state.cLang = 'all'; state.cGpu = 'all'; state.cStatus = 'all';
        renderActiveView();
      };
    }

    const qtSearch = document.getElementById('qtSearchInput');
    if (qtSearch) {
      qtSearch.addEventListener('input', (e) => {
        state.qtSearch = e.target.value;
        const pos = e.target.selectionStart;
        renderActiveView();
        const el = document.getElementById('qtSearchInput');
        if (el) { el.focus(); el.setSelectionRange(pos, pos); }
      });
    }

    const pfSearch = document.getElementById('pfSearchInput');
    if (pfSearch) {
      pfSearch.addEventListener('input', (e) => {
        state.pfSearch = e.target.value;
        const pos = e.target.selectionStart;
        renderActiveView();
        const el = document.getElementById('pfSearchInput');
        if (el) { el.focus(); el.setSelectionRange(pos, pos); }
      });
    }

    const galSearch = document.getElementById('galSearchInput');
    if (galSearch) {
      galSearch.addEventListener('input', (e) => {
        state.galSearch = e.target.value;
        const pos = e.target.selectionStart;
        renderActiveView();
        const el = document.getElementById('galSearchInput');
        if (el) { el.focus(); el.setSelectionRange(pos, pos); }
      });
    }
  }

  /* ---------- Delegated Click / Change Events ---------- */
  document.addEventListener('click', (e) => {
    const navBtn = e.target.closest('.nav-item[data-view]');
    if (navBtn) { setView(navBtn.getAttribute('data-view')); return; }

    const themeBtn = e.target.closest('[data-theme-set]');
    if (themeBtn) { applyTheme(themeBtn.getAttribute('data-theme-set')); return; }

    const gotoCard = e.target.closest('[data-goto]');
    if (gotoCard) { setView(gotoCard.getAttribute('data-goto')); return; }

    const trackCard = e.target.closest('[data-jump-track]');
    if (trackCard) { setView('curriculum', { track: trackCard.getAttribute('data-jump-track') }); return; }

    const copyBtn = e.target.closest('[data-copy-text]');
    if (copyBtn) {
      e.stopPropagation();
      copyText(copyBtn.getAttribute('data-copy-text'), copyBtn.getAttribute('data-copy-label'));
      return;
    }

    const doneBtn = e.target.closest('[data-toggle-done]');
    if (doneBtn) {
      e.stopPropagation();
      toggleDayDone(Number(doneBtn.getAttribute('data-toggle-done')));
      return;
    }

    const dayCard = e.target.closest('[data-open-day]');
    if (dayCard) {
      openDayDrawer(Number(dayCard.getAttribute('data-open-day')));
      return;
    }

    const stageHdr = e.target.closest('[data-toggle-stage]');
    if (stageHdr) {
      const sid = Number(stageHdr.getAttribute('data-toggle-stage'));
      if (state.collapsedStages.has(sid)) state.collapsedStages.delete(sid);
      else state.collapsedStages.add(sid);
      renderActiveView();
      return;
    }

    const cPart = e.target.closest('[data-cpart]');
    if (cPart) { state.cPart = cPart.getAttribute('data-cpart'); renderActiveView(); return; }

    const cLang = e.target.closest('[data-clang]');
    if (cLang) { state.cLang = cLang.getAttribute('data-clang'); renderActiveView(); return; }

    const sdCard = e.target.closest('[data-sd-repo]');
    if (sdCard) { state.sdRepo = sdCard.getAttribute('data-sd-repo'); renderActiveView(); return; }

    const tkTab = e.target.closest('[data-tk-tab]');
    if (tkTab) { state.tkTab = tkTab.getAttribute('data-tk-tab'); renderActiveView(); return; }

    const pfCat = e.target.closest('[data-pf-cat]');
    if (pfCat) { state.pfCategory = pfCat.getAttribute('data-pf-cat'); renderActiveView(); return; }

    const galTab = e.target.closest('[data-gal-tab]');
    if (galTab) { state.galTab = galTab.getAttribute('data-gal-tab'); renderActiveView(); return; }

    const openSlideBtn = e.target.closest('[data-open-slide]');
    if (openSlideBtn) {
      e.preventDefault();
      openVisualSlide(
        openSlideBtn.getAttribute('data-open-slide'),
        openSlideBtn.getAttribute('data-slide-title'),
        Number(openSlideBtn.getAttribute('data-slide-idx')) || 0
      );
      return;
    }

    const openDiagBtn = e.target.closest('[data-open-diagram]');
    if (openDiagBtn) {
      e.preventDefault();
      openVisualDiagram(
        openDiagBtn.getAttribute('data-open-diagram'),
        openDiagBtn.getAttribute('data-diagram-title')
      );
      return;
    }

    const openGuideBtn = e.target.closest('[data-open-guide]');
    if (openGuideBtn) {
      e.preventDefault();
      setView('guide', { guidePath: openGuideBtn.getAttribute('data-open-guide') });
      return;
    }

    const cmdItem = e.target.closest('[data-cmd-idx]');
    if (cmdItem) {
      const item = state.cmdMatches[Number(cmdItem.getAttribute('data-cmd-idx'))];
      closeCmd();
      if (item && item.action) item.action();
    }
  });

  document.addEventListener('change', (e) => {
    const chk = e.target.closest('input[data-check-id]');
    if (chk) {
      const id = chk.getAttribute('data-check-id');
      if (chk.checked) state.doneChecks.add(id);
      else state.doneChecks.delete(id);
      persistProgress();
      renderActiveView();
    }
  });

  /* ---------- Controls & Shortcuts ---------- */
  document.getElementById('openCmdBtn').onclick = openCmd;
  document.getElementById('cmdBackdrop').addEventListener('click', (e) => {
    if (e.target.id === 'cmdBackdrop') closeCmd();
  });
  document.getElementById('cmdInput').addEventListener('input', (e) => updateCmdResults(e.target.value));
  document.getElementById('closeDrawerBtn').onclick = closeDrawer;
  document.getElementById('drawerBackdrop').onclick = closeDrawer;
  document.getElementById('closeVisualBtn').onclick = closeVisualModal;
  document.getElementById('visualBackdrop').addEventListener('click', (e) => {
    if (e.target.id === 'visualBackdrop') closeVisualModal();
  });
  window.addEventListener('message', (e) => {
    if (e.data && e.data.type === 'cuda-slides-escape' && state.visualOpen) {
      closeVisualModal();
    }
  });

  document.getElementById('openSidebarBtn').onclick = () => document.getElementById('sidebar').classList.add('open');
  document.getElementById('closeSidebarBtn').onclick = () => document.getElementById('sidebar').classList.remove('open');

  document.getElementById('exportProgressBtn').onclick = () => {
    const payload = {
      exportedAt: new Date().toISOString(),
      doneDays: Array.from(state.doneDays).sort((a, b) => a - b),
      doneChecks: Array.from(state.doneChecks),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'cuda-portal-progress.json';
    a.click();
    showToast('已导出本地学习进度 JSON');
  };

  document.getElementById('importProgressBtn').onclick = () => document.getElementById('importProgressInput').click();
  document.getElementById('importProgressInput').addEventListener('change', (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(String(reader.result));
        if (Array.isArray(parsed.doneDays)) state.doneDays = new Set(parsed.doneDays.map(Number));
        if (Array.isArray(parsed.doneChecks)) state.doneChecks = new Set(parsed.doneChecks.map(String));
        persistProgress();
        renderActiveView();
        showToast(`已导入 ${state.doneDays.size} 天进度`);
      } catch (_) {
        showToast('导入失败：JSON 格式无效');
      }
    };
    reader.readAsText(file);
  });

  document.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      state.cmdOpen ? closeCmd() : openCmd();
      return;
    }
    if (e.key === '/' && !state.cmdOpen && !/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) {
      e.preventDefault();
      openCmd();
      return;
    }
    if (e.key === 'Escape') {
      if (state.visualOpen) closeVisualModal();
      else if (state.cmdOpen) closeCmd();
      else if (state.drawerDay !== null) closeDrawer();
      return;
    }
    if (state.cmdOpen) {
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        state.cmdIndex = Math.min(state.cmdMatches.length - 1, state.cmdIndex + 1);
        highlightCmdSelection();
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        state.cmdIndex = Math.max(0, state.cmdIndex - 1);
        highlightCmdSelection();
      } else if (e.key === 'Enter') {
        e.preventDefault();
        const item = state.cmdMatches[state.cmdIndex];
        closeCmd();
        if (item && item.action) item.action();
      }
    }
  });

  /* ---------- Bootstrap ---------- */
  document.getElementById('navDaysBadge').textContent = DATA.stats.totalDays;
  const navLabsBadge = document.getElementById('navLabsBadge');
  if (navLabsBadge) navLabsBadge.textContent = (DATA.wsl2Labs && DATA.wsl2Labs.topics) ? DATA.wsl2Labs.topics.length : 5;
  document.getElementById('navGalleryBadge').textContent = (DATA.stats.slidesCount || 0) + (DATA.stats.diagramsCount || 0);
  document.getElementById('navQtBadge').textContent = DATA.stats.qingtianModules;
  document.getElementById('navToolkitBadge').textContent = DATA.stats.pitfallCount;
  document.getElementById('syncDateHint').textContent = `SYNC · ${DATA.meta.generatedDate}`;

  document.getElementById('sidebarGuides').innerHTML = [
    { name: '仓库总入口 README', path: 'README.md' },
    ...DATA.guides.slice(0, 5),
  ].map((g) => `
    <button class="sidebar-guide-link" data-open-guide="${esc(g.path)}" type="button">
      <span>${esc(g.name)}</span>
      <span class="arrow">→</span>
    </button>
  `).join('');

  applyTheme(state.theme);
  updateSidebarProgress();

  const initialHash = location.hash.replace('#', '');
  setView(VIEW_COORDS[initialHash] ? initialHash : 'overview');
})();
