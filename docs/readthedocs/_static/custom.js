/* Read the Docs 站点轻量交互脚本：为交互式 Slides 链接补充新窗口打开属性 */
(function () {
  'use strict';
  document.addEventListener('DOMContentLoaded', function () {
    // 交互式幻灯片为全屏独立页面，默认新标签页打开以便保留当前阅读位置
    var links = document.querySelectorAll('.rst-content a[href*="_slides.html"]');
    links.forEach(function (a) {
      if (!a.getAttribute('target')) {
        a.setAttribute('target', '_blank');
        a.setAttribute('rel', 'noopener noreferrer');
      }
    });
  });
})();
