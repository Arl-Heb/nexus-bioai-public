// Draws a run's figures from the specs already on the page. Nothing is fetched.
// The tables underneath come from the server, so they're there without JavaScript too.
(function () {
  'use strict';

  var views = [];

  function theme() {
    return document.documentElement.dataset.theme === 'light' ? 'light' : 'dark';
  }

  // The figures inherit the page's inks rather than Vega's defaults, so a figure does not look
  // like a visitor from another application.
  function config() {
    var style = getComputedStyle(document.documentElement);
    var text = style.getPropertyValue('--text').trim() || '#e9eef6';
    var muted = style.getPropertyValue('--text-muted').trim() || '#9fb0c6';
    var grid = style.getPropertyValue('--grid').trim() || '#253040';
    return {
      background: 'transparent',
      font: style.getPropertyValue('font-family') || 'inherit',
      title: { color: text, subtitleColor: muted, fontSize: 15, subtitleFontSize: 12 },
      axis: { labelColor: muted, titleColor: text, gridColor: grid, domainColor: grid,
              tickColor: grid },
      legend: { labelColor: muted, titleColor: text },
      view: { stroke: 'transparent' }
    };
  }

  function draw(holder) {
    var source = document.getElementById(holder.dataset.spec);
    var canvas = holder.querySelector('.figure-canvas');
    var status = holder.querySelector('.figure-status');
    if (!source || !canvas) { return; }
    var spec;
    try {
      spec = JSON.parse(source.textContent);
    } catch (error) {
      status.textContent = 'This figure could not be read.';
      return;
    }
    status.textContent = 'Drawing…';
    // vega-embed only labels SVGs, so label the canvas for screen readers.
    if (typeof spec.description === 'string' && spec.description) {
      canvas.setAttribute('role', 'img');
      canvas.setAttribute('aria-label', spec.description);
    }
    window
      .vegaEmbed(canvas, spec, {
        actions: { export: true, source: false, compiled: false, editor: false },
        renderer: 'canvas',
        config: config(),
        downloadFileName: holder.dataset.download || 'figure'
      })
      .then(function (result) {
        status.textContent = '';
        status.hidden = true;
        views.push({ holder: holder, view: result.view });
      })
      .catch(function (error) {
        status.hidden = false;
        status.textContent =
          'This figure could not be drawn, so read the numbers under it instead.';
        if (window.console) { window.console.error(error); }
      });
  }

  function drawAll() {
    views.forEach(function (entry) { entry.view.finalize(); });
    views = [];
    var holders = document.querySelectorAll('[data-spec]');
    for (var i = 0; i < holders.length; i += 1) {
      holders[i].querySelector('.figure-canvas').innerHTML = '';
      draw(holders[i]);
    }
  }

  function start() {
    if (!window.vegaEmbed) {
      var holders = document.querySelectorAll('.figure-status');
      for (var i = 0; i < holders.length; i += 1) {
        holders[i].textContent = 'The drawing library did not load, so the numbers are below.';
      }
      return;
    }
    drawAll();
    // The theme toggle rewrites the attribute; a figure drawn in the other theme would keep
    // the other theme's inks, so it is drawn again.
    var current = theme();
    new MutationObserver(function () {
      if (theme() !== current) { current = theme(); drawAll(); }
    }).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  }

  // The workstation puts a view into its workspace after this file has run, so it asks for the
  // figures in the new content to be drawn.
  window.nexusFigures = { draw: drawAll };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start);
  } else {
    start();
  }
})();
