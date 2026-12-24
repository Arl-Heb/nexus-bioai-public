// The workstation: panels, tabs, command palette, inspector and keyboard navigation.
// Every region loads a normal page with ?fragment=1. Without this file the links still work.
(function () {
  'use strict';

  var body = document.body;
  var PREFIX = body.dataset.prefix || '/dashboard';
  var STORE = 'nexus-workstation';
  var NARROW = 960;

  var shell = document.getElementById('shell');
  var workspace = document.getElementById('workspace');
  var status = document.getElementById('workspace-status');
  var tabStrip = document.getElementById('tab-strip');
  var crumbs = document.getElementById('crumbs');
  var inspector = document.getElementById('inspector');
  var bench = document.getElementById('bench');
  var tree = document.getElementById('tree');

  // --- What the shell remembers ---------------------------------------------------------------

  var layout = {
    explorer: 300,
    inspector: 360,
    bench: 232,
    collapsed: { explorer: false, inspector: false, bench: false },
    compact: false,
    closed: [],
    pinned: [],
    tabs: [],
    active: ''
  };

  function load() {
    try {
      var stored = JSON.parse(localStorage.getItem(STORE) || '{}');
      ['explorer', 'inspector', 'bench'].forEach(function (name) {
        if (typeof stored[name] === 'number') { layout[name] = stored[name]; }
      });
      if (stored.collapsed) {
        Object.keys(layout.collapsed).forEach(function (name) {
          layout.collapsed[name] = Boolean(stored.collapsed[name]);
        });
      }
      layout.compact = Boolean(stored.compact);
      if (Array.isArray(stored.closed)) {
        layout.closed = stored.closed.filter(function (key) { return typeof key === 'string'; });
      }
      if (Array.isArray(stored.pinned)) {
        layout.pinned = stored.pinned.filter(function (item) {
          return item && typeof item.target === 'string' && typeof item.href === 'string';
        }).slice(0, 12);
      }
      if (Array.isArray(stored.tabs)) {
        layout.tabs = stored.tabs.filter(function (tab) {
          return tab && typeof tab.target === 'string' && typeof tab.href === 'string';
        }).slice(0, 12);
      }
    } catch (error) { /* a browser that refuses storage simply starts with the defaults */ }
  }

  function save() {
    try {
      localStorage.setItem(STORE, JSON.stringify(layout));
    } catch (error) { /* nothing to do: the layout is then only for this visit */ }
  }

  function applyLayout() {
    shell.classList.toggle('compact-explorer', layout.compact);
    var compactButton = document.querySelector('[data-tree="compact"]');
    if (compactButton) { compactButton.setAttribute('aria-pressed', String(layout.compact)); }
    // An inline custom property beats the class rule, so icon-only mode is set here too.
    shell.style.setProperty('--explorer-width', (layout.compact ? 48 : layout.explorer) + 'px');
    shell.style.setProperty('--inspector-width', layout.inspector + 'px');
    shell.style.setProperty('--bench-height', layout.bench + 'px');
    Object.keys(layout.collapsed).forEach(function (name) {
      shell.classList.toggle('collapsed-' + name, layout.collapsed[name]);
      var button = document.querySelector('[data-panel-toggle="' + name + '"]');
      if (button) { button.setAttribute('aria-expanded', String(!layout.collapsed[name])); }
    });
  }

  // --- Opening a resource in the workspace ----------------------------------------------------

  function withFragment(href) {
    return href + (href.indexOf('?') === -1 ? '?' : '&') + 'fragment=1';
  }

  function isInside(href) {
    if (!href) { return false; }
    var url;
    try { url = new URL(href, window.location.origin); } catch (error) { return false; }
    if (url.origin !== window.location.origin) { return false; }
    if (url.pathname.indexOf(PREFIX) !== 0) { return false; }
    // A download, a CSV of a figure and the sign-in form are left to the browser.
    return !/\.csv$/.test(url.pathname) && url.pathname.indexOf(PREFIX + '/signin') !== 0;
  }

  var current = { target: '', href: '' };

  function open(href, options) {
    var settings = options || {};
    if (!href) { return Promise.resolve(); }
    status.hidden = false;
    status.textContent = 'Opening…';
    workspace.setAttribute('aria-busy', 'true');
    return window
      .fetch(withFragment(href), { headers: { 'X-Requested-With': 'workstation' } })
      .then(function (response) {
        if (!response.ok) { throw new Error('This view answered ' + response.status); }
        return response.text();
      })
      .then(function (html) {
        workspace.innerHTML = html;
        workspace.insertBefore(status, workspace.firstChild);
        status.hidden = true;
        workspace.removeAttribute('aria-busy');
        var meta = workspace.querySelector('.fragment-meta');
        var title = meta ? meta.dataset.title : href;
        var target = meta && meta.dataset.target ? meta.dataset.target : '';
        current = { target: target, href: href };
        document.title = title + ' · workstation';
        rememberTab(target, href, title);
        markSelection(target);
        drawCrumbs(title, href);
        refreshExport();
        enhanceTables(workspace);
        if (window.nexusFigures) { window.nexusFigures.draw(); }
        if (!settings.keepScroll) { workspace.scrollTop = 0; }
        if (settings.push !== false) {
          window.history.pushState({ href: href }, '', PREFIX + '?open=' + encodeURIComponent(target || ''));
        }
        loadInspector(target);
        if (window.innerWidth <= NARROW) { closeOverlays(); }
      })
      .catch(function (error) {
        status.hidden = false;
        status.textContent = 'That view could not be opened: ' + error.message +
          '. Its own address still works: ' + href;
        workspace.removeAttribute('aria-busy');
      });
  }


  // --- Tables: sorting, filtering, paging, columns ---------------------------------------------

  var PAGE = 50;

  function cellValue(row, index) {
    var cell = row.children[index];
    return cell ? (cell.dataset.sort || cell.textContent).trim() : '';
  }

  function asNumber(text) {
    // A column counts as numeric only if every value in it parses, so "1 of 20" stays text.
    var cleaned = text.replace(/[,\s]/g, '').replace(/[%]$/, '');
    if (!cleaned || !/^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/.test(cleaned)) { return null; }
    return parseFloat(cleaned);
  }

  function bodyRows(table) {
    var body = table.tBodies[0];
    return body ? Array.prototype.slice.call(body.rows) : [];
  }

  function paint(table) {
    var state = table.nexusTable;
    var rows = state.rows;
    var text = (state.filter || '').toLowerCase();
    var shown = rows.filter(function (row) {
      return !text || row.textContent.toLowerCase().indexOf(text) !== -1;
    });
    var body = table.tBodies[0];
    rows.forEach(function (row) { if (row.parentNode) { body.removeChild(row); } });
    var page = shown.slice(state.page * PAGE, state.page * PAGE + PAGE);
    page.forEach(function (row) { body.appendChild(row); });
    if (state.count) {
      state.count.textContent = shown.length === rows.length
        ? rows.length.toLocaleString() + ' row' + (rows.length === 1 ? '' : 's')
        : shown.length.toLocaleString() + ' of ' + rows.length.toLocaleString() + ' rows';
    }
    if (state.empty) {
      state.empty.hidden = shown.length !== 0;
      state.empty.textContent = rows.length === 0
        ? 'Nothing here yet. This table shows what the platform holds, so it fills as work is done.'
        : 'No row matches ' + JSON.stringify(state.filter) + '.';
    }
    if (state.pager) {
      var pages = Math.max(1, Math.ceil(shown.length / PAGE));
      state.pager.hidden = pages === 1;
      state.pageLabel.textContent = 'Page ' + (state.page + 1) + ' of ' + pages;
      state.back.disabled = state.page === 0;
      state.forward.disabled = state.page >= pages - 1;
    }
  }

  function sortBy(table, index, heading) {
    var state = table.nexusTable;
    var ascending = heading.getAttribute('aria-sort') !== 'ascending';
    Array.prototype.forEach.call(table.tHead.rows[0].cells, function (cell) {
      cell.removeAttribute('aria-sort');
      var mark = cell.querySelector('.sort-mark');
      if (mark) { mark.textContent = '↕'; }
    });
    heading.setAttribute('aria-sort', ascending ? 'ascending' : 'descending');
    var mark = heading.querySelector('.sort-mark');
    if (mark) { mark.textContent = ascending ? '↑' : '↓'; }
    var numeric = state.rows.every(function (row) {
      var text = cellValue(row, index);
      return text === '' || text === '—' || asNumber(text) !== null;
    });
    state.rows.sort(function (left, right) {
      var a = cellValue(left, index);
      var b = cellValue(right, index);
      if (numeric) {
        var x = asNumber(a);
        var y = asNumber(b);
        // A blank sorts to the end whichever way the column is sorted: it is not a small number.
        if (x === null) { return 1; }
        if (y === null) { return -1; }
        return ascending ? x - y : y - x;
      }
      return ascending ? a.localeCompare(b) : b.localeCompare(a);
    });
    state.page = 0;
    paint(table);
  }

  function columnsMenu(table, tools) {
    var headings = Array.prototype.slice.call(table.tHead.rows[0].cells);
    var holder = document.createElement('div');
    holder.className = 'columns-menu';
    var button = document.createElement('button');
    button.type = 'button';
    button.className = 'icon-button';
    button.setAttribute('aria-expanded', 'false');
    button.textContent = 'Columns';
    var list = document.createElement('ul');
    list.className = 'columns-list';
    list.hidden = true;
    headings.forEach(function (heading, index) {
      var item = document.createElement('li');
      var box = document.createElement('input');
      box.type = 'checkbox';
      box.checked = true;
      box.id = 'col-' + Math.random().toString(36).slice(2);
      var label = document.createElement('label');
      label.setAttribute('for', box.id);
      label.textContent = (heading.textContent || 'column').trim() || 'column';
      box.addEventListener('change', function () {
        heading.hidden = !box.checked;
        bodyRows(table).concat(table.nexusTable.rows).forEach(function (row) {
          if (row.children[index]) { row.children[index].hidden = !box.checked; }
        });
      });
      item.appendChild(box);
      item.appendChild(label);
      list.appendChild(item);
    });
    button.addEventListener('click', function () {
      list.hidden = !list.hidden;
      button.setAttribute('aria-expanded', String(!list.hidden));
    });
    holder.appendChild(button);
    holder.appendChild(list);
    tools.appendChild(holder);
  }

  function widenable(heading) {
    var grip = document.createElement('button');
    grip.type = 'button';
    grip.className = 'col-grip';
    grip.tabIndex = -1;
    grip.setAttribute('aria-hidden', 'true');
    grip.addEventListener('pointerdown', function (event) {
      event.preventDefault();
      event.stopPropagation();
      grip.setPointerCapture(event.pointerId);
      var startX = event.clientX;
      var startWidth = heading.getBoundingClientRect().width;
      // A table laid out automatically ignores a width on one column and shares the space out
      // again, so every column is given the width it has now and the layout is fixed from here.
      var table = heading.closest('table');
      if (table.style.tableLayout !== 'fixed') {
        Array.prototype.forEach.call(table.tHead.rows[0].cells, function (cell) {
          cell.style.width = cell.getBoundingClientRect().width + 'px';
        });
        table.style.tableLayout = 'fixed';
      }
      var widen = function () {
        // A fixed layout shares the table's own width out again, so the table is told how wide
        // its columns now are and the panel around it scrolls.
        var total = 0;
        Array.prototype.forEach.call(table.tHead.rows[0].cells, function (cell) {
          if (!cell.hidden) { total += parseFloat(cell.style.width) || 0; }
        });
        table.style.width = Math.round(total) + 'px';
      };
      var move = function (moved) {
        heading.style.width = Math.max(48, startWidth + moved.clientX - startX) + 'px';
        widen();
      };
      var up = function () {
        grip.removeEventListener('pointermove', move);
        grip.removeEventListener('pointerup', up);
      };
      grip.addEventListener('pointermove', move);
      grip.addEventListener('pointerup', up);
    });
    grip.addEventListener('click', function (event) { event.stopPropagation(); });
    heading.appendChild(grip);
  }

  function enhance(table) {
    if (table.nexusTable || !table.tHead || !table.tHead.rows.length) { return; }
    var rows = bodyRows(table);
    // A cell clipped to one line keeps its whole value within reach.
    rows.forEach(function (row) {
      Array.prototype.forEach.call(row.cells, function (cell) {
        var text = cell.textContent.trim();
        if (text && !cell.title && text.length > 24) { cell.title = text; }
      });
    });
    var state = { rows: rows, filter: '', page: 0 };
    table.nexusTable = state;

    var tools = document.createElement('div');
    tools.className = 'table-tools';
    var count = document.createElement('span');
    count.className = 'table-count';
    state.count = count;
    tools.appendChild(count);
    if (rows.length > 8) {
      var search = document.createElement('input');
      search.type = 'search';
      search.placeholder = 'Filter these rows';
      search.setAttribute('aria-label', 'Filter the rows of this table');
      search.addEventListener('input', function () {
        state.filter = search.value.trim();
        state.page = 0;
        paint(table);
      });
      tools.appendChild(search);
    }
    columnsMenu(table, tools);
    table.parentNode.insertBefore(tools, table);

    Array.prototype.forEach.call(table.tHead.rows[0].cells, function (heading, index) {
      heading.classList.add('sortable');
      heading.setAttribute('role', 'columnheader');
      heading.tabIndex = 0;
      var mark = document.createElement('span');
      mark.className = 'sort-mark';
      mark.setAttribute('aria-hidden', 'true');
      mark.textContent = '↕';
      heading.appendChild(mark);
      widenable(heading);
      heading.addEventListener('click', function () { sortBy(table, index, heading); });
      heading.addEventListener('keydown', function (event) {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          sortBy(table, index, heading);
        }
      });
    });

    var empty = document.createElement('p');
    empty.className = 'table-empty';
    empty.hidden = true;
    state.empty = empty;
    table.parentNode.insertBefore(empty, table.nextSibling);

    if (rows.length > PAGE) {
      var pager = document.createElement('div');
      pager.className = 'table-pager';
      var back = document.createElement('button');
      back.type = 'button';
      back.className = 'icon-button';
      back.textContent = '‹ Previous';
      var forward = document.createElement('button');
      forward.type = 'button';
      forward.className = 'icon-button';
      forward.textContent = 'Next ›';
      var label = document.createElement('span');
      back.addEventListener('click', function () {
        state.page = Math.max(0, state.page - 1);
        paint(table);
      });
      forward.addEventListener('click', function () {
        state.page += 1;
        paint(table);
      });
      pager.appendChild(back);
      pager.appendChild(label);
      pager.appendChild(forward);
      state.pager = pager;
      state.pageLabel = label;
      state.back = back;
      state.forward = forward;
      table.parentNode.insertBefore(pager, empty.nextSibling);
    }
    paint(table);
  }

  function enhanceTables(root) {
    Array.prototype.forEach.call(root.querySelectorAll('table'), function (table) {
      // A figure's own table of numbers is already paired with its picture; leave it alone.
      if (table.closest('.figure-drawn')) { return; }
      enhance(table);
    });
  }

  // --- Tabs ------------------------------------------------------------------------------------

  function rememberTab(target, href, title) {
    if (!target) { return; }
    var existing = layout.tabs.filter(function (tab) { return tab.target === target; })[0];
    if (existing) {
      existing.href = href;
      existing.title = title;
    } else {
      layout.tabs.push({ target: target, href: href, title: title });
      if (layout.tabs.length > 12) { layout.tabs.shift(); }
    }
    layout.active = target;
    save();
    drawTabs();
  }

  function drawTabs() {
    tabStrip.innerHTML = '';
    layout.tabs.forEach(function (tab) {
      var holder = document.createElement('div');
      holder.className = 'tab' + (tab.target === layout.active ? ' tab-active' : '');
      var button = document.createElement('button');
      button.type = 'button';
      button.className = 'tab-open';
      button.setAttribute('role', 'tab');
      button.setAttribute('aria-selected', String(tab.target === layout.active));
      button.textContent = tab.title || tab.target;
      button.addEventListener('click', function () { open(tab.href); });
      var close = document.createElement('button');
      close.type = 'button';
      close.className = 'tab-close';
      close.setAttribute('aria-label', 'Close ' + (tab.title || tab.target));
      close.textContent = '×';
      close.addEventListener('click', function (event) {
        event.stopPropagation();
        layout.tabs = layout.tabs.filter(function (item) { return item.target !== tab.target; });
        save();
        drawTabs();
        if (tab.target === layout.active && layout.tabs.length) {
          open(layout.tabs[layout.tabs.length - 1].href);
        }
      });
      holder.appendChild(button);
      holder.appendChild(close);
      tabStrip.appendChild(holder);
    });
    tabStrip.hidden = layout.tabs.length === 0;
  }

  function drawCrumbs(title, href) {
    crumbs.innerHTML = '';
    var home = document.createElement('a');
    home.href = PREFIX + '/overview';
    home.textContent = 'Workstation';
    crumbs.appendChild(home);
    var parts = href.replace(PREFIX, '').split('?')[0].split('/').filter(function (part) {
      // A saved copy of the dashboard has a file name at the end of every address, which is
      // not a step a reader took.
      return part && part.indexOf('.htm') === -1;
    });
    parts.slice(0, 2).forEach(function (part) {
      var sep = document.createElement('span');
      sep.className = 'crumb-sep';
      sep.setAttribute('aria-hidden', 'true');
      sep.textContent = '›';
      crumbs.appendChild(sep);
      var span = document.createElement('span');
      span.textContent = part.length > 20 ? part.slice(0, 8) + '…' : part.replace(/-/g, ' ');
      crumbs.appendChild(span);
    });
    var last = document.createElement('strong');
    last.textContent = title;
    var sep2 = document.createElement('span');
    sep2.className = 'crumb-sep';
    sep2.setAttribute('aria-hidden', 'true');
    sep2.textContent = '›';
    crumbs.appendChild(sep2);
    crumbs.appendChild(last);
  }

  // --- The inspector ----------------------------------------------------------------------------

  function loadInspector(target) {
    if (!target) { return; }
    window
      .fetch(PREFIX + '/panels/inspector?fragment=1&target=' + encodeURIComponent(target))
      .then(function (response) { return response.ok ? response.text() : ''; })
      .then(function (html) {
        if (html) {
          inspector.innerHTML = html;
          var meta = inspector.querySelector('.fragment-meta');
          if (meta) { meta.remove(); }
        }
      })
      .catch(function () { /* the inspector keeps what it last showed */ });
  }

  function refreshBench() {
    window
      .fetch(PREFIX + '/panels/activity?fragment=1')
      .then(function (response) { return response.ok ? response.text() : ''; })
      .then(function (html) {
        if (!html) { return; }
        var active = bench.querySelector('[aria-selected="true"]');
        var chosen = active ? active.dataset.benchTab : 'results';
        bench.innerHTML = html;
        var meta = bench.querySelector('.fragment-meta');
        if (meta) { meta.remove(); }
        showBenchTab(chosen);
        enhanceTables(bench);
      })
      .catch(function () { /* the panel keeps what it last showed */ });
  }

  // --- The explorer tree -------------------------------------------------------------------------

  function rows() {
    return Array.prototype.slice.call(tree.querySelectorAll('.tree-row')).filter(function (row) {
      return row.offsetParent !== null;
    });
  }

  function setExpanded(row, expand) {
    var group = row.parentElement.querySelector('.tree-children');
    if (!group) { return; }
    group.hidden = !expand;
    row.setAttribute('aria-expanded', String(expand));
    // Which branches a reader folded away is part of the layout: it is remembered by key, so a
    // branch that no longer exists is simply never matched.
    var key = row.dataset.key;
    if (!key) { return; }
    var without = layout.closed.filter(function (item) { return item !== key; });
    layout.closed = expand ? without : without.concat([key]).slice(-200);
    save();
  }

  function applyOpenBranches() {
    Array.prototype.forEach.call(tree.querySelectorAll('.tree-row[aria-expanded]'), function (row) {
      if (layout.closed.indexOf(row.dataset.key) === -1) { return; }
      var group = row.parentElement.querySelector('.tree-children');
      if (group) {
        group.hidden = true;
        row.setAttribute('aria-expanded', 'false');
      }
    });
  }

  function focusRow(row) {
    rows().forEach(function (item) { item.tabIndex = -1; });
    row.tabIndex = 0;
    row.focus();
  }

  function markSelection(target) {
    Array.prototype.forEach.call(tree.querySelectorAll('.tree-row'), function (row) {
      var selected = Boolean(target) && row.dataset.target === target;
      if (selected) {
        row.setAttribute('aria-selected', 'true');
        var parent = row.parentElement.parentElement;
        while (parent && parent !== tree) {
          if (parent.classList && parent.classList.contains('tree-children')) {
            parent.hidden = false;
            var owner = parent.parentElement.querySelector('.tree-row');
            if (owner) { owner.setAttribute('aria-expanded', 'true'); }
          }
          parent = parent.parentElement;
        }
      } else {
        row.removeAttribute('aria-selected');
      }
    });
  }

  tree.addEventListener('click', function (event) {
    var row = event.target.closest ? event.target.closest('.tree-row') : null;
    if (!row) { return; }
    if (event.target.closest('.tree-twisty')) {
      setExpanded(row, row.getAttribute('aria-expanded') !== 'true');
      return;
    }
    var href = row.dataset.href;
    if (row.classList.contains('tree-row-missing')) {
      event.preventDefault();
      status.hidden = false;
      status.textContent = 'There is no knowledge graph in this installation, so there is ' +
        'nothing to open. The explorer names it rather than pretending it is there.';
      return;
    }
    if (href && isInside(href)) {
      event.preventDefault();
      focusRow(row);
      open(href);
    } else if (row.getAttribute('aria-expanded')) {
      setExpanded(row, row.getAttribute('aria-expanded') !== 'true');
    }
  });

  tree.addEventListener('keydown', function (event) {
    var row = event.target.closest ? event.target.closest('.tree-row') : null;
    if (!row) { return; }
    var all = rows();
    var index = all.indexOf(row);
    var handled = true;
    if (event.key === 'ArrowDown') {
      if (index + 1 < all.length) { focusRow(all[index + 1]); }
    } else if (event.key === 'ArrowUp') {
      if (index > 0) { focusRow(all[index - 1]); }
    } else if (event.key === 'ArrowRight') {
      if (row.getAttribute('aria-expanded') === 'false') {
        setExpanded(row, true);
      } else if (index + 1 < all.length) {
        focusRow(all[index + 1]);
      }
    } else if (event.key === 'ArrowLeft') {
      if (row.getAttribute('aria-expanded') === 'true') {
        setExpanded(row, false);
      } else {
        var parent = row.parentElement.parentElement;
        var owner = parent && parent.parentElement
          ? parent.parentElement.querySelector('.tree-row')
          : null;
        if (owner) { focusRow(owner); }
      }
    } else if (event.key === 'Enter' || event.key === ' ') {
      if (row.dataset.href && isInside(row.dataset.href)) {
        open(row.dataset.href);
      } else if (row.getAttribute('aria-expanded')) {
        setExpanded(row, row.getAttribute('aria-expanded') !== 'true');
      }
    } else if (event.key === 'Home') {
      focusRow(all[0]);
    } else if (event.key === 'End') {
      focusRow(all[all.length - 1]);
    } else {
      handled = false;
    }
    if (handled) { event.preventDefault(); }
  });

  var filter = document.getElementById('tree-filter');

  function haystack(item) {
    var row = item.querySelector('.tree-row');
    if (!row) { return ''; }
    return ((row.dataset.label || row.textContent) + ' ' + (row.dataset.target || ''))
      .toLowerCase();
  }

  function highlight(label, text) {
    var plain = label.dataset.plain || label.textContent;
    label.dataset.plain = plain;
    if (!text) {
      label.textContent = plain;
      return;
    }
    var at = plain.toLowerCase().indexOf(text);
    if (at === -1) {
      label.textContent = plain;
      return;
    }
    // Text nodes, so a dataset name can't inject HTML.
    label.textContent = '';
    label.appendChild(document.createTextNode(plain.slice(0, at)));
    var mark = document.createElement('mark');
    mark.textContent = plain.slice(at, at + text.length);
    label.appendChild(mark);
    label.appendChild(document.createTextNode(plain.slice(at + text.length)));
  }

  filter.addEventListener('input', function () {
    var text = filter.value.trim().toLowerCase();
    var items = Array.prototype.slice.call(tree.querySelectorAll('.tree-item'));
    Array.prototype.forEach.call(tree.querySelectorAll('.tree-label'), function (label) {
      highlight(label, text);
    });
    if (!text) {
      items.forEach(function (item) { item.hidden = false; });
      return;
    }
    // Hide everything, then bring back each match with the branch it hangs from and anything
    // under it, so a match is never orphaned and a parent is never hidden over its child.
    items.forEach(function (item) { item.hidden = true; });
    items.filter(function (item) { return haystack(item).indexOf(text) !== -1; })
      .forEach(function (item) {
        item.hidden = false;
        Array.prototype.forEach.call(item.querySelectorAll('.tree-item'), function (child) {
          child.hidden = false;
        });
        var parent = item.parentElement;
        while (parent && parent !== tree) {
          if (parent.classList.contains('tree-children')) {
            parent.hidden = false;
            var owner = parent.parentElement.querySelector('.tree-row');
            if (owner) { owner.setAttribute('aria-expanded', 'true'); }
          }
          if (parent.classList.contains('tree-item')) { parent.hidden = false; }
          parent = parent.parentElement;
        }
      });
  });

  function setAllExpanded(expand) {
    Array.prototype.forEach.call(tree.querySelectorAll('.tree-row[aria-expanded]'), function (row) {
      setExpanded(row, expand);
    });
  }

  Array.prototype.forEach.call(document.querySelectorAll('[data-tree]'), function (button) {
    button.addEventListener('click', function () {
      var which = button.dataset.tree;
      if (which === 'expand') { setAllExpanded(true); }
      if (which === 'collapse') { setAllExpanded(false); }
      if (which === 'compact') {
        layout.compact = !layout.compact;
        applyLayout();
        save();
      }
    });
  });

  // --- Pinned resources ---------------------------------------------------------------------
  // Just a target and an address, so a pin to a deleted run won't open.

  var pinnedHolder = document.getElementById('tree-pinned');
  var pinnedList = document.getElementById('pinned-list');

  function isPinned(target) {
    return layout.pinned.some(function (item) { return item.target === target; });
  }

  function drawPinned() {
    pinnedList.innerHTML = '';
    layout.pinned.forEach(function (item) {
      var row = document.createElement('li');
      row.setAttribute('role', 'none');
      var holder = document.createElement('div');
      holder.className = 'tree-row';
      holder.dataset.target = item.target;
      holder.dataset.href = item.href;
      holder.dataset.label = item.label;
      holder.style.setProperty('--depth', 0);
      var icon = document.createElement('span');
      icon.className = 'tree-icon tree-icon-branch';
      icon.setAttribute('aria-hidden', 'true');
      icon.textContent = '▸';
      var label = document.createElement('a');
      label.className = 'tree-label';
      label.href = item.href;
      label.textContent = item.label;
      var off = document.createElement('button');
      off.type = 'button';
      off.className = 'tree-pin';
      off.setAttribute('aria-pressed', 'true');
      off.title = 'Unpin ' + item.label;
      off.setAttribute('aria-label', 'Unpin ' + item.label);
      off.textContent = '★';
      off.addEventListener('click', function (event) {
        event.preventDefault();
        event.stopPropagation();
        togglePin(item.target, item.href, item.label);
      });
      holder.appendChild(icon);
      holder.appendChild(label);
      holder.appendChild(off);
      row.appendChild(holder);
      pinnedList.appendChild(row);
    });
    pinnedHolder.hidden = layout.pinned.length === 0;
    Array.prototype.forEach.call(tree.querySelectorAll('[data-pin]'), function (button) {
      var on = isPinned(button.dataset.pin);
      button.setAttribute('aria-pressed', String(on));
      button.textContent = on ? '\u2605' : '\u2606';
    });
  }

  function togglePin(target, href, label) {
    if (isPinned(target)) {
      layout.pinned = layout.pinned.filter(function (item) { return item.target !== target; });
    } else {
      layout.pinned = layout.pinned.concat([{ target: target, href: href, label: label }])
        .slice(-12);
    }
    save();
    drawPinned();
  }

  // --- The right-click menu --------------------------------------------------------------------

  var contextMenu = document.getElementById('context-menu');

  function closeMenu() {
    contextMenu.hidden = true;
    contextMenu.innerHTML = '';
  }

  function copyText(text, button) {
    var done = function () {
      if (!button) { return; }
      button.dataset.copied = 'yes';
      window.setTimeout(function () { delete button.dataset.copied; }, 1200);
    };
    if (window.navigator.clipboard && window.navigator.clipboard.writeText) {
      window.navigator.clipboard.writeText(text).then(done, function () { done(); });
      return;
    }
    // A browser without the clipboard API, or a page served without a secure origin, still
    // lets the reader copy: the text is selected for them.
    var field = document.createElement('textarea');
    field.value = text;
    field.setAttribute('readonly', 'readonly');
    field.style.position = 'fixed';
    field.style.opacity = '0';
    document.body.appendChild(field);
    field.select();
    try { document.execCommand('copy'); } catch (error) { /* nothing more to try */ }
    document.body.removeChild(field);
    done();
  }

  function openMenu(row, x, y) {
    closeMenu();
    var href = row.dataset.href || '';
    var target = row.dataset.target || '';
    var label = row.dataset.label || row.textContent.trim();
    var items = [];
    if (href) { items.push(['Open here', function () { open(href); }]); }
    if (href) {
      items.push(['Open in a new tab', function () { window.open(href, '_blank', 'noopener'); }]);
    }
    if (target) {
      items.push([isPinned(target) ? 'Unpin' : 'Pin to the top', function () {
        togglePin(target, href, label);
      }]);
      items.push(['Copy its identifier', function () {
        copyText(target.indexOf(':') === -1 ? target : target.split(':').slice(1).join(':'));
      }]);
    }
    if (href) {
      items.push(['Copy its address', function () {
        copyText(window.location.origin + href);
      }]);
    }
    if (!items.length) { return; }
    var title = document.createElement('li');
    title.className = 'context-title';
    title.textContent = label;
    contextMenu.appendChild(title);
    items.forEach(function (entry) {
      var item = document.createElement('li');
      item.setAttribute('role', 'none');
      var button = document.createElement('button');
      button.type = 'button';
      button.setAttribute('role', 'menuitem');
      button.textContent = entry[0];
      button.addEventListener('click', function () {
        closeMenu();
        entry[1]();
      });
      item.appendChild(button);
      contextMenu.appendChild(item);
    });
    contextMenu.hidden = false;
    var box = contextMenu.getBoundingClientRect();
    contextMenu.style.left = Math.min(x, window.innerWidth - box.width - 8) + 'px';
    contextMenu.style.top = Math.min(y, window.innerHeight - box.height - 8) + 'px';
    var first = contextMenu.querySelector('button');
    if (first) { first.focus(); }
  }

  document.addEventListener('contextmenu', function (event) {
    var row = event.target.closest ? event.target.closest('.tree-row') : null;
    if (!row || row.classList.contains('tree-row-empty')) { return; }
    event.preventDefault();
    openMenu(row, event.clientX, event.clientY);
  });

  document.addEventListener('click', function (event) {
    if (!contextMenu.hidden && !contextMenu.contains(event.target)) { closeMenu(); }
  });

  document.addEventListener('click', function (event) {
    var button = event.target.closest ? event.target.closest('[data-copy]') : null;
    if (button) {
      event.preventDefault();
      copyText(button.dataset.copy, button);
      return;
    }
    var pin = event.target.closest ? event.target.closest('[data-pin]') : null;
    if (pin) {
      event.preventDefault();
      event.stopPropagation();
      var row = pin.closest('.tree-row');
      togglePin(pin.dataset.pin, row.dataset.href || '', row.dataset.label || '');
    }
  });

  // --- Panels: resizing and collapsing -------------------------------------------------------------

  var LIMITS = { explorer: [180, 520], inspector: [220, 560], bench: [110, 560] };

  function resizeTo(name, value) {
    var bounds = LIMITS[name];
    layout[name] = Math.max(bounds[0], Math.min(bounds[1], Math.round(value)));
    applyLayout();
    save();
  }

  Array.prototype.forEach.call(document.querySelectorAll('[data-resize]'), function (divider) {
    var name = divider.dataset.resize;
    divider.addEventListener('pointerdown', function (event) {
      event.preventDefault();
      divider.setPointerCapture(event.pointerId);
      body.classList.add('resizing');
      var move = function (moved) {
        if (name === 'explorer') {
          resizeTo(name, moved.clientX - shell.getBoundingClientRect().left);
        } else if (name === 'inspector') {
          resizeTo(name, shell.getBoundingClientRect().right - moved.clientX);
        } else {
          resizeTo(name, shell.getBoundingClientRect().bottom - moved.clientY);
        }
      };
      var up = function () {
        divider.removeEventListener('pointermove', move);
        divider.removeEventListener('pointerup', up);
        body.classList.remove('resizing');
      };
      divider.addEventListener('pointermove', move);
      divider.addEventListener('pointerup', up);
    });
    divider.addEventListener('keydown', function (event) {
      var step = event.shiftKey ? 48 : 16;
      var vertical = name !== 'bench';
      var grow = vertical
        ? (name === 'explorer' ? event.key === 'ArrowRight' : event.key === 'ArrowLeft')
        : event.key === 'ArrowUp';
      var shrink = vertical
        ? (name === 'explorer' ? event.key === 'ArrowLeft' : event.key === 'ArrowRight')
        : event.key === 'ArrowDown';
      if (!grow && !shrink) { return; }
      event.preventDefault();
      resizeTo(name, layout[name] + (grow ? step : -step));
    });
    divider.addEventListener('dblclick', function () {
      layout.collapsed[name] = !layout.collapsed[name];
      applyLayout();
      save();
    });
  });

  // Delegated, because the inspector draws its own hide button and is replaced whenever the
  // selection changes.
  document.addEventListener('click', function (event) {
    var button = event.target.closest ? event.target.closest('[data-panel-toggle]') : null;
    if (!button) { return; }
    var name = button.dataset.panelToggle;
    if (window.innerWidth <= NARROW && name !== 'bench') {
      shell.classList.toggle('over-' + name);
      button.setAttribute('aria-expanded', String(shell.classList.contains('over-' + name)));
      return;
    }
    layout.collapsed[name] = !layout.collapsed[name];
    applyLayout();
    save();
  });

  function closeOverlays() {
    shell.classList.remove('over-explorer');
    shell.classList.remove('over-inspector');
  }

  // --- The activity panel's tabs --------------------------------------------------------------------

  function showBenchTab(name) {
    Array.prototype.forEach.call(bench.querySelectorAll('[data-bench-tab]'), function (tab) {
      var chosen = tab.dataset.benchTab === name;
      tab.setAttribute('aria-selected', String(chosen));
      tab.tabIndex = chosen ? 0 : -1;
    });
    Array.prototype.forEach.call(bench.querySelectorAll('.bench-pane'), function (pane) {
      pane.hidden = pane.id !== 'bench-pane-' + name;
    });
  }

  bench.addEventListener('click', function (event) {
    var tab = event.target.closest ? event.target.closest('[data-bench-tab]') : null;
    if (tab) {
      showBenchTab(tab.dataset.benchTab);
      if (layout.collapsed.bench) {
        layout.collapsed.bench = false;
        applyLayout();
        save();
      }
    }
  });

  bench.addEventListener('keydown', function (event) {
    var tab = event.target.closest ? event.target.closest('[data-bench-tab]') : null;
    if (!tab || (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft')) { return; }
    var tabs = Array.prototype.slice.call(bench.querySelectorAll('[data-bench-tab]'));
    var next = tabs[(tabs.indexOf(tab) + (event.key === 'ArrowRight' ? 1 : -1) + tabs.length) %
      tabs.length];
    event.preventDefault();
    showBenchTab(next.dataset.benchTab);
    next.focus();
  });

  // --- Links and forms inside the workspace -----------------------------------------------------------

  document.addEventListener('click', function (event) {
    var link = event.target.closest ? event.target.closest('a') : null;
    if (!link || event.metaKey || event.ctrlKey || event.shiftKey || link.target === '_blank') {
      return;
    }
    if (!workspace.contains(link) && !inspector.contains(link) && !bench.contains(link) &&
        !crumbs.contains(link)) {
      return;
    }
    if (!isInside(link.getAttribute('href'))) { return; }
    event.preventDefault();
    open(link.getAttribute('href'));
  });

  workspace.addEventListener('submit', function (event) {
    var form = event.target;
    if (form.method && form.method.toLowerCase() !== 'get') { return; }
    var action = form.getAttribute('action') || window.location.pathname;
    if (!isInside(action)) { return; }
    event.preventDefault();
    var data = new window.URLSearchParams(new window.FormData(form));
    data.delete('fragment');
    var query = data.toString();
    open(action + (query ? '?' + query : ''));
  });

  // --- Export: whatever the open view actually offers ----------------------------------------------------

  function downloads() {
    return Array.prototype.slice.call(workspace.querySelectorAll('a')).filter(function (link) {
      var href = link.getAttribute('href') || '';
      return /\.csv$/.test(href) || href.indexOf('/api/v1/') === 0;
    });
  }

  var exportButton = document.querySelector('[data-export]');

  function refreshExport() {
    var found = downloads();
    exportButton.disabled = found.length === 0;
    exportButton.title = found.length
      ? found.length + ' download' + (found.length === 1 ? '' : 's') + ' in this view'
      : 'This view offers nothing to download';
  }

  exportButton.addEventListener('click', function () {
    var found = downloads();
    if (!found.length) { return; }
    var list = found.map(function (link) {
      return '<li><a href="' + link.getAttribute('href') + '">' + link.textContent.trim() +
        '</a></li>';
    }).join('');
    openDialog('howto', 'What this view offers for download',
      'Each link below is served by the platform itself, with the same key.');
    var holder = document.getElementById('howto-body');
    holder.innerHTML = '<ul class="inspect-actions">' + list + '</ul>';
  });

  // --- The how-it-is-done dialogs ----------------------------------------------------------------------

  var COMMANDS = {
    project: 'curl -X POST http://localhost:8000/api/v1/projects \\\n' +
      '  -H "Authorization: Bearer nxs_..." -H "Content-Type: application/json" \\\n' +
      '  -d \'{"name": "My study", "description": "What it is for"}\'',
    dataset: 'uv run nexus register path/to/manifest.json\n\n' +
      '# or, through the API\ncurl -X POST http://localhost:8000/api/v1/datasets \\\n' +
      '  -H "Authorization: Bearer nxs_..." -F manifest=@manifest.json -F files=@matrix.csv',
    run: 'curl -X POST http://localhost:8000/api/v1/runs \\\n' +
      '  -H "Authorization: Bearer nxs_..." -H "Content-Type: application/json" \\\n' +
      '  -d \'{"project_id": "...", "dataset_version_id": "...",\n' +
      '       "kind": "biomarker_discovery", "config": {}}\'\n\n' +
      '# a worker executes what the API queues\nuv run nexus worker'
  };

  function openDialog(id, title, note) {
    var holder = document.getElementById(id);
    if (title) { document.getElementById('howto-title').textContent = title; }
    if (note) {
      var paragraph = holder.querySelector('p.note');
      if (paragraph) { paragraph.textContent = note; }
    }
    holder.hidden = false;
    var focusable = holder.querySelector('input, button');
    if (focusable) { focusable.focus(); }
  }

  Array.prototype.forEach.call(document.querySelectorAll('[data-open-create]'), function (button) {
    button.addEventListener('click', function () {
      var which = button.dataset.openCreate;
      openDialog('howto', 'Submitted through the API, not from here',
        'This interface reads the platform. Creating a project, registering a dataset and ' +
        'submitting an analysis all change it, so they are done with a writer key through the ' +
        'API or the command line. The commands below are the real ones.');
      document.getElementById('howto-body').innerHTML = '<code></code>';
      document.getElementById('howto-body').querySelector('code').textContent =
        COMMANDS[which] || '';
    });
  });

  // --- The command palette --------------------------------------------------------------------------------

  var palette = document.getElementById('palette');
  var paletteInput = document.getElementById('palette-input');
  var paletteResults = document.getElementById('palette-results');
  var entries = null;
  var chosen = 0;

  function loadPalette() {
    if (entries) { return Promise.resolve(entries); }
    return window
      .fetch(PREFIX + '/palette.json')
      .then(function (response) { return response.ok ? response.json() : { entries: [] }; })
      .then(function (data) {
        entries = data.entries || [];
        return entries;
      })
      .catch(function () {
        entries = [];
        return entries;
      });
  }

  function matches(text) {
    // Every word has to match, in any order. "run:" keeps only that kind.
    var words = text.trim().toLowerCase().split(/\s+/).filter(Boolean);
    var kinds = words.filter(function (word) { return /:$/.test(word); })
      .map(function (word) { return word.slice(0, -1); });
    var terms = words.filter(function (word) { return !/:$/.test(word); });
    var found = (entries || []).filter(function (entry) {
      var kind = entry.kind.toLowerCase();
      if (kinds.length && kinds.indexOf(kind) === -1 && kinds.indexOf(kind + 's') === -1) {
        return false;
      }
      var hay = (entry.label + ' ' + (entry.detail || '') + ' ' + entry.kind).toLowerCase();
      return terms.every(function (word) { return hay.indexOf(word) !== -1; });
    });
    return found.slice(0, 60);
  }

  function drawPalette() {
    var found = matches(paletteInput.value);
    chosen = Math.min(chosen, Math.max(0, found.length - 1));
    paletteResults.innerHTML = '';
    found.forEach(function (entry, index) {
      var item = document.createElement('li');
      item.className = 'palette-item' + (index === chosen ? ' palette-item-active' : '');
      item.setAttribute('role', 'option');
      item.setAttribute('aria-selected', String(index === chosen));
      var kind = document.createElement('span');
      kind.className = 'palette-kind';
      kind.textContent = entry.kind;
      var label = document.createElement('span');
      label.className = 'palette-label';
      label.textContent = entry.label;
      item.appendChild(kind);
      item.appendChild(label);
      if (entry.detail) {
        var detail = document.createElement('span');
        detail.className = 'palette-detail';
        detail.textContent = entry.detail;
        item.appendChild(detail);
      }
      item.addEventListener('click', function () { closePalette(); open(entry.href); });
      paletteResults.appendChild(item);
    });
    if (!found.length) {
      var empty = document.createElement('li');
      empty.className = 'palette-empty';
      empty.textContent = 'Nothing here matches that.';
      paletteResults.appendChild(empty);
    }
  }

  function openPalette() {
    palette.hidden = false;
    paletteInput.value = '';
    chosen = 0;
    loadPalette().then(drawPalette);
    paletteInput.focus();
  }

  function closePalette() {
    palette.hidden = true;
  }

  paletteInput.addEventListener('input', function () { chosen = 0; drawPalette(); });
  paletteInput.addEventListener('keydown', function (event) {
    var found = matches(paletteInput.value);
    if (event.key === 'ArrowDown') {
      chosen = Math.min(chosen + 1, found.length - 1);
      drawPalette();
      event.preventDefault();
    } else if (event.key === 'ArrowUp') {
      chosen = Math.max(chosen - 1, 0);
      drawPalette();
      event.preventDefault();
    } else if (event.key === 'Enter') {
      if (found[chosen]) { closePalette(); open(found[chosen].href); }
      event.preventDefault();
    }
  });

  Array.prototype.forEach.call(document.querySelectorAll('[data-open-palette]'), function (button) {
    button.addEventListener('click', openPalette);
  });

  Array.prototype.forEach.call(document.querySelectorAll('.palette-backdrop'), function (holder) {
    holder.addEventListener('click', function (event) {
      if (event.target === holder) { holder.hidden = true; }
    });
  });

  Array.prototype.forEach.call(document.querySelectorAll('[data-close-dialog]'), function (button) {
    button.addEventListener('click', function () {
      var holder = button.closest('.palette-backdrop');
      if (holder) { holder.hidden = true; }
    });
  });

  document.addEventListener('keydown', function (event) {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
      event.preventDefault();
      openPalette();
      return;
    }
    if (event.key === 'Escape') {
      Array.prototype.forEach.call(document.querySelectorAll('.palette-backdrop'),
        function (holder) { holder.hidden = true; });
      closeMenu();
      closeOverlays();
    }
  });

  // --- The theme, the history and the start -------------------------------------------------------------

  document.getElementById('theme-toggle').addEventListener('click', function () {
    var root = document.documentElement;
    var dark = root.dataset.theme !== 'dark';
    root.dataset.theme = dark ? 'dark' : 'light';
    this.setAttribute('aria-pressed', String(dark));
    try { localStorage.setItem('nexus-theme', dark ? 'dark' : 'light'); } catch (error) {}
  });

  var wide = window.innerWidth > NARROW;
  window.addEventListener('resize', function () {
    var now = window.innerWidth > NARROW;
    if (now !== wide) {
      wide = now;
      closeOverlays();
      Array.prototype.forEach.call(document.querySelectorAll('[data-panel-toggle]'),
        function (button) {
          var name = button.dataset.panelToggle;
          button.setAttribute('aria-expanded', String(!layout.collapsed[name]));
        });
    }
  });

  window.addEventListener('popstate', function (event) {
    if (event.state && event.state.href) { open(event.state.href, { push: false }); }
  });

  load();
  applyLayout();
  drawTabs();
  drawPinned();
  applyOpenBranches();
  showBenchTab('results');
  enhanceTables(bench);
  var first = rows()[0];
  if (first) { first.tabIndex = 0; }
  open(body.dataset.startHref || PREFIX + '/overview', { push: false });
  window.setInterval(refreshBench, 60000);
})();
