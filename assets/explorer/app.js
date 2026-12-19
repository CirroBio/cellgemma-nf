/* CellGemma Explorer: static viewer for an nf-cellgemma output dataset.
   Everything is read from the globals set by explorer/data/*.js; there is no network API. */
(function () {
  'use strict';

  var DATA_BASE = 'explorer/data/';
  var SHARD_SIZE = 100;
  var ROW_H = 30;
  var OVERSCAN = 10;
  var MAX_CANVAS_PX = 8000;
  var RENEW_HINT = 'Cirro signs these files for about an hour. Reload the page to renew access.';
  var RESIDUAL_NOTE = 'Rank and compare perturbations on the residual: it is the part of the response specific to this perturbation. Total LFC also contains the decoder mean shift that every perturbation in the training dataset shares, so it describes the absolute predicted state rather than what makes this perturbation different.';
  var SD_NOTE = 'SD across replicates is model sampling variation, not biological variation. It says how reproducible the model is at temperature above zero; it is not an estimate of experimental noise or of between-cell spread.';

  var NAV = [
    { id: 'overview', route: '#/', label: 'Overview' },
    { id: 'table', route: '#/table', label: 'Perturbations' },
    { id: 'heatmap', route: '#/heatmap', label: 'Heatmap' },
    { id: 'controls', route: '#/controls', label: 'Control QC' },
    { id: 'methods', route: '#/methods', label: 'Methods' }
  ];

  var view = document.getElementById('view');
  var navEl = document.getElementById('nav');
  var announceEl = document.getElementById('route-announce');
  var routeToken = 0;
  var firstRender = true;

  /* ---------------- small DOM helpers ---------------- */

  function el(tag, attrs, kids) {
    var node = document.createElement(tag);
    if (attrs) {
      for (var k in attrs) {
        var v = attrs[k];
        if (v === null || v === undefined || v === false) continue;
        if (k === 'text') node.textContent = v;
        else if (k === 'class') node.className = v;
        else if (k.indexOf('on') === 0 && typeof v === 'function') node.addEventListener(k.slice(2), v);
        else node.setAttribute(k, v === true ? '' : String(v));
      }
    }
    if (kids !== undefined && kids !== null) add(node, kids);
    return node;
  }

  function add(parent, kids) {
    if (Array.isArray(kids)) {
      for (var i = 0; i < kids.length; i++) if (kids[i] !== null && kids[i] !== undefined) add(parent, kids[i]);
    } else if (typeof kids === 'string' || typeof kids === 'number') {
      parent.appendChild(document.createTextNode(String(kids)));
    } else {
      parent.appendChild(kids);
    }
    return parent;
  }

  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }

  /* ---------------- formatting ---------------- */

  function isNum(v) { return typeof v === 'number' && isFinite(v); }

  function toNum(v) {
    if (typeof v === 'number') return v;
    if (v === null || v === undefined || v === '') return NaN;
    return Number(v);
  }

  function fmt(v, digits) {
    if (v === null || v === undefined || v === '') return '';
    var n = toNum(v);
    if (!isFinite(n)) return String(v);
    var d = (digits === null || digits === undefined) ? 3 : digits;
    var a = Math.abs(n);
    if (n !== 0 && (a < 1e-4 || a >= 1e7)) return n.toExponential(2);
    return n.toFixed(d);
  }

  function fmtBytes(n) {
    var b = toNum(n);
    if (!isFinite(b)) return '';
    var units = ['B', 'KB', 'MB', 'GB', 'TB'];
    var i = 0;
    while (b >= 1024 && i < units.length - 1) { b /= 1024; i++; }
    return (i === 0 ? b.toFixed(0) : b.toFixed(b < 10 ? 1 : 0)) + ' ' + units[i];
  }

  function signed(v, digits) {
    var n = toNum(v);
    if (!isFinite(n)) return '';
    return (n > 0 ? '+' : n < 0 ? '−' : '') + fmt(Math.abs(n), digits);
  }

  /* ---------------- data access ---------------- */

  var summary = window.CG_SUMMARY && typeof window.CG_SUMMARY === 'object' ? window.CG_SUMMARY : null;
  var failed = Array.isArray(window.CG_LOAD_FAILED) ? window.CG_LOAD_FAILED : [];

  function declaredPages() {
    var p = summary && summary.pages;
    return Array.isArray(p) ? p : null;
  }

  function dataFor(pageId) {
    if (pageId === 'table') return window.CG_TABLE || null;
    if (pageId === 'heatmap') return window.CG_HEATMAP || null;
    if (pageId === 'controls') return window.CG_CONTROLS || null;
    return null;
  }

  function pageDeclared(pageId) {
    if (pageId === 'overview' || pageId === 'methods') return true;
    var pages = declaredPages();
    if (pages) return pages.indexOf(pageId) >= 0;
    return !!dataFor(pageId);
  }

  function fileFor(pageId) {
    return DATA_BASE + (pageId === 'controls' ? 'controls.js' : pageId + '.js');
  }

  /* index.html requests every optional data file, so a 404 is expected for a page this run
     did not write. Only a file belonging to a declared page is a real load failure. */
  function realFailures() {
    return failed.filter(function (path) {
      for (var i = 0; i < NAV.length; i++) {
        if (path === fileFor(NAV[i].id)) return pageDeclared(NAV[i].id);
      }
      return true;
    });
  }

  /* Column descriptors are accepted either as objects or as bare strings. */
  function normColumns(columns, rows) {
    var out = [];
    var raw = Array.isArray(columns) ? columns : [];
    for (var i = 0; i < raw.length; i++) {
      var c = raw[i];
      if (typeof c === 'string') c = { key: c, label: c };
      var type = c.type;
      if (type !== 'num' && type !== 'text') {
        type = 'text';
        for (var r = 0; r < rows.length && r < 50; r++) {
          var v = rows[r][i];
          if (v === null || v === undefined || v === '') continue;
          type = isNum(v) ? 'num' : 'text';
          break;
        }
      }
      out.push({
        key: c.key || c.label || ('col' + i),
        label: c.label || c.key || ('col' + i),
        type: type,
        digits: isNum(c.digits) ? c.digits : null,
        index: i
      });
    }
    return out;
  }

  var tableData = null;
  function getTable() {
    if (tableData) return tableData;
    var t = window.CG_TABLE;
    if (!t || !Array.isArray(t.rows)) return null;
    tableData = { rows: t.rows, columns: normColumns(t.columns, t.rows), index: Object.create(null) };
    for (var i = 0; i < t.rows.length; i++) {
      var id = t.rows[i][0];
      if (id !== null && id !== undefined && !(id in tableData.index)) tableData.index[String(id)] = i;
    }
    return tableData;
  }

  /* ---------------- shard loading ---------------- */

  var shardRecords = Object.create(null);
  var shardLoaded = Object.create(null);
  var shardWaiting = Object.create(null);

  window.CG_REGISTER = function (shardIndex, records) {
    shardLoaded[shardIndex] = true;
    if (!records || typeof records !== 'object') return;
    for (var id in records) shardRecords[id] = records[id];
  };

  function shardPath(i) {
    var s = String(i);
    while (s.length < 4) s = '0' + s;
    return DATA_BASE + 'pert/' + s + '.js';
  }

  function loadShard(index, done) {
    if (shardLoaded[index]) { done(null); return; }
    if (shardWaiting[index]) { shardWaiting[index].push(done); return; }
    shardWaiting[index] = [done];
    var script = document.createElement('script');
    script.src = shardPath(index);
    script.addEventListener('load', function () { settle(index, shardLoaded[index] ? null : shardPath(index)); });
    script.addEventListener('error', function () { settle(index, shardPath(index)); });
    document.head.appendChild(script);
  }

  function settle(index, err) {
    var waiting = shardWaiting[index] || [];
    delete shardWaiting[index];
    for (var i = 0; i < waiting.length; i++) waiting[i](err);
  }

  /* ---------------- shared page furniture ---------------- */

  function heading(title, lede) {
    return [
      el('h1', { tabindex: '-1', text: title }),
      lede ? el('p', { class: 'lede', text: lede }) : null
    ];
  }

  function loadErrorPanel(path) {
    return el('div', { class: 'panel error' }, [
      el('h1', { tabindex: '-1', text: 'This page could not load its data' }),
      el('p', {}, ['The run lists this page, but ', el('code', { text: path }), ' did not load.']),
      el('p', { text: RENEW_HINT }),
      el('p', { text: 'If reloading does not help, the file is missing from the dataset and the run should be reported to whoever maintains the pipeline.' })
    ]);
  }

  function note(text, label) {
    return el('p', { class: 'note' }, [label ? el('strong', { text: label + ' ' }) : null, text]);
  }

  function kvList(obj, skip) {
    var dl = el('dl', { class: 'kv' });
    var keys = Object.keys(obj || {});
    for (var i = 0; i < keys.length; i++) {
      var k = keys[i];
      if (skip && skip.indexOf(k) >= 0) continue;
      var v = obj[k];
      var text;
      if (v === null || v === undefined) text = '—';
      else if (Array.isArray(v)) text = v.length ? v.join(', ') : '—';
      else if (typeof v === 'object') text = Object.keys(v).map(function (sk) { return sk + ': ' + v[sk]; }).join('\n');
      else text = String(v);
      dl.appendChild(el('div', {}, [
        el('dt', { text: k.replace(/_/g, ' ') }),
        el('dd', { text: text, style: text.indexOf('\n') >= 0 ? 'white-space:pre-wrap' : null })
      ]));
    }
    return dl;
  }

  function statCards(pairs) {
    var wrap = el('div', { class: 'cards' });
    for (var i = 0; i < pairs.length; i++) {
      if (pairs[i][1] === null || pairs[i][1] === undefined || pairs[i][1] === '') continue;
      wrap.appendChild(el('dl', { class: 'card' }, [
        el('dt', { text: pairs[i][0] }),
        el('dd', { text: String(pairs[i][1]) })
      ]));
    }
    return wrap.children.length ? wrap : null;
  }

  /* A compact non-virtualised sortable table, used for every table except the 20k-row one. */
  function sortableTable(columns, rows, caption) {
    var state = { col: -1, dir: 1 };
    var wrap = el('div', { class: 'table-wrap' });
    var table = el('table', { class: 'dt' });
    if (caption) table.appendChild(el('caption', { text: caption }));
    var thead = el('thead');
    var headRow = el('tr');
    var tbody = el('tbody');

    function paint() {
      var order = rows.map(function (_, i) { return i; });
      if (state.col >= 0) order.sort(comparator(rows, columns[state.col], state.dir));
      clear(tbody);
      for (var i = 0; i < order.length; i++) {
        var row = rows[order[i]];
        var tr = el('tr');
        for (var c = 0; c < columns.length; c++) {
          var col = columns[c];
          var raw = row[col.index];
          tr.appendChild(el('td', {
            class: col.type === 'num' ? 'num' : null,
            text: col.type === 'num' ? fmt(raw, col.digits) : (raw === null || raw === undefined ? '' : String(raw))
          }));
        }
        tbody.appendChild(tr);
      }
      for (var h = 0; h < columns.length; h++) {
        headRow.children[h].setAttribute('aria-sort', state.col === h ? (state.dir === 1 ? 'ascending' : 'descending') : 'none');
        var mark = headRow.children[h].querySelector('.sort-mark');
        if (mark) mark.textContent = state.col === h ? (state.dir === 1 ? '▲' : '▼') : '↕';
      }
    }

    columns.forEach(function (col, i) {
      var th = el('th', { scope: 'col', class: col.type === 'num' ? 'num' : null, 'aria-sort': 'none' });
      th.appendChild(el('button', {
        type: 'button', class: 'hd',
        onclick: function () {
          if (state.col === i) state.dir = -state.dir; else { state.col = i; state.dir = 1; }
          paint();
        }
      }, [col.label, el('span', { class: 'sort-mark', 'aria-hidden': 'true', text: '↕' })]));
      headRow.appendChild(th);
    });

    thead.appendChild(headRow);
    table.appendChild(thead);
    table.appendChild(tbody);
    wrap.appendChild(table);
    paint();
    return wrap;
  }

  function comparator(rows, col, dir) {
    var c = col.index;
    if (col.type === 'num') {
      return function (a, b) {
        var x = toNum(rows[a][c]), y = toNum(rows[b][c]);
        var xn = !isFinite(x), yn = !isFinite(y);
        if (xn && yn) return a - b;
        if (xn) return 1;
        if (yn) return -1;
        if (x === y) return a - b;
        return x < y ? -dir : dir;
      };
    }
    return function (a, b) {
      var x = rows[a][c], y = rows[b][c];
      x = x === null || x === undefined ? '' : String(x);
      y = y === null || y === undefined ? '' : String(y);
      var r = x.localeCompare(y, undefined, { numeric: true, sensitivity: 'base' });
      return r ? r * dir : a - b;
    };
  }

  /* ---------------- overview ---------------- */

  function renderOverview() {
    var frag = document.createDocumentFragment();
    add(frag, heading(summary.run_name || 'CellGemma run',
      'Predicted transcriptional responses produced by nf-cellgemma. Everything on these pages comes from files inside this dataset.'));

    var cards = statCards([
      ['Predictions', summary.n_predictions],
      ['Perturbations', summary.n_perturbations],
      ['Control profiles', summary.n_controls],
      ['Replicates', summary.replicates],
      ['Max new tokens', summary.max_new_tokens],
      ['Decoder', summary.decoder]
    ]);
    if (cards) frag.appendChild(cards);

    if (summary.decoder_description) {
      frag.appendChild(el('p', {}, [
        el('strong', { text: 'Decoder context: ' }),
        summary.decoder_description
      ]));
    }

    frag.appendChild(note(RESIDUAL_NOTE, 'Residual vs total LFC.'));
    frag.appendChild(note(SD_NOTE, 'What the SD means.'));

    var warnings = Array.isArray(summary.warnings) ? summary.warnings : [];
    if (warnings.length) {
      var wl = el('ul', { class: 'plain' });
      warnings.forEach(function (w) { wl.appendChild(el('li', { text: String(w) })); });
      frag.appendChild(el('div', { class: 'panel warn' }, [
        el('h2', { text: 'Run warnings (' + warnings.length + ')', style: 'margin-top:0' }),
        wl
      ]));
    }

    var broken = realFailures();
    if (broken.length) {
      frag.appendChild(el('div', { class: 'panel error' }, [
        el('h2', { text: 'Some data files did not load', style: 'margin-top:0' }),
        el('p', { text: broken.join(', ') }),
        el('p', { text: RENEW_HINT })
      ]));
    }

    frag.appendChild(el('h2', { text: 'Run details' }));
    frag.appendChild(kvList({
      mode: summary.mode,
      output_detail: summary.output_detail,
      generated_utc: summary.generated_utc,
      pipeline_version: summary.pipeline_version,
      schema_version: summary.schema_version,
      readout_genes: summary.readout_genes
    }));

    if (summary.provenance && typeof summary.provenance === 'object') {
      frag.appendChild(el('h2', { text: 'Provenance' }));
      frag.appendChild(kvList(summary.provenance));
    }

    frag.appendChild(el('h2', { text: 'Files in this dataset' }));
    frag.appendChild(fileList());
    return frag;
  }

  function fileList() {
    var files = Array.isArray(summary.files) ? summary.files : [];
    if (!files.length) return el('p', { text: 'The run did not record a file list.' });
    var rows = files.map(function (f) { return [f.path || '', f.bytes, f.description || '']; });
    var cols = normColumns([
      { key: 'path', label: 'Path', type: 'text' },
      { key: 'bytes', label: 'Size', type: 'text' },
      { key: 'description', label: 'Contents', type: 'text' }
    ], rows);
    rows = rows.map(function (r) { return [r[0], fmtBytes(r[1]), r[2]]; });
    return el('div', {}, [
      el('p', { class: 'note', text: 'Paths are listed as plain text. The Web Viewer sandbox blocks downloads and new tabs, so open these files from the dataset’s file browser in Cirro.' }),
      sortableTable(cols, rows, files.length + ' files written by this run')
    ]);
  }

  /* ---------------- perturbation table (windowed) ---------------- */

  var tableState = { query: '', sortCol: -1, sortDir: 1, filters: {}, view: null, cursor: 0, haystack: null };

  function haystackFor(t, i) {
    if (!tableState.haystack) tableState.haystack = new Array(t.rows.length);
    var s = tableState.haystack[i];
    if (s === undefined) {
      var row = t.rows[i];
      var parts = [];
      for (var c = 0; c < t.columns.length; c++) {
        if (t.columns[c].type === 'text' && row[c] !== null && row[c] !== undefined) parts.push(String(row[c]));
      }
      s = parts.join(' \u0001 ').toLowerCase();
      tableState.haystack[i] = s;
    }
    return s;
  }

  function buildView(t) {
    var q = tableState.query.trim().toLowerCase();
    var fkeys = Object.keys(tableState.filters);
    var out = [];
    for (var i = 0; i < t.rows.length; i++) {
      if (q && haystackFor(t, i).indexOf(q) < 0) continue;
      var keep = true;
      for (var f = 0; f < fkeys.length; f++) {
        var flt = tableState.filters[fkeys[f]];
        var v = toNum(t.rows[i][flt.col]);
        if (flt.min !== null && !(v >= flt.min)) { keep = false; break; }
        if (flt.max !== null && !(v <= flt.max)) { keep = false; break; }
      }
      if (keep) out.push(i);
    }
    if (tableState.sortCol >= 0) out.sort(comparator(t.rows, t.columns[tableState.sortCol], tableState.sortDir));
    tableState.view = out;
  }

  function renderTablePage() {
    var t = getTable();
    if (!t) return loadErrorPanel(fileFor('table'));

    var frag = document.createDocumentFragment();
    add(frag, heading('Perturbations',
      t.rows.length.toLocaleString() + ' predictions. Search, sort and filter, then open a row for the predicted gene list.'));
    frag.appendChild(note(RESIDUAL_NOTE, 'Ranking.'));

    var scroll = el('div', { class: 'tscroll' });
    var table = el('table', { class: 'vt', 'aria-label': 'Predictions' });
    var thead = el('thead');
    var headRow = el('tr', { 'aria-rowindex': '1' });
    var tbody = el('tbody');
    var countEl = el('p', { class: 'count', role: 'status', 'aria-live': 'polite' });

    function repaintHead() {
      for (var h = 0; h < t.columns.length; h++) {
        var th = headRow.children[h];
        var sorted = tableState.sortCol === h;
        th.setAttribute('aria-sort', sorted ? (tableState.sortDir === 1 ? 'ascending' : 'descending') : 'none');
        th.querySelector('.sort-mark').textContent = sorted ? (tableState.sortDir === 1 ? '▲' : '▼') : '↕';
      }
    }

    function refresh(resetScroll) {
      buildView(t);
      if (tableState.cursor >= tableState.view.length) tableState.cursor = Math.max(0, tableState.view.length - 1);
      countEl.textContent = tableState.view.length.toLocaleString() + ' of ' + t.rows.length.toLocaleString() + ' predictions shown';
      table.setAttribute('aria-rowcount', String(tableState.view.length + 1));
      if (resetScroll) scroll.scrollTop = 0;
      repaintHead();
      paintRows();
    }

    function paintRows(wantFocus) {
      var total = tableState.view.length;
      var viewportH = scroll.clientHeight || 420;
      var firstVisible = Math.floor(scroll.scrollTop / ROW_H);
      var fit = Math.max(1, Math.floor(viewportH / ROW_H));
      if (total) {
        var lo = Math.min(firstVisible, total - 1);
        var hi = Math.min(firstVisible + fit - 1, total - 1);
        if (tableState.cursor < lo) tableState.cursor = lo;
        if (tableState.cursor > hi) tableState.cursor = hi;
      }
      var start = Math.max(0, firstVisible - OVERSCAN);
      var end = Math.min(total, firstVisible + fit + OVERSCAN);

      clear(tbody);
      if (!total) {
        tbody.appendChild(el('tr', {}, el('td', { colspan: t.columns.length, style: 'padding:14px', text: 'No prediction matches the current search and filters.' })));
        return;
      }
      tbody.appendChild(padRow(start * ROW_H, t.columns.length));
      for (var i = start; i < end; i++) {
        tbody.appendChild(buildRow(t, tableState.view[i], i));
      }
      tbody.appendChild(padRow((total - end) * ROW_H, t.columns.length));
      if (wantFocus) {
        var target = tbody.querySelector('tr.row[data-pos="' + tableState.cursor + '"]');
        if (target) target.focus();
      }
    }

    function buildRow(tbl, rowIndex, pos) {
      var row = tbl.rows[rowIndex];
      var id = String(row[0]);
      var tr = el('tr', {
        class: 'row',
        'data-pos': pos,
        'aria-rowindex': pos + 2,
        tabindex: pos === tableState.cursor ? '0' : '-1',
        onclick: function () { tableState.cursor = pos; go('#/p/' + encodeURIComponent(id)); },
        onfocus: function () { tableState.cursor = pos; },
        onkeydown: function (ev) { onRowKey(ev, pos, id); }
      });
      for (var c = 0; c < tbl.columns.length; c++) {
        var col = tbl.columns[c];
        var raw = row[c];
        tr.appendChild(el('td', {
          class: col.type === 'num' ? 'num' : null,
          title: col.type === 'num' ? null : (raw === null || raw === undefined ? null : String(raw)),
          text: col.type === 'num' ? fmt(raw, col.digits) : (raw === null || raw === undefined ? '' : String(raw))
        }));
      }
      return tr;
    }

    function onRowKey(ev, pos, id) {
      var total = tableState.view.length;
      var fit = Math.max(1, Math.floor((scroll.clientHeight || 420) / ROW_H));
      var next = null;
      if (ev.key === 'ArrowDown') next = pos + 1;
      else if (ev.key === 'ArrowUp') next = pos - 1;
      else if (ev.key === 'PageDown') next = pos + fit;
      else if (ev.key === 'PageUp') next = pos - fit;
      else if (ev.key === 'Home') next = 0;
      else if (ev.key === 'End') next = total - 1;
      else if (ev.key === 'Enter' || ev.key === ' ') {
        ev.preventDefault();
        go('#/p/' + encodeURIComponent(id));
        return;
      } else return;
      ev.preventDefault();
      next = Math.max(0, Math.min(total - 1, next));
      tableState.cursor = next;
      var top = next * ROW_H;
      if (top < scroll.scrollTop) scroll.scrollTop = top;
      else if (top + ROW_H > scroll.scrollTop + scroll.clientHeight) scroll.scrollTop = top + ROW_H - scroll.clientHeight;
      paintRows(true);
    }

    t.columns.forEach(function (col, i) {
      var th = el('th', { scope: 'col', class: col.type === 'num' ? 'num' : null, 'aria-sort': 'none' });
      th.appendChild(el('button', {
        type: 'button', class: 'hd',
        onclick: function () {
          if (tableState.sortCol === i) tableState.sortDir = -tableState.sortDir;
          else { tableState.sortCol = i; tableState.sortDir = 1; }
          refresh(true);
        }
      }, [col.label, el('span', { class: 'sort-mark', 'aria-hidden': 'true', text: '↕' })]));
      headRow.appendChild(th);
    });

    thead.appendChild(headRow);
    table.appendChild(thead);
    table.appendChild(tbody);
    scroll.appendChild(table);
    scroll.addEventListener('scroll', function () { paintRows(false); });

    var search = el('input', {
      type: 'search', id: 'cg-search', autocomplete: 'off', placeholder: 'drug name, gene, control…',
      oninput: function () { tableState.query = this.value; refresh(true); }
    });
    search.value = tableState.query;

    var numericCols = t.columns.filter(function (c) { return c.type === 'num'; });
    var toolbar = el('div', { class: 'toolbar' }, [
      el('div', { class: 'field' }, [el('label', { for: 'cg-search', text: 'Search text columns' }), search]),
      el('button', {
        type: 'button', class: 'btn', text: 'Reset search, sort and filters',
        onclick: function () {
          tableState.query = ''; search.value = '';
          tableState.sortCol = -1; tableState.sortDir = 1; tableState.filters = {};
          var inputs = filterPanel.querySelectorAll('input');
          for (var i = 0; i < inputs.length; i++) inputs[i].value = '';
          refresh(true);
        }
      })
    ]);

    var activeFilters = Object.keys(tableState.filters).length;
    var filterPanel = el('details', { class: 'filters', open: activeFilters > 0 });
    filterPanel.appendChild(el('summary', {
      text: 'Numeric filters (' + numericCols.length + ' columns' + (activeFilters ? ', ' + activeFilters + ' active' : '') + ')'
    }));
    var grid = el('div', { class: 'filter-grid' });
    numericCols.forEach(function (col) {
      var minId = 'f-min-' + col.index, maxId = 'f-max-' + col.index;
      function onChange() {
        var minV = toNum(document.getElementById(minId).value);
        var maxV = toNum(document.getElementById(maxId).value);
        var hasMin = isFinite(minV), hasMax = isFinite(maxV);
        if (!hasMin && !hasMax) delete tableState.filters[col.key];
        else tableState.filters[col.key] = { col: col.index, min: hasMin ? minV : null, max: hasMax ? maxV : null };
        refresh(true);
      }
      var active = tableState.filters[col.key];
      var minInput = el('input', { type: 'number', step: 'any', id: minId, 'aria-label': col.label + ' minimum', placeholder: 'min', onchange: onChange });
      var maxInput = el('input', { type: 'number', step: 'any', id: maxId, 'aria-label': col.label + ' maximum', placeholder: 'max', onchange: onChange });
      if (active) {
        if (active.min !== null) minInput.value = String(active.min);
        if (active.max !== null) maxInput.value = String(active.max);
      }
      grid.appendChild(el('div', { class: 'filter-row' }, [
        el('span', { class: 'fname', text: col.label }),
        minInput,
        el('span', { 'aria-hidden': 'true', text: '–' }),
        maxInput
      ]));
    });
    filterPanel.appendChild(grid);

    frag.appendChild(toolbar);
    frag.appendChild(filterPanel);
    frag.appendChild(countEl);
    frag.appendChild(scroll);
    frag.appendChild(el('p', { class: 'note', text: 'Keyboard: Tab into the table, then arrow keys, Page Up/Down, Home and End to move; Enter opens the prediction. Column headers are buttons that sort.' }));

    tableState.cursor = 0;
    requestAnimationFrame(function () { refresh(false); });
    refresh(false);
    return frag;
  }

  function padRow(height, cols) {
    return el('tr', { class: 'pad', 'aria-hidden': 'true' }, el('td', { colspan: cols, style: 'height:' + height + 'px' }));
  }

  /* ---------------- perturbation detail ---------------- */

  function renderDetailPage(id) {
    var t = getTable();
    if (!t) return loadErrorPanel(fileFor('table'));
    var rowIndex = t.index[id];
    if (rowIndex === undefined) {
      return el('div', { class: 'panel error' }, [
        el('h1', { tabindex: '-1', text: 'Unknown prediction' }),
        el('p', {}, ['No prediction with id ', el('code', { text: id }), ' is in this run.']),
        el('p', {}, [el('a', { href: '#/table', text: 'Back to the perturbations table' })])
      ]);
    }

    var record = shardRecords[id];
    if (record) return detailBody(id, record);

    var host = el('div', {}, el('p', { class: 'panel', text: 'Loading the gene list for ' + id + '…' }));
    var token = routeToken;
    loadShard(Math.floor(rowIndex / SHARD_SIZE), function (err) {
      if (token !== routeToken) return;
      clear(host);
      if (err || !shardRecords[id]) {
        host.appendChild(loadErrorPanel(shardPath(Math.floor(rowIndex / SHARD_SIZE))));
      } else {
        host.appendChild(detailBody(id, shardRecords[id]));
        announcePage();
        focusHeading(host);
      }
    });
    return host;
  }

  function detailBody(id, rec) {
    var frag = document.createDocumentFragment();
    add(frag, heading(rec.label || id, null));
    frag.appendChild(el('p', { class: 'lede mono', text: id }));

    add(frag, statCards([
      ['Type', rec.type],
      ['Control', rec.control_id],
      ['Replicates', rec.n_replicates],
      ['Top-50 Jaccard', isNum(rec.jaccard_top50) ? fmt(rec.jaccard_top50, 2) : null],
      ['Median list length', rec.median_list_length],
      ['Truncated', isNum(rec.frac_truncated) ? fmt(rec.frac_truncated * 100, 0) + '%' : null]
    ]));

    var up = Array.isArray(rec.up) ? rec.up.slice(0, 20) : [];
    var down = Array.isArray(rec.down) ? rec.down.slice(0, 20) : [];

    frag.appendChild(el('h2', { text: 'Top predicted changes' }));
    frag.appendChild(note(RESIDUAL_NOTE, 'Residual vs total LFC.'));
    frag.appendChild(note(SD_NOTE, 'Whiskers.'));

    if (!up.length && !down.length) {
      frag.appendChild(el('p', { class: 'panel', text: 'This prediction has no called genes.' }));
    } else {
      frag.appendChild(el('div', { class: 'chart-and-table' }, [
        el('div', {}, [
          el('div', { class: 'chart-box' }, divergingBars(up, down)),
          el('p', { class: 'legend' }, [
            el('span', {}, [el('span', { class: 'swatch', style: 'background:var(--up)', 'aria-hidden': 'true' }), '+ up (positive residual)']),
            el('span', {}, [el('span', { class: 'swatch', style: 'background:var(--down)', 'aria-hidden': 'true' }), '− down (negative residual)']),
            el('span', { text: 'Whiskers span ±1 SD across replicates.' })
          ])
        ]),
        geneTable(up, down)
      ]));
    }

    var readouts = Array.isArray(rec.readouts) ? rec.readouts : [];
    if (readouts.length) {
      frag.appendChild(el('h2', { text: 'Readout genes' }));
      frag.appendChild(readoutTable(readouts));
      frag.appendChild(note('A readout marked "baseline only" was never called by the model for this perturbation, so its residual is exactly zero and the reported LFC comes entirely from the decoder mean shift. Treat it as "no predicted perturbation-specific change", not as a measured null.', 'Baseline only.'));
    }

    frag.appendChild(el('h2', { text: 'Replicate agreement' }));
    frag.appendChild(kvList({
      n_replicates: rec.n_replicates,
      jaccard_top50: isNum(rec.jaccard_top50) ? fmt(rec.jaccard_top50, 3) : rec.jaccard_top50,
      median_list_length: rec.median_list_length,
      frac_truncated: isNum(rec.frac_truncated) ? fmt(rec.frac_truncated, 3) : rec.frac_truncated
    }));
    frag.appendChild(note('Top-50 Jaccard is the overlap between replicate gene lists: low values mean the model sampled different answers, so the ranking for this perturbation is unstable. A high truncated fraction means lists hit the max_new_tokens cap, which is expected at 1,024 tokens and is a cap, not an error.', 'Reading these numbers.'));

    var neighbors = Array.isArray(rec.neighbors) ? rec.neighbors : [];
    if (neighbors.length) {
      frag.appendChild(el('h2', { text: 'Nearest neighbours' }));
      var nRows = neighbors.map(function (n) { return [n[0], n[1]]; });
      var nWrap = el('div', { class: 'table-wrap' });
      var nTable = el('table', { class: 'dt' }, [
        el('caption', { text: 'Most similar predictions by Pearson correlation of the residual vector' }),
        el('thead', {}, el('tr', {}, [
          el('th', { scope: 'col', class: 'plain', text: 'Prediction' }),
          el('th', { scope: 'col', class: 'plain num', text: 'Pearson r' })
        ]))
      ]);
      var nBody = el('tbody');
      nRows.forEach(function (n) {
        nBody.appendChild(el('tr', {}, [
          el('td', {}, el('a', { href: '#/p/' + encodeURIComponent(String(n[0])), class: 'mono', text: String(n[0]) })),
          el('td', { class: 'num', text: fmt(n[1], 3) })
        ]));
      });
      nTable.appendChild(nBody);
      nWrap.appendChild(nTable);
      frag.appendChild(nWrap);
    }

    if (rec.inputs && typeof rec.inputs === 'object') {
      frag.appendChild(el('h2', { text: 'Input specification' }));
      frag.appendChild(kvList(rec.inputs));
      frag.appendChild(note('This is the resolved perturbation as it was written into the prompt. The prompt text is fixed by the model card; changing it degrades predictions.', 'Prompt input.'));
    }

    frag.appendChild(el('p', { style: 'margin-top:26px' }, el('a', { href: '#/table', text: '← Back to the perturbations table' })));
    return frag;
  }

  /* up/down rows are [gene, consensus_rank, call_freq, residual_mean, residual_sd, lfc_mean] */
  function divergingBars(up, down) {
    var items = [];
    up.forEach(function (r) { items.push({ dir: 1, gene: String(r[0]), rank: r[1], freq: r[2], value: toNum(r[3]), sd: toNum(r[4]) }); });
    down.forEach(function (r) { items.push({ dir: -1, gene: String(r[0]), rank: r[1], freq: r[2], value: toNum(r[3]), sd: toNum(r[4]) }); });

    var W = 700, labelW = 118, rightPad = 56, rowH = 16, topPad = 26, bottomPad = 20;
    var plotW = W - labelW - rightPad;
    var H = topPad + items.length * rowH + bottomPad;
    var cx = labelW + plotW / 2;

    var maxAbs = 0;
    items.forEach(function (it) {
      var v = isFinite(it.value) ? Math.abs(it.value) : 0;
      var s = isFinite(it.sd) ? Math.abs(it.sd) : 0;
      if (v + s > maxAbs) maxAbs = v + s;
    });
    if (!(maxAbs > 0)) maxAbs = 1;
    var scale = (plotW / 2 - 4) / maxAbs;

    var NS = 'http://www.w3.org/2000/svg';
    function svgEl(tag, attrs) {
      var n = document.createElementNS(NS, tag);
      for (var k in attrs) if (attrs[k] !== null && attrs[k] !== undefined) n.setAttribute(k, String(attrs[k]));
      return n;
    }

    var svg = svgEl('svg', {
      viewBox: '0 0 ' + W + ' ' + H,
      role: 'img',
      'aria-label': 'Diverging bar chart of the ' + up.length + ' most up-regulated and ' + down.length +
        ' most down-regulated genes by mean residual, with whiskers spanning one standard deviation across replicates. The same values are listed in the table beside the chart.'
    });

    svg.appendChild(svgEl('line', { x1: labelW, y1: topPad - 6, x2: labelW + plotW, y2: topPad - 6, class: 'axis-line' }));
    [-maxAbs, 0, maxAbs].forEach(function (v) {
      var x = cx + v * scale;
      var label = svgEl('text', { x: x, y: topPad - 11, 'text-anchor': v === 0 ? 'middle' : (v < 0 ? 'start' : 'end'), class: 'vlabel' });
      label.textContent = v === 0 ? '0' : signed(v, 2);
      svg.appendChild(label);
    });
    svg.appendChild(svgEl('line', { x1: cx, y1: topPad - 6, x2: cx, y2: topPad + items.length * rowH, class: 'zero-line' }));

    items.forEach(function (it, i) {
      var y = topPad + i * rowH;
      var mid = y + rowH / 2;
      var v = isFinite(it.value) ? it.value : 0;
      var x1 = cx + v * scale;
      var barX = Math.min(cx, x1);
      var barW = Math.max(1, Math.abs(x1 - cx));

      svg.appendChild(svgEl('rect', {
        x: barX, y: y + 3, width: barW, height: rowH - 6,
        class: it.dir > 0 ? 'bar-up' : 'bar-down'
      }));

      if (isFinite(it.sd) && it.sd > 0) {
        var lo = cx + (v - it.sd) * scale, hi = cx + (v + it.sd) * scale;
        svg.appendChild(svgEl('line', { x1: lo, y1: mid, x2: hi, y2: mid, class: 'whisker' }));
        svg.appendChild(svgEl('line', { x1: lo, y1: mid - 3.5, x2: lo, y2: mid + 3.5, class: 'whisker' }));
        svg.appendChild(svgEl('line', { x1: hi, y1: mid - 3.5, x2: hi, y2: mid + 3.5, class: 'whisker' }));
      }

      var gl = svgEl('text', { x: labelW - 8, y: mid + 3.5, 'text-anchor': 'end', class: 'glabel' });
      gl.textContent = (it.dir > 0 ? '+' : '−') + ' ' + it.gene;
      svg.appendChild(gl);

      var vl = svgEl('text', { x: W - rightPad + 6, y: mid + 3.5, class: 'vlabel' });
      vl.textContent = signed(v, 2);
      svg.appendChild(vl);
    });

    if (up.length && down.length) {
      var sepY = topPad + up.length * rowH;
      svg.appendChild(svgEl('line', { x1: 6, y1: sepY, x2: W - 6, y2: sepY, class: 'sep-line' }));
    }
    return svg;
  }

  function geneTable(up, down) {
    var rows = [];
    up.forEach(function (r) { rows.push(['+', String(r[0]), r[1], r[2], r[3], r[4], r[5]]); });
    down.forEach(function (r) { rows.push(['−', String(r[0]), r[1], r[2], r[3], r[4], r[5]]); });

    var wrap = el('div', { class: 'table-wrap' });
    var table = el('table', { class: 'dt' }, [
      el('caption', { text: 'Every value drawn in the chart, as text' }),
      el('thead', {}, el('tr', {}, [
        el('th', { scope: 'col', class: 'plain', text: 'Dir' }),
        el('th', { scope: 'col', class: 'plain', text: 'Gene' }),
        el('th', { scope: 'col', class: 'plain num', text: 'Rank' }),
        el('th', { scope: 'col', class: 'plain num', text: 'Call freq' }),
        el('th', { scope: 'col', class: 'plain num', text: 'Residual mean' }),
        el('th', { scope: 'col', class: 'plain num', text: 'Residual SD' }),
        el('th', { scope: 'col', class: 'plain num', text: 'Total LFC' })
      ]))
    ]);
    var body = el('tbody');
    rows.forEach(function (r) {
      body.appendChild(el('tr', {}, [
        el('td', { class: r[0] === '+' ? 'dir-up' : 'dir-down', text: r[0] }),
        el('td', { class: 'mono', text: r[1] }),
        el('td', { class: 'num', text: fmt(r[2], 0) }),
        el('td', { class: 'num', text: fmt(r[3], 2) }),
        el('td', { class: 'num', text: signed(r[4], 3) }),
        el('td', { class: 'num', text: fmt(r[5], 3) }),
        el('td', { class: 'num', text: signed(r[6], 3) })
      ]));
    });
    table.appendChild(body);
    wrap.appendChild(table);
    return wrap;
  }

  function readoutTable(readouts) {
    var wrap = el('div', { class: 'table-wrap' });
    var table = el('table', { class: 'dt' }, [
      el('caption', { text: 'Readout genes chosen for this run' }),
      el('thead', {}, el('tr', {}, [
        el('th', { scope: 'col', class: 'plain', text: 'Gene' }),
        el('th', { scope: 'col', class: 'plain', text: 'Status' }),
        el('th', { scope: 'col', class: 'plain num', text: 'Mean LFC' }),
        el('th', { scope: 'col', class: 'plain num', text: 'SD LFC' }),
        el('th', { scope: 'col', class: 'plain num', text: 'Mean residual' }),
        el('th', { scope: 'col', class: 'plain num', text: 't' }),
        el('th', { scope: 'col', class: 'plain num', text: 'z' }),
        el('th', { scope: 'col', class: 'plain num', text: 'Up freq' }),
        el('th', { scope: 'col', class: 'plain num', text: 'Down freq' })
      ]))
    ]);
    var body = el('tbody');
    readouts.forEach(function (r) {
      var dir = toNum(r.mean_residual);
      var status = r.baseline_only
        ? el('span', { class: 'badge badge-baseline', text: 'baseline only' })
        : el('span', { class: dir > 0 ? 'dir-up' : dir < 0 ? 'dir-down' : null, text: dir > 0 ? '+ up' : dir < 0 ? '− down' : 'no change' });
      body.appendChild(el('tr', {}, [
        el('td', { class: 'mono', text: String(r.gene) }),
        el('td', {}, status),
        el('td', { class: 'num', text: signed(r.mean_lfc, 3) }),
        el('td', { class: 'num', text: fmt(r.sd_lfc, 3) }),
        el('td', { class: 'num', text: signed(r.mean_residual, 3) }),
        el('td', { class: 'num', text: fmt(r.t, 2) }),
        el('td', { class: 'num', text: signed(r.z, 2) }),
        el('td', { class: 'num', text: fmt(r.frac_up, 2) }),
        el('td', { class: 'num', text: fmt(r.frac_down, 2) })
      ]));
    });
    table.appendChild(body);
    wrap.appendChild(table);
    return wrap;
  }

  /* ---------------- heatmap ---------------- */

  function divergingColor(v, maxAbs) {
    var t = Math.max(-1, Math.min(1, v / maxAbs));
    var a = Math.abs(t);
    var target = t < 0 ? [0, 114, 178] : [213, 94, 0];
    var mid = [246, 246, 246];
    return 'rgb(' + Math.round(mid[0] + (target[0] - mid[0]) * a) + ',' +
      Math.round(mid[1] + (target[1] - mid[1]) * a) + ',' +
      Math.round(mid[2] + (target[2] - mid[2]) * a) + ')';
  }

  function robustMax(values) {
    var sample = [];
    var stride = Math.max(1, Math.round(values.length * (values[0] ? values[0].length : 1) / 40000));
    var seen = 0;
    for (var r = 0; r < values.length; r++) {
      var row = values[r];
      if (!row) continue;
      for (var c = 0; c < row.length; c++) {
        if (seen++ % stride) continue;
        var a = Math.abs(toNum(row[c]));
        if (isFinite(a)) sample.push(a);
      }
    }
    if (!sample.length) return 1;
    sample.sort(function (a, b) { return a - b; });
    var m = sample[Math.min(sample.length - 1, Math.floor(sample.length * 0.98))];
    return m > 0 ? m : 1;
  }

  function renderHeatmapPage() {
    var hm = window.CG_HEATMAP;
    if (!hm || !Array.isArray(hm.values) || !Array.isArray(hm.genes) || !Array.isArray(hm.predictions)) {
      return loadErrorPanel(fileFor('heatmap'));
    }

    var genes = hm.genes.map(String);
    var allPredictions = hm.predictions.map(String);
    var maxAbs = robustMax(hm.values);

    var frag = document.createDocumentFragment();
    add(frag, heading('Screen heatmap', 'Mean residual for every prediction (rows) across ' + genes.length + ' genes (columns).'));
    frag.appendChild(note(RESIDUAL_NOTE, 'What is plotted.'));

    var cellW = Math.max(2, Math.min(20, Math.floor(1100 / Math.max(1, genes.length))));
    var cellH = Math.max(2, Math.min(20, Math.floor(700 / Math.max(1, allPredictions.length))));
    var gutterL = cellH >= 9 ? 190 : 12;
    var gutterT = cellW >= 8 ? 110 : 12;
    var maxRows = Math.floor((MAX_CANVAS_PX - gutterT) / cellH);
    var nRows = Math.min(allPredictions.length, maxRows);
    var nCols = Math.min(genes.length, Math.floor((MAX_CANVAS_PX - gutterL) / cellW));

    if (nRows < allPredictions.length || nCols < genes.length) {
      frag.appendChild(el('p', { class: 'panel warn', text: 'This heatmap is larger than one canvas can draw. Showing the first ' + nRows + ' of ' + allPredictions.length + ' predictions and the first ' + nCols + ' of ' + genes.length + ' genes. Use the perturbations table for the full set.' }));
    }

    var width = gutterL + nCols * cellW + 8;
    var height = gutterT + nRows * cellH + 8;
    var dpr = Math.min(2, window.devicePixelRatio || 1);

    var base = el('canvas', {
      class: 'hm-base', tabindex: '0', role: 'img',
      'aria-label': 'Heatmap of mean residual for ' + nRows + ' predictions across ' + nCols +
        ' genes. Use the arrow keys to move between cells; the selected cell and its whole row are listed in the table below.'
    });
    var over = el('canvas', { class: 'hm-over', 'aria-hidden': 'true' });
    [base, over].forEach(function (c) {
      c.width = Math.round(width * dpr);
      c.height = Math.round(height * dpr);
      c.style.width = width + 'px';
      c.style.height = height + 'px';
    });

    var tip = el('div', { class: 'hm-tip', hidden: true });
    var wrap = el('div', { class: 'hm-wrap' }, [base, over, tip]);
    var scroll = el('div', { class: 'hm-scroll' }, wrap);

    var ctx = base.getContext('2d');
    ctx.scale(dpr, dpr);
    ctx.textBaseline = 'middle';
    ctx.font = '10px ui-monospace, Menlo, Consolas, monospace';
    var labelColor = getComputedStyle(document.body).color;

    for (var r = 0; r < nRows; r++) {
      var row = hm.values[r] || [];
      for (var c = 0; c < nCols; c++) {
        var v = toNum(row[c]);
        ctx.fillStyle = isFinite(v) ? divergingColor(v, maxAbs) : 'rgba(128,128,128,0.25)';
        ctx.fillRect(gutterL + c * cellW, gutterT + r * cellH, cellW, cellH);
      }
    }
    ctx.fillStyle = labelColor;
    if (gutterL > 12) {
      ctx.textAlign = 'right';
      for (var lr = 0; lr < nRows; lr++) {
        ctx.fillText(truncLabel(allPredictions[lr], 26), gutterL - 6, gutterT + lr * cellH + cellH / 2);
      }
    }
    if (gutterT > 12) {
      ctx.textAlign = 'left';
      for (var lc = 0; lc < nCols; lc++) {
        ctx.save();
        ctx.translate(gutterL + lc * cellW + cellW / 2 + 3, gutterT - 6);
        ctx.rotate(-Math.PI / 2);
        ctx.fillText(truncLabel(genes[lc], 14), 0, 0);
        ctx.restore();
      }
    }

    var octx = over.getContext('2d');
    octx.scale(dpr, dpr);
    var cursor = { r: 0, c: 0 };

    var detailLine = el('p', { class: 'count', role: 'status', 'aria-live': 'polite' });
    var rowTableHost = el('div', {});

    function drawCursor() {
      octx.clearRect(0, 0, width, height);
      octx.strokeStyle = labelColor;
      octx.lineWidth = 2;
      octx.strokeRect(gutterL + cursor.c * cellW - 1, gutterT + cursor.r * cellH - 1, cellW + 2, cellH + 2);
      octx.lineWidth = 1;
      octx.globalAlpha = 0.35;
      octx.strokeRect(gutterL - 1, gutterT + cursor.r * cellH - 1, nCols * cellW + 2, cellH + 2);
      octx.globalAlpha = 1;
    }

    function describe() {
      var v = toNum((hm.values[cursor.r] || [])[cursor.c]);
      var dir = v > 0 ? '+ up' : v < 0 ? '− down' : 'no change';
      detailLine.textContent = allPredictions[cursor.r] + ' · ' + genes[cursor.c] + ' · residual ' + signed(v, 3) + ' (' + dir + ')';
      picker.value = String(cursor.r);
      clear(rowTableHost);
      rowTableHost.appendChild(rowValuesTable(cursor.r));
    }

    function rowValuesTable(rowIdx) {
      var vals = hm.values[rowIdx] || [];
      var rows = [];
      for (var i = 0; i < nCols; i++) {
        var v = toNum(vals[i]);
        rows.push([genes[i], v > 0 ? '+' : v < 0 ? '−' : '0', v]);
      }
      var wrapEl = el('div', { class: 'table-wrap' });
      var table = el('table', { class: 'dt' }, [
        el('caption', { text: 'Values for the selected row: ' + allPredictions[rowIdx] }),
        el('thead', {}, el('tr', {}, [
          el('th', { scope: 'col', class: 'plain', text: 'Gene' }),
          el('th', { scope: 'col', class: 'plain', text: 'Dir' }),
          el('th', { scope: 'col', class: 'plain num', text: 'Mean residual' })
        ]))
      ]);
      var body = el('tbody');
      rows.forEach(function (rw) {
        body.appendChild(el('tr', {}, [
          el('td', { class: 'mono', text: rw[0] }),
          el('td', { class: rw[1] === '+' ? 'dir-up' : rw[1] === '−' ? 'dir-down' : null, text: rw[1] }),
          el('td', { class: 'num', text: signed(rw[2], 3) })
        ]));
      });
      table.appendChild(body);
      wrapEl.appendChild(table);
      return wrapEl;
    }

    function cellAt(ev) {
      var rect = base.getBoundingClientRect();
      var x = ev.clientX - rect.left - gutterL;
      var y = ev.clientY - rect.top - gutterT;
      var c = Math.floor(x / cellW), r = Math.floor(y / cellH);
      if (r < 0 || c < 0 || r >= nRows || c >= nCols) return null;
      return { r: r, c: c };
    }

    base.addEventListener('mousemove', function (ev) {
      var cell = cellAt(ev);
      if (!cell) { tip.hidden = true; return; }
      var v = toNum((hm.values[cell.r] || [])[cell.c]);
      clear(tip);
      add(tip, [allPredictions[cell.r], el('br'), genes[cell.c] + '  ' + signed(v, 3)]);
      tip.hidden = false;
      tip.style.left = Math.min(width - 10, gutterL + cell.c * cellW + cellW + 8) + 'px';
      tip.style.top = (gutterT + cell.r * cellH - 6) + 'px';
    });
    base.addEventListener('mouseleave', function () { tip.hidden = true; });
    base.addEventListener('click', function (ev) {
      var cell = cellAt(ev);
      if (!cell) return;
      cursor = cell;
      base.focus();
      drawCursor();
      describe();
    });
    base.addEventListener('keydown', function (ev) {
      var moved = true;
      if (ev.key === 'ArrowDown') cursor.r = Math.min(nRows - 1, cursor.r + 1);
      else if (ev.key === 'ArrowUp') cursor.r = Math.max(0, cursor.r - 1);
      else if (ev.key === 'ArrowRight') cursor.c = Math.min(nCols - 1, cursor.c + 1);
      else if (ev.key === 'ArrowLeft') cursor.c = Math.max(0, cursor.c - 1);
      else if (ev.key === 'Home') cursor.c = 0;
      else if (ev.key === 'End') cursor.c = nCols - 1;
      else if (ev.key === 'Enter') {
        var t = getTable();
        if (t && t.index[allPredictions[cursor.r]] !== undefined) {
          ev.preventDefault();
          go('#/p/' + encodeURIComponent(allPredictions[cursor.r]));
        }
        return;
      } else moved = false;
      if (!moved) return;
      ev.preventDefault();
      drawCursor();
      describe();
    });

    var picker = el('select', {
      id: 'hm-row', onchange: function () { cursor = { r: Number(this.value), c: cursor.c }; drawCursor(); describe(); }
    });
    for (var pi = 0; pi < nRows; pi++) picker.appendChild(el('option', { value: pi, text: allPredictions[pi] }));

    frag.appendChild(el('div', { class: 'toolbar' }, [
      el('div', { class: 'field' }, [el('label', { for: 'hm-row', text: 'Selected prediction' }), picker]),
      el('div', { class: 'field' }, [
        el('span', { class: 'legend' }, [
          el('span', { text: signed(-maxAbs, 2) }),
          el('span', { class: 'scale-bar', 'aria-hidden': 'true', style: 'background:linear-gradient(to right,' + divergingColor(-maxAbs, maxAbs) + ',' + divergingColor(0, maxAbs) + ',' + divergingColor(maxAbs, maxAbs) + ')' }),
          el('span', { text: signed(maxAbs, 2) }),
          el('span', { text: 'blue − down, orange + up (98th percentile of |residual|)' })
        ])
      ])
    ]));
    frag.appendChild(scroll);
    frag.appendChild(detailLine);
    frag.appendChild(el('p', { class: 'note', text: 'Keyboard: Tab to the heatmap, then arrow keys to move, Home and End to jump across genes, Enter to open the selected prediction. The selected row is also listed as a table below.' }));
    frag.appendChild(rowTableHost);

    drawCursor();
    describe();
    return frag;
  }

  function truncLabel(s, max) {
    s = String(s);
    return s.length > max ? s.slice(0, max - 1) + '…' : s;
  }

  /* ---------------- control QC ---------------- */

  function renderControlsPage() {
    var data = window.CG_CONTROLS;
    if (!data || !Array.isArray(data.rows)) return loadErrorPanel(fileFor('controls'));
    var cols = normColumns(data.columns, data.rows);
    var frag = document.createDocumentFragment();
    add(frag, heading('Control profile QC',
      'One row per control profile built from the uploaded single-cell data. Check these before spending GPU time on predictions.'));
    frag.appendChild(note('Gene coverage is the fraction of the decoder’s gene list found in the input. A profile with low coverage, or one built for a different decoder, cannot be used in a predict run with this decoder: renormalising across decoders is out of scope.', 'What to check.'));
    frag.appendChild(sortableTable(cols, data.rows, data.rows.length + ' control profiles'));
    return frag;
  }

  /* ---------------- methods ---------------- */

  function renderMethodsPage() {
    var frag = document.createDocumentFragment();
    add(frag, heading('Methods and caveats', 'How these predictions were produced, what they do and do not mean, and what else this dataset contains.'));

    frag.appendChild(el('div', { class: 'panel warn' }, [
      el('h2', { text: 'Research-use notice', style: 'margin-top:0' }),
      el('p', { text: 'Research use only. CellGemma outputs are computational hypotheses requiring laboratory validation; not for clinical diagnosis, patient care or medical decisions. This pipeline runs CellGemma, a model developed and released by Google DeepMind under the Apache License 2.0. "CellGemma" and "Gemma" are marks of Google LLC, used here only to identify the model this pipeline runs. This pipeline is not a Google product. Cirro is not affiliated with, endorsed by, or sponsored by Google.' })
    ]));

    frag.appendChild(el('h2', { text: 'What the model does' }));
    frag.appendChild(el('p', { text: 'CellGemma is given a control profile (pseudobulked, log1p-normalised expression of unperturbed human cells) and a text description of a perturbation. It generates a ranked list of differentially expressed genes, signed + for up and - for down, earliest meaning largest change. A small per-dataset decoder then turns that ranked list into expression values, using the control profile as the baseline.' }));

    frag.appendChild(el('h2', { text: 'Residual, mean shift and total LFC' }));
    frag.appendChild(el('p', { text: RESIDUAL_NOTE }));
    frag.appendChild(el('p', { text: 'The bounded residual is exactly zero for genes the model did not call, so total LFC and predicted expression for an uncalled gene are fully determined by the control profile and the decoder mean shift. That is what the "baseline only" badge marks on the readout panel.' }));

    frag.appendChild(el('h2', { text: 'Replicates and the SD' }));
    frag.appendChild(el('p', { text: SD_NOTE }));
    frag.appendChild(el('p', { text: 'Generation is sampled at a temperature above zero, so each replicate is a different draw from the model. Top-50 Jaccard across replicates is the practical stability measure: a low value means the ranking for that perturbation should not be trusted.' }));

    frag.appendChild(el('h2', { text: 'Limits' }));
    var limits = el('ul');
    [
      'Human cells only.',
      'Inputs and outputs are pseudobulk: these are average responses, not cell-to-cell variation.',
      'The decoder has to match the assay context. Predictions decoded with the wrong context are in the wrong units.',
      'Gene lists differ between decoders and are not interchangeable.',
      'With a token cap in place most gene lists are truncated by design; truncation is a cap, not an error.',
      'No independent benchmarks of this model exist yet; the published accuracy numbers are the model authors’ own.'
    ].forEach(function (s) { limits.appendChild(el('li', { text: s })); });
    frag.appendChild(limits);

    frag.appendChild(el('h2', { text: 'Citation' }));
    frag.appendChild(el('ul', {}, [
      el('li', { text: 'Wang, Mahmoudieh et al. "Predicting Transcriptional Responses to Diverse Perturbations with CellGemma." Google DeepMind technical report, 2026-12-01.' }),
      el('li', { text: 'Szklarczyk et al., Nucleic Acids Research 51(D1):D638-D646 (2023), string-db.org, CC BY 4.0. Google DeepMind transformed STRING’s interaction records into the sentences the prompts use; the STRING release used is not disclosed. Credit as a data source does not imply endorsement by the STRING Consortium.' }),
      el('li', { text: 'The source dataset behind the decoder used in this run' + (summary.decoder ? ' (' + summary.decoder + ').' : '.') })
    ]));

    if (summary.provenance && typeof summary.provenance === 'object') {
      frag.appendChild(el('h2', { text: 'Run provenance' }));
      frag.appendChild(kvList(summary.provenance));
    }

    frag.appendChild(el('h2', { text: 'Files in this dataset' }));
    frag.appendChild(fileList());

    frag.appendChild(el('h2', { text: 'About this viewer' }));
    frag.appendChild(el('p', { text: 'This page is a static site shipped inside the output dataset. It makes no API calls and holds no credentials; everything shown is read from JavaScript data files beside it. The Cirro Web Viewer sandbox blocks downloads, pop-ups and new tabs, which is why file paths above are plain text rather than links.' }));
    frag.appendChild(el('p', { text: RENEW_HINT }));
    return frag;
  }

  /* ---------------- router ---------------- */

  function parseRoute() {
    var hash = location.hash || '#/';
    var path = hash.replace(/^#\/?/, '');
    if (path === '' ) return { page: 'overview' };
    if (path.indexOf('p/') === 0) return { page: 'detail', id: decodeURIComponent(path.slice(2)) };
    var known = ['table', 'heatmap', 'controls', 'methods'];
    if (known.indexOf(path) >= 0) return { page: path };
    return { page: 'overview' };
  }

  function go(hash) {
    if (location.hash === hash) render();
    else location.hash = hash;
  }

  function buildNav(active) {
    clear(navEl);
    NAV.forEach(function (item) {
      if (!pageDeclared(item.id)) return;
      navEl.appendChild(el('a', {
        href: item.route,
        text: item.label,
        'aria-current': (item.id === active || (item.id === 'table' && active === 'detail')) ? 'page' : null
      }));
    });
  }

  function focusHeading(scope) {
    var h = (scope || view).querySelector('h1');
    if (h) h.focus();
  }

  function render() {
    routeToken++;
    var route = parseRoute();
    var page = route.page;

    if (page !== 'overview' && page !== 'methods' && !pageDeclared(page === 'detail' ? 'table' : page)) {
      page = 'overview';
      route = { page: 'overview' };
    }

    buildNav(page);
    clear(view);

    var body;
    if (page === 'table') body = renderTablePage();
    else if (page === 'detail') body = renderDetailPage(route.id);
    else if (page === 'heatmap') body = renderHeatmapPage();
    else if (page === 'controls') body = renderControlsPage();
    else if (page === 'methods') body = renderMethodsPage();
    else body = renderOverview();

    view.appendChild(body);
    announcePage();
    if (!firstRender) focusHeading();
    firstRender = false;
  }

  function announcePage() {
    var title = view.querySelector('h1');
    var name = title ? title.textContent : 'CellGemma Explorer';
    document.title = name + ' — CellGemma Explorer';
    announceEl.textContent = name;
  }

  /* ---------------- boot ---------------- */

  if (!summary) {
    clear(view);
    view.appendChild(el('div', { class: 'panel error' }, [
      el('h1', { tabindex: '-1', text: 'The run summary did not load' }),
      el('p', {}, ['This viewer reads ', el('code', { text: DATA_BASE + 'summary.js' }), ', and that file did not load.']),
      el('p', { text: RENEW_HINT }),
      el('p', { text: 'If reloading does not help, the dataset is missing its explorer data files and the run should be reported to whoever maintains the pipeline.' })
    ]));
  } else {
    var runLabel = [summary.run_name, summary.mode, summary.generated_utc].filter(Boolean).join(' · ');
    document.getElementById('brand-run').textContent = runLabel;
    window.addEventListener('hashchange', render);
    render();
  }
})();
