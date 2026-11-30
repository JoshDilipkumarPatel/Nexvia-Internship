import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from recommender.service.app import app

APP_JS_PATH = Path(__file__).resolve().parents[1] / "web" / "app.js"


def test_living_canvas_html_css_js_contracts():
    client = TestClient(app)

    html_resp = client.get("/")
    assert html_resp.status_code == 200
    html = html_resp.text
    assert '<p class="eyebrow">Two stage recommendation engine</p>' in html
    assert 'id="ambient-backdrop"' in html
    assert 'id="session-memory-status"' in html
    assert "/static/styles.css" in html
    assert "/static/app.js" in html

    css_resp = client.get("/static/styles.css")
    assert css_resp.status_code == 200
    css = css_resp.text
    for token in (
        "scale(1.18)",
        "translateY(-8px)",
        "cubic-bezier(0.16, 1, 0.3, 1)",
        "--card-glow",
        "@keyframes slateCascadeIn",
        "24px",
        "blur(12px)",
        "blur(0px)",
        "45ms",
        "backwards",
        "isolation",
        "transform-origin",
        "will-change",
        "backface-visibility",
        "overflow-x:clip",
        "#ambient-backdrop",
        "@media (prefers-reduced-motion: reduce)",
    ):
        assert token in css, f"Missing expected CSS token: {token}"

    js_resp = client.get("/static/app.js")
    assert js_resp.status_code == 200
    js = js_resp.text
    assert "innerHTML" not in js, "web/app.js should not use innerHTML"
    assert "document.createElement" in js
    assert "textContent" in js
    assert "replaceChildren" in js
    assert "GENRE_PALETTE" in js
    assert "recent_clicks" in js


def test_app_js_runtime_dom_behavior_via_node():
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node runtime not installed")

    harness = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

class FakeClassList {
  constructor(el) { this.el = el; this.set = new Set(); }
  add(...names) { names.forEach((n) => this.set.add(n)); }
  remove(...names) { names.forEach((n) => this.set.delete(n)); }
  toggle(name, force) {
    if (force === undefined) {
      if (this.set.has(name)) { this.set.delete(name); return false; }
      this.set.add(name); return true;
    }
    if (force) this.set.add(name); else this.set.delete(name);
    return Boolean(force);
  }
  contains(name) { return this.set.has(name); }
}

class FakeStyle {
  constructor() { this.map = {}; }
  setProperty(k, v) { this.map[k] = String(v); }
  getPropertyValue(k) { return this.map[k] || ''; }
}

class FakeElement {
  constructor(tagName = 'div', id = null) {
    this.tagName = tagName.toUpperCase();
    this.nodeName = this.tagName;
    this.nodeType = 1;
    this.id = id;
    this.children = [];
    this.childNodes = [];
    this.parentNode = null;
    this.attributes = {};
    this.dataset = {};
    this.listeners = {};
    this.style = new FakeStyle();
    this.classList = new FakeClassList(this);
    this._className = '';
    this._textContent = '';
    this.hidden = false;
    this.value = '';
  }
  set className(val) {
    this._className = String(val);
    this.classList.set = new Set(this._className.split(/\s+/).filter(Boolean));
  }
  get className() { return Array.from(this.classList.set).join(' '); }
  set textContent(val) {
    this._textContent = String(val);
    this.children = [];
    this.childNodes = [{ nodeType: 3, textContent: this._textContent }];
  }
  get textContent() {
    if (this.children.length === 0) return this._textContent;
    return this.children.map((c) => c.textContent || '').join('');
  }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  getAttribute(k) { return this.attributes[k] ?? null; }
  append(...nodes) {
    nodes.forEach((n) => {
      if (!n) return;
      n.parentNode = this;
      this.childNodes.push(n);
      if (n.nodeType === 1) this.children.push(n);
    });
  }
  appendChild(n) { this.append(n); return n; }
  replaceChildren(...nodes) {
    this.children = [];
    this.childNodes = [];
    const expand = (node) => {
      if (node && node._isFragment) {
        node.children.forEach(expand);
        return;
      }
      this.append(node);
    };
    nodes.forEach(expand);
  }
  contains(target) {
    if (!target) return false;
    if (target === this) return true;
    return this.children.some((c) => c.contains(target));
  }
  addEventListener(type, fn) {
    if (!this.listeners[type]) this.listeners[type] = [];
    this.listeners[type].push(fn);
  }
  dispatch(type, eventObj = {}) {
    const ev = { preventDefault() {}, target: this, relatedTarget: null, ...eventObj };
    (this.listeners[type] || []).forEach((fn) => fn(ev));
  }
  querySelectorAll(sel) {
    if (sel.startsWith('.')) {
      const cls = sel.slice(1);
      const out = [];
      const walk = (el) => {
        el.children.forEach((c) => {
          if (c.classList.contains(cls)) out.push(c);
          walk(c);
        });
      };
      walk(this);
      return out;
    }
    return [];
  }
}

const byId = {
  'recommendation-form': new FakeElement('form', 'recommendation-form'),
  'results-list': new FakeElement('ol', 'results-list'),
  'results-title': new FakeElement('h3', 'results-title'),
  'results-copy': new FakeElement('p', 'results-copy'),
  'source-badge': new FakeElement('span', 'source-badge'),
  'form-error': new FakeElement('p', 'form-error'),
  'ambient-backdrop': new FakeElement('div', 'ambient-backdrop'),
  'session-memory-status': new FakeElement('p', 'session-memory-status'),
  'mobile-menu': new FakeElement('div', 'mobile-menu'),
  'tagline-reveal': new FakeElement('p', 'tagline-reveal'),
};

byId['recommendation-form'].userId = { value: '1' };
byId['recommendation-form'].categories = { value: '' };
byId['recommendation-form'].variant = { value: 'control' };
byId['tagline-reveal'].childNodes = [
  { nodeType: 3, textContent: 'A short list.' },
  { nodeType: 1, nodeName: 'BR' },
  { nodeType: 3, textContent: 'Measurable.' },
];
const toggleEl = new FakeElement('button');

const fetchCalls = [];
let nextRecPayload = {
  request_id: 'req_1',
  user_id: '1',
  model_version: 'v1',
  variant: 'control',
  ranker_status: 'promoted',
  source: 'model',
  fallback_used: false,
  items: [],
};

const context = {
  Node: { TEXT_NODE: 3 },
  URLSearchParams,
  encodeURIComponent,
  IntersectionObserver: class { observe() {} unobserve() {} },
  setTimeout,
  document: {
    querySelector(sel) {
      if (sel.startsWith('#')) return byId[sel.slice(1)] || null;
      if (sel === '.menu-toggle') return toggleEl;
      return null;
    },
    querySelectorAll() { return []; },
    createElement(tag) { return new FakeElement(tag); },
    createTextNode(text) { return { nodeType: 3, textContent: String(text) }; },
    createDocumentFragment() {
      return {
        _isFragment: true,
        children: [],
        appendChild(n) { this.children.push(n); },
      };
    },
  },
  fetch(url, opts = {}) {
    fetchCalls.push({ url, opts });
    if (url.startsWith('/v1/events/')) {
      return new Promise(() => {}); // unresolved promise proves UI does not block on telemetry
    }
    return Promise.resolve({
      ok: true,
      json: async () => nextRecPayload,
    });
  },
};

const code = fs.readFileSync(process.argv[1], 'utf8');
const vmCtx = vm.createContext(context);
vm.runInContext(code, vmCtx);
const GENRE_PALETTE = vm.runInContext('GENRE_PALETTE', vmCtx);

// 1. Genre mapping + fallback
assert.strictEqual(context.resolveItemGenre({ item_id: '1' }), 'Action');
assert.strictEqual(context.resolveItemGenre({ item_id: '61' }), 'Comedy');
assert.strictEqual(context.resolveItemGenre({ item_id: '121' }), 'Drama');
assert.strictEqual(context.resolveItemGenre({ item_id: '181' }), 'Sci-Fi');
assert.strictEqual(context.resolveItemGenre({ item_id: '241' }), 'Thriller');
assert.strictEqual(context.resolveItemGenre({ item_id: '9999' }), 'Unknown');
assert.strictEqual(context.getGenrePalette('Unknown'), GENRE_PALETTE.default);

// 2. Empty slate renders gracefully and skips telemetry
context.showResults({ ...nextRecPayload, items: [] });
assert.strictEqual(byId['results-list'].children.length, 1);
assert.strictEqual(byId['results-list'].children[0].className, 'empty-slate');
assert.strictEqual(fetchCalls.length, 0);

// 3. XSS payload rendering & hover backdrop updates + 5-click session memory
const items = [
  { item_id: '<img src=x onerror=alert(1)>', score: 0.99 },
  { item_id: '1', score: 0.91 },
  { item_id: '62', score: 0.88 },
  { item_id: '123', score: 0.85 },
  { item_id: '184', score: 0.82 },
  { item_id: '245', score: 0.80 },
];
context.showResults({ ...nextRecPayload, items });
assert.strictEqual(byId['results-list'].children.length, 6);
const xssCard = byId['results-list'].children[0];
assert.strictEqual(xssCard.children[1].textContent, 'Movie <img src=x onerror=alert(1)>');
assert.strictEqual(xssCard.style.animationDelay, '0ms');
assert.strictEqual(byId['results-list'].children[2].style.animationDelay, '90ms');

// Hover Drama card (index 3, id 123) and leave
const dramaCard = byId['results-list'].children[3];
dramaCard.dispatch('mouseenter');
assert.strictEqual(byId['ambient-backdrop'].dataset.genre, 'drama');
dramaCard.dispatch('mouseleave');
assert.strictEqual(byId['ambient-backdrop'].dataset.genre, undefined);

// Click all 6 cards synchronously; verify non-blocking optimistic UI + cap at 5
byId['results-list'].children.forEach((card) => {
  const btn = card.children[4];
  btn.dispatch('click');
  assert.strictEqual(card.classList.contains('is-clicked'), true);
  assert.strictEqual(btn.textContent, 'Clicked');
});

// Submit form and verify recent_clicks contains last 5 clicks only
(async () => {
  fetchCalls.length = 0;
  byId['recommendation-form'].dispatch('submit');
  await new Promise((r) => setTimeout(r, 10));
  assert.strictEqual(fetchCalls[0].url, '/v1/recommendations/1?limit=10&variant=control&recent_clicks=1%2C62%2C123%2C184%2C245');

  // Switch userId -> isolated session clicks
  fetchCalls.length = 0;
  byId['recommendation-form'].userId.value = '9999';
  byId['recommendation-form'].dispatch('submit');
  await new Promise((r) => setTimeout(r, 10));
  assert.strictEqual(fetchCalls[0].url, '/v1/recommendations/9999?limit=10&variant=control');
  console.log(JSON.stringify({ ok: true }));
})().catch((err) => { console.error(err); process.exit(1); });
"""
    proc = subprocess.run(
        [node_bin, "-e", harness, str(APP_JS_PATH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node harness failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    parsed = json.loads(proc.stdout.strip())
    assert parsed["ok"] is True
