const form = document.querySelector('#recommendation-form');
const list = document.querySelector('#results-list');
const title = document.querySelector('#results-title');
const copy = document.querySelector('#results-copy');
const badge = document.querySelector('#source-badge');
const error = document.querySelector('#form-error');
const announcement = document.querySelector('#results-announcement');
const ambientBackdrop = document.querySelector('#ambient-backdrop');
const sessionMemoryStatus = document.querySelector('#session-memory-status');
const livePipeline = document.querySelector('#live-pipeline');
const pipelineLabel = document.querySelector('#pipeline-label');
const pipelineResult = document.querySelector('#pipeline-result');

const GENRE_PALETTE = {
  Action: 'action', Comedy: 'comedy', Drama: 'drama', 'Sci-Fi': 'sci-fi', Thriller: 'thriller', default: 'default',
};

const sessionClicks = new Map();
let stageTimers = [];

function resolveItemGenre(item) {
  const itemId = Number.parseInt(item.item_id, 10);
  if (!Number.isInteger(itemId) || itemId < 1 || itemId > 300) return 'Unknown';
  return ['Action', 'Comedy', 'Drama', 'Sci-Fi', 'Thriller'][Math.floor((itemId - 1) / 60)];
}

function getGenrePalette(genre) { return GENRE_PALETTE[genre] || GENRE_PALETTE.default; }

function clearStageTimers() {
  if (typeof clearTimeout === 'function') stageTimers.forEach((timer) => clearTimeout(timer));
  stageTimers = [];
}

function setPipelineStage(stage, detail = '') {
  if (livePipeline) livePipeline.dataset.stage = stage;
  if (detail && pipelineLabel) pipelineLabel.textContent = detail;
  document.querySelectorAll('[data-stage-step]').forEach((step) => {
    const isCurrent = step.dataset.stageStep === stage;
    const order = ['retrieve', 'rank', 'diversify'];
    const isComplete = stage === 'ready' || order.indexOf(step.dataset.stageStep) < order.indexOf(stage);
    step.classList.toggle('is-active', isCurrent);
    step.classList.toggle('is-complete', isComplete);
  });
}

function createTextElement(tagName, className, text) {
  const element = document.createElement(tagName);
  element.className = className;
  element.textContent = text;
  return element;
}

function announce(message) { if (announcement) announcement.textContent = message; }

function showLoading() {
  clearStageTimers();
  title.textContent = 'Retrieving candidates';
  copy.textContent = 'Searching the candidate space before the final list is prepared.';
  badge.className = 'source-badge';
  badge.textContent = 'Working';
  announce('Retrieving recommendation candidates.');
  setPipelineStage('retrieve', 'Retrieving candidates');
  const fragment = document.createDocumentFragment();
  Array.from({ length: 5 }).forEach(() => {
    const skeleton = document.createElement('li');
    skeleton.className = 'skeleton';
    skeleton.setAttribute('aria-hidden', 'true');
    fragment.appendChild(skeleton);
  });
  list.replaceChildren(fragment);
  stageTimers = [
    setTimeout(() => { title.textContent = 'Ranking the shortlist'; copy.textContent = 'Evaluating the retrieved candidates against the selected ranking path.'; setPipelineStage('rank', 'Ranking candidates'); }, 90),
    setTimeout(() => { title.textContent = 'Preparing the final list'; copy.textContent = 'Finalizing the ordered recommendations for this request.'; setPipelineStage('diversify', 'Preparing the list'); }, 180),
  ];
}

function setSessionMemoryStatus(userId) {
  if (!sessionMemoryStatus) return;
  const clicks = sessionClicks.get(String(userId)) || [];
  sessionMemoryStatus.textContent = clicks.length
    ? `${clicks.length} session signal${clicks.length === 1 ? '' : 's'} saved — run again to let the slate adapt.`
    : 'Choose a title to teach the next request about this session.';
}

function updateAmbient(genre) { if (ambientBackdrop) ambientBackdrop.dataset.genre = getGenrePalette(genre); }
function clearAmbient() { if (ambientBackdrop) delete ambientBackdrop.dataset.genre; }

function rememberClick(userId, itemId) {
  const key = String(userId);
  const next = (sessionClicks.get(key) || []).filter((saved) => saved !== String(itemId));
  next.push(String(itemId));
  sessionClicks.set(key, next.slice(-5));
  setSessionMemoryStatus(key);
}

function renderRecommendation(item, index, payload) {
  const genre = resolveItemGenre(item);
  const card = document.createElement('li');
  card.className = 'result-item';
  card.style.animationDelay = `${index * 45}ms`;
  const rank = createTextElement('span', 'result-rank', String(index + 1).padStart(2, '0'));
  const name = createTextElement('strong', '', `Movie ${item.item_id}`);
  const genreLabel = createTextElement('span', 'result-genre', genre);
  const score = createTextElement('span', 'result-score', `score ${item.score.toFixed(3)}`);
  const action = createTextElement('button', 'result-action', 'Choose');
  action.type = 'button';
  action.setAttribute('aria-label', `Choose Movie ${item.item_id}`);
  card.append(rank, name, genreLabel, score, action);
  card.addEventListener('mouseenter', () => updateAmbient(genre));
  card.addEventListener('mouseleave', clearAmbient);
  action.addEventListener('click', () => {
    if (card.classList.contains('is-clicked')) return;
    card.classList.add('is-clicked');
    action.textContent = 'Clicked';
    rememberClick(payload.user_id, item.item_id);
    recordEvent('click', payload, item.item_id);
  });
  return card;
}

function showResults(payload) {
  clearStageTimers();
  const fallback = payload.source !== 'model';
  const resultCount = payload.items.length;
  title.textContent = fallback ? 'Fallback recommendations' : 'Your ranked slate is ready';
  copy.textContent = fallback
    ? 'No model history was available, so the system selected a safe popularity path you can now refine.'
    : `${resultCount} candidates made the final ${payload.variant} ranking path. Choose a title to create a fresh session signal.`;
  badge.className = `source-badge ${fallback ? 'fallback' : 'model'}`;
  badge.textContent = fallback ? 'Fallback' : 'Model';
  announce(fallback ? `${resultCount} fallback recommendations are ready.` : `${resultCount} ranked recommendations are ready.`);
  setPipelineStage('ready', `For user ${payload.user_id}`);
  if (pipelineResult) pipelineResult.textContent = `${resultCount} ranked items`;
  setSessionMemoryStatus(payload.user_id);
  if (!resultCount) {
    list.replaceChildren(createTextElement('li', 'empty-slate', 'No recommendations were returned. Change a preference or try another demo user.'));
    return;
  }
  const fragment = document.createDocumentFragment();
  payload.items.forEach((item, index) => fragment.appendChild(renderRecommendation(item, index, payload)));
  list.replaceChildren(fragment);
  payload.items.forEach((item) => recordEvent('exposure', payload, item.item_id));
}

async function recordEvent(eventType, payload, itemId) {
  try {
    await fetch(`/v1/events/${eventType}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ request_id: payload.request_id, user_id: payload.user_id, item_id: String(itemId), variant: payload.variant, event_type: eventType }) });
  } catch { /* Telemetry must never interrupt the response. */ }
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const userId = form.userId.value.trim();
  const categories = form.categories.value.trim();
  const variant = form.variant.value;
  error.hidden = true;
  if (!userId) { error.textContent = 'Enter a user ID before requesting recommendations.'; error.hidden = false; return; }
  showLoading();
  const params = new URLSearchParams({ limit: '10', variant });
  if (categories) params.set('categories', categories);
  const recentClicks = sessionClicks.get(userId);
  if (recentClicks && recentClicks.length) params.set('recent_clicks', recentClicks.join(','));
  try {
    const response = await fetch(`/v1/recommendations/${encodeURIComponent(userId)}?${params}`);
    if (!response.ok) throw new Error('The recommendation service did not return a valid response. Try again in a moment.');
    showResults(await response.json());
  } catch (requestError) {
    clearStageTimers();
    list.replaceChildren();
    title.textContent = 'Request unavailable';
    copy.textContent = 'The recommendation service could not complete this request.';
    badge.className = 'source-badge fallback'; badge.textContent = 'Error';
    setPipelineStage('idle', 'System standing by');
    announce('The recommendation request could not be completed.');
    error.textContent = requestError.message; error.hidden = false;
  }
});

document.querySelectorAll('[data-category]').forEach((chip) => {
  chip.setAttribute('aria-pressed', 'false');
  chip.addEventListener('click', () => {
    form.categories.value = chip.dataset.category;
    document.querySelectorAll('[data-category]').forEach((other) => other.setAttribute('aria-pressed', String(other === chip)));
  });
});

function syncCategoryChips() {
  const selected = form.categories.value.trim().toLowerCase();
  document.querySelectorAll('[data-category]').forEach((chip) => chip.setAttribute('aria-pressed', String(chip.dataset.category.toLowerCase() === selected)));
}

if (form.categories?.addEventListener) form.categories.addEventListener('input', syncCategoryChips);

const toggle = document.querySelector('.menu-toggle');
const menu = document.querySelector('#mobile-menu');
toggle.addEventListener('click', () => { const open = toggle.getAttribute('aria-expanded') === 'true'; toggle.setAttribute('aria-expanded', String(!open)); toggle.setAttribute('aria-label', open ? 'Open navigation' : 'Close navigation'); menu.classList.toggle('is-open', !open); menu.setAttribute('aria-hidden', String(open)); });
menu.querySelectorAll('a').forEach((link) => link.addEventListener('click', () => { toggle.setAttribute('aria-expanded', 'false'); menu.classList.remove('is-open'); menu.setAttribute('aria-hidden', 'true'); }));

document.querySelectorAll('.reveal').forEach((element) => new IntersectionObserver((entries, observer) => entries.forEach((entry) => { if (entry.isIntersecting) { entry.target.classList.add('is-visible'); observer.unobserve(entry.target); } }), { threshold: .12 }).observe(element));

const tagline = document.querySelector('#tagline-reveal');
const taglineFragment = document.createDocumentFragment();
tagline.childNodes.forEach((node) => {
  if (node.nodeType !== Node.TEXT_NODE) { taglineFragment.appendChild(document.createElement('br')); return; }
  node.textContent.split(/(\s+)/).forEach((part) => {
    if (!part.trim()) { taglineFragment.appendChild(document.createTextNode(part)); return; }
    taglineFragment.appendChild(createTextElement('span', 'tagline-word', part));
  });
});
tagline.replaceChildren(taglineFragment);
const words = tagline.querySelectorAll('.tagline-word');
new IntersectionObserver((entries, observer) => entries.forEach((entry) => { if (entry.isIntersecting) { words.forEach((word, index) => setTimeout(() => word.classList.add('is-active'), index * 70)); observer.unobserve(entry.target); } }), { threshold: .45 }).observe(tagline);
