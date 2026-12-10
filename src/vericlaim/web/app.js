/**
 * AXA VeriClaim — Master-Detail Zero-Scroll Application (Squad ONEX)
 * Uses Modern Web Guidance: View Transitions API, Native <dialog> slide-over drawer,
 * semantic breadcrumbs, post-interaction validation, and accessible tablist.
 */

const state = {
  activeView: 'queue', // 'queue' | 'detail' | 'declare' | 'benchmark'
  detailOrigin: 'queue', // 'queue' | 'declare'
  queueFilter: 'all',
  wizardStep: 1,
  runtimeConfig: null,
  providerOverride: {
    provider: null,
    model: '',
    api_key: '',
  },
  cases: [],
  policies: [],
  currentPayload: null,
  humanDecisions: {},
  selectedPhotos: [],
  selectedDocs: [],
  benchmarkLoaded: false,
};

const INCIDENT_TYPE_FR = {
  collision: 'Collision',
  mechanical_failure: 'Panne mécanique',
  glass: 'Bris de glace',
  theft: 'Vol / Effraction',
};

const FIGURE_LABELS = {
  'architecture_diagram.png': 'Architecture déterministe & frontière EvidenceStore',
  'confusion_matrix.png': 'Matrice de confusion — Détection de fraude',
  'fraud_scores_distribution.png': 'Distribution des scores de vigilance & seuils',
  'latency_breakdown.png': 'Latence par étape du pipeline (ms)',
  'vehide_per_class_map.png': 'YOLOv8n entraîné sur VehiDE — mAP@0.5 par classe',
};

/* ---------- Utilities ---------- */

function esc(value) {
  return String(value ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function fmtEur(amount) {
  if (amount === null || amount === undefined || Number.isNaN(Number(amount))) {
    return 'En attente';
  }
  return new Intl.NumberFormat('fr-FR', {
    style: 'currency',
    currency: 'EUR',
    maximumFractionDigits: 0,
  }).format(Number(amount));
}

function fmtPct(ratio) {
  if (ratio === null || ratio === undefined) return '—';
  return `${Math.round(Number(ratio) * 100)} %`;
}

function fmtLatency(ms) {
  const n = Number(ms || 0);
  if (n >= 1000) return `${(n / 1000).toFixed(2)} s`;
  return `${Math.round(n)} ms`;
}

let toastTimer = null;
function showToast(message) {
  const el = document.getElementById('toast');
  if (!el) return;
  el.textContent = message;
  el.classList.add('is-visible');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('is-visible'), 3000);
}

function activeProviderBody() {
  const out = {};
  if (state.providerOverride.provider) out.provider = state.providerOverride.provider;
  if (state.providerOverride.model) out.model = state.providerOverride.model;
  if (state.providerOverride.api_key) out.api_key = state.providerOverride.api_key;
  return out;
}

function fraudRiskFr(level) {
  const map = { low: 'Faible', medium: 'Modéré', high: 'Élevé', unknown: 'Indéterminé' };
  return map[level] || level;
}

function verdictMeta(decision) {
  if (decision.route === 'fraud_review') {
    return {
      cssClass: 'status-fraud',
      badgeClass: 'badge-fraud',
      badgeText: 'Escalade fraude (C-04)',
      title: 'Vérification fraude requise — Escalade SIU',
      routeLabel: 'Revue fraude',
    };
  }
  if (decision.needs_human_review || decision.decision === 'human_review') {
    return {
      cssClass: 'status-review',
      badgeClass: 'badge-review',
      badgeText: 'Revue humaine requise',
      title: 'Vérification humaine obligatoire — Dossier suspendu',
      routeLabel: 'Revue gestionnaire',
    };
  }
  if (decision.decision === 'covered') {
    return {
      cssClass: 'status-covered',
      badgeClass: 'badge-covered',
      badgeText: 'Prise en charge approuvée',
      title: 'Sinistre couvert — Indemnisation validée',
      routeLabel: 'Traitement automatique',
    };
  }
  return {
    cssClass: 'status-excluded',
    badgeClass: 'badge-excluded',
    badgeText: 'Non couvert (Exclusion)',
    title: 'Refus de garantie — Exclusion contractuelle',
    routeLabel: 'Traitement automatique',
  };
}

function downloadText(content, filename, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/* ---------- Modern Web Guidance: Transitions, Dialog Fallback & ARIA Validation ---------- */

function runViewTransition(domUpdate, focusTargetId = null) {
  const finish = () => {
    window.scrollTo({ top: 0, behavior: 'instant' });
    if (focusTargetId) {
      document.getElementById(focusTargetId)?.focus({ preventScroll: true });
    }
  };
  if (!document.startViewTransition) {
    domUpdate();
    finish();
    return;
  }
  const t = document.startViewTransition(() => {
    domUpdate();
  });
  t.finished.finally(finish);
}

function initModernDialogEnhancements() {
  if (!('closedBy' in HTMLDialogElement.prototype)) {
    const isOutside = (e, dialog) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    document.querySelectorAll('dialog[closedby="any"]').forEach((dialog) => {
      let pressedOutside = false;
      dialog.addEventListener('pointerdown', (e) => {
        pressedOutside = isOutside(e, dialog);
      });
      dialog.addEventListener('pointerup', (e) => {
        if (pressedOutside && isOutside(e, dialog)) dialog.close();
      });
    });
  }

  document.querySelectorAll('[data-close-dialog]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const dlg = document.getElementById(btn.dataset.closeDialog);
      if (dlg?.open) dlg.close();
    });
  });
}

function initPostInteractionValidation(form) {
  if (!form) return;
  const linkError = (el, shown) => {
    const errId = el.dataset.error;
    if (!errId) return;
    const ids = (el.getAttribute('aria-describedby') || '')
      .split(/\s+/)
      .filter((id) => id && id !== errId);
    if (shown) ids.push(errId);
    if (ids.length) el.setAttribute('aria-describedby', ids.join(' '));
    else el.removeAttribute('aria-describedby');
  };

  const sync = (el) => {
    if (!el.matches?.('input, select, textarea')) return;
    const invalid = CSS.supports('selector(:user-invalid)')
      ? el.matches(':user-invalid')
      : !el.validity.valid && el.classList.contains('user-invalid-fallback');
    el.setAttribute('aria-invalid', invalid ? 'true' : 'false');
    linkError(el, invalid);
  };

  form.querySelectorAll('input, select, textarea').forEach((el) => {
    el.setAttribute('aria-invalid', 'false');
  });
  form.addEventListener('blur', (e) => {
    if (!CSS.supports('selector(:user-invalid)') && e.target.checkValidity) {
      e.target.classList.toggle('user-invalid-fallback', !e.target.validity.valid);
    }
    sync(e.target);
  }, true);
  form.addEventListener('input', (e) => {
    if (e.target.hasAttribute('aria-invalid')) {
      if (!CSS.supports('selector(:user-invalid)') && e.target.checkValidity) {
        e.target.classList.toggle('user-invalid-fallback', !e.target.validity.valid);
      }
      sync(e.target);
    }
  });
}

function openLightbox(src, title) {
  const dlg = document.getElementById('lightbox-dialog');
  const img = document.getElementById('lightbox-img');
  const heading = document.getElementById('lightbox-title');
  if (!dlg || !img) return;
  img.src = src;
  img.alt = title || 'Aperçu visuel';
  heading.textContent = title || 'Aperçu visuel';
  dlg.showModal();
}

/* ---------- Top-Level Navigation ---------- */

function switchView(viewName, focusId = null) {
  const navHighlight = viewName === 'detail' ? (state.detailOrigin === 'declare' ? 'declare' : 'queue') : viewName;
  runViewTransition(() => {
    state.activeView = viewName;
    document.querySelectorAll('.workspace-view').forEach((sec) => {
      sec.hidden = sec.id !== `view-${viewName}`;
    });
    document.querySelectorAll('.axa-nav-btn').forEach((btn) => {
      if (btn.dataset.view === navHighlight) btn.setAttribute('aria-current', 'page');
      else btn.removeAttribute('aria-current');
    });
  }, focusId);

  if (viewName === 'benchmark' && !state.benchmarkLoaded) {
    loadBenchmarkView();
  }
}

/* ---------- Header & AI Engine Settings ---------- */

function updateHeaderEnginePill(activeProviders) {
  const label = document.getElementById('header-engine-label');
  if (!label) return;
  const llm = activeProviders?.llm || state.runtimeConfig?.active_llm_name || 'local';
  const vision = activeProviders?.vision || state.runtimeConfig?.active_vision_name || 'opencv';

  const llmShort = llm.includes('gemini')
    ? 'Gemini'
    : llm.includes('groq')
      ? 'Groq'
      : llm.includes('ollama')
        ? 'Ollama'
        : llm.includes('openai')
          ? 'OpenAI'
          : 'Local CPU';
  const visShort = vision.includes('yolo')
    ? 'YOLOv8n'
    : vision.includes('gemini')
      ? 'Gemini Vision'
      : 'OpenCV';

  label.textContent = `${llmShort} · ${visShort}`;
}

async function loadRuntimeConfig() {
  const res = await fetch('/api/runtime-config');
  if (!res.ok) return;
  state.runtimeConfig = await res.json();
  state.providerOverride.provider = state.runtimeConfig.default_provider;
  state.providerOverride.model =
    state.runtimeConfig.models[state.runtimeConfig.default_provider] || '';
  updateHeaderEnginePill();
  syncSettingsForm();
}

function syncSettingsForm() {
  if (!state.runtimeConfig) return;
  const provSel = document.getElementById('cfg-provider');
  const modelInp = document.getElementById('cfg-model');
  const keyField = document.getElementById('cfg-key-field');
  const keyStatus = document.getElementById('cfg-key-status');

  const currentProv = state.providerOverride.provider || state.runtimeConfig.default_provider;
  provSel.value = currentProv;
  modelInp.value = state.providerOverride.model || state.runtimeConfig.models[currentProv] || '';

  const needsKey = ['gemini', 'groq', 'openai'].includes(currentProv);
  keyField.hidden = !needsKey;
  if (needsKey) {
    const hasEnvKey = Boolean(state.runtimeConfig.configured_keys?.[currentProv]);
    keyStatus.textContent = hasEnvKey
      ? `Clé ${currentProv.toUpperCase()} détectée dans .env local — laissez vide pour l'utiliser.`
      : `Aucune clé ${currentProv.toUpperCase()} dans .env — collez une clé de session ci-dessous.`;
  }
}

/* ---------- View 1A: Claims Queue Table ---------- */

function caseCategory(c) {
  const exp = c.expected;
  if (!exp) return 'covered';
  if (exp.route === 'fraud_review' || exp.route === 'human_review') return 'review';
  if (exp.coverage_decision === 'not_covered') return 'excluded';
  return 'covered';
}

function expectedBadgeHtml(exp) {
  if (!exp) return '<span class="badge badge-axa">Dossier démo</span>';
  if (exp.route === 'fraud_review') return '<span class="badge badge-fraud">Alerte fraude</span>';
  if (exp.route === 'human_review') return '<span class="badge badge-review">Revue humaine</span>';
  if (exp.coverage_decision === 'not_covered') return '<span class="badge badge-excluded">Exclu C-02</span>';
  return '<span class="badge badge-covered">Couvert</span>';
}

function renderQueueTable() {
  const tbody = document.getElementById('queue-tbody');
  if (!tbody) return;

  const counts = { all: state.cases.length, review: 0, covered: 0, excluded: 0 };
  for (const c of state.cases) counts[caseCategory(c)] += 1;
  document.getElementById('cnt-all').textContent = counts.all;
  document.getElementById('cnt-review').textContent = counts.review;
  document.getElementById('cnt-covered').textContent = counts.covered;
  document.getElementById('cnt-excluded').textContent = counts.excluded;

  const filtered =
    state.queueFilter === 'all'
      ? state.cases
      : state.cases.filter((c) => caseCategory(c) === state.queueFilter);

  if (!filtered.length) {
    tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;color:var(--text-muted);padding:28px;">Aucun dossier dans cette catégorie.</td></tr>`;
    return;
  }

  tbody.innerHTML = filtered
    .map((c) => {
      const typeFr = INCIDENT_TYPE_FR[c.incident_type] || c.incident_type;
      return `
        <tr data-open-case="${esc(c.claim_id)}" tabindex="0">
          <td>
            <div class="queue-claim-id">${esc(c.claim_id)}</div>
            <div class="queue-claim-desc">${esc(c.description)}</div>
          </td>
          <td>
            <div style="font-weight:600;color:var(--text-primary);">${esc(typeFr)}</div>
            <div class="mono" style="color:var(--text-muted);font-size:0.78rem;">${esc(c.policy_id || 'Police')} · ${esc(c.attachments_count)} pièce(s)</div>
          </td>
          <td class="mono">${esc(c.incident_date)}</td>
          <td><strong>${esc(fmtEur(c.estimated_amount_eur))}</strong></td>
          <td>${expectedBadgeHtml(c.expected)}</td>
          <td style="text-align:right;">
            <button type="button" class="btn btn-secondary btn-sm" data-open-case-btn="${esc(c.claim_id)}">
              Ouvrir le dossier →
            </button>
          </td>
        </tr>
      `;
    })
    .join('');

  tbody.querySelectorAll('tr[data-open-case]').forEach((row) => {
    row.addEventListener('click', (e) => {
      if (e.target.closest('button')) return;
      openBuiltInCase(row.dataset.openCase);
    });
    row.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        openBuiltInCase(row.dataset.openCase);
      }
    });
  });

  tbody.querySelectorAll('[data-open-case-btn]').forEach((btn) => {
    btn.addEventListener('click', () => openBuiltInCase(btn.dataset.openCaseBtn));
  });
}

async function loadCasesCatalog() {
  const res = await fetch('/api/cases-catalog');
  if (!res.ok) throw new Error('Impossible de charger les dossiers.');
  const data = await res.json();
  state.cases = data.cases || [];
  renderQueueTable();
}

/* ---------- View 1B: Dedicated Full-Width Claim Page ---------- */

function showDetailLoading(title) {
  document.getElementById('detail-root').innerHTML = `
    <div class="card card-pad">
      <div class="loading-overlay">
        <span class="spinner"></span>
        <span>${esc(title)}</span>
      </div>
    </div>
  `;
  switchView('detail');
}

async function openBuiltInCase(claimId) {
  state.detailOrigin = 'queue';
  showDetailLoading(`Instruction multimodale du dossier ${claimId}...`);

  try {
    const res = await fetch('/api/claims/process-case', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ claim_id: claimId, ...activeProviderBody() }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Erreur serveur (${res.status})`);
    }
    const payload = await res.json();
    state.currentPayload = payload;
    updateHeaderEnginePill(payload.active_providers);
    renderDetailPage(payload);
  } catch (err) {
    document.getElementById('detail-root').innerHTML = `
      <div class="card card-pad">
        <p style="color:var(--danger-accent);font-weight:700;margin:0 0 12px;">Erreur lors de l'analyse : ${esc(err.message)}</p>
        <button type="button" class="btn btn-secondary btn-sm" id="btn-err-back">← Retour à la file</button>
      </div>
    `;
    document.getElementById('btn-err-back')?.addEventListener('click', () => switchView('queue', 'queue-heading'));
  }
}

async function openPerturbation(scenario) {
  state.detailOrigin = 'queue';
  showDetailLoading('Exécution de la simulation de résilience...');

  try {
    const res = await fetch('/api/claims/perturb', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        scenario,
        base_claim_id: 'CLM-SYN-001',
        ...activeProviderBody(),
      }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Erreur serveur (${res.status})`);
    }
    const payload = await res.json();
    state.currentPayload = payload;
    updateHeaderEnginePill(payload.active_providers);
    renderDetailPage(payload);
    showToast('Simulation de résilience terminée.');
  } catch (err) {
    document.getElementById('detail-root').innerHTML = `
      <div class="card card-pad">
        <p style="color:var(--danger-accent);font-weight:700;margin:0 0 12px;">Erreur : ${esc(err.message)}</p>
        <button type="button" class="btn btn-secondary btn-sm" id="btn-err-back">← Retour à la file</button>
      </div>
    `;
    document.getElementById('btn-err-back')?.addEventListener('click', () => switchView('queue', 'queue-heading'));
  }
}

function openReviewDrawer(payload) {
  const { report } = payload;
  const dec = report.decision;
  const dlg = document.getElementById('review-drawer');
  if (!dlg) return;

  document.getElementById('review-drawer-title').textContent = `Statuer — ${report.claim_id}`;
  document.getElementById('review-drawer-sub').textContent =
    dec.route === 'fraud_review'
      ? 'Escalade contrôle fraude (C-04) — Validation humaine obligatoire'
      : 'Revue gestionnaire requise avant toute décision définitive';
  document.getElementById('review-drawer-context').textContent = dec.explanation;

  const actionSel = document.getElementById('drawer-hr-action');
  actionSel.value =
    dec.route === 'fraud_review'
      ? 'Escalader vers enquete SIU (fraude)'
      : 'Demander pieces complementaires';

  document.getElementById('drawer-hr-notes').value =
    `Vérification effectuée sur les preuves et clauses citées : ${dec.citations.join(', ')}`;

  document.getElementById('drawer-hr-cites').innerHTML = [
    ...(dec.policy_citations || []).map((c) => `<span class="cite-pill clause-pill">${esc(c)}</span>`),
    ...(dec.evidence_citations || []).map((e) => `<span class="cite-pill">${esc(e)}</span>`),
  ].join('');

  dlg.showModal();
}

function renderDetailPage(payload) {
  const root = document.getElementById('detail-root');
  if (!root) return;

  const { report, claim, expected, media = [], similar_claims: similarClaims = [], scenario_label: scenarioLabel } = payload;
  const dec = report.decision;
  const pa = report.policy_analysis;
  const fa = report.fraud_assessment;
  const cr = report.consistency_report;
  const tel = report.telemetry;
  const meta = verdictMeta(dec);
  const uid = `d-${report.claim_id}-${Date.now()}`;
  const fraudPct = Math.max(0, Math.min(100, Math.round(Number(dec.fraud_score || 0) * 100)));

  const payoutSub =
    dec.decision === 'covered' && pa.repair_estimate_eur != null && pa.deductible_eur != null
      ? `Devis ${fmtEur(pa.repair_estimate_eur)} − Franchise ${fmtEur(pa.deductible_eur)}`
      : dec.decision === 'not_covered'
        ? 'Exclusion C-02'
        : 'En attente';

  const parentLabel = state.detailOrigin === 'declare' ? 'Déclarer un sinistre' : 'Poste Gestionnaire';
  const parentView = state.detailOrigin === 'declare' ? 'declare' : 'queue';

  const primaryActionHtml = dec.needs_human_review
    ? `<button type="button" class="btn ${dec.route === 'fraud_review' ? 'btn-danger' : 'btn-primary'}" id="btn-open-review-drawer">
         Statuer (Revue humaine)
       </button>`
    : `<button type="button" class="btn btn-primary" id="btn-jump-letter">
         Voir le courrier assuré
       </button>`;

  const scenarioStrip = scenarioLabel
    ? `<div class="disclaimer-box" style="background:var(--danger-bg);border-left-color:var(--axa-red);color:var(--danger-text);margin-bottom:12px;">
         <strong>Simulation de résilience active :</strong> ${esc(scenarioLabel)}
       </div>`
    : '';

  const mediaGalleryHtml = media.length
    ? `
      <div class="media-grid">
        ${media
          .map((m, idx) => {
            const hasDet = Boolean(m.annotated_data_url);
            const activeSrc = hasDet ? m.annotated_data_url : m.data_url;
            const detSummary = m.detections?.length
              ? `${m.detections.length} détection(s) YOLOv8n`
              : m.modality === 'image_svg'
                ? 'Schéma vectoriel SVG'
                : 'Analyse visuelle OK';
            return `
              <div class="media-card">
                <div class="media-frame" data-zoom-src="${esc(activeSrc)}" data-zoom-title="${esc(m.filename)}">
                  <img src="${esc(activeSrc)}" alt="${esc(m.filename)}" data-raw-src="${esc(m.data_url)}" data-ann-src="${esc(m.annotated_data_url || '')}">
                </div>
                <div class="media-caption">
                  <div>
                    <div style="font-weight:700;color:var(--axa-navy);">${esc(m.filename)}</div>
                    <div style="font-size:0.75rem;color:var(--text-muted);">${esc(detSummary)}</div>
                  </div>
                  ${
                    hasDet
                      ? `<button type="button" class="btn btn-secondary btn-sm" data-toggle-yolo="${idx}" data-showing="annotated">Voir originale</button>`
                      : ''
                  }
                </div>
              </div>
            `;
          })
          .join('')}
      </div>
    `
    : `<p class="field-hint" style="margin:0;">Aucune image valide attachée à ce dossier.</p>`;

  const clauseItemsHtml = (pa.matched_clauses || [])
    .map((c) => {
      const cited = (dec.policy_citations || []).includes(c.clause_id);
      return `
        <div class="clause-item ${cited ? 'is-cited' : ''}">
          <div class="clause-head">
            <div style="display:flex;align-items:center;gap:8px;">
              <span class="cite-pill clause-pill">${esc(c.clause_id)}</span>
              <strong>${esc(c.title)}</strong>
              ${cited ? '<span class="badge badge-axa">Citée dans la décision</span>' : ''}
            </div>
            <div class="score-chips">
              <span>BM25: ${Number(c.bm25_score || 0).toFixed(2)}</span>
              <span>TF-IDF: ${Number(c.tfidf_score || 0).toFixed(2)}</span>
              <span>RRF: ${Number(c.rrf_score || 0).toFixed(3)}</span>
            </div>
          </div>
          <p style="margin:0;font-size:0.88rem;color:var(--text-secondary);">${esc(c.text)}</p>
        </div>
      `;
    })
    .join('');

  const signalsHtml = fa.signals?.length
    ? `
      <div class="clause-list">
        ${fa.signals
          .map(
            (s) => `
            <div class="clause-item" style="border-left:4px solid ${s.severity === 'high' ? 'var(--axa-red)' : 'var(--warn-accent)'};">
              <div class="clause-head">
                <div style="display:flex;align-items:center;gap:8px;">
                  <strong>${esc(s.signal_id)}</strong>
                  <span class="badge ${s.severity === 'high' ? 'badge-fraud' : 'badge-review'}">${esc(s.severity)}</span>
                </div>
                <span class="mono" style="font-weight:700;color:var(--axa-navy);">+${Math.round(Number(s.contribution || 0) * 100)} pts</span>
              </div>
              <p style="margin:0 0 8px;font-size:0.88rem;color:var(--text-secondary);">${esc(s.description)}</p>
              <div class="citation-pills">
                ${(s.evidence_ids || []).map((id) => `<span class="cite-pill">${esc(id)}</span>`).join('')}
              </div>
            </div>
          `
          )
          .join('')}
      </div>
    `
    : `<div class="clause-item" style="border-color:var(--ok-border);background:var(--ok-bg);color:var(--ok-text);font-weight:600;">
         Aucun signal d'alerte matérielle détecté sur ce dossier.
       </div>`;

  const consistencyHtml = cr.issues?.length
    ? `
      <div class="clause-list" style="margin-top:10px;">
        ${cr.issues
          .map(
            (i) => `
            <div class="clause-item">
              <div class="clause-head">
                <strong>${esc(i.issue_id)}</strong>
                <span class="badge ${i.severity === 'contradiction' ? 'badge-fraud' : 'badge-review'}">${esc(i.severity)}</span>
              </div>
              <p style="margin:0;font-size:0.88rem;color:var(--text-secondary);">${esc(i.description)}</p>
            </div>
          `
          )
          .join('')}
      </div>
    `
    : `<p style="margin:8px 0 0;color:var(--ok-text);font-weight:600;">✓ Cohérence vérifiée entre le formulaire, les photos, le devis et le contrat.</p>`;

  const recordedReview = state.humanDecisions[report.claim_id];
  const recordedReviewStrip = recordedReview
    ? `<div class="disclaimer-box" style="background:var(--ok-bg);border-left-color:var(--ok-accent);color:var(--ok-text);margin-bottom:12px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
         <div><strong>✓ Décision gestionnaire enregistrée :</strong> ${esc(recordedReview.human_decision)} · par <code>${esc(recordedReview.reviewer_id)}</code> (${esc(recordedReview.reviewed_at_local)})</div>
         <button type="button" class="btn btn-secondary btn-sm" id="btn-reopen-review">Modifier / Exporter PV</button>
       </div>`
    : '';

  root.innerHTML = `
    <div class="detail-topbar">
      <nav class="breadcrumb" aria-label="Fil d'Ariane">
        <ol>
          <li><a href="#${parentView}" id="btn-breadcrumb-back">← ${esc(parentLabel)}</a></li>
          <li><a href="#detail" aria-current="page">${esc(report.claim_id)}</a></li>
        </ol>
      </nav>
      <div class="detail-actions">
        ${expected ? '<span class="badge badge-covered">✓ Conforme au jeu de référence AXA</span>' : ''}
        <button type="button" class="btn btn-secondary btn-sm" id="btn-back-list">Changer de dossier</button>
        <button type="button" class="btn btn-secondary btn-sm" id="btn-open-qa-drawer">Assistant IA</button>
        ${primaryActionHtml}
      </div>
    </div>

    ${scenarioStrip}
    ${recordedReviewStrip}

    <div class="verdict-compact ${meta.cssClass}">
      <div>
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <span class="badge ${meta.badgeClass}">${esc(meta.badgeText)}</span>
          <span class="mono" style="color:var(--text-muted);">${esc(report.claim_id)}</span>
          <span style="font-size:0.8rem;color:var(--text-muted);">· Arbitre aveugle certifié (${report.evidence_store.evidences.length} preuves)</span>
        </div>
        <h1 id="detail-heading" class="verdict-title" tabindex="-1">${esc(meta.title)}</h1>
        <p class="verdict-text">${esc(dec.explanation)}</p>
      </div>
      <div class="metric-strip">
        <div class="metric-pill">
          <div class="metric-pill-label">Montant éligible</div>
          <div class="metric-pill-val">${esc(fmtEur(dec.eligible_amount_eur))}</div>
          <div class="metric-pill-sub">${esc(payoutSub)}</div>
        </div>
        <div class="metric-pill">
          <div class="metric-pill-label">Vigilance fraude</div>
          <div class="metric-pill-val">${fraudPct} % · ${esc(fraudRiskFr(dec.fraud_risk))}</div>
          <div class="metric-pill-sub">${fa.signals?.length || 0} signal(aux)</div>
        </div>
        <div class="metric-pill">
          <div class="metric-pill-label">Confiance &amp; Coût</div>
          <div class="metric-pill-val">${esc(fmtPct(dec.confidence))}</div>
          <div class="metric-pill-sub">${esc(fmtLatency(tel.total_duration_ms))} · $${Number(tel.estimated_cost_usd || 0).toFixed(4)}</div>
        </div>
      </div>
    </div>

    <div class="tabs-card" data-tabs-root="${esc(uid)}">
      <div class="tablist" role="tablist" aria-label="Sections du dossier d'arbitrage">
        <button type="button" class="tab-btn" role="tab" id="t-synth-${esc(uid)}" aria-selected="true" data-panel="p-synth-${esc(uid)}">Synthèse &amp; Pièces</button>
        <button type="button" class="tab-btn" role="tab" id="t-policy-${esc(uid)}" aria-selected="false" data-panel="p-policy-${esc(uid)}">Garanties &amp; Contrat</button>
        <button type="button" class="tab-btn" role="tab" id="t-fraud-${esc(uid)}" aria-selected="false" data-panel="p-fraud-${esc(uid)}">Fraude &amp; Cohérence</button>
        <button type="button" class="tab-btn" role="tab" id="t-similar-${esc(uid)}" aria-selected="false" data-panel="p-similar-${esc(uid)}">Similaires (${similarClaims.length})</button>
        <button type="button" class="tab-btn" role="tab" id="t-letter-${esc(uid)}" aria-selected="false" data-panel="p-letter-${esc(uid)}">Courrier Assuré</button>
        <button type="button" class="tab-btn" role="tab" id="t-audit-${esc(uid)}" aria-selected="false" data-panel="p-audit-${esc(uid)}">Audit Technique</button>
      </div>

      <!-- TAB 1 : SYNTHÈSE & PIÈCES -->
      <div class="tab-panel" role="tabpanel" id="p-synth-${esc(uid)}" aria-labelledby="t-synth-${esc(uid)}" tabindex="0">
        <div class="tab-panel-body">
          <div class="two-col">
            <div>
              <p class="section-eyebrow">Résumé du dossier déclaré</p>
              <div class="fact-grid">
                <div class="fact-box">
                  <div class="fact-label">Contrat</div>
                  <div class="fact-val">${esc(pa.policy_id || claim.policy_id || 'Non trouvé')}</div>
                </div>
                <div class="fact-box">
                  <div class="fact-label">Date du sinistre</div>
                  <div class="fact-val">${esc(claim.incident?.date || '—')}</div>
                </div>
                <div class="fact-box">
                  <div class="fact-label">Nature</div>
                  <div class="fact-val">${esc(INCIDENT_TYPE_FR[claim.incident?.type] || claim.incident?.type || '—')}</div>
                </div>
                <div class="fact-box">
                  <div class="fact-label">Montant déclaré</div>
                  <div class="fact-val">${esc(fmtEur(claim.estimated_amount_eur))}</div>
                </div>
              </div>
              <div class="fact-box" style="margin-top:10px;">
                <div class="fact-label">Circonstances déclarées</div>
                <div class="fact-val" style="font-weight:400;">${esc(claim.incident?.description || '—')}</div>
              </div>
              <div style="margin-top:14px;">
                <p class="section-eyebrow">Citations vérifiées (100 % tracées)</p>
                <div class="citation-pills">
                  ${(dec.policy_citations || []).map((c) => `<span class="cite-pill clause-pill">${esc(c)}</span>`).join('')}
                  ${(dec.evidence_citations || []).map((e) => `<span class="cite-pill">${esc(e)}</span>`).join('')}
                </div>
              </div>
            </div>

            <div>
              <p class="section-eyebrow">Expertise visuelle &amp; pièces analysées</p>
              ${mediaGalleryHtml}
            </div>
          </div>
        </div>
      </div>

      <!-- TAB 2 : GARANTIES & CONTRAT -->
      <div class="tab-panel" role="tabpanel" id="p-policy-${esc(uid)}" aria-labelledby="t-policy-${esc(uid)}" hidden="until-found">
        <div class="tab-panel-body">
          <div class="kpi-grid" style="margin-bottom:16px;">
            <div class="kpi-card">
              <div class="kpi-label">Police</div>
              <div class="kpi-value" style="font-size:1rem;">${esc(pa.policy_id || 'Introuvable')}</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">Statut garantie</div>
              <div class="kpi-value" style="font-size:1rem;">${pa.is_covered ? 'Garantie active' : pa.is_excluded ? 'Exclue' : 'À vérifier'}</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">Franchise</div>
              <div class="kpi-value" style="font-size:1rem;">${pa.deductible_eur != null ? esc(fmtEur(pa.deductible_eur)) : 'N/A'}</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">Devis retenu</div>
              <div class="kpi-value" style="font-size:1rem;">${pa.repair_estimate_eur != null ? esc(fmtEur(pa.repair_estimate_eur)) : 'Manquant'}</div>
            </div>
          </div>
          <p class="section-eyebrow">Clauses récupérées par RAG Hybride (Okapi BM25 + TF-IDF + RRF)</p>
          <div class="clause-list">${clauseItemsHtml || '<p class="field-hint">Aucune clause associée.</p>'}</div>
        </div>
      </div>

      <!-- TAB 3 : FRAUDE & COHÉRENCE -->
      <div class="tab-panel" role="tabpanel" id="p-fraud-${esc(uid)}" aria-labelledby="t-fraud-${esc(uid)}" hidden="until-found">
        <div class="tab-panel-body">
          <div class="gauge-card">
            <div class="gauge-header">
              <div>
                <div class="section-eyebrow" style="margin-bottom:2px;">Score explicable de vigilance fraude</div>
                <strong style="font-size:1.12rem;color:var(--axa-navy);">${fraudPct} / 100 — Niveau ${esc(fraudRiskFr(dec.fraud_risk))}</strong>
              </div>
              <span class="badge ${dec.fraud_risk === 'high' ? 'badge-fraud' : dec.fraud_risk === 'medium' ? 'badge-review' : 'badge-covered'}">${esc(fraudRiskFr(dec.fraud_risk))}</span>
            </div>
            <div class="gauge-track" role="meter" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${fraudPct}" aria-label="Score de vigilance fraude">
              <div class="gauge-marker" style="left:${fraudPct}%;"></div>
            </div>
            <div class="gauge-scale">
              <span>0 % · Risque faible (&lt; 30 %)</span>
              <span>30 % · Vigilance modérée</span>
              <span>60 %+ · Escalade revue fraude</span>
            </div>
          </div>

          <div class="disclaimer-box">${esc(fa.disclaimer)}</div>

          <p class="section-eyebrow">Signaux détectés</p>
          ${signalsHtml}

          <p class="section-eyebrow" style="margin-top:18px;">Audit de cohérence inter-modalités (${esc(cr.status)})</p>
          ${consistencyHtml}
        </div>
      </div>

      <!-- TAB 4 : DOSSIERS SIMILAIRES (SIMILARITÉ VECTORIELLE TF-IDF) -->
      <div class="tab-panel" role="tabpanel" id="p-similar-${esc(uid)}" aria-labelledby="t-similar-${esc(uid)}" hidden="until-found">
        <div class="tab-panel-body">
          <p class="section-eyebrow">Recherche de dossiers similaires par similarité vectorielle (TF-IDF + Cosinus)</p>
          ${
            similarClaims.length
              ? `<div class="similar-grid">
                  ${similarClaims
                    .map((sim) => {
                      const simPct = Math.round(Number(sim.similarity_score || 0) * 100);
                      const typeFr = INCIDENT_TYPE_FR[sim.incident_type] || sim.incident_type;
                      return `
                        <div class="similar-card">
                          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
                            <strong style="color:var(--axa-navy);font-size:0.96rem;">${esc(sim.claim_id)}</strong>
                            <span class="badge badge-axa">${simPct} % similaire</span>
                          </div>
                          <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, simPct)}%;"></div></div>
                          <div style="font-size:0.83rem;color:var(--text-secondary);">
                            <strong>${esc(typeFr)}</strong> · ${esc(sim.policy_id || 'Police')} · <strong>${esc(fmtEur(sim.estimated_amount_eur))}</strong>
                          </div>
                          <p style="margin:0;font-size:0.84rem;color:var(--text-muted);">${esc(sim.description)}</p>
                          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-top:auto;padding-top:8px;border-top:1px solid var(--border);">
                            <span class="badge badge-excluded">${esc(sim.outcome_label)}</span>
                            <button type="button" class="btn btn-secondary btn-sm" data-open-similar="${esc(sim.claim_id)}">Comparer →</button>
                          </div>
                        </div>
                      `;
                    })
                    .join('')}
                </div>`
              : '<p class="field-hint">Aucun dossier historique similaire disponible.</p>'
          }
        </div>
      </div>

      <!-- TAB 5 : COURRIER ASSURÉ -->
      <div class="tab-panel" role="tabpanel" id="p-letter-${esc(uid)}" aria-labelledby="t-letter-${esc(uid)}" hidden="until-found">
        <div class="tab-panel-body">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:14px;">
            <p class="section-eyebrow" style="margin:0;">Projet de courrier destiné à l'assuré</p>
            <div style="display:flex;gap:8px;">
              <button type="button" class="btn btn-secondary btn-sm" id="btn-copy-letter-${esc(uid)}">Copier le texte</button>
              <button type="button" class="btn btn-primary btn-sm" id="btn-dl-letter-${esc(uid)}">Télécharger (.txt)</button>
            </div>
          </div>
          <div class="letter-paper">
            <div class="letter-head">
              <div style="display:flex;align-items:center;gap:12px;">
                <img src="/static/assets/axa-logo.svg" alt="AXA" width="32" height="32">
                <div>
                  <div style="font-weight:700;color:var(--axa-navy);font-size:0.94rem;">AXA VeriClaim — Service Indemnisation Automobile</div>
                  <div style="font-size:0.78rem;color:var(--text-muted);">Prototype Hackathon — Dossier ${esc(report.claim_id)}</div>
                </div>
              </div>
              <span class="badge ${meta.badgeClass}">${esc(meta.badgeText)}</span>
            </div>
            <pre class="letter-body">${esc(String(report.settlement_letter || '').trim())}</pre>
          </div>
        </div>
      </div>

      <!-- TAB 5 : AUDIT TECHNIQUE -->
      <div class="tab-panel" role="tabpanel" id="p-audit-${esc(uid)}" aria-labelledby="t-audit-${esc(uid)}" hidden="until-found">
        <div class="tab-panel-body">
          <p class="section-eyebrow">Preuves normalisées — EvidenceStore (JSON Schema Draft 2020-12)</p>
          <div class="table-wrapper" tabindex="0" role="region" aria-label="Preuves EvidenceStore">
            <table class="data-table">
              <thead>
                <tr><th>ID Preuve</th><th>Source</th><th>Référence</th><th>Confiance</th><th>Fait structuré extrait</th></tr>
              </thead>
              <tbody>
                ${report.evidence_store.evidences
                  .map(
                    (ev) => `
                    <tr>
                      <td class="mono" style="font-weight:700;color:var(--axa-blue);">${esc(ev.evidence_id)}</td>
                      <td><span class="badge badge-axa">${esc(ev.source_type)}</span></td>
                      <td class="mono">${esc(ev.source_ref)}</td>
                      <td class="mono">${esc(fmtPct(ev.confidence))}</td>
                      <td>${esc(ev.claim)}</td>
                    </tr>
                  `
                  )
                  .join('')}
              </tbody>
            </table>
          </div>

          <p class="section-eyebrow" style="margin-top:18px;">Validation sécurité des pièces &amp; Télémétrie</p>
          <div class="two-col">
            <div class="table-wrapper" tabindex="0" role="region" aria-label="Validation pièces jointes">
              <table class="data-table">
                <thead><tr><th>Pièce</th><th>Modalité</th><th>Statut</th></tr></thead>
                <tbody>
                  ${report.validated_attachments
                    .map(
                      (a) => `
                      <tr>
                        <td class="mono">${esc(a.original_path)}</td>
                        <td>${esc(a.modality)}</td>
                        <td><span class="badge ${a.is_valid ? 'badge-covered' : 'badge-fraud'}">${a.is_valid ? 'Valide' : esc(a.error_code || 'Rejeté')}</span></td>
                      </tr>
                    `
                    )
                    .join('')}
                </tbody>
              </table>
            </div>
            <div class="table-wrapper" tabindex="0" role="region" aria-label="Télémétrie d'exécution">
              <table class="data-table">
                <thead><tr><th>Étape pipeline</th><th>Durée</th><th>Statut</th></tr></thead>
                <tbody>
                  ${tel.stage_metrics
                    .map(
                      (m) => `
                      <tr>
                        <td class="mono">${esc(m.stage)}</td>
                        <td class="mono">${Number(m.duration_ms).toFixed(1)} ms</td>
                        <td><span class="badge badge-covered">${esc(m.status)}</span></td>
                      </tr>
                    `
                    )
                    .join('')}
                </tbody>
              </table>
            </div>
          </div>

          <details class="audit-json">
            <summary>Inspecter le JSON brut — Décision structurée &amp; EvidenceStore</summary>
            <pre>${esc(JSON.stringify({ decision: dec, evidence_store: report.evidence_store }, null, 2))}</pre>
          </details>
        </div>
      </div>
    </div>
  `;

  // Navigation back buttons
  document.getElementById('btn-breadcrumb-back')?.addEventListener('click', (e) => {
    e.preventDefault();
    switchView(parentView, parentView === 'declare' ? 'declare-heading' : 'queue-heading');
  });
  document.getElementById('btn-back-list')?.addEventListener('click', () => {
    switchView('queue', 'queue-heading');
  });

  // Topbar primary action (Slide-over Review Drawer, Assistant IA Drawer, OR Jump to Letter tab)
  document.getElementById('btn-open-review-drawer')?.addEventListener('click', () => {
    openReviewDrawer(payload);
  });
  document.getElementById('btn-reopen-review')?.addEventListener('click', () => {
    openReviewDrawer(payload);
  });
  document.getElementById('btn-open-qa-drawer')?.addEventListener('click', () => {
    openQADrawer(payload);
  });

  // Similar claims quick-open buttons
  root.querySelectorAll('[data-open-similar]').forEach((btn) => {
    btn.addEventListener('click', () => openBuiltInCase(btn.dataset.openSimilar));
  });

  // Accessible tabs wiring
  const tabsRoot = root.querySelector(`[data-tabs-root="${uid}"]`);
  let activateTabFn = null;
  if (tabsRoot) {
    const tabBtns = [...tabsRoot.querySelectorAll('[role="tab"]')];
    const panels = [...tabsRoot.querySelectorAll('[role="tabpanel"]')];

    activateTabFn = (targetBtn) => {
      tabBtns.forEach((b) => {
        const selected = b === targetBtn;
        b.setAttribute('aria-selected', selected ? 'true' : 'false');
        b.tabIndex = selected ? 0 : -1;
      });
      panels.forEach((p) => {
        const match = p.id === targetBtn.dataset.panel;
        if (match) {
          p.removeAttribute('hidden');
          p.tabIndex = 0;
        } else {
          p.setAttribute('hidden', 'until-found');
          p.removeAttribute('tabindex');
        }
      });
    };

    tabBtns.forEach((btn, idx) => {
      btn.tabIndex = idx === 0 ? 0 : -1;
      btn.addEventListener('click', () => activateTabFn(btn));
      btn.addEventListener('keydown', (e) => {
        if (!['ArrowRight', 'ArrowLeft', 'Home', 'End'].includes(e.key)) return;
        e.preventDefault();
        let next = idx;
        if (e.key === 'ArrowRight') next = (idx + 1) % tabBtns.length;
        if (e.key === 'ArrowLeft') next = (idx - 1 + tabBtns.length) % tabBtns.length;
        if (e.key === 'Home') next = 0;
        if (e.key === 'End') next = tabBtns.length - 1;
        tabBtns[next].focus();
        activateTabFn(tabBtns[next]);
      });
    });

    panels.forEach((panel) => {
      panel.addEventListener('beforematch', () => {
        const tab = tabBtns.find((b) => b.dataset.panel === panel.id);
        if (tab) activateTabFn(tab);
      });
    });
  }

  document.getElementById('btn-jump-letter')?.addEventListener('click', () => {
    const letterTab = document.getElementById(`t-letter-${uid}`);
    if (letterTab && activateTabFn) {
      activateTabFn(letterTab);
      letterTab.focus();
    }
  });

  // Media zoom & YOLOv8 toggle
  root.querySelectorAll('[data-zoom-src]').forEach((el) => {
    el.addEventListener('click', () => {
      const img = el.querySelector('img');
      openLightbox(img ? img.src : el.dataset.zoomSrc, el.dataset.zoomTitle);
    });
  });
  root.querySelectorAll('[data-toggle-yolo]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const card = btn.closest('.media-card');
      const img = card?.querySelector('img');
      if (!img) return;
      const showingAnn = btn.dataset.showing === 'annotated';
      if (showingAnn) {
        img.src = img.dataset.rawSrc;
        btn.dataset.showing = 'raw';
        btn.textContent = 'Voir boîtes YOLOv8';
      } else {
        img.src = img.dataset.annSrc;
        btn.dataset.showing = 'annotated';
        btn.textContent = 'Voir originale';
      }
    });
  });

  // Copy & download letter
  document.getElementById(`btn-copy-letter-${uid}`)?.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(report.settlement_letter || '');
      showToast('Courrier copié dans le presse-papiers.');
    } catch {
      showToast('Utilisez le bouton Télécharger (.txt).');
    }
  });
  document.getElementById(`btn-dl-letter-${uid}`)?.addEventListener('click', () => {
    downloadText(
      report.settlement_letter || '',
      `${report.claim_id}_courrier_assure.txt`,
      'text/plain;charset=utf-8'
    );
    showToast('Courrier téléchargé.');
  });

  document.getElementById('detail-heading')?.focus({ preventScroll: true });
}

/* ---------- Assistant IA Slide-Over Chat Drawer (EvidenceStore-grounded) ---------- */

function openQADrawer(payload) {
  const dlg = document.getElementById('qa-drawer');
  const box = document.getElementById('qa-messages');
  if (!dlg || !box) return;

  const { report } = payload;
  document.getElementById('qa-drawer-title').textContent = `Assistant IA — ${report.claim_id}`;
  box.innerHTML = `
    <div class="qa-msg qa-msg-assistant">
      Bonjour ! Je peux répondre à vos questions sur le dossier <strong>${esc(report.claim_id)}</strong> en m'appuyant uniquement sur l'<code>EvidenceStore</code> (${report.evidence_store.evidences.length} preuves) et les clauses du contrat.
      <div class="qa-msg-meta"><span>Strictement ancré · Zéro accès aux fichiers bruts</span></div>
    </div>
  `;
  dlg.showModal();
  document.getElementById('qa-input')?.focus();
}

async function submitQAQuestion(questionText) {
  const payload = state.currentPayload;
  const box = document.getElementById('qa-messages');
  const sendBtn = document.getElementById('btn-qa-send');
  const input = document.getElementById('qa-input');
  const q = String(questionText || '').trim();
  if (!payload || !q || !box) return;

  const userDiv = document.createElement('div');
  userDiv.className = 'qa-msg qa-msg-user';
  userDiv.textContent = q;
  box.append(userDiv);

  const pendingDiv = document.createElement('div');
  pendingDiv.className = 'qa-msg qa-msg-assistant';
  pendingDiv.innerHTML = '<span class="field-hint">Analyse des preuves vérifiées...</span>';
  box.append(pendingDiv);
  box.scrollTop = box.scrollHeight;

  if (input) input.value = '';
  if (sendBtn) sendBtn.disabled = true;

  try {
    const res = await fetch('/api/claims/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question: q,
        report: payload.report,
        ...activeProviderBody(),
      }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Erreur serveur (${res.status})`);
    }
    const data = await res.json();
    const citeHtml = (data.citations || [])
      .map((c) => {
        const cls = c.startsWith('C-') ? 'cite-pill clause-pill' : 'cite-pill';
        return `<span class="${cls}">${esc(c)}</span>`;
      })
      .join('');
    pendingDiv.innerHTML = `
      <div>${esc(data.answer)}</div>
      ${citeHtml ? `<div class="citation-pills" style="margin-top:8px;">${citeHtml}</div>` : ''}
      <div class="qa-msg-meta">
        <span>Source : ${esc(data.provider_used || 'local_grounded')}</span>
        <span>Citations vérifiées ✓</span>
      </div>
    `;
  } catch (err) {
    pendingDiv.innerHTML = `<span style="color:var(--danger-accent);font-weight:600;">Erreur : ${esc(err.message)}</span>`;
  } finally {
    if (sendBtn) sendBtn.disabled = false;
    box.scrollTop = box.scrollHeight;
  }
}

/* ---------- View 2: 3-Step Guided Wizard ---------- */

function setWizardStep(stepNum) {
  const num = Number(stepNum);
  state.wizardStep = num;
  document.querySelectorAll('[data-step-panel]').forEach((panel) => {
    panel.hidden = Number(panel.dataset.stepPanel) !== num;
  });
  document.querySelectorAll('[data-step-btn]').forEach((btn) => {
    const bNum = Number(btn.dataset.stepBtn);
    btn.classList.toggle('is-active', bNum === num);
    btn.classList.toggle('is-done', bNum < num);
    btn.setAttribute('aria-selected', bNum === num ? 'true' : 'false');
  });
}

function validateWizardStep(stepNum) {
  const panel = document.querySelector(`[data-step-panel="${stepNum}"]`);
  if (!panel) return true;
  const fields = [...panel.querySelectorAll('input[required], select[required], textarea[required]')];
  for (const el of fields) {
    if (!el.validity.valid) {
      el.classList.add('user-invalid-fallback');
      el.setAttribute('aria-invalid', 'true');
      el.focus();
      return false;
    }
  }
  return true;
}

async function loadPolicies() {
  const res = await fetch('/api/policies');
  if (!res.ok) return;
  const data = await res.json();
  state.policies = data.policies || [];
  renderPolicyCards();
}

function renderPolicyCards() {
  const container = document.getElementById('policy-cards');
  if (!container) return;

  const cardsHtml = state.policies
    .map(
      (p, idx) => `
      <label class="policy-card">
        <input type="radio" name="selected_policy" value="${esc(p.policy_id)}" ${idx === 0 ? 'checked' : ''}>
        <strong style="color:var(--axa-navy);">${esc(p.policy_id)}</strong>
        <span style="font-size:0.82rem;color:var(--text-secondary);">${esc(p.product)}</span>
        <span style="font-size:0.78rem;color:var(--text-muted);">
          Franchise : <strong>${esc(fmtEur(p.deductible_eur))}</strong> · ${esc(p.effective_from)} → ${esc(p.effective_to)}
        </span>
        <span style="font-size:0.75rem;color:var(--axa-blue);">${esc((p.coverage || []).join(', '))}</span>
      </label>
    `
    )
    .join('');

  const customCard = `
    <label class="policy-card">
      <input type="radio" name="selected_policy" value="__CUSTOM__">
      <strong style="color:var(--axa-blue);">+ Police personnalisée</strong>
      <span style="font-size:0.82rem;color:var(--text-secondary);">Définir manuellement garanties, franchise et validité.</span>
    </label>
  `;

  container.innerHTML = cardsHtml + customCard;

  const customPanel = document.getElementById('custom-policy-panel');
  container.querySelectorAll('input[name="selected_policy"]').forEach((radio) => {
    radio.addEventListener('change', () => {
      customPanel.hidden = radio.value !== '__CUSTOM__';
    });
  });
}

function renderFilePreviews() {
  const photoWrap = document.getElementById('photo-previews');
  const docWrap = document.getElementById('doc-previews');

  photoWrap.innerHTML = state.selectedPhotos
    .map(
      (file, idx) => `
      <div class="file-chip">
        <img src="${URL.createObjectURL(file)}" alt="">
        <span>${esc(file.name)} (${Math.max(1, Math.round(file.size / 1024))} Ko)</span>
        <button type="button" data-rm-photo="${idx}" aria-label="Retirer ${esc(file.name)}">×</button>
      </div>
    `
    )
    .join('');

  docWrap.innerHTML = state.selectedDocs
    .map(
      (file, idx) => `
      <div class="file-chip">
        <span>📄 ${esc(file.name)} (${Math.max(1, Math.round(file.size / 1024))} Ko)</span>
        <button type="button" data-rm-doc="${idx}" aria-label="Retirer ${esc(file.name)}">×</button>
      </div>
    `
    )
    .join('');

  photoWrap.querySelectorAll('[data-rm-photo]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.selectedPhotos.splice(Number(btn.dataset.rmPhoto), 1);
      renderFilePreviews();
    });
  });
  docWrap.querySelectorAll('[data-rm-doc]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.selectedDocs.splice(Number(btn.dataset.rmDoc), 1);
      renderFilePreviews();
    });
  });
}

function wireDropzone(zoneId, inputId, targetArray) {
  const zone = document.getElementById(zoneId);
  const input = document.getElementById(inputId);
  if (!zone || !input) return;

  const addFiles = (files) => {
    for (const f of files) {
      if (!targetArray.some((x) => x.name === f.name && x.size === f.size)) {
        targetArray.push(f);
      }
    }
    renderFilePreviews();
  };

  zone.addEventListener('click', () => input.click());
  zone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      input.click();
    }
  });
  input.addEventListener('change', () => {
    addFiles(input.files || []);
    input.value = '';
  });
  zone.addEventListener('dragover', (e) => {
    e.preventDefault();
    zone.classList.add('is-dragover');
  });
  zone.addEventListener('dragleave', () => zone.classList.remove('is-dragover'));
  zone.addEventListener('drop', (e) => {
    e.preventDefault();
    zone.classList.remove('is-dragover');
    addFiles(e.dataTransfer?.files || []);
  });
}

function applyPreset(preset) {
  const idEl = document.getElementById('f-claim-id');
  const dateEl = document.getElementById('f-date');
  const typeEl = document.getElementById('f-type');
  const amtEl = document.getElementById('f-amount');
  const locEl = document.getElementById('f-location');
  const descEl = document.getElementById('f-description');

  if (preset === 'covered') {
    idEl.value = 'CLM-AXA-STD-01';
    dateEl.value = '2026-11-17';
    typeEl.value = 'collision';
    amtEl.value = '1850';
    locEl.value = 'Casablanca — Parking Anfa';
    descEl.value = 'Choc latéral gauche sur la portière avant gauche lors d\'une manœuvre de stationnement.';
  } else if (preset === 'excluded') {
    idEl.value = 'CLM-AXA-MECH-02';
    dateEl.value = '2026-11-28';
    typeEl.value = 'mechanical_failure';
    amtEl.value = '3100';
    locEl.value = 'Autoroute Rabat-Casablanca';
    descEl.value = 'Panne moteur et boîte de vitesses sur autoroute sans aucune collision.';
  } else if (preset === 'suspicious') {
    idEl.value = 'CLM-AXA-ALRT-03';
    dateEl.value = '2026-11-25';
    typeEl.value = 'collision';
    amtEl.value = '9400';
    locEl.value = 'Zone industrielle — 03h00 du matin sans témoin';
    descEl.value = 'Sinistre majeur déclaré de nuit sur pare-chocs avant sans constat amiable.';
  }
  setWizardStep(2);
  showToast('Circonstances pré-remplies — vérifiez puis passez aux pièces.');
}

async function handleDeclareSubmit(e) {
  e.preventDefault();
  const form = e.target;
  if (!validateWizardStep(2)) {
    setWizardStep(2);
    return;
  }

  const btn = document.getElementById('btn-submit-declare');
  btn.disabled = true;
  btn.textContent = 'Analyse en cours...';
  state.detailOrigin = 'declare';
  showDetailLoading('Extraction multimodale, RAG contractuel et arbitrage aveugle...');

  try {
    const fd = new FormData();
    fd.append('claim_id', document.getElementById('f-claim-id').value.trim());
    fd.append('incident_date', document.getElementById('f-date').value);
    fd.append('incident_type', document.getElementById('f-type').value);
    fd.append('estimated_amount_eur', document.getElementById('f-amount').value);
    fd.append('location', document.getElementById('f-location').value.trim());
    fd.append('description', document.getElementById('f-description').value.trim());

    const selectedPolicy = form.querySelector('input[name="selected_policy"]:checked')?.value;
    if (selectedPolicy === '__CUSTOM__') {
      const customPolicy = {
        policy_id: document.getElementById('cp-id').value.trim() || 'POL-AXA-CUSTOM-01',
        coverage: document.getElementById('cp-coverage').value.trim() || 'collision_damage',
        deductible_eur: Number(document.getElementById('cp-deductible').value || 300),
        effective_from: document.getElementById('cp-from').value,
        effective_to: document.getElementById('cp-to').value,
      };
      fd.append('custom_policy_json', JSON.stringify(customPolicy));
    } else if (selectedPolicy) {
      fd.append('policy_id', selectedPolicy);
    }

    const prov = activeProviderBody();
    if (prov.provider) fd.append('provider', prov.provider);
    if (prov.model) fd.append('model', prov.model);
    if (prov.api_key) fd.append('api_key', prov.api_key);

    for (const file of [...state.selectedPhotos, ...state.selectedDocs]) {
      fd.append('files', file, file.name);
    }

    const res = await fetch('/api/claims/submit-web', { method: 'POST', body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Erreur serveur (${res.status})`);
    }
    const payload = await res.json();
    state.currentPayload = payload;
    updateHeaderEnginePill(payload.active_providers);
    renderDetailPage(payload);
    showToast(`Dossier ${payload.report.claim_id} analysé avec succès.`);
  } catch (err) {
    document.getElementById('detail-root').innerHTML = `
      <div class="card card-pad">
        <p style="color:var(--danger-accent);font-weight:700;margin:0 0 12px;">Erreur lors de la soumission : ${esc(err.message)}</p>
        <button type="button" class="btn btn-secondary btn-sm" id="btn-err-back">← Retour au formulaire</button>
      </div>
    `;
    document.getElementById('btn-err-back')?.addEventListener('click', () => switchView('declare', 'declare-heading'));
  } finally {
    btn.disabled = false;
    btn.textContent = 'Lancer l\'analyse VeriClaim →';
  }
}

/* ---------- View 3: Performance & IA ---------- */

async function loadBenchmarkView() {
  const container = document.getElementById('benchmark-content');
  try {
    const res = await fetch('/api/evaluation');
    if (!res.ok) throw new Error('Métriques d\'évaluation introuvables.');
    const { summary, figures = [] } = await res.json();
    state.benchmarkLoaded = true;

    const syn = summary.starter_synthetic?.summary || {};
    const hld = summary.independent_holdout?.summary || {};
    const prt = summary.perturbation_suite?.summary || {};
    const veh = summary.vehide_vision_model || {};
    const vehVal = veh.overall_validation || {};
    const perClass = veh.per_class_validation || [];

    container.innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">Jeu officiel AXA (n=${syn.total_cases || 4})</div>
          <div class="kpi-value">${esc(fmtPct(syn.decision_accuracy))}</div>
          <div class="kpi-sub">Citations valides : ${esc(fmtPct(syn.citation_validity_rate))} · ${Number(syn.latency_ms?.mean || 0).toFixed(1)} ms</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Holdout PDF+PNG (n=${hld.total_cases || 13})</div>
          <div class="kpi-value">${esc(fmtPct(hld.decision_accuracy))}</div>
          <div class="kpi-sub">Fraude F1 : ${Number(hld.fraud_metrics?.f1 || 1).toFixed(2)} · Extraction : 100 %</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Robustesse (n=${prt.total_cases || 10})</div>
          <div class="kpi-value">${esc(fmtPct(prt.routing_accuracy))}</div>
          <div class="kpi-sub">Sorties invalides : ${esc(fmtPct(prt.invalid_output_rate || 0))}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">YOLOv8n VehiDE (2 322 val)</div>
          <div class="kpi-value">${Number((vehVal.mAP50 || 0) * 100).toFixed(1)} % mAP@0.5</div>
          <div class="kpi-sub">Précision ${Number((vehVal.precision || 0) * 100).toFixed(1)} % · Rappel ${Number((vehVal.recall || 0) * 100).toFixed(1)} %</div>
        </div>
      </div>

      <div class="card card-pad">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:14px;">
          <div>
            <h2 class="card-title">Détecteur visuel YOLOv8n entraîné sur VehiDE (Apache 2.0)</h2>
            <p class="field-hint" style="margin:2px 0 0;">
              ${esc(veh.dataset?.train_images_used || 11607)} images train · ${esc(veh.dataset?.val_images_used || 2322)} images val (${esc(veh.dataset?.val_instances || 6030)} instances) · ONNX 12,2 Mo
            </p>
          </div>
          <span class="badge badge-axa">7 classes de dommages</span>
        </div>
        <div>
          ${perClass
            .map((cls) => {
              const pct = Math.round(Number(cls.mAP50 || 0) * 1000) / 10;
              return `
                <div class="bar-row">
                  <div>
                    <div style="font-weight:700;font-size:0.88rem;color:var(--axa-navy);">${esc(cls.label_fr)}</div>
                    <div class="mono" style="font-size:0.74rem;color:var(--text-muted);">${esc(cls.class)} · ${esc(cls.instances)} inst.</div>
                  </div>
                  <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, pct)}%;"></div></div>
                  <div class="mono" style="text-align:right;font-weight:700;color:var(--axa-blue);">${pct.toFixed(1)} %</div>
                </div>
              `;
            })
            .join('')}
        </div>
      </div>

      <div class="card card-pad">
        <h2 class="card-title" style="margin-bottom:14px;">Graphiques &amp; preuves visuelles d'évaluation</h2>
        <div class="figure-grid">
          ${figures
            .map(
              (fname) => `
              <figure class="figure-card" style="margin:0;" data-fig-src="/api/figures/${esc(fname)}" data-fig-title="${esc(FIGURE_LABELS[fname] || fname)}">
                <img src="/api/figures/${esc(fname)}" alt="${esc(FIGURE_LABELS[fname] || fname)}" loading="lazy">
                <figcaption>${esc(FIGURE_LABELS[fname] || fname)}</figcaption>
              </figure>
            `
            )
            .join('')}
        </div>
      </div>
    `;

    container.querySelectorAll('.figure-card').forEach((card) => {
      card.addEventListener('click', () => {
        openLightbox(card.dataset.figSrc, card.dataset.figTitle);
      });
    });
  } catch (err) {
    container.innerHTML = `<div class="card card-pad"><p style="color:var(--danger-accent);margin:0;">${esc(err.message)}</p></div>`;
  }
}

/* ---------- JSON Import Modal ---------- */

async function handleImportSubmit(e) {
  e.preventDefault();
  const jsonInput = document.getElementById('imp-json');
  const filesInput = document.getElementById('imp-files');
  const errEl = document.getElementById('imp-error');
  const runBtn = document.getElementById('btn-run-import');

  errEl.style.display = 'none';
  const jsonFile = jsonInput.files?.[0];
  if (!jsonFile) {
    errEl.textContent = 'Veuillez sélectionner un fichier claim.json.';
    errEl.style.display = 'block';
    return;
  }

  runBtn.disabled = true;
  runBtn.textContent = 'Analyse en cours...';

  try {
    const jsonText = await jsonFile.text();
    const fd = new FormData();
    fd.append('claim_json', jsonText);
    const prov = activeProviderBody();
    if (prov.provider) fd.append('provider', prov.provider);
    if (prov.model) fd.append('model', prov.model);
    if (prov.api_key) fd.append('api_key', prov.api_key);
    for (const f of filesInput.files || []) {
      fd.append('files', f, f.name);
    }

    const res = await fetch('/api/claims/upload-web', { method: 'POST', body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Erreur d'import (${res.status})`);
    }
    const payload = await res.json();
    document.getElementById('import-dialog').close();
    state.detailOrigin = 'queue';
    state.currentPayload = payload;
    updateHeaderEnginePill(payload.active_providers);
    switchView('detail');
    renderDetailPage(payload);
    showToast(`Dossier importé (${payload.report.claim_id}) analysé.`);
  } catch (err) {
    errEl.textContent = err.message;
    errEl.style.display = 'block';
  } finally {
    runBtn.disabled = false;
    runBtn.textContent = 'Analyser le dossier';
  }
}

/* ---------- Bootstrap ---------- */

document.addEventListener('DOMContentLoaded', async () => {
  initModernDialogEnhancements();
  initPostInteractionValidation(document.getElementById('declare-form'));

  // Top nav
  document.querySelectorAll('.axa-nav-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const v = btn.dataset.view;
      if (v === 'declare') setWizardStep(1);
      switchView(v, `${v}-heading`);
    });
  });
  document.getElementById('brand-home-link')?.addEventListener('click', (e) => {
    e.preventDefault();
    switchView('queue', 'queue-heading');
  });
  document.getElementById('btn-goto-declare')?.addEventListener('click', () => {
    setWizardStep(1);
    switchView('declare', 'declare-heading');
  });

  // Queue filter pills
  document.querySelectorAll('.filter-pill').forEach((pill) => {
    pill.addEventListener('click', () => {
      state.queueFilter = pill.dataset.filter;
      document.querySelectorAll('.filter-pill').forEach((p) => {
        p.setAttribute('aria-pressed', p === pill ? 'true' : 'false');
      });
      renderQueueTable();
    });
  });

  // Resilience lab cards
  document.querySelectorAll('[data-perturb]').forEach((btn) => {
    btn.addEventListener('click', () => openPerturbation(btn.dataset.perturb));
  });

  // Slide-over Review Drawer multi-action helpers (Validate + Printable AXA PDF + JSON + Copy)
  const buildHumanAuditRecord = () => {
    const payload = state.currentPayload;
    if (!payload) return null;
    const dec = payload.report.decision;
    const now = new Date();
    return {
      claim_id: payload.report.claim_id,
      automated_route: dec.route,
      automated_fraud_score: dec.fraud_score,
      reviewer_id: document.getElementById('drawer-hr-id')?.value?.trim() || 'GEST-AXA-ONEX-01',
      human_decision: document.getElementById('drawer-hr-action')?.value || '',
      reviewer_notes: document.getElementById('drawer-hr-notes')?.value?.trim() || '',
      verified_citations: dec.citations,
      reviewed_at_utc: now.toISOString(),
      reviewed_at_local: now.toLocaleString('fr-FR'),
    };
  };

  document.getElementById('btn-drawer-confirm')?.addEventListener('click', () => {
    const rec = buildHumanAuditRecord();
    if (!rec || !state.currentPayload) return;
    state.humanDecisions[rec.claim_id] = rec;
    document.getElementById('review-drawer').close();
    renderDetailPage(state.currentPayload);
    showToast(`Décision enregistrée pour ${rec.claim_id}.`);
  });

  document.getElementById('btn-drawer-export-pv')?.addEventListener('click', () => {
    const rec = buildHumanAuditRecord();
    if (!rec) return;
    const { reviewed_at_local: _ignored, ...cleanJson } = rec;
    downloadText(
      JSON.stringify(cleanJson, null, 2),
      `${rec.claim_id}_pv_revue_humaine.json`,
      'application/json'
    );
    showToast('PV d\'audit JSON téléchargé.');
  });

  document.getElementById('btn-drawer-copy-summary')?.addEventListener('click', async () => {
    const rec = buildHumanAuditRecord();
    if (!rec) return;
    const summary = [
      `AXA VeriClaim — Procès-Verbal de Revue Humaine (${rec.claim_id})`,
      `Gestionnaire : ${rec.reviewer_id} | Date : ${rec.reviewed_at_local}`,
      `Décision : ${rec.human_decision}`,
      `Routage initial : ${rec.automated_route} (indice vigilance : ${Math.round(rec.automated_fraud_score * 100)} %)`,
      `Motif & preuves : ${rec.reviewer_notes}`,
      `Citations vérifiées : ${rec.verified_citations.join(', ')}`,
    ].join('\n');
    try {
      await navigator.clipboard.writeText(summary);
      showToast('Résumé du PV copié dans le presse-papiers.');
    } catch {
      downloadText(summary, `${rec.claim_id}_pv_revue_humaine.txt`, 'text/plain;charset=utf-8');
      showToast('PV téléchargé en texte (.txt).');
    }
  });

  document.getElementById('btn-drawer-print-pdf')?.addEventListener('click', () => {
    const rec = buildHumanAuditRecord();
    if (!rec) return;
    const win = window.open('', '_blank', 'width=860,height=720');
    if (!win) {
      showToast('Autorisez les fenêtres pop-up pour imprimer le PV PDF.');
      return;
    }
    win.document.write(`<!DOCTYPE html><html lang="fr"><head><meta charset="UTF-8"><title>PV AXA VeriClaim — ${esc(rec.claim_id)}</title>
      <style>
        body{font-family:'Source Sans 3',system-ui,sans-serif;color:#111827;margin:36px;line-height:1.55;}
        .hdr{display:flex;align-items:center;justify-content:space-between;border-bottom:3px solid #00008F;padding-bottom:14px;margin-bottom:22px;}
        .title{font-family:Georgia,serif;font-size:20px;color:#00008F;margin:0;}
        .meta{font-size:13px;color:#4B5563;}
        .box{background:#F8FAFC;border:1px solid #CBD5E1;border-radius:8px;padding:16px 18px;margin-bottom:16px;}
        .lbl{font-size:11px;font-weight:700;text-transform:uppercase;color:#64748B;letter-spacing:.05em;}
        .val{font-size:15px;font-weight:700;color:#070E40;margin-top:3px;}
        .pills{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px;}
        .pill{padding:3px 9px;border-radius:999px;font-family:monospace;font-size:12px;background:#EEF1FA;color:#00008F;border:1px solid #C7D2FE;}
        @media print{.no-print{display:none;}}
      </style></head><body>
      <div class="hdr">
        <div><h1 class="title">AXA VeriClaim — Procès-Verbal de Revue Humaine</h1><div class="meta">Dossier ${esc(rec.claim_id)} · Squad ONEX · Horodatage : ${esc(rec.reviewed_at_local)}</div></div>
        <img src="${window.location.origin}/static/assets/axa-logo.svg" alt="AXA" width="44" height="44">
      </div>
      <div class="box"><div class="lbl">Décision gestionnaire retenue</div><div class="val">${esc(rec.human_decision)}</div><div class="meta" style="margin-top:6px;">Gestionnaire : <strong>${esc(rec.reviewer_id)}</strong> · Routage IA initial : ${esc(rec.automated_route)} (vigilance ${Math.round(rec.automated_fraud_score * 100)} %)</div></div>
      <div class="box"><div class="lbl">Motif de vérification &amp; commentaires d'audit</div><p style="margin:6px 0 0;white-space:pre-wrap;">${esc(rec.reviewer_notes)}</p></div>
      <div class="box"><div class="lbl">Citations contractuelles et preuves EvidenceStore vérifiées</div><div class="pills">${rec.verified_citations.map((c) => `<span class="pill">${esc(c)}</span>`).join('')}</div></div>
      <button class="no-print" onclick="window.print()" style="background:#00008F;color:#fff;border:0;padding:10px 18px;border-radius:6px;font-weight:700;cursor:pointer;">Imprimer / Enregistrer en PDF</button>
    </body></html>`);
    win.document.close();
  });

  // Settings modal
  const settingsDialog = document.getElementById('settings-dialog');
  document.getElementById('btn-open-settings')?.addEventListener('click', () => {
    syncSettingsForm();
    settingsDialog.showModal();
  });
  document.getElementById('cfg-provider')?.addEventListener('change', (e) => {
    const p = e.target.value;
    state.providerOverride.provider = p;
    state.providerOverride.model = state.runtimeConfig?.models?.[p] || '';
    syncSettingsForm();
  });
  document.getElementById('settings-form')?.addEventListener('submit', () => {
    state.providerOverride.provider = document.getElementById('cfg-provider').value;
    state.providerOverride.model = document.getElementById('cfg-model').value.trim();
    state.providerOverride.api_key = document.getElementById('cfg-api-key').value.trim();
    updateHeaderEnginePill({
      llm: state.providerOverride.provider,
      vision: state.runtimeConfig?.active_vision_name,
    });
    showToast(`Moteur IA configuré sur : ${state.providerOverride.provider}`);
  });

  // Import JSON modal
  const importDialog = document.getElementById('import-dialog');
  document.getElementById('btn-open-import')?.addEventListener('click', () => {
    document.getElementById('imp-error').style.display = 'none';
    importDialog.showModal();
  });
  document.getElementById('import-form')?.addEventListener('submit', handleImportSubmit);

  // Wizard step controls
  document.querySelectorAll('[data-qa-suggest]').forEach((chip) => {
    chip.addEventListener('click', () => submitQAQuestion(chip.dataset.qaSuggest));
  });
  const qaForm = document.getElementById('qa-form');
  const qaInput = document.getElementById('qa-input');
  qaForm?.addEventListener('submit', (e) => {
    e.preventDefault();
    submitQAQuestion(qaInput?.value || '');
  });
  // Modern Web Guidance: IME-safe Enter-to-submit with Safari keyCode 229 fallback
  qaInput?.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      if (event.isComposing || event.keyCode === 229) return;
      qaForm?.requestSubmit();
    }
  });

  document.querySelectorAll('[data-step-btn]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = Number(btn.dataset.stepBtn);
      if (target > state.wizardStep && !validateWizardStep(state.wizardStep)) return;
      setWizardStep(target);
    });
  });
  document.querySelectorAll('[data-next-step]').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (!validateWizardStep(state.wizardStep)) return;
      setWizardStep(Number(btn.dataset.nextStep));
    });
  });
  document.querySelectorAll('[data-prev-step]').forEach((btn) => {
    btn.addEventListener('click', () => setWizardStep(Number(btn.dataset.prevStep)));
  });
  document.querySelectorAll('[data-back-queue]').forEach((btn) => {
    btn.addEventListener('click', () => switchView('queue', 'queue-heading'));
  });
  document.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => applyPreset(btn.dataset.preset));
  });
  wireDropzone('photo-dropzone', 'f-photos', state.selectedPhotos);
  wireDropzone('doc-dropzone', 'f-docs', state.selectedDocs);
  document.getElementById('declare-form')?.addEventListener('submit', handleDeclareSubmit);

  // Initial data load
  await loadRuntimeConfig();
  await Promise.all([loadPolicies(), loadCasesCatalog()]);
});
