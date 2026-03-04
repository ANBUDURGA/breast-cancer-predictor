/**
 * Early Breast Cancer Risk Predictor — Frontend Logic
 * Handles form generation, API calls, result rendering, and animations.
 */

// ===== State =====
let featureInfo = [];
let samplePatients = [];

// ===== Initialisation =====
document.addEventListener('DOMContentLoaded', async () => {
    await loadFeatureNames();
    await loadSamplePatients();
    await loadModelInfo();
    setupGroupToggles();
    setupForm();
});

// ================== DATA LOADING ==================

async function loadFeatureNames() {
    try {
        const res = await fetch('/api/feature-names');
        featureInfo = await res.json();
        buildInputFields();
    } catch (e) {
        console.error('Failed to load feature names', e);
    }
}

async function loadSamplePatients() {
    try {
        const res = await fetch('/api/sample-patients');
        samplePatients = await res.json();
        renderSampleCards();
    } catch (e) {
        console.error('Failed to load samples', e);
    }
}

async function loadModelInfo() {
    try {
        const res = await fetch('/api/model-info');
        const info = await res.json();
        renderModelMetrics(info);

        // Hero stats
        const best = info.metrics[info.best_model];
        if (best) {
            document.getElementById('stat-accuracy').textContent = (best.accuracy * 100).toFixed(1) + '%';
            document.getElementById('stat-auc').textContent = best.roc_auc.toFixed(3);
        }
    } catch (e) {
        console.error('Failed to load model info', e);
    }
}

// ================== INPUT FIELDS ==================

function categorise(name) {
    if (name.startsWith('worst')) return 'worst';
    if (name.includes('error')) return 'se';
    return 'mean';
}

function buildInputFields() {
    const groups = { mean: [], se: [], worst: [] };
    featureInfo.forEach((f, idx) => {
        const cat = categorise(f.name);
        groups[cat].push({ ...f, index: idx });
    });

    Object.entries(groups).forEach(([cat, features]) => {
        const container = document.getElementById(`inputs-${cat}`);
        if (!container) return;
        container.innerHTML = '';
        features.forEach(f => {
            const div = document.createElement('div');
            div.className = 'input-group';
            const shortName = f.name.replace(/^(mean |worst )/, '').replace(/ error$/, '');
            div.innerHTML = `
                <label for="feat-${f.index}">
                    ${shortName}
                    <svg class="info-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" title="${f.description}">
                        <circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>
                    </svg>
                </label>
                <input type="number" step="any" id="feat-${f.index}" name="feat-${f.index}"
                       placeholder="${f.stats.mean !== undefined ? f.stats.mean.toFixed(2) : ''}"
                       title="${f.description}">
                <span class="input-hint">Range: ${f.stats.min?.toFixed(2)} – ${f.stats.max?.toFixed(2)}</span>
            `;
            container.appendChild(div);
        });
    });
}

// ================== SAMPLE PATIENTS ==================

function renderSampleCards() {
    const grid = document.getElementById('sample-grid');
    if (!samplePatients.length) {
        grid.innerHTML = '<div class="sample-card">No samples available</div>';
        return;
    }
    grid.innerHTML = '';
    samplePatients.forEach((p, idx) => {
        const card = document.createElement('div');
        card.className = 'sample-card';
        const tagClass = p.actual === 'Malignant' ? 'malignant' : 'benign';
        card.innerHTML = `
            <div class="sample-name">${p.label}</div>
            <div class="sample-actual">Actual: <span class="tag ${tagClass}">${p.actual}</span></div>
        `;
        card.addEventListener('click', () => loadSampleData(p));
        grid.appendChild(card);
    });
}

function loadSampleData(patient) {
    const names = featureInfo.map(f => f.name);
    names.forEach((name, idx) => {
        const input = document.getElementById(`feat-${idx}`);
        if (input && patient.features[name] !== undefined) {
            input.value = patient.features[name];
        }
    });
    // Scroll to form
    document.getElementById('predict-form').scrollIntoView({ behavior: 'smooth', block: 'start' });
    // Flash effect on inputs
    document.querySelectorAll('.input-group input').forEach(inp => {
        inp.style.borderColor = 'var(--accent)';
        setTimeout(() => inp.style.borderColor = '', 600);
    });
}

// ================== FORM HANDLING ==================

function setupForm() {
    document.getElementById('predict-form').addEventListener('submit', async (e) => {
        e.preventDefault();
        await submitPrediction();
    });
    document.getElementById('btn-clear').addEventListener('click', () => {
        document.querySelectorAll('.feature-form input[type="number"]').forEach(inp => inp.value = '');
        document.getElementById('results').style.display = 'none';
    });
}

function setupGroupToggles() {
    document.querySelectorAll('.group-header').forEach(header => {
        header.addEventListener('click', () => {
            const group = header.dataset.group;
            const inputs = document.getElementById(`inputs-${group}`);
            if (inputs) {
                inputs.classList.toggle('open');
                header.classList.toggle('expanded');
            }
        });
        // Initial state
        const group = header.dataset.group;
        if (group === 'mean') header.classList.add('expanded');
    });
}

async function submitPrediction() {
    const features = [];
    let allFilled = true;

    for (let i = 0; i < featureInfo.length; i++) {
        const input = document.getElementById(`feat-${i}`);
        if (!input || input.value === '') {
            allFilled = false;
            // Use mean as default
            features.push(featureInfo[i].stats.mean || 0);
        } else {
            features.push(parseFloat(input.value));
        }
    }

    if (!allFilled) {
        // Fill empty inputs with mean values visually
        for (let i = 0; i < featureInfo.length; i++) {
            const input = document.getElementById(`feat-${i}`);
            if (input && input.value === '') {
                input.value = (featureInfo[i].stats.mean || 0).toFixed(4);
                input.style.color = 'var(--text-dim)';
            }
        }
    }

    // Show loading
    document.getElementById('loading-overlay').style.display = 'flex';

    try {
        const res = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ features }),
        });
        const result = await res.json();

        if (result.error) {
            alert('Prediction error: ' + result.error);
            return;
        }

        renderResults(result);
    } catch (e) {
        alert('Server error: ' + e.message);
    } finally {
        document.getElementById('loading-overlay').style.display = 'none';
    }
}

// ================== RESULTS RENDERING ==================

function renderResults(result) {
    const section = document.getElementById('results');
    section.style.display = 'block';

    // Scroll to results
    setTimeout(() => {
        section.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 100);

    // --- Gauge ---
    animateGauge(result.risk_percentage);

    // --- Prediction label ---
    const label = document.getElementById('prediction-label');
    label.textContent = result.prediction;
    label.className = 'prediction-label ' + result.prediction.toLowerCase();

    // --- Classification ---
    const isMalignant = result.prediction === 'Malignant';
    const classIcon = document.getElementById('class-icon');
    classIcon.textContent = isMalignant ? '⚠' : '✓';
    classIcon.className = 'class-icon ' + (isMalignant ? 'malignant' : 'benign');

    const classText = document.getElementById('class-text');
    classText.textContent = result.prediction;
    classText.className = 'class-text ' + result.prediction.toLowerCase();

    // --- Probability bars ---
    const malPct = (result.prob_malignant * 100).toFixed(1);
    const benPct = (result.prob_benign * 100).toFixed(1);
    setTimeout(() => {
        document.getElementById('prob-malignant').style.width = malPct + '%';
        document.getElementById('prob-benign').style.width = benPct + '%';
    }, 200);
    document.getElementById('prob-malignant-val').textContent = malPct + '%';
    document.getElementById('prob-benign-val').textContent = benPct + '%';

    // --- Agreement ring ---
    animateAgreementRing(result.model_agreement);
    renderModelVotes(result.per_model, result.best_model);

    // --- Risk factors ---
    renderRiskFactors(result.risk_increasing, result.risk_decreasing);

    // --- SHAP chart ---
    renderShapChart(result.shap_features);

    // --- LIME rules ---
    renderLimeRules(result.lime_features);

    // --- Model table ---
    renderModelTable(result.per_model, result.best_model);
}

function animateGauge(pct) {
    const fill = document.getElementById('gauge-fill');
    const text = document.getElementById('gauge-text');
    const totalLength = 251.2; // approx arc length
    const offset = totalLength - (totalLength * pct / 100);

    // Animate
    fill.style.transition = 'stroke-dashoffset 1.2s ease';
    setTimeout(() => {
        fill.style.strokeDashoffset = offset;
    }, 100);

    // Counter animation
    let current = 0;
    const increment = pct / 40;
    const timer = setInterval(() => {
        current += increment;
        if (current >= pct) {
            current = pct;
            clearInterval(timer);
        }
        text.textContent = current.toFixed(1) + '%';
    }, 30);
}

function animateAgreementRing(pct) {
    const ring = document.getElementById('agreement-ring');
    const text = document.getElementById('agreement-text');
    const totalLength = 314.16;
    const offset = totalLength - (totalLength * pct / 100);

    ring.style.transition = 'stroke-dashoffset 1s ease';
    setTimeout(() => ring.style.strokeDashoffset = offset, 200);

    let current = 0;
    const increment = pct / 30;
    const timer = setInterval(() => {
        current += increment;
        if (current >= pct) { current = pct; clearInterval(timer); }
        text.textContent = current.toFixed(0) + '%';
    }, 30);
}

function renderModelVotes(perModel, bestName) {
    const container = document.getElementById('model-votes');
    container.innerHTML = '';
    Object.entries(perModel).forEach(([name, data]) => {
        const vote = document.createElement('div');
        vote.className = 'model-vote';
        const dotClass = data.label === 'Benign' ? 'benign' : 'malignant';
        vote.innerHTML = `
            <span class="dot ${dotClass}"></span>
            <span>${name}: <strong>${data.label}</strong></span>
        `;
        container.appendChild(vote);
    });
}

function renderRiskFactors(increasing, decreasing) {
    const incList = document.getElementById('risk-increasing-list');
    const decList = document.getElementById('risk-decreasing-list');

    incList.innerHTML = '';
    decList.innerHTML = '';

    if (increasing.length === 0) {
        incList.innerHTML = '<div class="risk-item" style="opacity:.5">No significant risk-increasing factors</div>';
    }
    increasing.forEach(f => {
        const item = document.createElement('div');
        item.className = 'risk-item danger';
        item.innerHTML = `
            <div class="ri-name">${f.feature}</div>
            <div class="ri-desc">${f.description}</div>
            <div class="ri-value">Value: ${f.value} | SHAP Impact: ${f.shap_value.toFixed(4)}</div>
            <div class="ri-shap danger">↑ Increases malignancy risk</div>
        `;
        incList.appendChild(item);
    });

    if (decreasing.length === 0) {
        decList.innerHTML = '<div class="risk-item" style="opacity:.5">No significant risk-decreasing factors</div>';
    }
    decreasing.forEach(f => {
        const item = document.createElement('div');
        item.className = 'risk-item safe';
        item.innerHTML = `
            <div class="ri-name">${f.feature}</div>
            <div class="ri-desc">${f.description}</div>
            <div class="ri-value">Value: ${f.value} | SHAP Impact: ${f.shap_value.toFixed(4)}</div>
            <div class="ri-shap safe">↓ Decreases malignancy risk</div>
        `;
        decList.appendChild(item);
    });
}

function renderShapChart(features) {
    const chart = document.getElementById('shap-chart');
    chart.innerHTML = '';

    // Show top 15 features
    const topFeatures = features.slice(0, 15);
    const maxAbsVal = Math.max(...topFeatures.map(f => Math.abs(f.shap_value)), 0.001);

    topFeatures.forEach(f => {
        const row = document.createElement('div');
        row.className = 'shap-bar-row';

        const isPositive = f.shap_value > 0;
        const widthPct = Math.min((Math.abs(f.shap_value) / maxAbsVal) * 45, 45);
        const barClass = isPositive ? 'positive' : 'negative';

        row.innerHTML = `
            <div class="shap-bar-label" title="${f.feature}">${f.feature}</div>
            <div class="shap-bar-container">
                <div class="shap-bar-center"></div>
                <div class="shap-bar ${barClass}" style="width: ${widthPct}%;"></div>
            </div>
        `;
        chart.appendChild(row);
    });
}

function renderLimeRules(features) {
    const container = document.getElementById('lime-rules');
    container.innerHTML = '';

    features.forEach(f => {
        const rule = document.createElement('div');
        rule.className = 'lime-rule';
        const isPositive = f.weight > 0;
        const weightClass = isPositive ? 'positive' : 'negative';
        const sign = isPositive ? '+' : '';

        rule.innerHTML = `
            <div class="lr-rule">${f.rule}</div>
            <div class="lr-weight ${weightClass}">${sign}${f.weight.toFixed(4)}</div>
        `;
        container.appendChild(rule);
    });
}

function renderModelTable(perModel, bestName) {
    const tbody = document.getElementById('model-table-body');
    tbody.innerHTML = '';

    Object.entries(perModel).forEach(([name, data]) => {
        const tr = document.createElement('tr');
        const isBest = name === bestName;
        const predClass = data.label === 'Malignant' ? 'danger' : 'safe';

        tr.innerHTML = `
            <td>${name}${isBest ? '<span class="best-badge">BEST</span>' : ''}</td>
            <td style="color: var(--${predClass}); font-weight: 600;">${data.label}</td>
            <td>${(data.prob_malignant * 100).toFixed(1)}%</td>
            <td>${(data.prob_benign * 100).toFixed(1)}%</td>
        `;
        tbody.appendChild(tr);
    });
}

function renderModelMetrics(info) {
    const grid = document.getElementById('metrics-grid');
    grid.innerHTML = '';

    Object.entries(info.metrics).forEach(([name, metrics]) => {
        const card = document.createElement('div');
        card.className = 'metric-card';
        const isBest = name === info.best_model;

        let rows = '';
        Object.entries(metrics).forEach(([key, val]) => {
            const label = key.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
            rows += `
                <div class="metric-row">
                    <span class="metric-name">${label}</span>
                    <span class="metric-val">${(val * 100).toFixed(1)}%</span>
                </div>
            `;
        });

        card.innerHTML = `
            <h4>${name} ${isBest ? '<span class="best-tag">★ Best Model</span>' : ''}</h4>
            ${rows}
        `;
        grid.appendChild(card);
    });
}
