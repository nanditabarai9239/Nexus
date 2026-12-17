const $ = id => document.getElementById(id);
const percent = x => `${(x * 100).toFixed(0)}%`;
const charts = {};
let current = null;      // the model being shown
let chatHistory = [];
let aiAvailable = false;

// ---------- Helpers ----------

// Builds an element. Text is always set with textContent, so data from a CSV can never run as code.
function make(tag, text, className) {
    const el = document.createElement(tag);
    if (text !== undefined && text !== null) el.textContent = text;
    if (className) el.className = className;
    return el;
}

function addRow(table, cells) {
    const tr = make('tr');
    cells.forEach(cell => {
        const td = make('td');
        td.append(cell instanceof Node ? cell : String(cell));
        tr.append(td);
    });
    table.append(tr);
}

async function api(path, options = {}) {
    if (options.json) {
        options = { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(options.json) };
    }
    let response;
    try {
        response = await fetch(`/api/${path}`, options);
    } catch {
        throw new Error('Could not reach the server. Check your connection and try again.');
    }
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
        throw new Error(typeof data.detail === 'string' ? data.detail : 'Something went wrong. Please try again.');
    }
    return data;
}

function drawBarChart(id, labels, series, { horizontal = false, percentAxis = false } = {}) {
    if (typeof Chart === 'undefined') return;
    if (charts[id]) charts[id].destroy();
    const colors = ['#2563eb', '#f59e0b', '#10b981', '#8b5cf6', '#ef4444', '#64748b'];
    charts[id] = new Chart($(id), {
        type: 'bar',
        data: {
            labels,
            datasets: series.map((s, i) => ({ label: s.name, data: s.values, backgroundColor: colors[i % 6], borderRadius: 4 })),
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            indexAxis: horizontal ? 'y' : 'x',
            plugins: { legend: { display: series.length > 1 } },
            scales: { [horizontal ? 'x' : 'y']: { beginAtZero: true, max: percentAxis ? 100 : undefined } },
        },
    });
}

// ---------- Tabs ----------

document.querySelectorAll('[data-tab]').forEach(tab => tab.addEventListener('click', () => {
    document.querySelectorAll('[data-tab]').forEach(t => t.classList.toggle('active', t === tab));
    document.querySelectorAll('.tab-content').forEach(s => s.classList.toggle('active', s.id === tab.dataset.tab));
    document.body.dataset.page = tab.dataset.tab;
    if (tab.dataset.tab === 'history') loadHistory().catch(showPageError);
}));

function showPageError(error) {
    $('current-model').textContent = error.message;
}

// ---------- Load the current model into every tab ----------

async function loadModel() {
    current = await api('model');
    $('current-model').textContent = `Showing: ${current.filename} · predicts "${current.target_col}"`;
    showOverview();
    showData();
    showPredictForm();
    resetList();
    fillInsightOptions();
    resetChat();
}

// 0.73 -> "7 in 10"
function inTen(x) {
    if (x >= 0.95) return x >= 0.995 ? 'All' : 'Over 9 in 10';
    if (x < 0.05) return 'Almost none';
    return `${Math.round(x * 10)} in 10`;
}

// One idea per card: the plain answer is large, and its technical name sits under it
function addCard(big, plain, technical) {
    const card = make('div', null, 'metric-card');
    card.append(make('div', big, 'big'), make('div', plain, 'plain'), make('div', technical, 'technical'));
    $('score-cards').append(card);
}

function getVerdict(m, rows, answer) {
    if (m.roc_auc > 0.99) {
        return ['Almost perfect, so double-check it',
            `Scores this high can mean a column gives the answer away, for example one filled in after ${current.target_col} was already known.`];
    }
    if (m.roc_auc >= 0.9) return [`Very good at predicting ${answer}`, `You can rely on it to sort your ${rows}, but still check important decisions yourself.`];
    if (m.roc_auc >= 0.8) return [`Good at predicting ${answer}`, `Use it to decide which ${rows} to look at first, not as a final answer.`];
    if (m.roc_auc >= 0.7) return [`Fair at predicting ${answer}`, 'It is better than guessing, but it will be wrong often. Treat its answers as hints.'];
    return [`Weak at predicting ${answer}`, 'It does little better than guessing. More rows, or columns more closely linked to the answer, may help.'];
}

function showOverview() {
    const m = current.metrics;
    const target = current.target_col;
    const rows = current.profile.row_name;
    const focus = m.focus_class;
    const answer = focus !== null ? `${target}: ${focus}` : target;

    const [title, text] = getVerdict(m, rows, answer);
    $('verdict-title').textContent = title;
    $('verdict-text').textContent = text + (m.test_rows < 100 ? ` Only ${m.test_rows} ${rows} were used for testing, so these numbers are rough.` : '');

    $('score-cards').replaceChildren();
    if (focus !== null) {
        addCard(inTen(m.recall), `of the ${rows} with ${answer} are found`, `Recall ${percent(m.recall)}`);
        addCard(inTen(m.precision), `of its "${focus}" answers are right`, `Precision ${percent(m.precision)}`);
    } else {
        addCard(inTen(m.recall), `of each ${target} group are found, on average`, `Macro recall ${percent(m.recall)}`);
        addCard(inTen(m.precision), 'of its answers are right for each group, on average', `Macro precision ${percent(m.precision)}`);
    }
    addCard(inTen(m.accuracy), 'of all its answers are right', `Accuracy ${percent(m.accuracy)}. Always giving the most common answer: ${percent(m.baseline_accuracy)}`);
    addCard(percent(m.roc_auc), focus !== null ? `of the time, it ranks a real "${focus}" above the others` : 'of the time, it ranks the right group higher', `ROC-AUC ${m.roc_auc.toFixed(2)}. Guessing gets 0.50`);

    $('patterns-title').textContent = `What goes with ${answer}`;
    $('patterns').replaceChildren(...(m.patterns.length ? m.patterns : ['No single column stands out on its own.']).map(p => make('li', p)));
    const important = Object.entries(m.feature_importance).filter(([, score]) => score > 0).slice(0, 6);
    drawBarChart('feature-chart', important.map(([name]) => name), [{ name: 'Drop in F1', values: important.map(([, score]) => score) }], { horizontal: true });

    const total = m.test_rows.toLocaleString();
    $('test-title').textContent = `Tested on ${total} ${rows} it had never seen`;
    if (focus !== null) {
        const f = m.classes.indexOf(focus);
        const found = m.confusion_matrix[f][f];
        $('test-text').textContent = `It found ${found} of the ${found + m.confusion_matrix[f][1 - f]} with ${answer}, and raised ${m.confusion_matrix[1 - f][f]} false alarms.`;
    } else {
        $('test-text').textContent = 'Each row is the real answer, and each column is what the model said.';
    }
    const table = make('table', null, 'data-table');
    addRow(table, ['', ...m.classes.map(c => make('strong', `Said ${c}`))]);
    m.confusion_matrix.forEach((row, i) => addRow(table, [make('strong', `Was ${m.classes[i]}`), ...row]));
    $('confusion').replaceChildren(table);

    $('chosen-title').textContent = m.leaderboard.length > 1 ? `${m.best_model_name} won out of ${m.leaderboard.length} models` : `Uses one model: ${m.best_model_name}`;
    $('leaderboard').replaceChildren();
    m.leaderboard.forEach(row => addRow($('leaderboard'), [row.model, row.cv_f1.toFixed(3), `${row.time_sec.toFixed(1)}s`]));
}

function showData() {
    const p = current.profile;
    const cells = p.rows * p.columns.length;
    const unused = p.columns.filter(c => c.ignored).length;
    $('data-title').textContent = `${p.rows.toLocaleString()} ${p.row_name}, ${p.columns.length} columns`;
    $('data-text').textContent = (p.missing_total
        ? `${p.missing_total.toLocaleString()} cells are empty (${(p.missing_total / cells * 100).toFixed(2)}%). Nexus fills them with the median or the most common value.`
        : 'No cells are empty.') + (unused ? ` ${unused} ${unused === 1 ? 'column is' : 'columns are'} not used, for the reason shown below.` : '');

    $('columns-table').replaceChildren();
    p.columns.forEach(c => {
        const name = make('div', c.name);
        if (c.name === current.target_col) name.append(make('div', 'What the model predicts', 'tag'));
        if (c.ignored) name.append(make('div', `Not used: ${c.ignored}`, 'tag muted'));
        addRow($('columns-table'), [name, c.type, c.missing.toLocaleString(), c.unique.toLocaleString(), c.summary]);
    });

    const { labels, values } = p.correlation;
    if (!labels.length) {
        $('heatmap').replaceChildren(make('p', 'This needs at least two number columns.', 'hint'));
        return;
    }
    const table = make('table', null, 'heatmap');
    addRow(table, ['', ...labels.map(l => make('strong', l))]);
    values.forEach((row, i) => {
        addRow(table, [make('strong', labels[i]), ...row.map(v => (v === null ? '–' : v.toFixed(2)))]);
        row.forEach((v, j) => {
            // Blue for positive, orange for negative, stronger color for a stronger link
            const rgb = v < 0 ? '245, 158, 11' : '37, 99, 235';
            const cell = table.lastChild.children[j + 1];
            cell.style.background = `rgba(${rgb}, ${Math.abs(v || 0) * 0.85})`;
            if (v > 0.6) cell.style.color = '#ffffff';
        });
    });
    $('heatmap').replaceChildren(table);
}

// ---------- Upload and train ----------

// Reads the column names from the first line of the CSV (names may be inside quotes)
function readHeader(text) {
    const names = [];
    let name = '', quoted = false;
    for (const ch of text.replace(/^\uFEFF/, '')) {
        if (ch === '"') quoted = !quoted;
        else if (ch === ',' && !quoted) { names.push(name.trim()); name = ''; }
        else if ((ch === '\n' || ch === '\r') && !quoted) break;
        else name += ch;
    }
    names.push(name.trim());
    return names.filter(Boolean);
}

function setUploadStatus(text, type = '') {
    $('upload-status').textContent = text;
    $('upload-status').className = `upload-status ${type}`;
}

$('dataset-upload').addEventListener('change', async () => {
    const file = $('dataset-upload').files[0];
    $('upload-options').hidden = true;
    if (!file) return;
    $('upload-label').textContent = file.name;
    const names = readHeader(await file.slice(0, 100000).text());
    if (names.length < 2) return setUploadStatus('This does not look like a CSV with several columns.', 'error');
    $('target-select').replaceChildren(...names.map(n => new Option(n, n)));
    $('target-select').selectedIndex = names.length - 1;
    $('upload-options').hidden = false;
    setUploadStatus('');
});

$('train-btn').addEventListener('click', async () => {
    const form = new FormData();
    form.append('file', $('dataset-upload').files[0]);
    form.append('target_col', $('target-select').value);
    form.append('strategy', $('strategy-select').value);
    form.append('row_name', $('row-name').value);
    $('train-btn').disabled = true;
    setUploadStatus('Training. This can take a few minutes on the free server...');
    try {
        await api('upload', { method: 'POST', body: form });
        await loadModel();
        setUploadStatus('Done. Every page now shows your data.', 'success');
        document.querySelector('[data-tab="overview"]').click();
    } catch (error) {
        setUploadStatus(error.message, 'error');
    } finally {
        $('train-btn').disabled = false;
    }
});

// ---------- Insights ----------

function fillInsightOptions() {
    const names = current.profile.columns.filter(c => !c.ignored).map(c => c.name);
    ['insight-var-1', 'insight-var-2'].forEach(id => $(id).replaceChildren(...names.map(n => new Option(n, n))));
    const strongest = Object.keys(current.metrics.feature_importance)[0];
    $('insight-var-1').value = strongest;
    $('insight-var-2').value = current.target_col;
    $('insight-results').hidden = true;
    $('insight-error').textContent = '';
}

let chartRequest = null;
$('insight-form').addEventListener('submit', async event => {
    event.preventDefault();
    $('insight-error').textContent = '';
    const request = { var1: $('insight-var-1').value, var2: $('insight-var-2').value };
    try {
        const chart = await api('chart', { json: request });
        chartRequest = request;
        $('insight-results').hidden = false;
        $('insight-text').hidden = true;
        $('explain-btn').hidden = !aiAvailable;
        $('insight-title').textContent = chart.title;
        drawBarChart('insight-chart', chart.labels, chart.series, { percentAxis: chart.percent });
    } catch (error) {
        $('insight-results').hidden = true;
        $('insight-error').textContent = error.message;
    }
});

$('explain-btn').addEventListener('click', async () => {
    $('explain-btn').disabled = true;
    $('insight-text').hidden = false;
    $('insight-text').textContent = 'Thinking...';
    try {
        $('insight-text').textContent = (await api('explain', { json: chartRequest })).text;
    } catch (error) {
        $('insight-text').textContent = error.message;
    } finally {
        $('explain-btn').disabled = false;
    }
});

// ---------- Predict ----------

function showPredictForm() {
    $('predict-title').textContent = `Check one: ${current.target_col}`;
    $('prediction-result').hidden = true;
    const groups = current.schema.map((column, i) => {
        const group = make('div', null, 'form-group');
        const label = make('label', column.name);
        label.htmlFor = `input-${i}`;
        let input;
        if (column.type === 'categorical') {
            input = make('select');
            input.append(...column.options.map(o => new Option(o, o)));
        } else {
            input = make('input');
            input.type = 'number';
            input.step = 'any';
            input.value = column.default;
            input.placeholder = `${column.min} to ${column.max}`;
        }
        input.id = `input-${i}`;
        input.dataset.column = column.name;
        group.append(label, input);
        return group;
    });
    // The server sends the most important columns first, so show six and fold the rest
    const visible = groups.length <= 8 ? groups.length : 6;
    $('form-grid').replaceChildren(...groups.slice(0, visible));
    $('form-grid-more').replaceChildren(...groups.slice(visible));
    $('more-inputs').hidden = visible === groups.length;
    $('more-inputs').open = false;
    $('more-summary').textContent = `More details (${groups.length - visible})`;
}

$('predict-form').addEventListener('submit', async event => {
    event.preventDefault();
    const inputs = {};
    $('predict-form').querySelectorAll('[data-column]').forEach(el => { inputs[el.dataset.column] = el.value; });
    const box = $('prediction-result');
    box.hidden = false;
    box.className = 'prediction-result';
    box.textContent = 'Working...';
    try {
        const result = await api('predict', { json: { inputs } });
        box.classList.add(result.prediction === result.focus_class ? 'flagged' : 'normal');
        box.replaceChildren(make('strong', `${result.target_col}: ${result.prediction}`));
        if (result.reasons.length) {
            const points = result.reasons.map(r => `${r.column} is ${r.value} (+${Math.round(r.effect * 100)} points)`);
            box.append(make('div', `Mostly because ${points.join(', ')}.`));
        }
        box.append(make('div', `Model score ${percent(result.confidence)}. A guide, not an exact chance.`, 'hint'));
    } catch (error) {
        box.classList.add('flagged');
        box.textContent = error.message;
    }
});

// ---------- Check a whole list ----------

let listCsv = '';

function resetList() {
    $('list-title').textContent = `Check a list of ${current.profile.row_name}`;
    $('sample-btn').hidden = !current.is_demo;
    $('list-results').hidden = true;
    $('list-status').textContent = '';
}

async function checkList(file) {
    $('list-results').hidden = true;
    $('list-status').className = '';
    $('list-status').textContent = 'Checking...';
    const form = new FormData();
    form.append('file', file);
    try {
        const r = await api('predict-list', { method: 'POST', body: form });
        const total = Object.values(r.counts).reduce((a, b) => a + b, 0);
        const summary = r.focus_class !== null
            ? `${(r.counts[r.focus_class] || 0).toLocaleString()} of ${total.toLocaleString()} ${current.profile.row_name} may have ${r.target_col}: ${r.focus_class}. The highest scores are on top.`
            : `${total.toLocaleString()} checked: ${Object.entries(r.counts).map(([k, v]) => `${v} ${k}`).join(', ')}.`;
        $('list-status').textContent = summary
            + (r.missing.length ? ` Missing columns were filled with typical values: ${r.missing.join(', ')}.` : '')
            + (total > r.rows.length ? ` Showing the first ${r.rows.length}.` : '');

        const head = make('tr');
        r.columns.forEach((name, i) => head.append(make('th', i === 0 ? r.target_col : i === 1 ? 'Model score' : name)));
        const body = make('tbody');
        r.rows.forEach(row => {
            addRow(body, row.map((v, i) => (i === 1 ? percent(v) : v)));
            if (row[0] === r.focus_class) body.lastChild.className = 'flagged';
        });
        const thead = make('thead');
        thead.append(head);
        $('list-table').replaceChildren(thead, body);
        listCsv = r.csv;
        $('list-results').hidden = false;
    } catch (error) {
        $('list-status').className = 'error-text';
        $('list-status').textContent = error.message;
    }
}

$('list-upload').addEventListener('change', async () => {
    const file = $('list-upload').files[0];
    if (file) await checkList(file);
    $('list-upload').value = ''; // so the same file can be chosen again
});

$('sample-btn').addEventListener('click', async () => {
    const response = await fetch('/sample_customers.csv');
    await checkList(new File([await response.blob()], 'sample_customers.csv'));
});

$('list-download').addEventListener('click', () => {
    const link = make('a');
    link.href = URL.createObjectURL(new Blob(['\uFEFF' + listCsv], { type: 'text/csv' }));
    link.download = 'nexus_results.csv';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
});

// ---------- AI assistant ----------

function addMessage(role, text) {
    const message = make('div', null, `message ${role}`);
    message.append(make('div', text, 'bubble'));
    $('chat-history').append(message);
    $('chat-history').scrollTop = $('chat-history').scrollHeight;
    return message;
}

function resetChat() {
    chatHistory = [];
    $('chat-history').replaceChildren();
    $('chat-input').disabled = $('send-btn').disabled = !aiAvailable;
    addMessage('system', aiAvailable
        ? `Ask me about "${current.filename}", or describe a case and I'll run a prediction.`
        : 'The AI assistant is not set up on this server. Everything else works without it.');
}

$('chat-form').addEventListener('submit', async event => {
    event.preventDefault();
    const text = $('chat-input').value.trim();
    if (!text) return;
    $('chat-input').value = '';
    $('send-btn').disabled = true;
    addMessage('user', text);
    const waiting = addMessage('system', 'Thinking...');
    try {
        const { reply } = await api('chat', { json: { message: text, history: chatHistory.slice(-5) } });
        waiting.remove();
        addMessage('system', reply);
        chatHistory.push({ role: 'user', content: text }, { role: 'assistant', content: reply.slice(0, 5000) });
    } catch (error) {
        waiting.remove();
        addMessage('system', error.message);
    } finally {
        $('send-btn').disabled = false;
    }
});

// ---------- History ----------

async function loadHistory() {
    const { models, predictions, lists } = await api('history');
    $('models-table').replaceChildren();
    models.forEach(m => {
        let action = make('span', 'In use', 'tag');
        if (!m.current) {
            action = make('button', 'Use this', 'btn-secondary small');
            action.addEventListener('click', async () => {
                try {
                    await api(`models/${m.id}/use`, { method: 'POST' });
                    await loadModel();
                    await loadHistory();
                } catch (error) { showPageError(error); }
            });
        }
        const file = make('div', m.filename);
        const wrapper = make('div');
        wrapper.append(action);
        file.append(wrapper);
        addRow($('models-table'), [file, m.target_col, m.model, m.f1.toFixed(2)]);
    });

    $('lists-table').replaceChildren();
    if (!lists.length) addRow($('lists-table'), ['No lists yet.', '', '']);
    lists.forEach(l => addRow($('lists-table'), [l.filename, l.target_col, Object.entries(l.counts).map(([k, v]) => `${v} ${k}`).join(', ')]));

    $('predictions-table').replaceChildren();
    if (!predictions.length) addRow($('predictions-table'), ['No predictions yet.', '', '']);
    predictions.forEach(p => {
        const details = make('details');
        details.append(make('summary', `${Object.keys(p.inputs).length} values`),
            make('div', Object.entries(p.inputs).map(([k, v]) => `${k}: ${v}`).join(', '), 'hint'));
        addRow($('predictions-table'), [`${p.target_col}: ${p.result}`, percent(p.confidence), details]);
    });
}

$('delete-btn').addEventListener('click', async () => {
    if (!confirm('Delete your uploaded files, models and predictions? This cannot be undone.')) return;
    try {
        await api('my-data', { method: 'DELETE' });
        await loadModel();
        await loadHistory();
    } catch (error) { showPageError(error); }
});

// ---------- Start ----------

(async () => {
    try {
        // The session comes first: it sets the cookie that keeps each visitor's data separate
        aiAvailable = (await api('session', { method: 'POST' })).ai_available;
        await loadModel();
    } catch (error) {
        showPageError(error);
    }
})();
