const $ = (id) => document.getElementById(id);
let trained = false;

function setSource(source) {
  document.querySelectorAll('.source-option').forEach(el => el.classList.remove('selected'));
  $(source === 'demo' ? 'demo-option' : 'upload-option').classList.add('selected');
  $('upload-area').classList.toggle('show', source === 'upload');
  if (source === 'demo') $('csv-file').value = '';
}
document.querySelectorAll('input[name="source"]').forEach(el => el.addEventListener('change', e => setSource(e.target.value)));
$('csv-file').addEventListener('change', e => $('file-name').textContent = e.target.files[0]?.name || '');

function pct(value) { return `${(Number(value) * 100).toFixed(1)}%`; }
function safe(text) { return String(text).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }

$('train-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  $('train-error').textContent = '';
  const source = document.querySelector('input[name="source"]:checked').value;
  const file = $('csv-file').files[0];
  if (source === 'upload' && !file) { $('train-error').textContent = 'Please choose a CSV file to upload.'; return; }
  const data = new FormData();
  data.append('target', $('target').value.trim() || 'Diagnosis');
  data.append('selector', $('selector').value);
  if (source === 'upload') data.append('file', file);
  $('train-btn').disabled = true; $('train-btn').innerHTML = 'Training models…'; $('train-progress').classList.add('show');
  try {
    const response = await fetch('/api/train', {method:'POST', body:data});
    const result = await response.json();
    if (!response.ok || !result.ok) throw new Error(result.error || 'Training failed.');
    trained = true;
    $('stat-rows').textContent = result.rows.toLocaleString();
    $('stat-source').textContent = result.source.length > 34 ? result.source.slice(0,31)+'…' : result.source;
    $('stat-model').textContent = result.best.replace('Support Vector Machine','SVM').replace('K-Nearest Neighbors','KNN');
    $('evaluation-status').textContent = 'EVALUATION COMPLETE';
    $('best-label').textContent = 'BEST MODEL · '+result.best.toUpperCase();
    $('test-count').textContent = `${result.test_rows} holdout records`;
    $('metrics-body').innerHTML = result.results.map((m,i)=>`<tr><td>${safe(m.model)} ${i===0?'<span class="model-badge">TOP SCORE</span>':''}</td><td class="${i===0?'metric-strong':''}">${pct(m.accuracy)}</td><td>${pct(m.precision)}</td><td>${pct(m.recall)}</td><td class="${i===0?'metric-strong':''}">${pct(m.f1)}</td><td>${m.roc_auc===null?'—':Number(m.roc_auc).toFixed(3)}</td></tr>`).join('');
    $('feature-chips').innerHTML = (result.selected.length ? result.selected : result.features).map(x=>`<span class="feature-chip">${safe(x)}</span>`).join('');
    const top = result.results[0];
    $('model-insight').innerHTML = `<b>${safe(result.best)}</b> ranked highest on the held-out test set with a weighted F1-score of <b>${pct(top.f1)}</b> and accuracy of <b>${pct(top.accuracy)}</b>. The selected pipeline retained ${top.selected_features.length} encoded feature(s). These metrics describe this dataset split only; they are not clinical validation.`;
    $('train-progress').classList.remove('show');
    $('predict-btn').disabled = false;
    $('prediction').scrollIntoView({behavior:'smooth',block:'start'});
  } catch (error) { $('train-error').textContent = error.message; }
  finally { $('train-btn').disabled = false; $('train-btn').innerHTML = 'Train & compare models <span>↗</span>'; $('train-progress').classList.remove('show'); }
});

$('predict-form').addEventListener('submit', async (event) => {
  event.preventDefault(); $('predict-error').textContent = '';
  if (!trained) { $('predict-error').textContent = 'Train a model in the Model laboratory before generating a prediction.'; return; }
  const payload = Object.fromEntries(new FormData(event.currentTarget).entries());
  $('predict-btn').disabled = true; $('predict-btn').textContent = 'Analysing…';
  try {
    const response = await fetch('/api/predict', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    const result = await response.json();
    if (!response.ok || !result.ok) throw new Error(result.error || 'Prediction failed.');
    $('result-panel').innerHTML = `<div class="result-content"><div class="result-kicker">MODEL ASSESSMENT · ${safe(result.model.toUpperCase())}</div><h3>${safe(result.prediction)}</h3><div class="subline">Highest model probability · ${pct(result.probability)}</div><div class="confidence-row"><span>Top class probability</span><b>${pct(result.probability)}</b></div><div class="confidence-track"><span style="width:${Math.max(2,Math.min(100,result.probability*100))}%"></span></div><div class="prob-list">${result.probabilities.map(p=>`<div class="prob-item"><span>${safe(p.label)}</span><b>${pct(p.value)}</b></div>`).join('')}</div><div class="rule-result"><b>Hormone-rule observation</b><small>${safe(result.thyroid_status)} · ${safe(result.rule)}</small></div><div class="disclaimer">${safe(result.disclaimer)}</div></div>`;
  } catch(error) { $('predict-error').textContent = error.message; }
  finally { $('predict-btn').disabled = false; $('predict-btn').innerHTML = 'Generate prediction <span>↗</span>'; }
});

async function checkStatus() {
  try { const r = await fetch('/api/status'); const s = await r.json(); if (s.trained) { trained = true; $('stat-rows').textContent = s.rows.toLocaleString(); $('stat-model').textContent = s.best; $('stat-source').textContent = s.source; $('predict-btn').disabled = false; } }
  catch (_) { /* server not ready yet */ }
}
$('predict-btn').disabled = true;
checkStatus();
