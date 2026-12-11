'use strict';

const colors = ['#17677a', '#bd612c'];
const model = value => value == null ? '—' : value === 0 ? 'Failed' : `${value}G`;
const supported = value => Number.isFinite(value);
const number = value => supported(value) ? Number(value.toPrecision(6)).toString() :
  value === Infinity ? '∞' : value === -Infinity ? '−∞' : '—';
const count = value => supported(value) ? value.toLocaleString('en-US') : '—';
const escapeHTML = value => String(value ?? '').replace(/[&<>"']/g, char => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
})[char]);
const standardNames = {
  1: ['Center', 'Width σ'],
  3: ['Left weight', 'Right weight', 'Center', 'Shift', 'Width σ'],
  5: ['Inner left weight', 'Inner right weight', 'Outer left weight', 'Outer right weight', 'Center', 'Inner shift', 'Outer shift', 'Width σ'],
};
const qualityFields = {
  weighted_sse: 'Weighted SSE', unweighted_sse: 'Unweighted SSE',
  heldout_weighted_sse: 'Held-out weighted SSE', heldout_unweighted_sse: 'Held-out unweighted SSE',
  bic: 'Approximate BIC', reduced_chi2: 'Reduced χ²', jacobian_rank: 'Jacobian rank',
  condition_number: 'Jacobian condition number', dof: 'Degrees of freedom',
  nfev: 'Function evaluations for chosen start', total_nfev: 'Total function evaluations',
  start_index: 'Start index', starts_attempted: 'Starts attempted', starts_converged: 'Starts converged', status: 'Solver status',
  r2_best_weighted_sse: 'Best Round 2 weighted SSE before review',
};
const qualityFlags = {
  1: 'Invalid covariance', 2: 'Coincident shifts', 4: 'Relative uncertainty',
  8: 'Global error outlier', 16: 'Invalid fit',
};

function binaryBlocks(encoded) {
  if (typeof Uint8Array.fromBase64 === 'function') return [Uint8Array.fromBase64(encoded)];
  const blocks = [];
  for (let offset = 0; offset < encoded.length; offset += 32768) {
    const decoded = atob(encoded.slice(offset, offset + 32768));
    const bytes = new Uint8Array(decoded.length);
    for (let index = 0; index < decoded.length; index += 1) bytes[index] = decoded.charCodeAt(index);
    blocks.push(bytes);
  }
  return blocks;
}

async function unpack(script) {
  if (!('DecompressionStream' in window)) {
    throw new Error('This browser cannot unpack the embedded archive. The linked numerical archives contain the same measurements.');
  }
  const blocks = binaryBlocks(script.textContent.trim());
  const stream = new Blob(blocks).stream().pipeThrough(new DecompressionStream('gzip'));
  return JSON.parse(await new Response(stream).text());
}

function readColumn(field) {
  const types = {f8: Float64Array, i4: Int32Array, u1: Uint8Array, b1: Uint8Array};
  const type = types[field.dtype];
  if (!type) throw new Error('Unknown array type in the embedded archive.');
  const length = field.shape.reduce((product, value) => product * value, 1);
  const bytes = new Uint8Array(length * type.BYTES_PER_ELEMENT);
  let position = 0;
  for (const block of binaryBlocks(field.bytes)) {
    bytes.set(block, position);
    position += block.length;
  }
  if (position !== bytes.length) throw new Error('The embedded array has an invalid length.');
  const values = new type(bytes.buffer);
  const size = field.shape.slice(1).reduce((total, value) => total * value, 1);
  const clean = field.dtype === 'b1' ? Boolean : value => Number.isNaN(value) ? null : value;
  return {
    values,
    at(row) {
      if (field.shape.length === 1) return clean(values[row]);
      const current = Array.from(values.subarray(row * size, (row + 1) * size), clean);
      if (field.shape.length === 2) return current;
      const columns = field.shape[2];
      return Array.from({length: field.shape[1]}, (_, n) => current.slice(n * columns, (n + 1) * columns));
    },
  };
}

function readFitField(field, previous) {
  if (!field.kind) return readColumn(field);
  if (!previous) throw new Error('The embedded refinement is missing its baseline field.');
  if (field.kind === 'base') return previous;
  if (field.kind !== 'patch') throw new Error('Unknown refinement field encoding.');
  const rows = readColumn(field.indices).values;
  const changes = readColumn(field.data);
  const index = new Map(Array.from(rows, (row, position) => [row, position]));
  return {at: row => index.has(row) ? changes.at(index.get(row)) : previous.at(row)};
}

function readMethod(method, size, baseline) {
  const indices = readColumn(method.indices).values;
  const rowByCandidate = new Int32Array(size).fill(-1);
  indices.forEach((value, row) => { rowByCandidate[value] = row; });
  const labels = Object.fromEntries(Object.entries(method.labels).map(([field, column]) => [field, readColumn(column)]));
  const families = Object.fromEntries(Object.entries(method.families).map(([family, fields]) => [
    family, Object.fromEntries(Object.entries(fields).map(([field, column]) => [
      field, readFitField(column, baseline?.familyColumn(family, field)),
    ])),
  ]));
  return {
    id: method.id,
    label: method.label,
    parameters: method.parameters,
    triggers: method.triggers,
    residual: method.residual,
    familyColumn: (family, field) => families[family]?.[field],
    finalAt(index) {
      const row = rowByCandidate[index];
      return row >= 0 ? labels.final.at(row) : null;
    },
    rowAt(index) {
      const row = rowByCandidate[index];
      if (!(row >= 0)) return null;
      const result = Object.fromEntries(Object.entries(labels).map(([field, column]) => [field, column.at(row)]));
      result.families = Object.fromEntries(Object.entries(families).map(([family, fields]) => [
        family, Object.fromEntries(Object.entries(fields).map(([field, column]) => [field, column.at(row)])),
      ]));
      return result;
    },
  };
}

function pdf(x, mean, width) {
  return Math.exp(-0.5 * ((x - mean) / width) ** 2) / (Math.sqrt(2 * Math.PI) * width);
}

function mixture(x, family, p, width) {
  if (family === 1) {
    return (p.length === 2 ? 1 : p[0]) * pdf(x, p.at(-2), p.at(-1)) * width;
  }
  if (family === 3) {
    return (p[0] * pdf(x, p[2] - p[3], p[4]) + (1 - p[0] - p[1]) * pdf(x, p[2], p[4]) +
      p[1] * pdf(x, p[2] + p[3], p[4])) * width;
  }
  return (p[0] * pdf(x, p[4] - p[5], p[7]) + p[1] * pdf(x, p[4] + p[5], p[7]) +
    p[2] * pdf(x, p[4] - p[6], p[7]) + p[3] * pdf(x, p[4] + p[6], p[7]) +
    (1 - p.slice(0, 4).reduce((a, b) => a + b, 0)) * pdf(x, p[4], p[7])) * width;
}

function curveChart(x, observed, curves, densityTitle, residuals = false) {
  if (!x.length) return '<p>There are no stored histogram bins for this pixel.</p>';
  const geometry = {left: 61, right: 702, top: 16, bottom: 207};
  const {left, right, top, bottom} = geometry;
  const xStart = x[0];
  const xSpan = x.length > 1 ? x.at(-1) - xStart : 1;
  const values = residuals ? curves.flatMap(curve => curve.values) : observed.concat(curves.flatMap(curve => curve.values));
  const peak = values.reduce((limit, value) => Math.max(limit, Math.abs(value)), 0) * 1.05 || 1;
  const low = residuals ? -peak : 0;
  const range = peak - low;
  const positionX = value => left + (value - xStart) / xSpan * (right - left);
  const positionY = value => bottom - (value - low) / range * (bottom - top);
  const path = series => series.map((value, index) => `${index ? 'L' : 'M'}${positionX(x[index]).toFixed(2)},${positionY(value).toFixed(2)}`).join('');
  const xTicks = Array.from({length: 5}, (_, index) => xStart + xSpan * index / 4);
  const yTicks = Array.from({length: 4}, (_, index) => low + range * index / 3);
  const grid = yTicks.map(value => {
    const y = positionY(value);
    return `<path d="M${left},${y}H${right}" stroke="#dde8ec"/><text x="${left - 7}" y="${y + 4}" text-anchor="end">${escapeHTML(number(value))}</text>`;
  }).join('');
  const labels = xTicks.map(value => `<text x="${positionX(value)}" y="${bottom + 17}" text-anchor="middle">${escapeHTML(number(value))}</text>`).join('');
  const bars = residuals ? '' : observed.map((value, index) => `<path d="M${positionX(x[index])},${bottom}V${positionY(value)}" stroke="#9fbac4" stroke-width="${Math.min(14, (right - left) / Math.max(x.length, 1))}"/>`).join('');
  const zero = residuals ? `<path d="M${left},${positionY(0)}H${right}" stroke="#6b8491"/>` : '';
  const lines = curves.map(curve => `<path d="${path(curve.values)}" fill="none" stroke="${curve.color}" stroke-width="1.7"/>`).join('');
  const title = residuals ? 'Observed minus fitted' : densityTitle;
  return `<svg class="chart" viewBox="0 0 720 251" role="img" aria-label="${escapeHTML(title)} by centered signal in ADU" font-size="11">${grid}${labels}${bars}${zero}${lines}<path d="M${left},${top}V${bottom}H${right}" fill="none" stroke="#6b8491"/><text x="${(left + right) / 2}" y="244" text-anchor="middle">Centered signal (ADU)</text><text x="${left + 6}" y="${top + 9}">${escapeHTML(title)}</text></svg>`;
}

function fitHTML(method, row, family, fit) {
  const names = method.parameters?.[family] ?? standardNames[family];
  const flags = Object.entries(qualityFlags).filter(([bit]) => fit.review_flags & Number(bit)).map(([, text]) => text);
  const quality = Object.entries(qualityFields).filter(([key]) => Object.hasOwn(fit, key)).map(([key, label]) =>
    `<tr><th scope="row">${label}</th><td class="num">${number(fit[key])}</td></tr>`).join('');
  const param = (fit.params ?? []).map((value, index) => {
    const bound = Array.isArray(fit.active_bounds) ? fit.active_bounds[index] : null;
    const active = bound === true ? 'Active' : bound === -1 ? 'Lower' : bound === 1 ? 'Upper' :
      bound === false || bound === 0 ? 'Interior' : '—';
    return `<tr><th scope="row">${escapeHTML(names[index] ?? `Parameter ${index + 1}`)}</th><td class="num">${number(value)}</td><td class="num">${number(fit.errors?.[index])}</td><td>${supported(value) ? active : '—'}</td></tr>`;
  }).join('');
  const covariance = fit.covariance ?? [];
  const matrix = covariance.map((values, index) => `<tr><th scope="row">${escapeHTML(names[index] ?? index + 1)}</th>${values.map(value => `<td class="num">${number(value)}</td>`).join('')}</tr>`).join('');
  const header = names.map(name => `<th scope="col">${escapeHTML(name)}</th>`).join('');
  const state = [Number(family) === row.final ? 'Final fit' : 'Alternative'];
  if (fit.review_pass === true) state.push('passed review');
  if (fit.review_pass === false && Number(family) !== 1) state.push('review flag');
  if (fit.converged === true) state.push('converged');
  if (fit.converged === false) state.push('solver did not converge');
  const refinementKinds = ['original fit', 'residual seeds', 'projected 5G seeds'];
  const refinement = fit.r2_triggered ?
    `Round 2 retained ${refinementKinds[fit.r2_trial_kind]}. Best raw objective came from ${refinementKinds[fit.r2_objective_kind]}.` : '';
  return `<details${Number(family) === row.final ? ' open' : ''}>
    <summary>${family}G · ${state.join(' · ')}</summary>
    ${flags.length ? `<p class="note">${escapeHTML(flags.join(', '))}</p>` : ''}
    ${refinement ? `<p class="note">${escapeHTML(refinement)}</p>` : ''}
    <div class="split"><div class="table-wrap"><table class="fit-table"><caption>Parameters and standard errors</caption><thead><tr><th scope="col">Parameter</th><th scope="col" class="num">Estimate</th><th scope="col" class="num">Standard error</th><th scope="col">Bound</th></tr></thead><tbody>${param}</tbody></table></div>
    <div class="table-wrap"><table class="fit-table"><caption>Fit diagnostics</caption><tbody>${quality}</tbody></table></div></div>
    <details><summary>Covariance matrix</summary><div class="table-wrap"><table class="covariance"><thead><tr><th scope="col">Parameter</th>${header}</tr></thead><tbody>${matrix}</tbody></table></div></details>
  </details>`;
}

function traceHTML(audits) {
  if (!audits?.length) return '';
  const sections = audits.map(audit => {
    const peaks = audit.trace.repeatable_peaks_adu.map(number).join(', ');
    const support = audit.chronology ?
      audit.trace.persistent_return ? 'The return-state criterion was met.' : 'The return-state criterion was unmet.' :
      'Physical time order was unavailable for this check.';
    const ceiling = audit.trace.agreement_threshold_reachable === false ?
      ' The decoded occupancies make the absolute adjacency threshold unreachable for this trace.' : '';
    const modes = Object.entries(audit.families).map(([method, family]) => {
      const details = audit.fittedModes[method];
      const positions = details?.peaks.map(number).join(', ');
      const fallback = audit.trace.persistent_return ? family > 1 ? 'corroborated' : 'temporal_support_only' :
        family > 1 ? audit.chronology ? 'marginal_only' : 'marginal_with_unknown_chronology' : 'no_positive_evidence';
      const tier = (audit.tiers[method] ?? fallback).replaceAll('_', ' ');
      const peakNote = details ? ` · fitted modes in ADU ${positions || '—'}${details.outside ? ` (${details.outside} outside observed range)` : ''}` : '';
      return `<li>${escapeHTML(method)} · ${escapeHTML(tier)}${peakNote}</li>`;
    }).join('');
    return `<p><strong>${escapeHTML(audit.title)}</strong></p><p>Peaks repeated in both halves in ADU · ${peaks || 'none'}. ${support}${ceiling}</p>${modes ? `<ul>${modes}</ul>` : ''}`;
  }).join('');
  return `<details><summary>Independent trace evidence for this pixel</summary>${sections}</details>`;
}

function mount(section, data) {
  const controls = section.querySelector('.controls');
  const left = controls.querySelector('[data-left]');
  const right = controls.querySelector('[data-right]');
  const filter = controls.querySelector('[data-filter]');
  const partition = controls.querySelector('[data-partition]');
  const plottedFamily = controls.querySelector('[data-family]');
  const space = controls.querySelector('[data-space]');
  const rowInput = controls.querySelector('[data-row]');
  const colInput = controls.querySelector('[data-col]');
  const records = section.querySelector('[data-records]');
  const status = section.querySelector('[data-status]');
  const detail = section.querySelector('[data-detail]');
  const load = section.querySelector('[data-load]');
  const previous = section.querySelector('[data-prev]');
  const next = section.querySelector('[data-next]');
  const csv = section.querySelector('[data-export]');
  const pageSize = 15;
  let page = 0;
  let active = null;
  let filtered = [];
  const [height, width] = data.shape;
  const key = (row, col) => row * width + col;
  const lookup = new Map(data.coords.map(([row, col], index) => [key(row, col), index]));
  const byID = new Map();
  const methods = data.methods.map(method => {
    const loaded = readMethod(method, data.coords.length, byID.get(method.baseline));
    byID.set(method.id, loaded);
    return loaded;
  });
  data.methods = null;
  const pilots = (data.pilots ?? []).map(method => readMethod(method, data.coords.length));
  data.pilots = null;
  for (const hist of [data.hist, data.allHist].filter(Boolean)) {
    for (const field of ['counts', 'train_counts', 'test_counts', 'offsets', 'left']) {
      if (hist[field]) hist[field] = readColumn(hist[field]).values;
    }
  }
  const options = methods.map((method, index) => `<option value="${index}">${escapeHTML(method.label)}</option>`).join('');
  left.innerHTML = options;
  right.innerHTML = options;
  left.value = data.default_pair[0];
  right.value = data.default_pair[1];
  load.hidden = true;
  controls.hidden = false;

  function comparable(index) {
    const a = methods[left.value]?.finalAt(index);
    const b = methods[right.value]?.finalAt(index);
    return {a, b, overlap: a != null && b != null};
  }

  function renderList() {
    const start = page * pageSize;
    const batch = filtered.slice(start, start + pageSize);
    const byIndex = index => {
      const [row, col] = data.coords[index];
      const [sensorRow, sensorCol] = data.sensorCoords[index];
      const {a, b, overlap} = comparable(index);
      const relation = overlap ? (a === b ? 'Same' : 'Different') : 'Partial coverage';
      const pressed = active?.[0] === row && active?.[1] === col;
      return `<tr><td><button class="pixel-link" data-pixel="${index}" aria-pressed="${pressed}">${sensorRow}, ${sensorCol}</button></td><td>${row}, ${col}</td><td>${model(a)}</td><td>${model(b)}</td><td>${relation}</td><td class="num">${number(data.ad[key(row, col)])}</td></tr>`;
    };
    records.innerHTML = `<div class="table-wrap"><table><caption>Screened coordinates</caption><thead><tr><th scope="col">Sensor row, col</th><th scope="col">Block row, col</th><th scope="col">${escapeHTML(methods[left.value]?.label)}</th><th scope="col">${escapeHTML(methods[right.value]?.label)}</th><th scope="col">Label comparison</th><th scope="col" class="num">AD</th></tr></thead><tbody>${batch.map(byIndex).join('') || '<tr><td colspan="6">No coordinates meet this filter.</td></tr>'}</tbody></table></div>`;
    status.textContent = filtered.length ? `${count(start + 1)}–${count(start + batch.length)} of ${count(filtered.length)} matching screened pixels.` : 'No screened pixels match these options.';
    previous.disabled = page === 0;
    next.disabled = start + pageSize >= filtered.length;
    csv.disabled = !filtered.length;
  }

  function updateList() {
    const condition = filter.value;
    filtered = data.coords.map((_, index) => index).filter(index => {
      const {a, b, overlap} = comparable(index);
      if (condition === 'all') return true;
      if (condition === 'different') return overlap && a !== b;
      if (condition === 'same') return overlap && a === b;
      if (condition === 'partial') return !overlap;
      return overlap && a === b && a === Number(condition);
    });
    page = 0;
    renderList();
  }

  function showPixel(row, col, focus = false) {
    if (!Number.isInteger(row) || !Number.isInteger(col) || row < 0 || row >= height || col < 0 || col >= width) {
      detail.innerHTML = '<p>Enter a row and column within this block.</p>';
      return;
    }
    active = [row, col];
    if (space.value === 'sensor') {
      rowInput.value = row + data.origin[0];
      colInput.value = col + data.origin[1];
    } else {
      rowInput.value = row;
      colInput.value = col;
    }
    const flat = key(row, col);
    const index = lookup.get(flat);
    const sensor = index == null ? [row + data.origin[0], col + data.origin[1]] : data.sensorCoords[index];
    const pixelSpace = `Block (${row}, ${col}) · AD ${number(data.ad[flat])} · RMS ${number(data.rms[flat])} ADU` +
      (data.clipped ? ` · ${count(data.clipped[flat])} clipped samples` : '');
    let source = data.hist;
    let histIndex = index;
    if (index == null && data.allHist) {
      source = data.allHist;
      histIndex = flat;
    }
    const header = `<h4 id="${section.id}-pixel" tabindex="-1">Sensor (${sensor[0]}, ${sensor[1]})</h4><p class="note">${pixelSpace}</p>`;
    let histogram = '';
    if (histIndex != null) {
      const begin = source.offsets[histIndex];
      const end = source.offsets[histIndex + 1];
      const selected = source[partition.value];
      const histogramTitle = selected ? partition.selectedOptions[0].textContent : 'All frames';
      const histCounts = Array.from((selected ?? source.counts).subarray(begin, end));
      const bins = histCounts.map((_, bin) => source.left[histIndex] + bin * data.width);
      const total = histCounts.reduce((sum, value) => sum + value, 0);
      const observed = histCounts.map(value => value / (Math.max(total, 1) * data.width));
      const selectedMethods = [...new Set([Number(left.value), Number(right.value)])];
      const curves = selectedMethods.flatMap((methodIndex, curveIndex) => {
        const method = methods[methodIndex];
        const result = method.rowAt(index);
        const family = Number(plottedFamily.value) || result?.final;
        const p = result?.families[family]?.params;
        if (!p?.every(supported)) return [];
        return [{label: `${method.label} ${model(family)}`, color: colors[curveIndex], values: bins.map(x => mixture(x, family, p, data.width))}];
      });
      const legend = curves.map(curve => `<li><span class="swatch" style="background:${curve.color}"></span>${escapeHTML(curve.label)}</li>`).join('');
      const residuals = curves.map(curve => ({...curve, values: curve.values.map((value, bin) => observed[bin] - value)}));
      const graph = curveChart(bins, observed, curves, 'Histogram density');
      const residualGraph = curves.length ? curveChart(bins, observed, residuals, '', true) : '';
      const subsetNote = selected ? '' : ' This coordinate has no stored separate frame partitions.';
      histogram = `<div class="${curves.length ? 'split' : ''}">${graph}${residualGraph}</div><ul class="swatches"><li><span class="swatch" style="background:#9fbac4"></span>${escapeHTML(histogramTitle)} histogram</li>${legend}</ul><p class="note">${count(total)} samples counted in ${count(histCounts.length)} bins of width ${number(data.width)} ADU. The diagnostic SSE uses the run's archived fit partition.${subsetNote}</p>`;
    }
    if (index == null) {
      detail.innerHTML = header + '<p>This pixel is outside the Anderson–Darling candidate set. It has no fitted model in the common comparison.</p>' + histogram;
    } else {
      const {a, b, overlap} = comparable(index);
      const message = overlap ? `Selected pair ${a === b ? 'agrees' : 'differs'} (${model(a)} and ${model(b)}).` : 'The selected pair has partial coverage here.';
      const current = methods.map(method => method.rowAt(index));
      const comparisons = [current[left.value], current[right.value]];
      let firstDifference = '';
      if (overlap && a !== b) {
        if (comparisons[0].initial !== comparisons[1].initial) {
          firstDifference = 'The labels already differ by initial unweighted SSE.';
        } else if (comparisons[0].bic !== comparisons[1].bic) {
          firstDifference = 'The first label difference appears after the complexity penalty.';
        } else {
          firstDifference = 'The pre-review label agrees and the final reviewed labels differ.';
        }
      }
      const panels = methods.map((method, methodIndex) => {
        const result = current[methodIndex];
        if (result == null) return '';
        const alternatives = Object.entries(result.families).map(([family, fit]) => fitHTML(method, result, family, fit)).join('');
        const selected = methodIndex === Number(left.value) || methodIndex === Number(right.value);
        return `<details class="method"${selected ? ' open' : ''}><summary>${escapeHTML(method.label)} · final ${model(result.final)}</summary><p class="note">Initial ${model(result.initial)} · lowest BIC ${model(result.bic)}</p>${alternatives}</details>`;
      }).join('');
      const trials = pilots.map(pilot => {
        const result = pilot.rowAt(index);
        if (!result) return '';
        if (pilot.residual) {
          const alternatives = Object.entries(result.families).map(([family, fit]) => {
            const projected = fit.seed_weighted_sse.map(number).join(', ');
            const trial = {...result, final: fit.admissible ? result.final : null};
            const review = fit.admissible ? 'Passed review' : fit.accepted ? 'Failed review' : 'Baseline fit retained';
            return `<p class="note">${family}G baseline weighted SSE ${number(fit.old_weighted_sse)}. Seed scores ${projected}. ${review}.</p>${fitHTML(pilot, trial, family, fit)}`;
          }).join('');
          return `<article class="method"><h4>${escapeHTML(pilot.label)}</h4><p class="note">Baseline ${model(result.prior)} · updated label ${model(result.final)}</p>${alternatives}</article>`;
        }
        const trigger = escapeHTML(pilot.triggers[result.trigger]);
        const projected = result.projectedSse.map(number).join(', ');
        const proposal = result.eligible ? 'The proposed 3G lowered weighted SSE and passed review.' :
          result.accepted ? 'The proposed 3G lowered weighted SSE and failed review.' : 'The baseline 3G was retained.';
        const trial = {...result, final: result.eligible ? result.final : null};
        return `<article class="method"><h4>${escapeHTML(pilot.label)}</h4><p class="note">${trigger}. Baseline ${model(result.prior)} · updated label ${model(result.final)}. Baseline 3G weighted SSE ${number(result.priorSse)}. Projected start scores ${projected}. ${proposal}</p>${fitHTML(pilot, trial, '3', result.families[3])}</article>`;
      }).join('');
      const traces = traceHTML(data.auditedPixels?.[index]);
      detail.innerHTML = header + `<p>${escapeHTML(message)} ${firstDifference} ${data.split[index] == null ? '' : data.split[index] === 1 ? 'Held-out coordinate.' : 'Development coordinate.'}</p>` + histogram + traces + panels + trials;
    }
    renderList();
    if (focus) detail.querySelector('h4')?.focus();
  }

  section.addEventListener('click', event => {
    const button = event.target.closest('[data-pixel]');
    if (button) showPixel(...data.coords[Number(button.dataset.pixel)], true);
  });
  controls.querySelector('form').addEventListener('submit', event => {
    event.preventDefault();
    const [row, col] = [rowInput.valueAsNumber, colInput.valueAsNumber];
    const offset = space.value === 'sensor' ? data.origin : [0, 0];
    showPixel(row - offset[0], col - offset[1], true);
  });
  [left, right, filter].forEach(element => element.addEventListener('change', () => {
    updateList();
    if (active) showPixel(...active);
  }));
  space.addEventListener('change', () => { if (active) showPixel(...active); });
  partition.addEventListener('change', () => { if (active) showPixel(...active); });
  plottedFamily.addEventListener('change', () => { if (active) showPixel(...active); });
  previous.addEventListener('click', () => { page -= 1; renderList(); });
  next.addEventListener('click', () => { page += 1; renderList(); });
  csv.addEventListener('click', () => {
    const safeCell = value => /^[=+\-@]/.test(String(value)) ? `'${value}` : value;
    const line = [
      'candidate_index', 'sensor_row', 'sensor_col', 'block_row', 'block_col',
      'left_run', 'right_run', 'left_final', 'right_final', 'label_agreement',
    ];
    const lines = [line.join(',')].concat(filtered.map(index => {
      const {a, b, overlap} = comparable(index);
      return [index, ...data.sensorCoords[index], ...data.coords[index], safeCell(methods[left.value]?.id),
        safeCell(methods[right.value]?.id), a ?? '', b ?? '', overlap ? a === b : ''].join(',');
    }));
    const file = new Blob([lines.join('\n') + '\n'], {type: 'text/csv;charset=utf-8'});
    const uri = URL.createObjectURL(file);
    const link = document.createElement('a');
    link.href = uri;
    link.download = `${section.dataset.camera}-coordinates.csv`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(uri), 1000);
  });

  updateList();
  const firstDifference = filtered.find(index => {
    const {a, b, overlap} = comparable(index);
    return overlap && a !== b;
  });
  if (data.coords.length) showPixel(...data.coords[firstDifference ?? 0]);
  return {
    showSensor(row, col) {
      space.value = 'sensor';
      showPixel(row - data.origin[0], col - data.origin[1], true);
    },
  };
}

for (const section of document.querySelectorAll('.explorer')) {
  const load = section.querySelector('[data-load]');
  const status = section.querySelector('[data-status]');
  let pending;
  async function open() {
    if (pending) return pending;
    load.disabled = true;
    status.textContent = 'Opening the embedded pixel archive…';
    const source = document.getElementById(`data-${section.dataset.camera}`);
    pending = new Promise(resolve => setTimeout(resolve, 0)).then(() => unpack(source)).then(data => mount(section, data)).catch(error => {
      load.disabled = false;
      status.textContent = `The pixel archive could not be opened. ${error.message}`;
      pending = null;
      return null;
    });
    return pending;
  }
  load.addEventListener('click', open);
  const examples = document.querySelectorAll(`[data-example="${section.dataset.camera}"]`);
  examples.forEach(button => button.addEventListener('click', async () => {
    section.scrollIntoView();
    const explorer = await open();
    explorer?.showSensor(Number(button.dataset.row), Number(button.dataset.col));
  }));
}
