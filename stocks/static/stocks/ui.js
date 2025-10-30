/* IIFE UI module for advanced front-end features: IndexedDB cache, object mapping, hooks, animations */
(function(window, document){
  const DB_NAME = 'stocks_cache_v1';
  const STORE = 'watch_results';

  function openDB(){
    return new Promise((resolve, reject)=>{
      const req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = function(e){
        const db = e.target.result;
        if(!db.objectStoreNames.contains(STORE)){
          db.createObjectStore(STORE, {keyPath: 'id', autoIncrement: true});
        }
      };
      req.onsuccess = ()=>resolve(req.result);
      req.onerror = ()=>reject(req.error);
    });
  }

  async function saveWatchResults(results){
    try{
      const db = await openDB();
      const tx = db.transaction(STORE, 'readwrite');
      const s = tx.objectStore(STORE);
      s.add({ts: Date.now(), results: results});
      return tx.complete;
    }catch(e){
      console.warn('IndexedDB save failed', e);
    }
  }

  /* Indicator computations (SMA, EMA, RSI) */
  function sma(values, period){
    const out = [];
    for(let i=0;i<values.length;i++){
      if(i+1 < period) { out.push(null); continue; }
      const slice = values.slice(i+1-period,i+1);
      const sum = slice.reduce((a,b)=>a+b,0);
      out.push(sum/period);
    }
    return out;
  }

  function ema(values, period){
    const out = [];
    const k = 2/(period+1);
    let prev = values[0];
    for(let i=0;i<values.length;i++){
      if(i===0){ out.push(values[0]); prev = values[0]; continue; }
      const v = values[i]*k + prev*(1-k);
      out.push(v);
      prev = v;
    }
    return out;
  }

  function rsi(values, period=14){
    const out = [];
    let gains = 0, losses = 0;
    for(let i=0;i<values.length;i++){
      if(i===0){ out.push(null); continue; }
      const change = values[i] - values[i-1];
      gains += Math.max(0, change);
      losses += Math.max(0, -change);
      if(i < period){ out.push(null); continue; }
      if(i===period){ gains/=period; losses/=period; }
      const rs = gains / (losses||1e-9);
      out.push(100 - (100 / (1 + rs)));
      // rolling -- approximate
      gains = gains * (period-1)/period; losses = losses * (period-1)/period;
    }
    return out;
  }

  function buildIndicatorDatasets(labels, data, indicators){
    const datasets = [{label: 'Close', data: data, borderColor: 'rgba(75,192,192,1)', tension:0.2}];
    indicators.forEach(ind=>{
      if(ind.type === 'SMA'){
        datasets.push({label: `SMA(${ind.period})`, data: sma(data, ind.period), borderColor: 'rgba(255,99,132,0.8)', borderDash:[5,5], fill:false});
      }else if(ind.type === 'EMA'){
        datasets.push({label: `EMA(${ind.period})`, data: ema(data, ind.period), borderColor: 'rgba(54,162,235,0.9)', fill:false});
      }else if(ind.type === 'RSI'){
        datasets.push({label: `RSI(${ind.period})`, data: rsi(data, ind.period), borderColor: 'rgba(255,206,86,0.9)', yAxisID:'rsi', fill:false});
      }
    });
    return datasets;
  }

  // simple object mapper
  function mapToViewModel(item){
    return {
      ticker: item.ticker,
      change: item.pct_change,
      projected: item.projected_pct
    };
  }

  // hooks registry
  const hooks = { beforeScan: [], afterScan: [] };
  function registerHook(name, fn){ if(hooks[name]) hooks[name].push(fn); }

  // animation control using CSS class toggles for SVG
  function startAnimation(svgId){
    const el = document.getElementById(svgId);
    if(el) el.classList.add('anim-play');
  }
  function stopAnimation(svgId){
    const el = document.getElementById(svgId);
    if(el) el.classList.remove('anim-play');
  }

  // attach to global for dev inspection
  window.__STOCKS_UI = {
    saveWatchResults,
    mapToViewModel,
    registerHook,
    startAnimation,
    stopAnimation
  };

  // wire scan button to call API and save results
  document.addEventListener('DOMContentLoaded', function(){
    const form = document.querySelector('.ticker-form');
    if(!form) return;
    form.addEventListener('submit', async function(e){
      // if action=scan, perform AJAX
      const action = form.querySelector('button[name=action]')?.getAttribute('value');
      if(action !== 'scan') return; // default behavior
      e.preventDefault();
      const tickers = form.querySelector('input[name=tickers]')?.value || '';
      const period = form.querySelector('select[name=period]')?.value || '1mo';
      hooks.beforeScan.forEach(fn=>{try{fn(tickers, period)}catch(e){console.warn(e)}});
      try{
        const resp = await fetch(`/api/scan/?tickers=${encodeURIComponent(tickers)}&period=${encodeURIComponent(period)}`);
        const json = await resp.json();
        // render table (simple replace)
        const tbody = document.querySelector('.watch-results tbody');
        if(tbody){
          tbody.innerHTML = '';
          json.watch_results.forEach(r=>{
            const tr = document.createElement('tr');
            tr.innerHTML = `<td><a href="/`+r.ticker+`">`+r.ticker+`</a></td><td>`+r.pct_change+`</td><td>`+r.last_close+`</td><td>`+(r.projected_pct===null? '—': r.projected_pct+'%')+`</td>`;
            tbody.appendChild(tr);
          });
        }
        // update chart with dynamic indicators if available
        try{
          const labels = document.querySelector('#priceChart')? window.__CHART_LABELS : null;
        }catch(e){}
        // save to IndexedDB
        saveWatchResults(json.watch_results);
        hooks.afterScan.forEach(fn=>{try{fn(json)}catch(e){console.warn(e)}});
      }catch(e){
        console.warn('AJAX scan failed', e);
      }
    });
    // build Chart.js instance if canvas exists
    const priceCanvas = document.getElementById('priceChart');
    let priceChart = null;
    function createOrUpdateChart(labels, data, indicators){
      const datasets = buildIndicatorDatasets(labels, data, indicators || []);
      if(priceChart){
        priceChart.data.labels = labels;
        priceChart.data.datasets = datasets;
        priceChart.update();
        return priceChart;
      }
      const ctx = priceCanvas?.getContext('2d');
      if(!ctx) return null;
      priceChart = new Chart(ctx, {
        type: 'line',
        data: { labels: labels, datasets: datasets },
        options: { responsive: true, interaction: { mode: 'nearest' }, scales: { rsi: { position: 'right', min: 0, max: 100 } } }
      });
      return priceChart;
    }

    // initialize from window globals if present
    try{
      const labels = window.__CHART_LABELS || [];
      const data = window.__CHART_DATA || [];
      createOrUpdateChart(labels, data, []);
    }catch(e){}

    // Apply indicators button
    const applyBtn = document.getElementById('applyIndicators');
    applyBtn?.addEventListener('click', function(){
      const checked = Array.from(document.querySelectorAll('input[name=indicator]:checked'));
      const indicators = checked.map(ch => ({ type: ch.value, period: parseInt(ch.dataset.period || '14', 10) }));
      const labels = window.__CHART_LABELS || [];
      const data = window.__CHART_DATA || [];
      createOrUpdateChart(labels, data, indicators);
    });

    // Suggest indicators button
    const suggestBtn = document.createElement('button');
    suggestBtn.className = 'btn';
    suggestBtn.textContent = 'Suggest Indicators';
    document.querySelector('.indicator-list')?.appendChild(suggestBtn);
    suggestBtn.addEventListener('click', async function(){
      const form = document.querySelector('.ticker-form');
      const tickers = form.querySelector('input[name=tickers]')?.value || '';
      const period = form.querySelector('select[name=period]')?.value || '1mo';
      try{
        const resp = await fetch(`/api/genai/?tickers=${encodeURIComponent(tickers)}&period=${encodeURIComponent(period)}`);
        const j = await resp.json();
        const recs = j.recommendations || {};
        // pick first ticker's recommendations
        const first = Object.keys(recs)[0];
        const list = recs[first] || [];
        // uncheck all indicator boxes then check recommended ones where applicable
        document.querySelectorAll('input[name=indicator]').forEach(inp => inp.checked = false);
        list.forEach(r => {
          const type = r.type || r.raw?.split(':')[0];
          const period = r.period || r.p || r.value;
          // find matching input by type and period
          let found = null;
          document.querySelectorAll('input[name=indicator]').forEach(inp => {
            const t = inp.value.toUpperCase();
            const p = parseInt(inp.dataset.period || '0', 10);
            if(t === (type || '').toUpperCase() && (!period || p === parseInt(period || '0'))){
              inp.checked = true; found = inp;
            }
          });
        });
        // apply
        applyBtn?.click();
      }catch(e){ console.warn('GenAI suggest failed', e); }
    });
  });

})(window, document);
