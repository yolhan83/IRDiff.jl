(() => {
  function enhance(root) {
    const table = root.querySelector("table");
    const headers = Array.from(table.tHead.rows[0].cells);
    const body = table.tBodies[0];
    const rows = Array.from(body.rows);
    const fmt = (n, digits) => n.toLocaleString("en-US", { maximumFractionDigits: digits });
    const time = ns => ns < 1000 ? fmt(ns, 1) + " ns" :
      ns < 1e6 ? fmt(ns / 1000, 2) + " μs" : fmt(ns / 1e6, 2) + " ms";
    const bytes = n => n < 1024 ? n + " B" : n < 1048576 ?
      fmt(n / 1024, 1) + " KiB" : fmt(n / 1048576, 2) + " MiB";
    const preview = root.id === "perf-preview";
    const controls = document.createElement("div");
    controls.className = "perf-controls";
    controls.innerHTML = `
      <label>Operation<select name="op"><option value="">All operations</option></select></label>
      <label>Metric<select name="metric">
        <option value="time">Median time</option><option value="min">Minimum time</option>
        <option value="bytes">Allocated memory</option><option value="allocs">Allocations</option>
        <option value="primal">Time / primal</option><option value="relative">Time / IRDiff</option>
      </select></label>
      <label>Precision<select name="type"><option value="">Both</option>
        <option>Float64</option><option>Float32</option></select></label>
      <label>Search<input type="search" placeholder="Workload or size"></label>
      <button type="button" class="perf-reset">Reset</button>
      <output aria-live="polite"></output>`;
    const [op, metric, precision] = controls.querySelectorAll("select");
    const search = controls.querySelector("input");
    const count = controls.querySelector("output");
    for (const name of new Set(rows.map(r => r.dataset.op))) op.add(new Option(name));
    if (!preview) root.prepend(controls);
    let col = -1, direction = 1;

    function update() {
      const shown = [];
      const mode = metric.value;
      const query = search.value.trim().toLowerCase();
      for (const row of rows) {
        const d = row.dataset;
        row.hidden = (op.value && op.value !== d.op) || (precision.value && precision.value !== d.type) ||
          ![row.cells[0].textContent, d.n, d.op].join(" ").toLowerCase().includes(query);
        if (row.hidden) continue;
        shown.push(row);
        const base = Number(row.cells[mode === "relative" ? 3 : 2].dataset.time);
        const cells = Array.from(row.cells).slice(3);
        let best = Infinity;
        for (const cell of cells) {
          if (!cell.dataset.time) continue;
          const ratio = mode === "relative" || mode === "primal";
          const value = ratio ? Number(cell.dataset.time) / base : Number(cell.dataset[mode]);
          cell.dataset.value = value;
          if (Number.isFinite(value)) best = Math.min(best, value);
          cell.textContent = !Number.isFinite(value) ? "—" : ratio ? fmt(value, 2) + "×" :
            mode === "bytes" ? bytes(value) : mode === "allocs" ? fmt(value, 0) : time(value);
        }
        for (const cell of cells) {
          cell.classList.toggle("perf-best", Number(cell.dataset.value) === best);
        }
      }
      headers.forEach((head, i) => {
        const hide = i === 2 ? !["time", "primal"].includes(mode) :
          i > 2 && shown.length > 0 && shown.every(r => r.cells[i].classList.contains("perf-na"));
        head.hidden = hide;
        for (const r of shown) r.cells[i].hidden = hide;
        head.removeAttribute("aria-sort");
      });
      if (col >= 0 && !headers[col].hidden) {
        headers[col].setAttribute("aria-sort", direction === 1 ? "ascending" : "descending");
        const key = row => Number(col === 1 ? row.dataset.n :
          col === 2 ? row.cells[col].dataset.time : row.cells[col].dataset.value);
        shown.sort((a, b) => {
          if (col === 0) return direction * a.dataset.name.localeCompare(b.dataset.name);
          const x = key(a), y = key(b);
          if (!Number.isFinite(x) || !Number.isFinite(y)) return Number.isFinite(y) - Number.isFinite(x);
          return direction * (x - y);
        });
      }
      for (const r of shown) body.append(r);
      count.textContent = shown.length + " of " + rows.length + " cases";
    }
    if (!preview) {
      headers.forEach((head, i) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.textContent = head.textContent;
        btn.title = "Sort by " + btn.textContent;
        btn.addEventListener("click", () => {
          direction = col === i ? -direction : 1;
          col = i;
          update();
        });
        head.replaceChildren(btn);
      });
      controls.addEventListener("input", update);
      controls.querySelector("button").onclick = () => {
        op.value = precision.value = search.value = "";
        metric.value = "time";
        col = -1;
        update();
      };
    }
    update();
  }
  const start = () => document.querySelectorAll("[data-perf]").forEach(enhance);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
