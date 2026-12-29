document.addEventListener("DOMContentLoaded", () => {
  const modeSelect = document.getElementById("ui-mode-select");
  const applyMode = () => {
    document.body.classList.remove("mode-beginner", "mode-expert");
    document.body.classList.add(`mode-${modeSelect.value}`);
  };
  modeSelect.addEventListener("change", applyMode);
  applyMode();

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  document.getElementById("btn-refresh-hw").addEventListener("click", async () => {
    const res = await fetch("/api/v1/hardware/profile");
    document.getElementById("hw-output").textContent = JSON.stringify(await res.json(), null, 2);
  });

  document.getElementById("btn-eval-feas").addEventListener("click", async () => {
    const ramVal = document.getElementById("feas-ram").value;
    const payload = {
      model_name: document.getElementById("feas-model").value,
      param_count_b: parseFloat(document.getElementById("feas-params").value),
      mode: document.getElementById("feas-mode").value,
      context_length: parseInt(document.getElementById("feas-ctx").value, 10),
      available_ram_mb: ramVal ? parseFloat(ramVal) : null,
    };
    const res = await fetch("/api/v1/feasibility/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    document.getElementById("feas-output").textContent = JSON.stringify(await res.json(), null, 2);
  });

  document.getElementById("btn-run-pareto").addEventListener("click", async () => {
    const sample = {
      points: [
        { name: "FP16", memory_mb: 3000, latency_ms: 45, error_metric: 0.0, energy_mj: 120 },
        { name: "Q5_K_M", memory_mb: 1100, latency_ms: 22, error_metric: 0.0005, energy_mj: 60 },
        { name: "Q4_K_M", memory_mb: 850, latency_ms: 17, error_metric: 0.0014, energy_mj: 45 },
        { name: "Q3_K_S", memory_mb: 650, latency_ms: 15, error_metric: 0.0045, energy_mj: 38 },
        { name: "Bad_Config", memory_mb: 1500, latency_ms: 30, error_metric: 0.005, energy_mj: 80 },
      ],
    };
    const res = await fetch("/api/v1/pareto/frontier", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(sample),
    });
    document.getElementById("pareto-output").textContent = JSON.stringify(await res.json(), null, 2);
  });

  document.getElementById("btn-run-offline").addEventListener("click", async () => {
    const res = await fetch("/api/v1/offline/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: document.getElementById("offline-query").value }),
    });
    document.getElementById("offline-output").textContent = JSON.stringify(await res.json(), null, 2);
  });

  document.getElementById("btn-export-pkg").addEventListener("click", async () => {
    const res = await fetch("/api/v1/package/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_name: document.getElementById("pkg-model").value,
        mode: document.getElementById("pkg-mode").value,
        target_runtime: document.getElementById("pkg-runtime").value,
      }),
    });
    document.getElementById("pkg-output").textContent = JSON.stringify(await res.json(), null, 2);
  });
});
