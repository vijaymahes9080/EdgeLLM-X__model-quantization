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

  document.getElementById("btn-preset-2gb").addEventListener("click", async () => {
    const res = await fetch("/api/v1/presets/2gb-extreme-edge");
    const data = await res.json();
    document.getElementById("hw-output").textContent = JSON.stringify(data, null, 2);
    document.getElementById("feas-preset").value = "2gb-extreme-edge";
    document.getElementById("feas-ram").value = data.hardware_profile.usable_ram_mb;
    document.getElementById("feas-mode").value = data.mode;
  });

  document.getElementById("feas-preset").addEventListener("change", (e) => {
    if (e.target.value === "2gb-extreme-edge") {
      document.getElementById("feas-ram").value = 1248;
      document.getElementById("feas-mode").value = "MODE_H";
    } else {
      document.getElementById("feas-ram").value = "";
    }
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

  // Model Library
  const applyActiveModel = (model) => {
    if (!model) return;
    document.getElementById("active-model-name").textContent = model.name;
    document.getElementById("active-model-meta").textContent =
      `${model.params_b}B · ${model.layers}L · ${model.recommended_quant} · ${model.license}`;
    document.getElementById("feas-model").value = model.name;
    document.getElementById("feas-params").value = model.params_b;
    document.getElementById("feas-ctx").value = model.context_length;
    document.getElementById("pkg-model").value = model.name;
  };

  const loadModels = async () => {
    const search = document.getElementById("model-search").value.trim();
    const family = document.getElementById("model-family-filter").value;
    const maxParams = document.getElementById("model-max-params").value;
    const params = new URLSearchParams();
    if (search) params.set("search", search);
    if (family) params.set("family", family);
    if (maxParams) params.set("max_params_b", maxParams);

    const res = await fetch(`/api/v1/models?${params.toString()}`);
    const data = await res.json();
    applyActiveModel(data.active_model);

    const famSelect = document.getElementById("model-family-filter");
    const currentFam = famSelect.value;
    if (famSelect.options.length <= 1 && Array.isArray(data.families)) {
      data.families.forEach((f) => {
        const opt = document.createElement("option");
        opt.value = f;
        opt.textContent = f;
        famSelect.appendChild(opt);
      });
      famSelect.value = currentFam;
    }

    const listEl = document.getElementById("model-list");
    listEl.innerHTML = "";
    if (!data.models || data.models.length === 0) {
      listEl.textContent = "No models match the current filter.";
      return;
    }
    data.models.forEach((m) => {
      const isActive = m.model_id === data.active_model_id;
      const card = document.createElement("div");
      card.className = `model-card${isActive ? " active" : ""}`;
      card.innerHTML = `
        <div class="model-card-title">${m.name}</div>
        <div class="model-card-meta">${m.family} · ${m.params_b}B · ${m.layers}L · KV ${m.kv_heads}x${m.head_dim}</div>
        <div class="model-card-meta">Ctx: ${m.context_length} · ${m.recommended_quant} · ${m.license}</div>
        <div class="model-card-actions">
          <button class="btn-sm primary btn-select-model">${isActive ? "Active" : "Select Active Model"}</button>
          ${m.is_custom ? '<button class="btn-sm danger btn-delete-model">Delete</button>' : ""}
        </div>
      `;
      card.querySelector(".btn-select-model").addEventListener("click", async () => {
        const selRes = await fetch("/api/v1/models/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model_id: m.model_id }),
        });
        if (selRes.ok) {
          await loadModels();
        }
      });
      const delBtn = card.querySelector(".btn-delete-model");
      if (delBtn) {
        delBtn.addEventListener("click", async () => {
          await fetch(`/api/v1/models/${encodeURIComponent(m.model_id)}`, { method: "DELETE" });
          await loadModels();
        });
      }
      listEl.appendChild(card);
    });
  };

  document.getElementById("model-search").addEventListener("input", loadModels);
  document.getElementById("model-family-filter").addEventListener("change", loadModels);
  document.getElementById("model-max-params").addEventListener("input", loadModels);

  document.getElementById("btn-register-model").addEventListener("click", async () => {
    const payload = {
      model_id: document.getElementById("reg-id").value.trim(),
      name: document.getElementById("reg-name").value.trim(),
      family: document.getElementById("reg-family").value.trim() || "Custom",
      params_b: parseFloat(document.getElementById("reg-params").value),
      layers: parseInt(document.getElementById("reg-layers").value, 10),
      kv_heads: parseInt(document.getElementById("reg-kv-heads").value, 10),
      head_dim: parseInt(document.getElementById("reg-head-dim").value, 10),
      context_length: parseInt(document.getElementById("reg-ctx").value, 10),
      hf_repo: document.getElementById("reg-hf").value.trim(),
      recommended_quant: document.getElementById("reg-quant").value.trim() || "Q4_K_M",
    };
    const res = await fetch("/api/v1/models/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    document.getElementById("reg-output").textContent = JSON.stringify(await res.json(), null, 2);
    if (res.ok) {
      await loadModels();
    }
  });

  loadModels();
});
