(() => {
  const $ = (id) => document.getElementById(id);
  let accessToken = null;
  let tenantId = null;

  function headers(extra = {}) {
    const h = { ...extra };
    if (accessToken) h.Authorization = `Bearer ${accessToken}`;
    if (tenantId) h["X-Tenant-Id"] = tenantId;
    return h;
  }

  async function api(path, opts = {}) {
    const res = await fetch(path, {
      ...opts,
      headers: headers(opts.headers || {}),
    });
    const text = await res.text();
    let data;
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      data = { detail: text };
    }
    if (!res.ok) throw new Error(data.detail || text || res.status);
    return data;
  }

  function showPanels(on) {
    ["tenant-panel", "docs-panel", "agent-panel", "members-panel"].forEach((id) => {
      $(id).hidden = !on;
    });
  }

  async function refreshTenants() {
    const data = await api("/admin/api/tenants");
    const sel = $("tenant");
    sel.innerHTML = "";
    for (const t of data.tenants || []) {
      const opt = document.createElement("option");
      opt.value = t.tenant_id;
      opt.textContent = `${t.name} (${t.tenant_id}) · ${t.role}`;
      sel.appendChild(opt);
    }
    if ((data.tenants || []).length) {
      tenantId = data.tenants[0].tenant_id;
      sel.value = tenantId;
      await refreshAll();
    }
  }

  async function refreshDocs() {
    const data = await api("/admin/api/documents");
    const ul = $("doc-list");
    ul.innerHTML = "";
    for (const d of data.documents || []) {
      const li = document.createElement("li");
      li.textContent = `${d.filename} — ${d.status} (${d.chunk_count} chunks)`;
      const del = document.createElement("button");
      del.textContent = "Delete";
      del.style.marginLeft = "0.5rem";
      del.onclick = async () => {
        await api(`/admin/api/documents/${d.id}`, { method: "DELETE" });
        await refreshDocs();
      };
      li.appendChild(del);
      ul.appendChild(li);
    }
  }

  async function refreshAgent() {
    const data = await api("/admin/api/agent");
    $("agent_name").value = data.agent_name || "";
    $("system_instructions").value = data.system_instructions || "";
  }

  async function refreshMembers() {
    const data = await api("/admin/api/members");
    const ul = $("member-list");
    ul.innerHTML = "";
    for (const m of data.members || []) {
      const li = document.createElement("li");
      li.textContent = `${m.user_id} · ${m.role}`;
      ul.appendChild(li);
    }
  }

  async function refreshAll() {
    await Promise.all([refreshDocs(), refreshAgent(), refreshMembers()]);
  }

  $("login").onclick = async () => {
    try {
      const userId = $("user_id").value.trim();
      const tok = await api("/auth/dev-login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user_id: userId }),
      });
      accessToken = tok.access_token;
      $("login-status").textContent = `signed in as ${tok.user_id}`;
      showPanels(true);
      await refreshTenants();
    } catch (e) {
      $("login-status").textContent = String(e.message || e);
    }
  };

  $("tenant").onchange = async () => {
    tenantId = $("tenant").value;
    await refreshAll();
  };

  $("create_tenant").onclick = async () => {
    try {
      await api("/admin/api/tenants", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          tenant_id: $("new_tenant_id").value.trim(),
          name: $("new_tenant_name").value.trim(),
        }),
      });
      await refreshTenants();
    } catch (e) {
      alert(String(e.message || e));
    }
  };

  $("upload").onclick = async () => {
    const file = $("file").files[0];
    if (!file) return alert("choose a file");
    const fd = new FormData();
    fd.append("file", file);
    fd.append("process_now", "true");
    try {
      const res = await fetch("/admin/api/documents", {
        method: "POST",
        headers: headers(),
        body: fd,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || res.status);
      await refreshDocs();
    } catch (e) {
      alert(String(e.message || e));
    }
  };

  $("save_agent").onclick = async () => {
    try {
      await api("/admin/api/agent", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          agent_name: $("agent_name").value,
          system_instructions: $("system_instructions").value,
        }),
      });
      alert("saved");
    } catch (e) {
      alert(String(e.message || e));
    }
  };

  $("add_member").onclick = async () => {
    try {
      await api("/admin/api/members", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          user_id: $("member_user").value.trim(),
          role: $("member_role").value,
        }),
      });
      await refreshMembers();
    } catch (e) {
      alert(String(e.message || e));
    }
  };
})();
