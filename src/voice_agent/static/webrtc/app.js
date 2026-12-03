/* SmallWebRTC client — login → Join / Leave / mute / transcript (Track D). */
(() => {
  const $ = (id) => document.getElementById(id);
  const statusEl = $("status");
  const transcriptEl = $("transcript");
  const remoteAudio = $("remote-audio");

  let pc = null;
  let localStream = null;
  let token = null;
  let sessionId = null;
  let pcId = null;
  let muted = false;
  let afterSeq = 0;
  let pollTimer = null;
  let accessToken = null;

  function setStatus(msg) {
    statusEl.textContent = msg;
  }

  function appendLine(who, text) {
    transcriptEl.textContent += `[${who}] ${text}\n`;
    transcriptEl.scrollTop = transcriptEl.scrollHeight;
  }

  async function mintToken() {
    const secret = $("secret").value.trim();
    const tenantId = $("tenant").value.trim();
    const headers = { "Content-Type": "application/json" };
    const body = { ttl_s: 600 };
    if (accessToken) {
      headers.Authorization = `Bearer ${accessToken}`;
      if (tenantId) {
        headers["X-Tenant-Id"] = tenantId;
        body.tenant_id = tenantId;
      }
    } else if (secret) {
      headers["X-WebRTC-Secret"] = secret;
      body.secret = secret;
    } else {
      throw new Error("login first (or enter break-glass secret)");
    }
    const res = await fetch("/webrtc/token", {
      method: "POST",
      headers,
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      const err = await res.text();
      throw new Error(`token failed: ${res.status} ${err}`);
    }
    return res.json();
  }

  async function pollTranscript() {
    if (!token || !sessionId) return;
    try {
      const res = await fetch(
        `/webrtc/transcript?session_id=${encodeURIComponent(sessionId)}&after=${afterSeq}`,
        { headers: { "X-WebRTC-Token": token } },
      );
      if (res.status === 401) {
        stopPoll();
        setStatus("session expired — Leave then Join again");
        return;
      }
      if (!res.ok) return;
      const data = await res.json();
      for (const line of data.lines || []) {
        appendLine(line.role || "?", line.text || "");
      }
      if (typeof data.next_after === "number") {
        afterSeq = data.next_after;
      }
    } catch (_) {
      /* ignore transient poll errors */
    }
  }

  function startPoll() {
    stopPoll();
    pollTimer = setInterval(pollTranscript, 800);
  }

  function stopPoll() {
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  async function login() {
    const userId = $("user_id").value.trim();
    if (!userId) {
      setStatus("enter user id");
      return;
    }
    setStatus("logging in…");
    try {
      const res = await fetch("/auth/dev-login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user_id: userId }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      accessToken = data.access_token;
      const sel = $("tenant");
      sel.innerHTML = "";
      for (const m of data.memberships || []) {
        const opt = document.createElement("option");
        opt.value = m.tenant_id;
        opt.textContent = `${m.name || m.tenant_id} (${m.role})`;
        sel.appendChild(opt);
      }
      sel.disabled = !(data.memberships || []).length;
      setStatus(
        (data.memberships || []).length
          ? `signed in as ${data.user_id}`
          : `signed in as ${data.user_id} — no tenants`,
      );
    } catch (e) {
      setStatus(String(e.message || e));
    }
  }

  async function join() {
    $("join").disabled = true;
    setStatus("minting token…");
    try {
      const tok = await mintToken();
      token = tok.token;
      sessionId = tok.session_id;
      afterSeq = 0;
      appendLine(
        "sys",
        `session=${tok.session_id} tenant=${tok.tenant_id || "-"} kb=${tok.kb_id}`,
      );

      localStream = await navigator.mediaDevices.getUserMedia({
        audio: true,
        video: false,
      });
      pc = new RTCPeerConnection({
        iceServers: tok.ice_servers || [{ urls: "stun:stun.l.google.com:19302" }],
      });

      pc.createDataChannel("pipecat");
      localStream.getTracks().forEach((t) => pc.addTrack(t, localStream));

      pc.ontrack = (ev) => {
        remoteAudio.srcObject = ev.streams[0];
        setStatus("receiving remote audio");
      };

      pc.onicecandidate = async (ev) => {
        if (!ev.candidate || !pcId || !token) return;
        try {
          await fetch("/webrtc/offer", {
            method: "PATCH",
            headers: {
              "Content-Type": "application/json",
              "X-WebRTC-Token": token,
            },
            body: JSON.stringify({
              pc_id: pcId,
              token,
              candidates: [
                {
                  candidate: ev.candidate.candidate,
                  sdp_mid: ev.candidate.sdpMid,
                  sdp_mline_index: ev.candidate.sdpMLineIndex,
                },
              ],
            }),
          });
        } catch (e) {
          console.warn("ice patch failed", e);
        }
      };

      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      setStatus("sending offer…");

      const offerRes = await fetch("/webrtc/offer", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-WebRTC-Token": token,
        },
        body: JSON.stringify({
          sdp: offer.sdp,
          type: offer.type,
          token,
          request_data: {
            session_id: tok.session_id,
            kb_id: tok.kb_id,
            agent_id: tok.agent_id,
            tenant_id: tok.tenant_id,
          },
        }),
      });
      if (!offerRes.ok) {
        const err = await offerRes.text();
        throw new Error(`offer failed: ${offerRes.status} ${err}`);
      }
      const answer = await offerRes.json();
      pcId = answer.pc_id;
      await pc.setRemoteDescription({ type: answer.type, sdp: answer.sdp });
      setStatus(`connected pc_id=${pcId}`);
      $("leave").disabled = false;
      $("mute").disabled = false;
      startPoll();
      appendLine("sys", "connected — speak when ready");
    } catch (e) {
      console.error(e);
      setStatus(String(e.message || e));
      await leave();
      $("join").disabled = false;
    }
  }

  async function leave() {
    stopPoll();
    try {
      if (localStream) {
        localStream.getTracks().forEach((t) => t.stop());
      }
      if (pc) {
        pc.close();
      }
    } catch (_) {
      /* ignore */
    }
    pc = null;
    localStream = null;
    token = null;
    sessionId = null;
    pcId = null;
    afterSeq = 0;
    muted = false;
    $("mute").textContent = "Mute";
    $("join").disabled = false;
    $("leave").disabled = true;
    $("mute").disabled = true;
    setStatus(accessToken ? "signed in — idle" : "idle");
  }

  function toggleMute() {
    if (!localStream) return;
    muted = !muted;
    localStream.getAudioTracks().forEach((t) => {
      t.enabled = !muted;
    });
    $("mute").textContent = muted ? "Unmute" : "Mute";
    setStatus(muted ? "muted" : "unmuted");
  }

  $("login").addEventListener("click", login);
  $("join").addEventListener("click", join);
  $("leave").addEventListener("click", leave);
  $("mute").addEventListener("click", toggleMute);
})();
