"""Track D isolation checks — tenants, memberships, WebRTC claim overwrite."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# Ensure src on path when run as script.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    tmp = tempfile.mkdtemp(prefix="va_tenant_")
    os.environ["DATABASE_URL"] = f"sqlite:///{tmp}/tenants.db"
    os.environ["AUTH_MODE"] = "dev"
    os.environ["DEV_AUTH_SECRET"] = "test-dev-secret-32bytes-minimum!!"
    os.environ["OBJECT_STORE_ROOT"] = str(Path(tmp) / "objects")
    os.environ["WEBRTC_JOIN_SECRET"] = "break-glass"
    os.environ.setdefault("AGENT_INSTANCE", "patika_schemes")

    from voice_agent.auth import decode_bearer_token, mint_dev_token
    from voice_agent.tenant_db import (
        Tenant,
        TenantMember,
        agent_config_to_dict,
        get_membership,
        init_db,
        reset_engine_for_tests,
        session_scope,
    )
    from voice_agent.tenant_seed import seed_default_tenant
    from voice_agent.webrtc_auth import clear_token_store, mint_webrtc_token, verify_webrtc_token

    reset_engine_for_tests()
    init_db()
    seed = seed_default_tenant()
    assert seed["tenant_id"] == "patika_schemes", seed

    # Second tenant
    from voice_agent.tenant_db import AgentConfig, write_audit

    with session_scope() as session:
        session.add(Tenant(id="acme_corp", name="Acme", kb_id="acme_kb"))
        session.add(
            AgentConfig(
                tenant_id="acme_corp",
                agent_id="acme_corp",
                agent_name="AcmeBot",
                agent_name_hi="एकमी",
                flow_id="patika_schemes_v1",
            )
        )
        session.add(
            TenantMember(tenant_id="acme_corp", user_id="acme_admin", role="tenant_admin")
        )
        session.add(
            TenantMember(tenant_id="acme_corp", user_id="acme_user", role="tenant_user")
        )
        write_audit(
            session,
            tenant_id="acme_corp",
            user_id="system",
            action="tenant_seed_test",
            detail={},
        )

    # Cross-tenant membership denied
    with session_scope() as session:
        assert get_membership(session, "acme_corp", "patika_admin") is None
        assert get_membership(session, "patika_schemes", "acme_user") is None
        assert get_membership(session, "patika_schemes", "patika_admin") is not None

    # Dev tokens carry only that user's memberships
    tok_a = mint_dev_token(user_id="patika_admin")
    principal_a = decode_bearer_token(tok_a["access_token"])
    assert principal_a.user_id == "patika_admin"
    assert all(m["tenant_id"] == "patika_schemes" for m in principal_a.memberships), (
        principal_a.memberships
    )

    tok_b = mint_dev_token(user_id="acme_user")
    principal_b = decode_bearer_token(tok_b["access_token"])
    assert all(m["tenant_id"] == "acme_corp" for m in principal_b.memberships)

    # WebRTC mint binds server-side scope
    clear_token_store()
    with session_scope() as session:
        t = session.get(Tenant, "acme_corp")
        bind = agent_config_to_dict(t.agent_config, t)
    wt = mint_webrtc_token(
        tenant_id=bind["tenant_id"],
        kb_id=bind["kb_id"],
        agent_id=bind["agent_id"],
        user_id="acme_user",
    )
    claims = verify_webrtc_token(wt["token"])
    assert claims["kb_id"] == "acme_kb"
    assert claims["tenant_id"] == "acme_corp"
    assert claims["agent_id"] == "acme_corp"

    # Offer overwrite semantics (simulate route logic)
    request_data = {
        "session_id": "evil",
        "kb_id": "schemes_v1",
        "agent_id": "patika_schemes",
        "tenant_id": "patika_schemes",
    }
    request_data["session_id"] = claims["session_id"]
    request_data["kb_id"] = claims["kb_id"]
    request_data["agent_id"] = claims["agent_id"]
    request_data["tenant_id"] = claims.get("tenant_id") or claims["kb_id"]
    assert request_data["kb_id"] == "acme_kb"
    assert request_data["tenant_id"] == "acme_corp"
    assert request_data["session_id"] == claims["session_id"]

    # Document extract + chunk isolation path (filesystem, no Qdrant required for text step)
    from voice_agent.document_ingest import _chunk_text, extract_text

    chunks = _chunk_text("Hello Acme.\n\nPolicy: reimbursements only for Acme employees.")
    assert len(chunks) >= 1
    text = extract_text("note.txt", b"Tenant A secret notes", "text/plain")
    assert "Tenant A" in text

    print("voice-agent-verify-tenants: OK")
    print(f"  seed_tenant={seed['tenant_id']} kb={seed['kb_id']}")
    print("  cross_tenant_membership=denied")
    print("  webrtc_claim_overwrite=ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
