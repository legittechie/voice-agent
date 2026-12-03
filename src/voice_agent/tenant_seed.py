"""Seed first tenant from Patika agent JSON + schemes_v1 KB."""

from __future__ import annotations

from sqlalchemy import select

from loguru import logger

from voice_agent.agent_instance import load_agent_instance
from voice_agent.tenant_db import (
    AgentConfig,
    Tenant,
    TenantMember,
    init_db,
    session_scope,
)


SEED_ADMIN_USER = "patika_admin"
SEED_USER = "patika_user"


def seed_default_tenant(*, admin_user_id: str = SEED_ADMIN_USER) -> dict:
    """Ensure Patika tenant + agent config + default memberships exist."""
    init_db()
    agent = load_agent_instance(refresh=True)
    tenant_id = agent.id  # patika_schemes
    kb_id = agent.kb_id

    with session_scope() as session:
        tenant = session.get(Tenant, tenant_id)
        created = False
        if tenant is None:
            tenant = Tenant(id=tenant_id, name=agent.agent_name, kb_id=kb_id)
            session.add(tenant)
            created = True
        else:
            tenant.name = agent.agent_name
            tenant.kb_id = kb_id

        cfg = session.get(AgentConfig, tenant_id)
        if cfg is None:
            cfg = AgentConfig(
                tenant_id=tenant_id,
                agent_id=agent.id,
                agent_name=agent.agent_name,
                agent_name_hi=agent.agent_name_hi,
                flow_id=agent.flow_id,
                lang_default=agent.lang_default,
                tts_voice_hi=agent.tts_voice_hi,
                tts_voice_en=agent.tts_voice_en,
                system_instructions="",
            )
            session.add(cfg)
        else:
            cfg.agent_id = agent.id
            cfg.agent_name = agent.agent_name
            cfg.agent_name_hi = agent.agent_name_hi
            cfg.flow_id = agent.flow_id
            cfg.lang_default = agent.lang_default
            cfg.tts_voice_hi = agent.tts_voice_hi
            cfg.tts_voice_en = agent.tts_voice_en

        for user_id, role in (
            (admin_user_id, "tenant_admin"),
            (SEED_USER, "tenant_user"),
        ):
            existing = session.scalar(
                select(TenantMember).where(
                    TenantMember.tenant_id == tenant_id,
                    TenantMember.user_id == user_id,
                )
            )
            if existing is None:
                session.add(
                    TenantMember(tenant_id=tenant_id, user_id=user_id, role=role)
                )

        session.flush()
        summary = {
            "tenant_id": tenant_id,
            "kb_id": kb_id,
            "agent_id": agent.id,
            "created": created,
            "admin_user_id": admin_user_id,
            "user_id": SEED_USER,
        }
    logger.info("tenant_seed_ok {}", summary)
    return summary
