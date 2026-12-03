# Addendum: Multi-Tenant Application Platform

**Status:** Satellite excerpt of master plan **§12 Track D Multi-tenant** — [`voice-agent-stitching-plan.md`](./voice-agent-stitching-plan.md) wins on conflict.  
**Provenance:** [`Voice_AI_Agent_Multi_Tenant_Architecture_Addendum.docx`](./Voice_AI_Agent_Multi_Tenant_Architecture_Addendum.docx)  
**Scope:** Application architecture — tenant identity, authZ, document ownership, scoped RAG, admin vs user surfaces. Transport remains Track C (WebRTC / Plivo).

---

## Purpose

Support multiple independent customer environments (**tenants**) on **shared infrastructure**. Multi-tenancy is an application-architecture problem, not a requirement to deploy a separate server per customer.

## Tenant means

- Tenant record / organization identity  
- One or more tenant administrators  
- Tenant users  
- Tenant-specific documents and knowledge base  
- Tenant-specific vector-search scope  
- Tenant-specific agent instructions/configuration  
- Tenant-specific conversation history and usage records  

## Core principle

**Shared platform, isolated data.** Every request carries a server-derived **tenant context**. Database queries, object storage, vector search, conversation lookups, and agent config reads are constrained to that tenant.

**Never trust a tenant ID supplied solely by the client.**

## Roles

| Role | Permissions |
|---|---|
| `tenant_admin` | Upload/delete documents, manage users, configure agent, view tenant conversations/usage |
| `tenant_user` | Converse with the Voice AI agent; no document/config management unless granted |

## Stack (interfaces)

| Component | V1 choice |
|---|---|
| AuthN | Keycloak (product) + `AUTH_MODE=dev` local JWT for break-glass / CI |
| Metadata | PostgreSQL |
| Vectors | Qdrant (shared collection, `tenant_id` / `kb_id` payload filter) |
| Objects | MinIO (S3) or local `data/object_store/` when MinIO unset |
| App | FastAPI tenant middleware + admin API/UI + WebRTC user client |

## What “instance” means

- **Logical tenant instance** (required): isolated space inside the app.  
- **Physical infra instance** (optional): dedicated deploy only when compliance/contract requires it.

V1 = one multi-tenant platform, many logical tenant spaces.

## Mapping to existing code

| Existing | Track D |
|---|---|
| `AGENT_INSTANCE` / `data/agents/*.json` | Tenant-owned agent config (DB + seed from JSON) |
| `kb_id` on FAQ/Qdrant | Primary retrieval scope; aliased as tenant KB (`tenant_id` → `kb_id`) |
| `WEBRTC_JOIN_SECRET` | Break-glass only; product path uses authenticated mint |
| `/webrtc/` Join/Leave/Mute | User conversation surface |
| New `/admin/` | Admin document + agent config surface |

## Isolation rule (session boundary)

Token/session mint binds `tenant_id` + `kb_id` + `agent_id`. The agent receives an already-scoped retrieval handle and must not look up another tenant mid-session. Offer path **overwrites** (does not `setdefault`) these claims from the validated token.

## Non-goals (V1)

- One bot process / container per customer  
- Social IdPs beyond Keycloak realm  
- Citation UI (still parked)  
- Per-tenant Qdrant clusters  
- OCR-heavy document pipelines (text-layer PDF / MD / plain / FAQ JSON first)

## Operator checklist

1. `docker compose up -d` (qdrant, redis, postgres, minio, keycloak)  
2. `.env`: `DATABASE_URL`, `AUTH_MODE`, Keycloak or `DEV_AUTH_SECRET`, optional MinIO  
3. Start whisper + `python3 scripts/start_bot.py`  
4. Admin: open `/admin/` → login → upload docs → reindex  
5. User: open `/webrtc/` → login → Join  

Verify isolation: `voice-agent-verify-tenants`.
