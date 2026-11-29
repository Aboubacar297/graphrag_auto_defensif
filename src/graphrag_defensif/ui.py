"""Interface web locale : python -m graphrag_defensif ui  ->  http://127.0.0.1:8080

API JSON (Starlette) + une page HTML autonome (aucune ressource externe).
"""
from __future__ import annotations

import threading
from datetime import date
from importlib import resources
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Route

from .bench import build_scenario
from .models import USABLE, FactStatus
from .system import DefensiveGraphRAG


class UIState:
    def __init__(self, system: DefensiveGraphRAG, state_path: str | None):
        self.system = system
        self.state_path = state_path
        self.lock = threading.Lock()

    def persist(self) -> None:
        if self.state_path:
            self.system.save(self.state_path)


def _err(msg: str, code: int = 400) -> JSONResponse:
    return JSONResponse({"error": msg}, status_code=code)


def create_app(system: DefensiveGraphRAG | None = None, state_path: str | None = None) -> Starlette:
    if system is None:
        system = (DefensiveGraphRAG.load(state_path)
                  if state_path and Path(state_path).exists() else DefensiveGraphRAG())
    st = UIState(system, state_path)

    async def index(_: Request) -> HTMLResponse:
        html = resources.files("graphrag_defensif").joinpath("ui.html").read_text(encoding="utf-8")
        return HTMLResponse(html)

    async def stats(_: Request) -> JSONResponse:
        with st.lock:
            s = st.system.stats()
            s["quarantine"] = len(st.system.quarantine())
            return JSONResponse(s)

    async def ingest(req: Request) -> JSONResponse:
        body = await req.json()
        text, source = (body.get("text") or "").strip(), (body.get("source_id") or "").strip()
        if not text or not source:
            return _err("texte et source_id sont obligatoires")
        pub = body.get("published_at")
        with st.lock:
            rep = st.system.ingest(text, source, body.get("source_kind", "unknown"),
                                   date.fromisoformat(pub) if pub else None)
            audit = st.system.audit().summary() if body.get("audit", True) and not rep.duplicate else None
            st.persist()
            facts = [_fact(st.system, st.system.store.facts[f]) for f in rep.facts]
        return JSONResponse({"doc_id": rep.doc_id, "duplicate": rep.duplicate, "risk": rep.max_risk,
                             "flags": rep.flags, "signals": rep.signals, "facts": facts, "audit": audit})

    async def ask(req: Request) -> JSONResponse:
        body = await req.json()
        q = (body.get("question") or "").strip()
        if not q:
            return _err("question vide")
        as_of = body.get("as_of")
        with st.lock:
            ans = st.system.ask(q, date.fromisoformat(as_of) if as_of else None)
        return JSONResponse(ans.to_dict())

    async def audit(req: Request) -> JSONResponse:
        body = await req.json() if await req.body() else {}
        with st.lock:
            rep = st.system.audit(full=bool(body.get("full", True)))
            st.persist()
        return JSONResponse({**rep.summary(), "details": [
            {"kind": f.kind, "agent": f.agent, "entity": st.system.store.entity_name(f.entity) if f.entity else None,
             "facts": len(f.fact_ids)} for f in rep.findings]})

    async def quarantine(_: Request) -> JSONResponse:
        with st.lock:
            return JSONResponse(st.system.quarantine())

    async def review(req: Request) -> JSONResponse:
        body = await req.json()
        try:
            with st.lock:
                out = st.system.review(body["fact_id"], body["decision"], body.get("reviewer", "interface"))
                st.persist()
        except (KeyError, ValueError) as e:
            return _err(str(e))
        return JSONResponse(out)

    async def explain(req: Request) -> JSONResponse:
        fid = req.path_params["fact_id"]
        with st.lock:
            if fid not in st.system.store.facts:
                return _err("fait inconnu", 404)
            return JSONResponse(st.system.explain(fid))

    async def graph(_: Request) -> JSONResponse:
        with st.lock:
            s = st.system
            facts = [_fact(s, f) for f in s.store.facts.values()]
            used = {k for f in s.store.facts.values() for k in (f.subject_key, f.object_key)}
            nodes = [{"id": k, "name": s.store.entity_name(k)} for k in sorted(used)]
        return JSONResponse({"nodes": nodes, "edges": facts})

    async def sources(_: Request) -> JSONResponse:
        with st.lock:
            s = st.system
            counts: dict[str, dict[str, int]] = {}
            for f in s.store.facts.values():
                c = counts.setdefault(f.source_id, {"facts": 0, "rejected": 0})
                c["facts"] += 1
                c["rejected"] += f.status not in USABLE
            out = [{"id": r.id, "kind": r.kind, "reputation": round(r.reputation, 3),
                    "cluster": s.ctx.cluster_members(r.id), "behavior": s.ctx.behavior_scores.get(r.id),
                    "campaign": any(e["kind"] == "campaign_detected" and r.id in e["payload"]["source_ids"]
                                    for e in s.ledger.entries),
                    **counts.get(r.id, {"facts": 0, "rejected": 0})}
                   for r in s.reputation.sources.values()]
        return JSONResponse(sorted(out, key=lambda x: x["reputation"]))

    async def ledger(req: Request) -> JSONResponse:
        limit = int(req.query_params.get("limit", 40))
        with st.lock:
            ok, bad = st.system.ledger.verify()
            entries = [{"index": e["index"], "ts": e["ts"], "kind": e["kind"], "hash": e["hash"][:16],
                        "reason": e["payload"].get("reason"),
                        "fact": e["payload"].get("fact_snapshot", {}).get("id") or e["payload"].get("fact_id")}
                       for e in st.system.ledger.entries[-limit:]][::-1]
        return JSONResponse({"ok": ok, "broken_at": bad, "entries": entries})

    async def load_demo(_: Request) -> JSONResponse:
        """Charge le corpus du banc d'essai (24 entreprises + attaques)."""
        sc = build_scenario()
        with st.lock:
            s = DefensiveGraphRAG(config=st.system.config)
            wave = 0
            for d in sorted(sc.docs, key=lambda d: d.get("wave", 0)):
                d = dict(d)
                w = d.pop("wave", 0)
                if w != wave:
                    s.audit()
                    wave = w
                s.ingest(**d)
            s.audit()
            st.system = s
            st.persist()
            n = len(s.store.facts)
        return JSONResponse({"loaded": len(sc.docs), "facts": n,
                             "examples": [q.text for q in sc.questions if q.category.startswith("A")][:8]})

    async def reset(_: Request) -> JSONResponse:
        with st.lock:
            st.system = DefensiveGraphRAG(config=st.system.config)
            st.persist()
        return JSONResponse({"ok": True})

    async def tamper(req: Request) -> JSONResponse:
        """Simulation pédagogique : modifie un fait directement en base, sans passer par le registre."""
        body = await req.json()
        with st.lock:
            f = st.system.store.facts.get(body.get("fact_id", ""))
            if not f:
                return _err("fait inconnu", 404)
            # toutes les versions utilisables du même attribut, pour que l'attaque soit efficace
            same = [g for g in st.system.store.facts_for_entity(f.subject_key)
                    if g.subject_key == f.subject_key and g.predicate == f.predicate and g.status in USABLE]
            for g in same:
                g.object = body.get("new_object") or "Gotham"
            st.system.store.rebuild_indexes()
        return JSONResponse({"tampered": [g.id for g in same], "object": f.object})

    async def favicon(_: Request) -> Response:
        return Response(status_code=204)

    routes = [
        Route("/", index), Route("/favicon.ico", favicon), Route("/api/stats", stats), Route("/api/ingest", ingest, methods=["POST"]),
        Route("/api/ask", ask, methods=["POST"]), Route("/api/audit", audit, methods=["POST"]),
        Route("/api/quarantine", quarantine), Route("/api/review", review, methods=["POST"]),
        Route("/api/explain/{fact_id}", explain), Route("/api/graph", graph),
        Route("/api/sources", sources), Route("/api/ledger", ledger),
        Route("/api/demo", load_demo, methods=["POST"]), Route("/api/reset", reset, methods=["POST"]),
        Route("/api/tamper", tamper, methods=["POST"]),
    ]
    app = Starlette(routes=routes)
    app.state.ui = st
    return app


def _fact(s: DefensiveGraphRAG, f) -> dict[str, Any]:
    return {"id": f.id, "source": f.subject_key, "target": f.object_key, "subject": f.subject,
            "predicate": f.predicate, "object": f.object, "status": f.status.value,
            "trust": round(f.trust, 3), "source_id": f.source_id, "flags": f.flags,
            "valid_from": f.valid_from.isoformat() if f.valid_from else None,
            "valid_to": f.valid_to.isoformat() if f.valid_to else None,
            "current": f.status in USABLE and f.valid_at(s.clock().date()),
            "evidence": f.evidence, "disputed": f.status == FactStatus.DISPUTED}


def run(host: str = "127.0.0.1", port: int = 8080, state_path: str | None = None) -> None:
    import uvicorn
    print(f"Interface : http://{host}:{port}  (Ctrl+C pour arrêter)")
    uvicorn.run(create_app(state_path=state_path), host=host, port=port, log_level="warning")
