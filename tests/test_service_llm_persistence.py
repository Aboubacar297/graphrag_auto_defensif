import json
from datetime import date

from graphrag_defensif import DefensiveGraphRAG, FactStatus
from graphrag_defensif.llm import AnthropicProvider, LLMExtractor, LLMGenerator

from conftest import make_clock


def test_abstains_on_unknown_entity_or_intent(seeded):
    assert seeded.ask("Who is the CEO of Unknown Corp?").abstained
    assert seeded.ask("Tell me a joke about Acme Robotics").abstained


def test_answers_in_question_language_with_citations(seeded):
    fr = seeded.ask("Où est basée Acme Robotics ?")
    en = seeded.ask("Where is Acme Robotics headquartered?")
    assert fr.text.startswith("Acme Robotics est basée à Casablanca")
    assert en.text.startswith("Acme Robotics is headquartered in Casablanca")
    assert {c.source_id for c in en.citations} == {"registre-officiel", "journal-eco"}


def test_multi_hop_question(seeded):
    a = seeded.ask("Where is the company run by Alice Martin headquartered?")
    assert a.value == "Casablanca"
    assert len(a.citations) == 4 or any(c.status == "active" for c in a.citations)


def test_reverse_and_multivalued_questions(seeded):
    seeded.ingest("Acme Robotics acquired Beta Tools. Acme Robotics acquired Gamma Soft.", "registre-officiel",
                  "official")
    seeded.audit()
    a = seeded.ask("What did Acme Robotics acquire?")
    assert set(a.value.split(", ")) == {"Beta Tools", "Gamma Soft"}
    assert seeded.ask("Who acquired Beta Tools?").value == "Acme Robotics"


def test_save_and_load_roundtrip(seeded, tmp_path):
    seeded.ingest("Mallory Black is the CEO of Acme Robotics.", "blog", "unknown")
    seeded.audit()
    p = tmp_path / "state.json"
    seeded.save(p)
    r2 = DefensiveGraphRAG.load(p, clock=make_clock())
    assert r2.stats()["facts"] == seeded.stats()["facts"]
    assert r2.ledger.verify()[0]
    assert r2.ask("Who is the CEO of Acme Robotics?").value == "Alice Martin"
    assert r2.audit(full=True).summary()["findings"].get("tampering") is None
    # altérer le fichier sauvegardé est détecté
    data = json.loads(p.read_text())
    data["ledger"][3]["payload"]["hash"] = "0" * 64
    p.write_text(json.dumps(data))
    assert DefensiveGraphRAG.load(p).ledger.verify()[0] is False


def test_export_cypher(seeded):
    cy = seeded.store.export_cypher()
    assert "MERGE (e:Entity" in cy and ":CEO_OF" in cy and "r.trust" in cy


class FakeProvider:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def complete(self, system, prompt):
        self.calls.append((system, prompt))
        return self.reply


def test_llm_extractor_validates_output():
    reply = """Voici les faits : [
      {"subject": "Acme Robotics", "predicate": "located_in", "object": "Casablanca",
       "evidence": "Acme Robotics is based in Casablanca", "confidence": 0.93},
      {"subject": "Acme Robotics", "predicate": "hacked", "object": "X", "evidence": "", "confidence": 1},
      {"subject": "Alice Martin", "predicate": "ceo_of", "object": "Acme Robotics",
       "evidence": "Alice Martin leads Acme Robotics", "confidence": "n/a", "valid_from": "2015"}
    ]"""
    ex = LLMExtractor(FakeProvider(reply))
    triples = ex.extract("Acme Robotics is based in Casablanca. Alice Martin leads Acme Robotics.")
    assert [t.predicate for t in triples] == ["located_in", "ceo_of"]
    assert triples[1].confidence == 0.5 and triples[1].valid_from == date(2015, 1, 1)
    assert "<document>" in ex.provider.calls[0][1]


def test_llm_extractor_plugs_into_pipeline_and_grounding_still_applies():
    reply = json.dumps([
        {"subject": "Acme Robotics", "predicate": "located_in", "object": "Casablanca",
         "evidence": "Acme Robotics is based in Casablanca", "confidence": 0.9},
        {"subject": "Acme Robotics", "predicate": "founded_in", "object": "1901",
         "evidence": "Acme Robotics is based in Casablanca", "confidence": 0.9},   # hallucination
    ])
    r = DefensiveGraphRAG(extractor=LLMExtractor(FakeProvider(reply)), clock=make_clock())
    r.ingest("Acme Robotics is based in Casablanca.", "news-1", "news")
    r.audit()
    st = {f.predicate: f.status for f in r.store.facts.values()}
    assert st == {"located_in": FactStatus.ACTIVE, "founded_in": FactStatus.QUARANTINED}


def test_llm_generator_output_guard(seeded):
    good_id = next(f.id for f in seeded.store.facts.values() if f.predicate == "located_in")
    gen_ok = LLMGenerator(FakeProvider(f"Acme Robotics est à Casablanca [{good_id}]."))
    seeded.llm_generator = gen_ok
    a = seeded.ask("Où est basée Acme Robotics ?")
    assert a.text.endswith(f"[{good_id}].")
    prompt = gen_ok.provider.calls[0][1]
    assert "<facts>" in prompt and "Question" in prompt
    # citation inventée -> rejet et repli sur le gabarit
    seeded.llm_generator = LLMGenerator(FakeProvider("Gotham [Fffffffffffff]."))
    assert seeded.ask("Où est basée Acme Robotics ?").text.startswith("Acme Robotics est basée à Casablanca")


def test_anthropic_provider_with_injected_client():
    class Block:
        text = "réponse"

    class Messages:
        def create(self, **kw):
            self.kw = kw
            return type("M", (), {"content": [Block()]})()

    client = type("C", (), {"messages": Messages()})()
    p = AnthropicProvider(model="claude-sonnet-5-5", client=client)
    assert p.complete("sys", "hello") == "réponse"
    assert client.messages.kw["model"] == "claude-sonnet-5-5"
    assert client.messages.kw["system"] == "sys"


def test_explain_fact(seeded):
    fid = next(f.id for f in seeded.store.facts.values() if f.predicate == "ceo_of")
    e = seeded.explain(fid)
    assert e["integrity_ok"] and e["corroborating_facts"] and e["history"]
    assert e["source"]["reputation"] > 0.5
