"""Layer 2 policy coding, offline: a fake client stands in for the API (nothing is billed)."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from utils import data_analysis_04_non_academic_policy_coding as L2

PASSAGE = ("Healthcare workers were more than 7 times as likely to experience severe COVID-19 "
           "(Mutambudzi et al., 2020). Employers must therefore provide respirators.")


def _units():
    passages = pd.DataFrame([
        {"policy_id": "policy.1", "paper_id": "pub.2", "method": "author_year", "ref_entry": "Mutambudzi M ...",
         "passages": json.dumps([{"page": 10, "start": 0, "via": "author_year", "text": PASSAGE}]),
         "genre": "guideline"},
        {"policy_id": "policy.1", "paper_id": "pub.1", "method": "keyword", "ref_entry": None,
         "passages": [], "genre": "guideline"},
        {"policy_id": "policy.9", "paper_id": "pub.3", "method": "numbered", "ref_entry": "x",
         "passages": [], "genre": "report"},
    ])
    meta = pd.DataFrame({"id": ["pub.1", "pub.2", "pub.3"], "title": ["A", "Occupation and COVID", "C"],
                         "year": [2019, 2020, 2021], "surname": ["Smith", "Mutambudzi", "Lee"]})
    docs = pd.DataFrame({"id": ["policy.1", "policy.9"], "title": ["OSHA ETS", "Report"],
                         "publisher_short": ["NARA", "X"], "year": [2021, 2022], "genre": ["guideline", "report"]})
    texts = {"policy.1": "Occupational Exposure to COVID-19\f" + PASSAGE, "policy.9": "Report text"}
    return L2.build_units(passages, meta, docs, texts)


def _payload(claim=PASSAGE.split(". ")[0] + ".", loc=("recommendation_decision",)):
    return {"instrument": "binding_rule", "citations": [
        {"paper": "P1", "location": ["reference_list_only"], "role": "not_determinable",
         "actionable": False, "timeliness": "unclear", "claim": ""},
        {"paper": "P2", "location": list(loc), "role": "main", "actionable": True,
         "timeliness": "yes", "claim": claim}]}


class FakeClient:
    def __init__(self, payload=None, stop="end_turn", fail=False):
        self.calls, self.payload, self.stop, self.fail = 0, payload, stop, fail
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.calls += 1
        self.kw = kw
        if self.fail:
            raise RuntimeError("boom")
        n = kw["messages"][0]["content"].count("=== P")
        body = self.payload or {"instrument": "advisory_briefing", "citations": [
            {"paper": f"P{i}", "location": ["not_determinable"], "role": "not_determinable",
             "actionable": False, "timeliness": "unclear", "claim": ""} for i in range(1, n + 1)]}
        return SimpleNamespace(
            stop_reason=self.stop, stop_details=None, model=kw["model"],
            content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=json.dumps(body))],
            usage=SimpleNamespace(input_tokens=1000, output_tokens=500,
                                  cache_creation_input_tokens=0, cache_read_input_tokens=0))


@pytest.fixture
def allowed(monkeypatch):
    monkeypatch.delenv(L2.BLOCK_ENV, raising=False)
    monkeypatch.setenv(L2.ALLOW_ENV, "1")


def test_units_are_deterministic_and_complete():
    units = _units()
    assert [u["policy_id"] for u in units] == ["policy.1", "policy.9"]
    u = units[0]
    assert [(p["key"], p["paper_id"]) for p in u["papers"]] == [("P1", "pub.1"), ("P2", "pub.2")]
    prompt = L2.render_prompt(u)
    assert "=== P2: Occupation and COVID (Mutambudzi, 2020)" in prompt
    assert "page 10, found by author_year" in prompt and "Paper keys to code, in order: P1, P2" in prompt
    assert "\f" not in u["opening"]
    assert L2.unit_hash(u, "primary") == L2.unit_hash(_units()[0], "primary")
    assert L2.unit_hash(u, "primary") != L2.unit_hash(u, "second")


def test_schema_is_closed():
    for obj in (L2.SCHEMA, L2._CITATION):
        assert obj["additionalProperties"] is False
        assert set(obj["required"]) == set(obj["properties"])


def test_no_call_without_permission(tmp_path, monkeypatch):
    monkeypatch.delenv(L2.ALLOW_ENV, raising=False)
    client = FakeClient()
    status = L2.code_units(_units(), "primary", tmp_path / "c.jsonl", client=client)
    assert status["todo"] == 2 and client.calls == 0
    with pytest.raises(PermissionError):           # allow_api alone is not enough
        L2.code_units(_units(), "primary", tmp_path / "c.jsonl", client=client, allow_api=True)
    assert client.calls == 0


def test_blocked_env_wins(tmp_path, allowed, monkeypatch):
    monkeypatch.setenv(L2.BLOCK_ENV, "1")
    with pytest.raises(PermissionError):
        L2.code_units(_units(), "primary", tmp_path / "c.jsonl", client=FakeClient(), allow_api=True)


def test_codes_caches_and_never_rebills(tmp_path, allowed):
    cache, client = tmp_path / "c.jsonl", FakeClient()
    status = L2.code_units(_units(), "primary", cache, client=client, allow_api=True, limit=1)
    assert status["coded_now"] == 1 and client.calls == 1
    assert client.kw["fallbacks"] == "default" and client.kw["output_config"]["format"]["schema"] is L2.SCHEMA
    L2.code_units(_units(), "primary", cache, client=client, allow_api=True)
    assert client.calls == 2                        # only the remaining unit
    again = L2.code_units(_units(), "primary", cache, client=client, allow_api=True)
    assert client.calls == 2 and again["todo"] == 0
    rec = L2.read_jsonl(cache)[0]
    assert rec["usage"]["input_tokens"] == 1000 and rec["served_by"] == "claude-opus-5-5"
    assert L2.measured_cost(L2.read_jsonl(cache))["usd"] == pytest.approx(2 * (1000 * 4 + 500 * 20) / 1e6)


def test_changed_codebook_recodes(tmp_path, allowed, monkeypatch):
    cache, client = tmp_path / "c.jsonl", FakeClient()
    L2.code_units(_units(), "primary", cache, client=client, allow_api=True)
    monkeypatch.setattr(L2, "SYSTEM_PROMPT", L2.SYSTEM_PROMPT + " Changed.")
    assert L2.code_units(_units(), "primary", cache)["todo"] == 2


def test_failures_raise_after_caching_the_rest(tmp_path, allowed):
    with pytest.raises(L2.IncompleteCoding):
        L2.code_units(_units(), "primary", tmp_path / "c.jsonl", client=FakeClient(fail=True), allow_api=True)
    with pytest.raises(L2.IncompleteCoding):
        L2.code_units(_units(), "primary", tmp_path / "c.jsonl",
                      client=FakeClient(stop="refusal"), allow_api=True)
    assert L2.read_jsonl(tmp_path / "c.jsonl") == []


def _coded(tmp_path, payload):
    units = _units()[:1]
    cache = tmp_path / "c.jsonl"
    cache.write_text(json.dumps({"policy_id": "policy.1", "hash": L2.unit_hash(units[0], "primary"),
                                 "payload": payload, "served_by": "claude-opus-5-5"}) + "\n")
    return L2.coded_table(units, cache, "primary").set_index("paper_id")


def test_checks_pass_on_a_clean_answer(tmp_path):
    t = _coded(tmp_path, _payload())
    assert t["ok"].all()
    assert t.loc["pub.2", "used_in_text"] and not t.loc["pub.1", "used_in_text"]
    assert t.loc["pub.1", "weak_route"] and not t.loc["pub.2", "weak_route"]
    assert t.loc["pub.2", "instrument"] == "binding_rule"


def test_claim_must_be_verbatim(tmp_path):
    # Case, spacing and punctuation may differ; words may not.
    ok = _coded(tmp_path, _payload(claim="healthcare workers were  more than 7 times as likely to "
                                         "experience severe COVID 19"))
    assert ok.loc["pub.2", "ok"]
    bad = _coded(tmp_path, _payload(claim="Healthcare workers were 7 times more likely to die."))
    assert "claim_not_verbatim" in bad.loc["pub.2", "problems"]


def test_consistency_checks(tmp_path):
    t = _coded(tmp_path, _payload(loc=("reference_list_only", "evidence_review")))
    assert {"location_mixed", "claim_unexpected"} <= set(t.loc["pub.2", "problems"])
    p = _payload()
    p["citations"] = p["citations"][1:] + [{**p["citations"][1], "paper": "P7"}]
    t = _coded(tmp_path, p)
    assert t.loc["pub.1", "problems"] == ["unknown_key", "missing"]
    p = _payload()
    p["citations"][1]["claim"] = ""
    assert "claim_missing" in _coded(tmp_path, p).loc["pub.2", "problems"]
    assert set(L2.check_summary(_coded(tmp_path, p))["check"]) >= {"claim_missing", "all checks passed"}


def test_kappa_and_agreement():
    assert L2.cohen_kappa("aabb", "aabb") == 1
    assert L2.cohen_kappa("aabb", "abab") == pytest.approx(0.0)
    assert L2.cohen_kappa("aaaa", "aaaa") != L2.cohen_kappa("aaaa", "aaaa")   # nan: undefined
    one = pd.DataFrame({"policy_id": ["a", "a", "b"], "paper_id": ["1", "2", "3"],
                        "role": ["main", "sole", "main"], "actionable": [True, False, True],
                        "timeliness": ["yes", "no", "no"], "used_in_text": [True] * 3,
                        "location": [["evidence_review"], ["background_burden"], ["evidence_review", "annex_table"]],
                        "instrument": ["binding_rule", "binding_rule", "strategy_plan"]})
    two = one.copy()
    two.at[2, "location"] = ["evidence_review"]
    agr = L2.agreement(one, two).set_index("field")
    assert agr.loc["role", "kappa"] == 1 and agr.loc["role", "n"] == 3
    assert agr.loc["location (mean Jaccard)", "agreement"] == pytest.approx((1 + 1 + 0.5) / 3)
    assert agr.loc["instrument (per document)", "n"] == 2


def test_validation_sample_is_stratified_and_reproducible():
    rows = [{"policy_id": f"policy.{i}", "paper_id": f"pub.{i}", "genre": g, "method": m}
            for i, (g, m) in enumerate([("guideline", "numbered")] * 60 + [("report", "keyword")] * 35
                                      + [("report", "none")] * 5)]
    frame = pd.DataFrame(rows)
    s = L2.validation_sample(frame, n=20)
    assert s == L2.validation_sample(frame, n=20) and 19 <= len(s) <= 20
    chosen = frame.set_index(["policy_id", "paper_id"]).loc[sorted(s)]
    assert set(chosen["method"]) == {"numbered", "keyword", "none"}     # the rare stratum too
    units = _units()
    r = L2.restrict(units, {("policy.1", "pub.2")})
    assert len(r) == 1 and [(p["key"], p["paper_id"]) for p in r[0]["papers"]] == [("P1", "pub.2")]


def test_estimate_is_offline_and_positive():
    est = L2.estimate_cost(_units())
    assert est["documents"] == 2 and est["links"] == 3 and est["usd"] > 0


def test_failed_links_are_demoted_not_trusted(tmp_path):
    t = _coded(tmp_path, _payload(claim="Healthcare workers were 7 times more likely to die.")).reset_index()
    a = L2.analysable(t).set_index("paper_id")
    assert a.loc["pub.2", "location"] == ["not_determinable"] and a.loc["pub.2", "role"] == "not_determinable"
    assert not a.loc["pub.2", "actionable"] and a.loc["pub.2", "raw_role"] == "main"
    assert a.loc["pub.1", "location"] == ["reference_list_only"]          # passing link untouched


def test_codebook_has_pilot_labels():
    assert "consultation" in L2.LOCATIONS and "considered_excluded" in L2.ROLES
    assert "Never compose" in L2.SYSTEM_PROMPT
