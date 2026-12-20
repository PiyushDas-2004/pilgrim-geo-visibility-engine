import csv
from datetime import date, datetime, timedelta

from app import content, export, pipeline, questions, sov
from app.collectors import serper, youtube
from app.models import ContentDraft, QuestionGroup, Signal, SovAnswer, SovResult
from app.reference import BUYER_QUESTIONS, brands_in, other_brands_in
from tests.conftest import found


# ------------------------------------------------------------ brands ---
def test_brand_aliases_and_false_friends():
    assert brands_in("Mama Earth onion oil and the Derma Co serum") == ["Mamaearth", "The Derma Co"]
    assert brands_in("Minimalist's 18% serum, WOW Skin Science, Plum goodness") == ["Minimalist", "Plum", "WOW Skin Science"]
    # Ordinary words are not brands.
    assert brands_in("a minimalist routine, plum oil and wow what a result") == []
    assert other_brands_in("Indulekha bringha and Traya") == ["Indulekha", "Traya"]


def test_no_buyer_question_names_a_tracked_brand():
    for _, q in BUYER_QUESTIONS:
        assert brands_in(q) == [], q


# ------------------------------------------------------- collectors ---
def test_serper_parsing_and_canonical_urls():
    assert serper.canonical("https://old.reddit.com/r/X/comments/1/t/?utm=1#c") == "https://www.reddit.com/r/X/comments/1/t"
    today = datetime(2026, 12, 20)
    assert serper.parse_date("3 days ago", today) == today - timedelta(days=3)
    assert serper.parse_date("Mar 5, 2025", today) == datetime(2025, 3, 5)
    assert serper.community_of("https://www.reddit.com/r/HaircareScience/comments/x") == "r/HaircareScience"


def test_youtube_keeps_questions_not_praise():
    assert youtube.looks_like_signal("Which serum should I use for hair fall after delivery?")
    assert not youtube.looks_like_signal("Nice video sister, love from Kerala")


# ------------------------------------------------- no duplicates ---
def test_second_run_adds_only_new_signals(db):
    a = [found("reddit", "https://www.reddit.com/r/a/comments/1", "rosemary oil for growth?")]
    assert pipeline.store(db, a, 1) == 1
    b = a + [found("reddit", "https://www.reddit.com/r/a/comments/2", "redensyl vs minoxidil?")]
    assert pipeline.store(db, b, 2) == 1
    assert db.query(Signal).count() == 2


def _seed(db, n_per_topic=3):
    items = []
    for k, title in [("rosemary", "rosemary oil worked?"), ("redensyl", "redensyl or minoxidil"),
                     ("shampoo", "shampoo for hard water fall"), ("postpartum", "postpartum shedding help")]:
        for i in range(n_per_topic):
            items.append(found("reddit", f"https://www.reddit.com/r/a/comments/{k}{i}", f"{title} {i}", days_ago=3 + i * 10))
    pipeline.store(db, items, 1)


# ------------------------------------------------------- grouping ---
def test_groups_are_distinct_ranked_and_keep_their_keys(db):
    _seed(db)
    questions.extract_new(db)
    questions.embed_missing(db)
    questions.cluster(db, date(2026, 12, 20), run_id=1)
    groups = db.query(QuestionGroup).filter(QuestionGroup.rank.isnot(None)).order_by(QuestionGroup.rank).all()
    assert len(groups) == 4 and all(g.mentions == 3 for g in groups)
    first_keys = {g.label: g.key for g in groups}
    # A week later two new posts arrive: same topics keep the same group ids.
    pipeline.store(db, [found("reddit", "https://www.reddit.com/r/a/comments/new1", "rosemary again", days_ago=1)], 2)
    questions.extract_new(db)
    questions.embed_missing(db)
    questions.cluster(db, date(2026, 12, 27), run_id=2)
    after = db.query(QuestionGroup).filter(QuestionGroup.rank.isnot(None)).all()
    assert {g.key for g in after} == set(first_keys.values())
    top = min(after, key=lambda g: g.rank)
    assert top.mentions == 4  # the topic that grew moved to the top


def test_recency_weight_halves_every_90_days():
    today = date(2026, 12, 20)
    assert questions.recency_weight(today, today) == 1.0
    assert abs(questions.recency_weight(today - timedelta(days=90), today) - 0.5) < 1e-9


# ------------------------------------------------- share of voice ---
def test_sov_majority_and_rerun_replaces_same_day(db):
    from app.models import Run
    r = Run(run_date=date(2026, 12, 21)); db.add(r); db.commit()
    qs = BUYER_QUESTIONS[:4]
    sov.measure(db, r.id, r.run_date, models=["gemini", "gemma-4-31b", "gemini+search"], questions=qs)
    res = {(x.model, x.brand): x for x in db.query(SovResult).all()}
    assert res[("gemini", "Pilgrim")].answers_mentioning == 4 and res[("gemini", "Pilgrim")].total_questions == 4
    assert res[("gemma-4-31b", "Pilgrim")].answers_mentioning == 0
    assert res[("gemma-4-31b", "Mamaearth")].agreement == 1.0
    assert ("gemini+search", "Plum") in res
    sov.measure(db, r.id, r.run_date, models=["gemini"], questions=qs)  # same day again
    assert db.query(SovResult).filter_by(model="gemini", brand="Pilgrim").count() == 1
    assert db.query(SovAnswer).filter_by(model="gemini").count() == 4 * 3  # replaced, not doubled
    assert sov.citation_domains(db, r.run_date)[0] == ("nykaa.com", 4) or sov.citation_domains(db, r.run_date)[0][1] == 4


def test_sov_counts_errors_without_counting_the_question(db, monkeypatch):
    from app import llm
    from app.models import Run
    r = Run(run_date=date(2026, 12, 22)); db.add(r); db.commit()

    def flaky(model, q):
        if "shampoo" in q.lower():
            raise llm.LLMError("quota")
        return "Pilgrim serum", []
    monkeypatch.setattr(sov, "ask", flaky)
    out = sov.measure(db, r.id, r.run_date, models=["gemini"], questions=BUYER_QUESTIONS[:2])
    assert out["errors"] == 3
    row = db.query(SovResult).filter_by(model="gemini", brand="Pilgrim").one()
    assert row.total_questions == 1 and row.answers_mentioning == 1


# --------------------------------------------------------- content ---
def test_claim_check_blocks_medical_claims_only():
    bad = ["This serum cures hair fall.", "It regrows hair in 4 weeks.", "Stops hair fall for good",
           "Clinically proven formula", "100% results guaranteed", "Blocks DHT blocking pathways for alopecia"]
    for t in bad:
        assert content.check_claims(t), t
    ok = "Many people use rosemary oil as part of a gentle scalp routine; it may help reduce breakage."
    assert content.check_claims(ok) == []


def test_drafts_and_exports(db, tmp_path):
    _seed(db)
    questions.extract_new(db)
    questions.embed_missing(db)
    questions.cluster(db, date(2026, 12, 20), run_id=1)
    out = content.write_drafts(db, run_id=1)
    assert out == {"drafts": 3, "blocked": 0}
    assert db.query(ContentDraft).count() == 3
    n = export.questions_csv(db, tmp_path / "questions.csv")
    rows = list(csv.reader(open(tmp_path / "questions.csv", encoding="utf-8")))
    assert rows[0] == ["group_id", "question", "mentions", "latest_date", "example_urls"] and len(rows) == n + 1
    export.sov_csv(db, tmp_path / "share_of_voice.csv")
    assert list(csv.reader(open(tmp_path / "share_of_voice.csv", encoding="utf-8")))[0] == \
        ["run_date", "model", "brand", "answers_mentioning", "total_questions"]
    assert export.content_files(db, tmp_path / "content") == 3
    assert len(list((tmp_path / "content").glob("*.md"))) == 3


def test_blocked_draft_is_never_exported(db, tmp_path, monkeypatch):
    _seed(db)
    questions.extract_new(db)
    questions.embed_missing(db)
    questions.cluster(db, date(2026, 12, 20), run_id=1)
    from app import llm
    real = llm.gemini_json

    def bad_drafts(prompt, schema, **kw):
        if "Write a" in prompt:
            return {"title": "Cure hair fall", "slug": "cure", "body_markdown": "This oil cures hair fall and regrows hair."}
        return real(prompt, schema, **kw)
    monkeypatch.setattr(llm, "gemini_json", bad_drafts)
    out = content.write_drafts(db, run_id=1)
    assert out["drafts"] == 0 and out["blocked"] == 4   # every candidate tried, none publishable
    assert export.content_files(db, tmp_path / "content") == 0


def test_google_redirect_resolves_to_thread_without_following(monkeypatch):
    import httpx
    calls = []

    def fake_get(url, follow_redirects=True, timeout=None):
        calls.append((url, follow_redirects))
        return httpx.Response(302, headers={"location": "https://www.reddit.com/r/IndianSkincareAddicts/comments/abc/x/"})
    monkeypatch.setattr(serper.httpx, "get", fake_get)
    assert serper.resolve_google_redirect("https://www.google.com/goto?url=XYZ").startswith("https://www.reddit.com/r/")
    assert calls == [("https://www.google.com/goto?url=XYZ", False)]
    assert serper.resolve_google_redirect("https://www.reddit.com/r/a") == "https://www.reddit.com/r/a"


def test_circuit_breaker_skips_a_model_that_is_down(db, monkeypatch):
    from app import llm
    from app.models import Run
    r = Run(run_date=date(2026, 12, 23)); db.add(r); db.commit()
    calls = []

    def down(model, q):
        calls.append(model)
        if model == "gemma-4-31b":
            raise llm.LLMError("503 high demand")
        return "Pilgrim serum", []
    monkeypatch.setattr(sov, "ask", down)
    out = sov.measure(db, r.id, r.run_date, models=["gemma-4-31b", "gemini"], questions=BUYER_QUESTIONS[:6])
    assert calls.count("gemma-4-31b") == 2 * 2          # two questions, two samples each, then skipped
    assert "gemma-4-31b" in out["skipped"] and calls.count("gemini") == 6 * 3
    assert db.query(SovResult).filter_by(model="gemma-4-31b").count() == 0   # no fake "0 mentions"


def test_hinglish_questions_are_redone_in_english(db):
    from app.models import Question
    pipeline.store(db, [found("youtube", "c1", "", text="Hair fall ko kaise roke? rosemary oil")], 1)
    s = db.query(Signal).one()
    db.add(Question(signal_id=s.id, text="Hair fall ko kaise roke?")); db.commit()
    assert questions.redo_non_english(db) == 1
    out = questions.extract_new(db)
    assert db.query(Question).one().text == "Does rosemary oil really help hair growth?"


def test_a_model_that_answered_too_few_questions_is_not_reported(db, monkeypatch):
    from app import llm
    from app.models import Run
    r = Run(run_date=date(2026, 12, 24)); db.add(r); db.commit()

    def mostly_down(model, q):
        if q != BUYER_QUESTIONS[0][1]:
            raise llm.LLMError("503")
        return "Pilgrim serum", []
    monkeypatch.setattr(sov, "ask", mostly_down)
    sov.measure(db, r.id, r.run_date, models=["gemini"], questions=BUYER_QUESTIONS[:4])
    assert db.query(SovResult).filter_by(model="gemini").count() == 0   # 1 of 4 answered: no "1/1" row


def test_front_pages_are_not_discussions():
    assert serper.is_discussion("https://www.reddit.com/r/IndianSkincareAddicts/comments/1abc/help")
    assert not serper.is_discussion("https://www.reddit.com/r/IndianHaircare")
    assert not serper.is_discussion("https://drhairindia.quora.com")
    assert serper.is_discussion("https://www.quora.com/What-do-I-do-to-prevent-severe-hairfall")


def test_negated_claims_are_honest_advice_not_claims():
    assert content.check_claims("Price does not automatically guarantee superior results.") == []
    assert content.check_claims("No serum can cure genetic hair loss; see a dermatologist.") == []
    assert content.check_claims("This serum is guaranteed to work.")          # still blocked
    assert content.check_claims("Our oil cures hair fall")                     # still blocked


def test_a_blocked_draft_hands_its_slot_to_the_next_question(db, tmp_path, monkeypatch):
    _seed(db)
    questions.extract_new(db); questions.embed_missing(db)
    questions.cluster(db, date(2026, 12, 20), run_id=1)
    from app import llm
    real = llm.gemini_json
    calls = {"n": 0}

    def first_one_bad(prompt, schema, **kw):
        if "Write a" in prompt:
            calls["n"] += 1
            if calls["n"] <= 2:   # the first pick and its rewrite both break the rules
                return {"title": "Cure it", "slug": "cure", "body_markdown": "This cures hair fall."}
        if "Pick the" in prompt:
            keys = [l.split("=", 1)[1].split(" |")[0] for l in prompt.split("\n") if l.startswith("key=")]
            return [{"key": k, "kind": "faq", "product": "Spanish Rosemary & Biotin anti-hairfall shampoo", "why": "x"} for k in keys[:4]]
        return real(prompt, schema, **kw)
    monkeypatch.setattr(llm, "gemini_json", first_one_bad)
    out = content.write_drafts(db, run_id=7)
    assert out == {"drafts": 3, "blocked": 1}
    assert export.content_files(db, tmp_path / "c") == 3


def test_brand_safety_rules_for_drafts():
    url = "https://discoverpilgrim.com/products/3-redensyl-4-anagain-hair-growth-serum"
    assert any(i["rule"] == "names another brand" for i in content.check_claims("Try Parachute or Mamaearth shampoo."))
    assert any("safety" in i["rule"] for i in content.check_claims("Redensyl is safer than minoxidil."))
    assert any("prescription" in i["rule"] for i in content.check_claims("You can stop minoxidil and switch to a serum."))
    bad = "See the [serum](https://discoverpilgrim.com/products/3-redensyl-4-ananything-hair-growth-serum)."
    assert any("verified" in i["rule"] for i in content.check_claims(bad))
    fixed = content.tidy("Intro. ## Is it good? Yes it is. - [a](https://x) - [b](https://y) " + bad, url)
    assert "\n\n## Is it good?" in fixed and "\n- [b]" in fixed and url in fixed and "ananything" not in fixed
    assert content.check_claims(fixed) == []
    ok = "Use a gentle shampoo.\n\n## Sources from the community\n- [Parachute shampoo good or bad?](https://y)"
    assert content.check_claims(ok) == []   # brands in the source list are fine


def test_tidy_keeps_h3_and_drops_invented_links():
    url = "https://discoverpilgrim.com/products/spanish-rosemary-biotin-anti-hairfall-shampoo"
    src = "https://www.youtube.com/watch?v=VQ8&lc=abc"
    md = "Intro text. ### Do they work? Yes. See [real](" + src + ") and [fake](https://www.youtube.com/watch?v=abc)."
    out = content.tidy(md, url, [src])
    assert "\n\n### Do they work?" in out and "#\n" not in out
    assert "[real](" + src + ")" in out and "[fake]" not in out and "fake" in out


def test_draft_markdown_cannot_inject_html_or_script():
    from app.web import safe_markdown
    out = str(safe_markdown('## Hi\nText <script>alert(1)</script> <img src=x onerror=alert(2)> '
                            '[bad](javascript:alert(3)) [good](https://www.reddit.com/r/a/comments/1)'))
    assert "<script>" not in out and "<img" not in out and "javascript:" not in out
    assert "<h2>Hi</h2>" in out and 'href="https://www.reddit.com/r/a/comments/1"' in out


def test_duplicate_groups_merge_into_the_bigger_one(db, monkeypatch):
    _seed(db)
    questions.extract_new(db); questions.embed_missing(db)
    questions.cluster(db, date(2026, 12, 20), run_id=1)
    before = {g.key: g.mentions for g in db.query(QuestionGroup).filter(QuestionGroup.rank.isnot(None))}
    assert len(before) == 4
    monkeypatch.setenv("MERGE_FIRST_TWO", "1")
    questions.cluster(db, date(2026, 12, 20), run_id=2, relabel_all=True)
    after = db.query(QuestionGroup).filter(QuestionGroup.rank.isnot(None)).all()
    assert len(after) == 3 and max(g.mentions for g in after) == 6
    assert {g.key for g in after} <= set(before)            # the survivor keeps an existing key
    from app.models import Question
    assert len({q.group_key for q in db.query(Question).all()}) == 3   # members re-pointed


def test_cited_titles_and_questions_are_not_claims():
    t = ("Many ask for [Any dermatologist recommended hair serum?](https://www.reddit.com/r/a/comments/1) and "
         "[Minimalist vs Man Matters serum](https://www.reddit.com/r/a/comments/2).\n\n"
         "**Will rosemary shampoo stop hair fall completely?** Cosmetic products support the scalp.")
    assert content.check_claims(t) == []
    assert content.check_claims("Our serum is dermatologist recommended.")      # our own claim still blocked
    assert content.check_claims("This shampoo will stop hair fall completely.")


def test_pilgrim_possessive_typos_still_count():
    for t in ["Pilgrim's serum", "Pilgrims's Salicylic Acid shampoo", "PILGRIM Redensyl"]:
        assert "Pilgrim" in brands_in(t), t
