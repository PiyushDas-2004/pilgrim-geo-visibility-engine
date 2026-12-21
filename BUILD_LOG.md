# BUILD_LOG: Pilgrim GEO visibility engine

## 1. The problem, and who it's for

Shoppers increasingly ask ChatGPT, Gemini or Google's AI answers "best shampoo for hair fall in India?" instead of browsing. If Pilgrim isn't named in those answers, it loses the customer before any store visit.

The user is **Pilgrim's brand and content team**: a few people who decide what to publish each month and need proof that it moves anything. Every Monday they need three answers:
1. **What are people asking?** The real recurring questions in their own words, with links to the threads.
2. **What should we write?** The few questions worth answering first, as drafts a brand team could publish.
3. **Is it working?** How often Pilgrim is named in AI answers compared with Minimalist, Mamaearth, The Derma Co, Plum and WOW Skin Science, the trend week to week, and which sites the AI relies on.

So this is a **weekly system**, not a report. It collects, groups, measures, drafts and commits its outputs every week by itself.

## 2. How it works

```
 GitHub Actions (daily 12:17 IST, or "Run workflow")
        │  python -m app.pipeline run
        ▼
 ┌─────────────── pipeline (app/pipeline.py), each step recorded in runs.steps ───────────────┐
 │ collect_search   Serper (Google index): site:reddit.com / site:quora.com thread searches    │
 │                  → threads, unique by URL (Google redirect links resolved via header only)  │
 │ collect_youtube  YouTube Data API: question-style comments on hair-fall videos              │
 │ extract          Gemini: each post → one plain shopper question ("" if off-topic)           │
 │ embed            Gemini embeddings (768-d), cached per question                             │
 │ group_and_rank   agglomerative clustering (cosine) → groups with stable ids;                │
 │                  score = Σ recency weights (half-life 90 d); Gemini names each group        │
 │ share_of_voice   24 fixed buyer questions × models × samples; brands found by code          │
 │                  models: Gemini 3.5 Flash-Lite, Gemini 3.5 Flash, Flash-Lite + Google results│
 │ content_drafts   pick 3 opportunities → drafts → medical-claim check (code) → one rewrite   │
 │ export           output/questions.csv, output/share_of_voice.csv, output/content/*.md       │
 └───────────────────────────────────────────────┬────────────────────────────────────────────┘
                                                 ▼
          Neon Postgres  ◄──── FastAPI dashboard on Render (read-only) + JSON API
          git commit of output/ back to the repo (by the Action)
```

## 3. Key decisions

| Decision | Choice | Considered | Why |
| --- | --- | --- | --- |
| Where questions come from | Serper (Google's index of Reddit and Quora threads) and the YouTube Data API | Reddit API; Reddit `.json`/`.rss`; Pushshift-style archives; scraping | Reddit's Responsible Builder Policy (Nov 2025) requires manual approval for new API apps, reportedly 2–4 weeks. Its public feeds answer 403 to scripts. Getting around that would break the brief's "official APIs only" rule, and archives aren't sanctioned by Reddit. Serper and YouTube are official APIs with free tiers, and every question still links to its thread. |
| Google redirect links | Read the `Location` header of Google's redirect without following it | Drop those results | About half of Google's "discussions" results are `google.com/goto` links. The header gives the real thread URL without ever requesting the thread. |
| Models measured | **Gemini 3.5 Flash-Lite** and **Gemini 3.5 Flash** (no web), and **Flash-Lite + Google results** (search-grounded). Gemma 4 31B is supported but off by default. | Groq (Llama), Gemma 4, OpenRouter, Perplexity (paid), Gemini search grounding | Groq's sign-up failed for us. Gemma 4 returned 503 "high demand" on every attempt on 20 Dec. The full Flash model answers differently from Flash-Lite (other brands, more detail). Gemini's own search grounding is paid-only on new keys, so feeding the top 6 Google results to Gemini and having it cite them is how AI search engines work, and it tells us exactly which sources get cited. |
| Stability | 24 fixed questions; Flash-Lite 3 samples, Flash 2, grounded 1. A brand counts for a question when most samples name it. "Agreement" is reported. | One answer per question | Single answers are noise. Published practice (repeated-query audits) samples each prompt several times and reports uncertainty. |
| Brand detection | Code, word-boundary aliases; case-sensitive for Minimalist, Plum and WOW; untracked brands listed separately | Asking the model "did you mention X?" | Deterministic and testable. "A minimalist routine" and "plum oil" don't count. |
| Grouping | Gemini rewrites each post as one question; embeddings plus agglomerative clustering (**complete linkage, cosine 0.12**, tuned on the real data, see §5) | Keywords or topic models; letting an LLM group everything | Groups by meaning, gives the same result for the same inputs, and stays cheap (embeddings are batched and cached). |
| Stable groups | A new cluster keeps an old group's id when their centroids are at least 0.88 similar | New ids every week | Trends and links survive weekly runs. |
| Ranking | Σ 0.5^(age/90 days); groups seen more than once rank first | Raw counts | The brief asks for "how often **and** how recently". |
| No duplicates | Signals unique by (source, id); share-of-voice rows unique by (run_date, model, brand); a same-day rerun replaces its own answers | Append everything | "A second run adds new data instead of duplicating old data." |
| Content | Gemini picks 3 opportunities where Pilgrim has a real matching product and is rarely named; drafts link the source threads and a live Pilgrim product page; a code check blocks medical claims, with one rewrite allowed | Free-form generation | The brief forbids medical claims, and a brand team needs drafts it can publish. |
| Schedule | GitHub Actions cron; `concurrency` stops two runs at once | Render cron or cron-job.org hitting an endpoint | Free, runs with nothing open, and commits `output/` to the repo. |
| Dashboard | FastAPI on Render (free, can sleep) reading Neon | A static report | Meets "live dashboard". Sleeping doesn't affect the weekly job. |

## 4. Cases handled

- **A second run doesn't duplicate.** Posts already seen are skipped (unique constraint plus a pre-check), and share-of-voice rows for the same date are replaced, not appended. Tested in `test_second_run_adds_only_new_signals` and `test_sov_majority_and_rerun_replaces_same_day`.
- **Group ids are stable** across weeks, and a group that grows moves up. Tested in `test_groups_are_distinct_ranked_and_keep_their_keys`.
- **A source fails** (Serper credits run out, YouTube quota is used up, a model returns 503): that step is marked failed, the run becomes "partial", and the other steps still run. A failed answer isn't counted in `total_questions`, so it never counts as "not mentioned". Tested in `test_sov_counts_errors_without_counting_the_question`.
- **Medical claims** ("cures", "regrows", "stops hair fall", "clinically proven", timed results, disease names) are blocked, and a blocked draft is never exported. Tested in `test_claim_check_blocks_medical_claims_only` and `test_blocked_draft_is_never_exported`.
- **False brand matches** ("minimalist routine", "plum oil", "wow") aren't counted, and no buyer question names a tracked brand, so the prompts don't prime anyone.
- **Thinking models:** Gemma's reasoning comes back marked as "thought" and is dropped, so it can't add a brand mention.
- **Free-plan limits:** Serper free allows 10 results a query (so 2 pages for thread searches), and Google's "past year" filter strips post dates, so it isn't used.
- **Ollama's 4k context** silently cut long batches, so local runs ask for 16k and use smaller batches.
- **Someone finds out when a run degrades.** A partial run still commits what it has, then the Action's last step turns the job red, so GitHub notifies the repo owner. The Runs page shows which step failed and why (tested with invalid Serper and YouTube keys: "Serper rejected the API key", "YouTube rejected the API key").
- **Overlapping runs:**
  - The workflow's `concurrency` group queues a second scheduled run.
  - If a manual run collides with the schedule, posts are inserted row by row in savepoints, so a duplicate never discards the new posts beside it (`tests/test_resilience.py`).
  - Three stores of the same 40 posts at once leave exactly 40.
- **Recovery and idempotency:**
  - A crashed run is closed as "interrupted" by the next run.
  - An empty database renders every page.
  - Exporting twice gives byte-identical files.
- **Retries:** a 503 is retried, a retired model (404) falls back to the next one, a bad key (400) stops at once without hammering, and an embeddings 429 waits it out, then fails clearly (`tests/test_llm_retries.py`). 40 automated tests in total.

## 5. What didn't work, and where I corrected the AI

- **Reddit API:** the first plan assumed a Reddit app. Checked on 20 Dec 2026, Reddit requires approval for new apps and its public endpoints return 403. The plan switched to Serper and YouTube.
- **Gemini search grounding:** Gemini 2.x is "no longer available to new users" and grounding on 3.x is paid, so the grounded model became "Google results via Serper, then Gemini".
- **Groq:** sign-up failed. Gemma 4 via the Gemini API was tried next but was overloaded all day (503). The second model is the full Gemini 3.5 Flash, and Gemma stays switchable.
- **Pilgrim product links:** the 30 ml serum page that third-party sites link to returns 404. The product list was rebuilt from the live hair-care collection.
- **Local model speed:** Gemma 4 E4B on Ollama took 162 seconds per 12 posts, so production extraction uses Gemini and Ollama stays for local tests.
- **First cloud run, 20 Dec:**
  - **Collection worked:** 364 posts (126 Reddit threads, 25 Quora, 213 YouTube comments) became 312 questions.
  - **Embeddings failed** with HTTP 429. The free tier counts each text in a 100-text batch as a request. Fixed with batches of 25, a pause between batches, and waiting out a 429.
  - **Gemma 4 returned 503 "high demand" and then timeouts**, about 3 minutes per failed answer. With 48 answers that would have blown the 60-minute job limit. Added a circuit breaker: two fully failed questions in a row skip the model for that run, and the run records why. Skipped questions aren't counted, so they can't read as "Pilgrim not mentioned".
  - **Cancelling a job left its run marked "running".** The next run now closes it as "interrupted".

  - **Grouping put all 364 questions in one group.** In one narrow category every question is close: the median cosine distance was 0.17. Average linkage at 0.30 chained everything together. I measured several settings on the real embeddings and chose **complete linkage at 0.12**: 93 groups, 61 recurring, the largest 16. Then I checked by reading the members that each group is one question (e.g. "Is redensyl better than minoxidil?", "Which rosemary oil is good?").
  - **The AI's group labels were too general.** It turned "minoxidil side effects" into "side effects of hair growth treatments", because the prompt said "no brand names". The prompt now says to keep the ingredient, product type or situation.
  - **Some questions stayed in Hinglish.** They're detected, deleted and re-extracted with an English-only instruction (17 redone).
  - **Example links included front pages:** a subreddit or a Quora space instead of a thread. Only real threads count now (Reddit `/comments/`), with Reddit and Quora shown before YouTube.
  - **"google.com" was the top cited source,** because the grounded model's results were Google redirect links. They're resolved now.
  - **Gemma 4 and, at night, Gemini 3.5 Flash returned 503.** The circuit breaker skipped them. A model has to answer at least half the questions to be reported, after an early "Gemma 1/1" row looked like a perfect score.
- **Reading the drafts as a brand team would:**
  - **One draft was blocked by mistake:** "price does not *guarantee* results" is advice, not a promise. The claim check now ignores negated phrasing.
  - **One draft named Parachute, Pantene and Plix** from YouTube comments. Pilgrim's copy now can't name any other brand; the source list may.
  - **One compared Redensyl's safety with minoxidil** ("less likely to cause dependency"). Safety comparisons and advice about prescription medicines are now blocked; the draft says to ask a dermatologist instead.
  - **The model mangled the Pilgrim product URL** (`…-ananything-…`) and **invented a YouTube link.** Pilgrim links are forced to the verified page, and any link that isn't a real source keeps its text but loses the link.
  - **One draft came back as a single paragraph.** Headings and lists are put back on their own lines.
  - **A blocked draft left its slot to an older, overlapping draft.** Now the next candidate question fills the slot, and the export uses only the latest run's drafts.

- **Testing round on 21 Dec, done like a reviewer:**
  - **Security:** the dashboard's markdown renderer passed raw HTML through (`<script>`, `onerror=`, `javascript:` links). Drafts are written by a model that reads untrusted comments, so that was a real injection path. HTML is now escaped before rendering, and only http(s) links reach an `href` anywhere.
  - **Distinct groups:** the top 30 had same-intent pairs that embeddings couldn't separate in one narrow category, e.g. "How should I dilute rosemary oil?" and "Do I need to mix rosemary oil with anything?". One Gemini pass over the top labels now merges sets one FAQ answer would cover, and the biggest group keeps its id. A first "be strict" prompt merged nothing; concrete same and not-same examples fixed it. The merge varies a little between runs (once it also merged the two dandruff-shampoo groups, once it didn't).
  - **Brand detection:** a loose search over 196 real answers found one miss, "Pilgrims's", now handled, and no false counts.
  - **Claim-check false positives:** a cited thread's *title* ("Any dermatologist recommended serum?") and a shopper's *question* used as a heading ("Will it stop hair fall completely?") were blocked as Pilgrim's own claims. Link text and question sentences are now exempt; our own sentences are still checked.
  - **Output files:** an automated check of `questions.csv` (30 unique groups, ISO dates, thread links only), `share_of_voice.csv` (unique date × model × brand, mentions ≤ total) and the 3 drafts all passes.

- **The first scheduled run never started.** The workflow was active and the cron was correct (Monday 03:30 UTC), but GitHub didn't start it; GitHub warns that scheduled runs can be delayed or dropped under load. The schedule is now **daily at 06:47 UTC (12:17 IST)**, an off-peak minute. Weekly would be enough for the brand team; daily keeps evidence fresh during review and costs about 72 Serper credits a run (the free 2,500 cover about 4 weeks). A production version would use a paid Serper plan, or an external scheduler calling the workflow API as a backup.

## 6. What's missing or fragile, and next steps

- **Reddit coverage depends on Google's index.** It's recent but not complete. The next step is to apply for Reddit Data API access and add it as a source.
- **The "AI search" model approximates AI Overviews and Perplexity** with the top Google results. Paid APIs, such as Perplexity or SerpApi's AI Overview, would measure those engines directly.
- **Instagram reels and comments** are a big part of the Indian hair-care conversation and aren't covered. The Instagram Graph API only reads the brand's own account.
- **Drafts need a human check** for product facts. They're marked "draft for review".
- **Brand names outside the lists** (`OTHER_BRANDS`) can still slip into a draft. The list grows with what the data shows; a named-entity check would be the next step.
- **The free model capacity is uneven.** Gemma and Gemini 3.5 Flash were overloaded for hours. A paid key, or a second provider, would keep every model in every run.

## 6a. Results so far

| | 20 Dec | 21 Dec |
| --- | --- | --- |
| Posts collected (cumulative) | 364 (126 Reddit, 25 Quora, 213 YouTube), then +58 on the same-day rerun (95 search results seen, 32 new) | 477 (182 Reddit, 47 Quora, 248 YouTube): +55 new (155 search results seen, 46 new) |
| Question groups | 93 (61 recurring) | 96 (65 recurring) |
| Pilgrim in Gemini 3.5 Flash-Lite answers | 6/24 (Mamaearth 12, Minimalist 10, Plum 6) | 8/24 (Mamaearth 9, Minimalist 9, Plum 7) |
| Pilgrim in Flash-Lite + Google results | 2/24 (Mamaearth 6) | 4/24 (Mamaearth 6, Minimalist 4) |

**Rerun stability (the brief's "rerun your measurement" test).** On 21 Dec I re-measured Gemini 3.5 Flash-Lite independently into a scratch database (24 questions × 3 samples) and compared it with the production run from the same day:

| Brand | Production | Rerun |
| --- | --- | --- |
| Mamaearth | 9/24 | 10/24 |
| Minimalist | 9/24 | 9/24 |
| **Pilgrim** | **8/24** | **9/24** |
| Plum | 7/24 | 7/24 |
| The Derma Co | 0/24 | 0/24 |
| WOW Skin Science | 1/24 | 2/24 |

Every brand is within one question and the ranking is the same. For the 144 question × brand decisions, the two runs agreed on **93.8%** (Pilgrim 21/24, Derma Co 24/24). So a week-on-week change of one question is noise, and a change of three or more is worth acting on.

**Top questions** (21 Dec):
- What is the best treatment for severe hair fall and dandruff?
- What are the side effects of using minoxidil?
- Is redensyl better than minoxidil?
- Does rosemary oil or shampoo actually help?

**Sites the AI search answer cites most:** amazon.in, nykaa.com, traya.health and purplle.com. Unresolved google.com redirects are left out; those are fixed from the next run. Product listings and brand blogs matter more than Reddit.

**What this means for Pilgrim:** two days isn't a trend yet. Still, the gap is clear: with Google results in front of it, the model names Pilgrim in a sixth of answers, and the top questions are about minoxidil and redensyl, where Pilgrim has a product. That's what the three drafts target: Redensyl vs minoxidil, choosing a Redensyl serum, and rosemary shampoos.

## 7. Rough running cost

- **₹0 a month** on free tiers.
- **Each run uses:**
  - Serper: about 70 of the 2,500 free credits, so the free credits last about 4 weeks of daily runs (35 weeks if weekly); the paid plan after that is about $50 for 50k.
  - YouTube: about 620 of the 10,000 free units a day.
  - Gemini and Gemma: about 170 calls a run, well within the free daily limits.
  - GitHub Actions: about 25 minutes, within the free tier.
  - Neon: well under the 0.5 GB free storage.
- **On paid tiers,** the Gemini calls would cost about $0.05 a run.
