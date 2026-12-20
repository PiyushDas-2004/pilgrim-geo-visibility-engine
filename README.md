# Pilgrim GEO visibility engine (hair fall & hair growth)

Pilgrim AI Intern Challenge, Track 05. A weekly system that tells Pilgrim's brand team three things:

1. **What people actually ask** about hair fall and hair growth, grouped, ranked and linked to the threads.
2. **What content to create**, with drafts for the top opportunities and no medical claims.
3. **Whether it's working**: Pilgrim's share of voice in AI answers against Minimalist, Mamaearth, The Derma Co, Plum and WOW Skin Science, over time, and which sources the AI cites.

Decisions, method and limits are in [BUILD_LOG.md](BUILD_LOG.md).

## For reviewers

- **Dashboard:** open the live link from the submission. It's read-only and needs no login.
  - **Overview:** Pilgrim's mentions per model, top questions, cited sources and drafts.
  - **Share of voice:** every AI answer from the latest run, with the brands it named.
  - **Questions:** the groups and their source links.
  - **Runs:** each run and its steps.
- **Runs by itself:** [`.github/workflows/weekly-run.yml`](.github/workflows/weekly-run.yml) runs every Monday at 09:00 IST. To start one by hand, open **Actions → Weekly GEO run → Run workflow**. Each run commits the files below. A second run adds only new posts, and share-of-voice rows are unique per date, model and brand.
- **Required files:**
  - [`output/questions.csv`](output/questions.csv)
  - [`output/share_of_voice.csv`](output/share_of_voice.csv)
  - [`output/content/`](output/content)
- **Rerun the measurement:**

  ```
  python -m app.pipeline run --skip collect,content
  ```

  This repeats only the share-of-voice step. The dashboard shows "agreement", the share of questions where repeated samples agreed, which tells you how stable each number is.

## Run locally

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env
.venv\Scripts\python -m app.pipeline run
.venv\Scripts\uvicorn app.web:app --reload
.venv\Scripts\python -m pytest -q
```

Fill in `.env` before running the pipeline. Set `LLM_PROVIDER=ollama` to run extraction, labels and drafts on a local Ollama model and save the Gemini free quota.

## API

| Method | Path | What it returns |
| --- | --- | --- |
| GET | `/api/questions` | Top 30 question groups |
| GET | `/api/share-of-voice` | Every run × model × brand row, with sample rate and agreement |
| GET | `/api/content` | Drafts, claim-check results and sources |
| GET | `/api/runs` | Runs and per-step status |
| POST | `/api/run` | Starts a run (needs the `X-Run-Secret` header) |
| GET | `/healthz` | Last run and its status |

## Free services used

| Service | Used for |
| --- | --- |
| Gemini API | Extraction, labels, drafts, embeddings, and the measured models (Gemini 3.5 Flash-Lite, Gemini 3.5 Flash; Gemma 4 optional) |
| Serper | Google's index of Reddit and Quora threads, and grounding for the search-based model |
| YouTube Data API | Question comments |
| Neon | Postgres |
| GitHub Actions | The weekly schedule |
| Render | The dashboard |
