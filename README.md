# Study Assistant

A Streamlit learning assistant that builds editable prompts for study tasks and sends them to an AI provider.

## Features

- **Ask, Plan, Test, and Explain** modes, with subject, difficulty, response profile, and mode-specific options.
- **Prerequisite guidance:** choose from a small built-in subject map or enter your own prerequisites.
- **Prompt Lab:** preview and edit system/user prompts, apply one of four prompt variants, refresh variants from the selected prompt, and send from either the Study tab or Prompt Lab.
- **Multi-chat history:** create and switch chats, continue a conversation, and retain messages, prompt settings, model and response metadata in local JSON storage.
- **RAG from files and URLs:** load TXT, Markdown, and PDF files or a web page; index extracted text; retrieve relevant chunks for a prompt; and display source labels.
- **Provider and quota controls:** dynamically list GitHub Copilot models when SDK access is configured, set a local per-model token budget, and view available GitHub REST API and Copilot account quota information separately.

Plans and tests are generated as model instructions; the app does not enforce a curriculum or independently grade answers.

## Providers

GitHub Copilot is the only implemented live provider. It uses `CopilotClient` from the Copilot SDK for model discovery and chat (no base URL or REST chat fallback). The app reads `COPILOT_GITHUB_TOKEN` first, then `GITHUB_PAT` as a compatibility fallback. GitHub REST is used separately to query REST API rate limits.

OpenAI, Anthropic, and Google appear as future options, but their adapters are placeholders and do not call those services yet. Their model names in the selector are catalog entries, not evidence that those providers are configured.

If the Copilot SDK cannot discover models in a restricted network, `COPILOT_CLI_PATH` can point to an approved local Copilot CLI executable.

## Requirements

- Python **3.11 or later, but earlier than 3.15** (per `pyproject.toml`); Python 3.11 is a good compatibility choice.
- Dependencies from `requirements.txt`, including Streamlit, `microsoft-copilot-sdk`, and the document-loading packages.
- A GitHub Copilot token/account with access to the Copilot SDK for live GitHub-provider requests.

## Setup (Windows PowerShell)

From the project directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set `COPILOT_GITHUB_TOKEN` to your own token. Keep `.env` private; do not commit it. `.env.example` contains placeholders and is safe to commit. Then start the app:

```powershell
python -m streamlit run app.py
```

If PowerShell blocks virtual-environment activation, either adjust the execution policy for your user according to your organization's guidance or run the environment's Python directly as `.\.venv\Scripts\python.exe -m pip ...` and `.\.venv\Scripts\python.exe -m streamlit run app.py`.

The provider imports `CopilotClient` from `copilot` and `AssistantMessageData` from `copilot.session_events`. If your environment supplies a private/approved SDK distribution rather than a compatible public package, install the organization-approved package into this same virtual environment.

### Optional advanced RAG dependencies

Install only if you need the optional packages:

```powershell
python -m pip install -r requirements-rag-advanced.txt
```

The current app only checks whether LangGraph and LangSmith are importable; it does not yet use them to run retrieval, orchestration, tracing, or evaluation. ChromaDB, sentence-transformers, and rank-bm25 are likewise not wired into the current retrieval pipeline.

## How it works

1. Select a provider/model and configure study options in the sidebar and Study tab.
2. Optionally upload documents or provide a URL, then select **Index RAG Sources**.
3. Select **Save options and build prompt**. The app builds system/user prompts from the selected mode and settings.
4. Review or edit the prompt in the Study preview or Prompt Lab; optionally apply or refresh a prompt suggestion.
5. Send the prompt. Start a new chat or use the chat input to ask a follow-up.

The prompt builder uses the response profile to set temperature and output-token limits. Follow-up prompts include up to the latest eight stored messages as context.

## Data and privacy

- Chat history is stored in `chat_history.json` in the project directory. It contains chat messages and metadata, so it is excluded by `.gitignore` and should not be committed.
- Uploaded/URL text is indexed in the current Streamlit session's in-memory RAG pipeline; the index is not persisted. Relevant retrieved text is added to the prompt sent to the selected provider.
- The app makes outbound requests to the configured AI provider and, for URL ingestion, to the supplied web address. Do not upload or submit material unless you are permitted to share it with those services.
- Keep `.env` and `.streamlit/secrets.toml` out of version control. Revoke and replace any token that is accidentally exposed.

## RAG details and limitations

The current pipeline extracts text from TXT/Markdown/PDF files and basic HTML page text, splits it into roughly 800-character chunks, and ranks chunks with a lightweight term-frequency/inverse-document-frequency-style lexical score. Up to four matching chunks are included in the prompt. Source labels are shown in the UI, but citations are not independently validated. Indexing replaces the active in-memory index.

Retrieval is not hybrid/vector search. PDF extraction requires extractable text; scanned PDFs may need OCR. URL loading depends on network access and page structure, and some sites block automated requests. The optional advanced packages are not integrated yet.

## Usage and quota notes

- The app displays provider-reported token usage when available and tracks reported usage by model in Streamlit session state; this local tracking is not durable across app restarts.
- The editable per-model token budget is a local tracking value, not an enforced provider quota.
- GitHub REST API request quota and Copilot account quota are different and shown separately. Provider quota units may be requests or credits rather than tokens.
- The Copilot SDK may not report per-response token usage or numeric account quota. In that case the UI marks usage as unreported instead of treating it as measured zero.

## Tests

Run the unit and Streamlit UI tests from the project directory:

```powershell
python -m unittest discover -s tests -p "test_*.py"
```

The tests cover prompt generation and prompt variants, RAG retrieval, chat persistence, quota/usage handling, provider configuration, and the prompt editor UI.

## Project structure

- `app.py` — Streamlit interface and application flow
- `study_assistant/config.py`, `models.py`, `services.py` — configuration, domain models, and request payload construction
- `study_assistant/prompt_builder.py` — study prompts and editable alternatives
- `study_assistant/chat_history.py`, `quota.py` — local chat persistence and usage tracking
- `study_assistant/providers/` — provider interface, GitHub Copilot implementation, and placeholder adapters
- `study_assistant/rag/` — document loading, lexical retrieval, and RAG pipeline
- `tests/` — unit and Streamlit UI tests
- `tools/` — development utilities

## Extending the project

To implement another provider, add a `BaseProvider` implementation under `study_assistant/providers/` and register it in `study_assistant/providers/factory.py`. Future RAG improvements could include hybrid/vector retrieval, reranking, persistent vector storage, citation verification, and integrated tracing/evaluation; these are not current features.

