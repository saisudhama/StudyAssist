# Provider Adapter Notes

Current live adapter:
- `github_models.py` (Copilot SDK first, optional REST fallback)

Planned adapters:
- `openai_provider.py`
- `anthropic_provider.py`
- `google_provider.py`

Each adapter should implement `BaseProvider.chat` and `BaseProvider.list_models`.

