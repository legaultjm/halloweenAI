from pathlib import Path
root = Path("/root/.cache/huggingface")
hits = []
for path in root.rglob("*"):
    if not path.is_file() or path.stat().st_size > 5_000_000:
        continue
    try:
        text = path.read_text(errors="ignore")
    except Exception:
        continue
    if "[laugh]" in text or "laugh" in text and "tokenizer" in path.name:
        hits.append(str(path))
print("\n".join(hits[:30]))
