from pathlib import Path
text = Path("/usr/local/lib/python3.12/dist-packages/chatterbox/tts_turbo.py").read_text().splitlines()
for i, line in enumerate(text[:90], 1):
    print(f"{i}:{line}")
