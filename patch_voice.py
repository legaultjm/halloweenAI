p = "/usr/local/lib/python3.12/dist-packages/chatterbox/tts_turbo.py"
text = open(p).read()
old = '''    sentence_enders = {".", "!", "?", "-", ","}
    if not any(text.endswith(p) for p in sentence_enders):
        text += "."
'''
new = '''    sentence_enders = {".", "!", "?", "-", ","}
    if text.endswith(("]", "[laugh]", "[chuckle]", "[cough]", "[sigh]")):
        return text
    if not any(text.endswith(p) for p in sentence_enders):
        text += "."
'''
if "text.endswith((\"]\"" not in text:
    if old not in text:
        raise SystemExit("punc block missing")
    text = text.replace(old, new, 1)
    open(p, "w").write(text)
print("punc patched")
