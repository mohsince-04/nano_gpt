import hashlib
import pathlib
import random
import re

SRC = pathlib.Path.home() / "cpp_data"
OUT = pathlib.Path("input.txt")
SKIP = {
    "single_include",
    "bundled",
    "third_party",
    "thirdparty",
    "extras",
    "test",
    "tests",
}

files, seen = [], set()
for path in sorted(SRC.rglob("*")):
    if not path.is_file() or path.suffix not in {".cpp", ".cc", ".h", ".hpp"}:
        continue
    if path.stem.endswith(("_test", "_benchmark")) or SKIP & set(
        path.relative_to(SRC).parts
    ):
        continue
    text = path.read_text(encoding="utf-8", errors="ignore")
    text = text.encode("ascii", errors="ignore").decode().replace("\r", "").strip()
    # drop the licence comment at the top, which repeats in file after file
    text = re.sub(r"\A(?://[^\n]*\n|/\*.*?\*/\s*|\s)+", "", text, flags=re.S)
    text = re.sub(r"(?<=\S) {2,}", " ", text)  # column alignment
    text = re.sub(r"(?m)^ {17,}", " " * 16, text)  # very deep indentation
    digest = hashlib.sha256(text.encode()).hexdigest()
    if text and digest not in seen:
        seen.add(digest)
        files.append(text)

if not files:
    raise SystemExit(f"No C++ files found under {SRC}")

random.Random(42).shuffle(files)
corpus = "\n\n// ---\n\n".join(files) + "\n"
OUT.write_text(corpus, encoding="utf-8")
print(f"{len(files)} files, {len(corpus):,} characters, {len(set(corpus))} unique")
