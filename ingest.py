import json
import re
import statistics
from pathlib import Path

DOCS_ROOT = Path("data/fastapi/docs/en/docs")
CODE_ROOT = Path("data/fastapi/docs_src")
OUT_FILE = Path("data/chunks.jsonl")
BASE_URL = "https://fastapi.tiangolo.com"

MAX_CHARS = 1200  # upper size target for a chunk
MIN_CHARS = 60    # drop chunks smaller than this
SKIP_FILES = {"release-notes.md"}  # huge changelog, mostly noise for Q&A

HEADING_RE = re.compile(r"^(#{1,4})\s+(.*)$")
ANCHOR_RE = re.compile(r"\s*\{\s*#([\w\-]+)\s*\}\s*$")                 # { #some-anchor }
INCLUDE_NEW_RE = re.compile(r"\{\*\s*(\S+)\s.*?\*\}")                   # {* path hl[1,3] *}
INCLUDE_OLD_RE = re.compile(r"\{!>?\s*(\S+?)\s*(?:\[[^\]]*\])?\s*!\}")  # {!> path !}
LANGS = {".py": "python", ".js": "javascript", ".ts": "typescript",
         ".sh": "bash", ".json": "json", ".html": "html", ".toml": "toml"}


def page_url(md_path: Path) -> str:
    parts = list(md_path.relative_to(DOCS_ROOT).with_suffix("").parts)
    if parts and parts[-1] == "index":
        parts = parts[:-1]
    return f"{BASE_URL}/" + "/".join(parts) + ("/" if parts else "")


def load_code(match: re.Match) -> str:
    raw = match.group(1)
    idx = raw.find("docs_src/")
    if idx == -1:
        return ""
    code_path = CODE_ROOT / raw[idx + len("docs_src/"):]
    if not code_path.exists():
        return ""
    code = code_path.read_text(encoding="utf-8").replace("\r\n", "\n").strip()
    lang = LANGS.get(code_path.suffix, "")
    return f"```{lang}\n{code}\n```"


def clean(text: str) -> str:
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)  # front matter
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)         # html comments
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)           # markdown images
    text = re.sub(r"</?(?:img|div)[^>]*>", "", text)           # <img ...> and <div ...>
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)       # [text](url) -> text
    # "/// tab | Node.js" -> "Node.js:"   "/// note" -> "Note:"   closing "///" -> removed
    text = re.sub(r"^/{3,4}[ \t]*\w+[ \t]*\|[ \t]*(.+?)[ \t]*$", r"\1:", text, flags=re.M)
    text = re.sub(r"^/{3,4}[ \t]*(\w+)[ \t]*$", lambda m: m.group(1).capitalize() + ":", text, flags=re.M)
    text = re.sub(r"^/{3,4}[ \t]*$", "", text, flags=re.M)
    text = INCLUDE_NEW_RE.sub(load_code, text)                 # insert code examples last
    text = INCLUDE_OLD_RE.sub(load_code, text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sections(text: str):
    """Return (heading_titles, anchor, body) for each heading section."""
    sections, titles, anchors, buf, in_code = [], [], [], [], False

    def flush():
        body = "\n".join(buf).strip()
        if body:
            sections.append((list(titles), anchors[-1] if anchors else "", body))

    for line in text.split("\n"):
        if line.strip().startswith("```"):
            in_code = not in_code
        m = None if in_code else HEADING_RE.match(line)
        if m:
            flush()
            buf.clear()
            level = len(m.group(1))
            raw = m.group(2).strip()
            a = ANCHOR_RE.search(raw)
            titles[:] = titles[: level - 1] + [ANCHOR_RE.sub("", raw).strip()]
            anchors[:] = anchors[: level - 1] + [a.group(1) if a else ""]
            continue
        buf.append(line)
    flush()
    return sections


def split_blocks(section: str):
    """Split a section into paragraphs and whole code blocks."""
    blocks, buf, in_code = [], [], False
    for line in section.split("\n"):
        if line.strip().startswith("```"):
            if not in_code and buf:
                blocks.append("\n".join(buf))
                buf = []
            in_code = not in_code
            buf.append(line)
            if not in_code:  # code block just closed
                blocks.append("\n".join(buf))
                buf = []
            continue
        if not in_code and line.strip() == "":
            if buf:
                blocks.append("\n".join(buf))
                buf = []
            continue
        buf.append(line)
    if buf:
        blocks.append("\n".join(buf))
    return blocks


def pack(blocks):
    """Greedily pack blocks into chunks of up to MAX_CHARS."""
    chunks, cur = [], ""
    for b in blocks:
        if cur and len(cur) + len(b) + 2 > MAX_CHARS:
            chunks.append(cur)
            cur = b
        else:
            cur = f"{cur}\n\n{b}" if cur else b
    if cur:
        chunks.append(cur)
    return chunks


def main():
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    lengths, n_files = [], 0
    with OUT_FILE.open("w", encoding="utf-8") as f:
        for md in sorted(DOCS_ROOT.rglob("*.md")):
            if md.name in SKIP_FILES:
                continue
            n_files += 1
            raw = md.read_text(encoding="utf-8").replace("\r\n", "\n")
            text = clean(raw)
            page = page_url(md)
            rel = md.relative_to(DOCS_ROOT).as_posix()
            for i, (titles, anchor, body) in enumerate(split_sections(text)):
                for j, piece in enumerate(pack(split_blocks(body))):
                    if len(piece) < MIN_CHARS:
                        continue
                    heading = " > ".join(titles)
                    chunk = {
                        "id": f"{rel}#{i}-{j}",
                        "page": page,
                        "url": page + (f"#{anchor}" if anchor else ""),
                        "headings": heading,
                        "text": f"{heading}\n\n{piece}" if heading else piece,
                    }
                    f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                    lengths.append(len(chunk["text"]))
    print(f"Processed {n_files} files -> {len(lengths)} chunks")
    print(f"chunk size: avg {statistics.mean(lengths):.0f} chars, "
          f"median {statistics.median(lengths):.0f}, max {max(lengths)}")


if __name__ == "__main__":
    main()