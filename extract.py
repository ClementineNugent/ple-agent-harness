# extract.py — stdlib-only document reader for the PLE harness.
#
# Reads a file inside the task container and prints its text to stdout, so the
# model can read PDFs, Word/Excel documents, and CAD (STEP / IGES / IFC) files
# that the plain read_file tool cannot make sense of.
#
# Usage:  python3 extract.py <path> [max_chars]
#   <path>      file to read (PDF, DOCX, XLSX, IFC, STEP, IGES, or plain text)
#   [max_chars] maximum characters of extracted text to print (default 20000)
#
# Method, in order of preference:
#   PDF  — `pdftotext` (poppler) if installed, else pypdf / PyPDF2 / pdfminer,
#          else a built-in best-effort extractor (zlib streams + Tj/TJ text).
#   DOCX — zipfile + word/document.xml (stdlib).
#   XLSX — zipfile + shared strings + worksheet XML (stdlib).
#   IFC / STEP / IGES — plain text with an entity-count summary (these formats
#          are ASCII; IFC is STEP Part 21 text).
#   anything else — read as UTF-8 text.
#
# Prints one header line, then the extracted text (middle-truncated to
# max_chars). Never writes a file. Only the standard library is used.

import os
import re
import sys
import zipfile
import zlib
from xml.etree import ElementTree as ET

MAX_DEFAULT = 20000


def truncate(text, limit):
    """Middle-truncates `text` to `limit` characters."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return (
        text[:half]
        + "\n[... %d characters cut ...]\n" % (len(text) - limit)
        + text[-half:]
    )


def pdf_unescape(body):
    """Decodes PDF literal-string escapes (\\n, octal \\ddd, line breaks)."""
    out = bytearray()
    i = 0
    simple = {ord("n"): b"\n", ord("r"): b"\r", ord("t"): b"\t",
              ord("b"): b"\b", ord("f"): b"\f"}
    while i < len(body):
        c = body[i]
        if c != 0x5C:  # not a backslash
            out.append(c)
            i += 1
            continue
        if i + 1 >= len(body):
            break
        n = body[i + 1]
        if n in simple:
            out += simple[n]
            i += 2
        elif n in b"()\\":
            out.append(n)
            i += 2
        elif 48 <= n <= 55:  # octal escape, up to 3 digits
            j = i + 1
            digits = b""
            while j < len(body) and j < i + 4 and 48 <= body[j] <= 55:
                digits += bytes([body[j]])
                j += 1
            out.append(int(digits, 8) & 0xFF)
            i = j
        elif n in (10, 13):  # backslash + line break: line continuation
            i += 2
            if n == 13 and i < len(body) and body[i] == 10:
                i += 1
        else:
            out.append(n)
            i += 2
    return bytes(out)


def pdf_minimal(data):
    """Best-effort text from PDF streams without external libraries.

    Decompresses FlateDecode streams and collects the literal strings shown by
    the Tj / TJ / ' / " operators. Returns the joined text.
    """
    texts = []
    string_re = rb"\((?:\\.|[^()\\])*\)"
    show_re = re.compile(
        rb"\((?:\\.|[^()\\])*\)\s*(?:Tj|TJ|'|\")", re.S)
    array_re = re.compile(rb"\[((?:[^\[\]\\]|\\.)*)\]\s*TJ", re.S)
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", data, re.S):
        raw = m.group(1)
        try:
            raw = zlib.decompress(raw)
        except Exception:
            pass
        for sm in show_re.finditer(raw):
            for pm in re.finditer(string_re, sm.group(0)):
                texts.append(
                    pdf_unescape(pm.group(0)[1:-1]).decode("utf-8", "replace"))
        for am in array_re.finditer(raw):
            for pm in re.finditer(string_re, am.group(1)):
                texts.append(
                    pdf_unescape(pm.group(0)[1:-1]).decode("utf-8", "replace"))
    return " ".join(texts)


def pdf_text(path):
    """Extracts text from a PDF, best method first.

    Returns (text, method).
    """
    import shutil
    import subprocess

    exe = shutil.which("pdftotext")
    if exe:
        try:
            out = subprocess.run(
                [exe, "-layout", path, "-"],
                capture_output=True, timeout=60)
            if out.returncode == 0:
                return out.stdout.decode("utf-8", "replace"), "pdftotext"
        except Exception:
            pass
    for mod in ("pypdf", "PyPDF2"):
        try:
            lib = __import__(mod)
            reader = lib.PdfReader(path)
            return "\n".join(
                (page.extract_text() or "") for page in reader.pages), mod
        except Exception:
            continue
    try:
        from pdfminer.high_level import extract_text
        return extract_text(path), "pdfminer"
    except Exception:
        pass
    with open(path, "rb") as f:
        data = f.read()
    return pdf_minimal(data), (
        "built-in best-effort PDF reader"
        " (install poppler-utils or pypdf for better results)")


def docx_text(path):
    """Extracts paragraph text from a .docx (zipfile + document.xml)."""
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml")
    root = ET.fromstring(xml)
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    lines = []
    for p in root.iter(ns + "p"):
        parts = [t.text for t in p.iter(ns + "t") if t.text]
        if parts:
            lines.append("".join(parts))
    return "\n".join(lines), "docx"


def xlsx_text(path):
    """Extracts cell values from an .xlsx (zipfile + shared strings + sheets)."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        shared = []
        if "xl/sharedStrings.xml" in names:
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.iter(ns + "si"):
                shared.append(
                    "".join(t.text or "" for t in si.iter(ns + "t")))
        sheets = sorted(
            n for n in names
            if re.match(r"xl/worksheets/sheet\d+\.xml$", n))
        out = []
        for name in sheets:
            root = ET.fromstring(z.read(name))
            out.append("--- %s ---" % name)
            for row in root.iter(ns + "row"):
                cells = []
                for c in row.iter(ns + "c"):
                    t = c.get("t")
                    v = c.find(ns + "v")
                    if t == "s" and v is not None and v.text is not None:
                        try:
                            cells.append(shared[int(v.text)])
                        except Exception:
                            cells.append(v.text)
                    elif v is not None and v.text is not None:
                        cells.append(v.text)
                    else:
                        cells.append("")
                out.append("\t".join(cells))
    return "\n".join(out), "xlsx"


def cad_text(path):
    """Summarizes a STEP / IGES / IFC file (ASCII text) with entity counts.

    IFC is STEP Part 21 text, so entity types are counted with one regex.
    Returns the summary plus the file head.
    """
    with open(path, "rb") as f:
        text = f.read().decode("utf-8", "replace")
    lines = text.splitlines()
    counts = {}
    for m in re.finditer(r"=([A-Z][A-Z0-9_]*)\(", text):
        counts[m.group(1)] = counts.get(m.group(1), 0) + 1
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:30]
    summary = "lines=%d entities=%d\n" % (len(lines), sum(counts.values()))
    summary += "entity counts (top 30): " + ", ".join(
        "%s:%d" % kv for kv in top)
    head = "\n".join(lines[:120])
    return summary + "\n\n--- file head ---\n" + head, "cad/step/ifc text"


def plain_text(path):
    """Reads a file as UTF-8 text (errors replaced)."""
    with open(path, "rb") as f:
        return f.read().decode("utf-8", "replace"), "text"


def main(argv):
    if len(argv) < 2:
        print("usage: extract.py <path> [max_chars]")
        return 2
    path = argv[1]
    try:
        limit = int(argv[2]) if len(argv) > 2 else MAX_DEFAULT
    except ValueError:
        limit = MAX_DEFAULT
    limit = max(1000, min(limit, 100000))
    ext = os.path.splitext(path)[1].lower()
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        print("[read_document] %s: error: %s: %s"
              % (path, type(exc).__name__, exc))
        return 1
    try:
        if ext == ".pdf":
            text, method = pdf_text(path)
            kind = "pdf"
        elif ext == ".docx":
            text, method = docx_text(path)
            kind = "docx"
        elif ext == ".xlsx":
            text, method = xlsx_text(path)
            kind = "xlsx"
        elif ext in (".ifc", ".step", ".stp", ".iges", ".igs"):
            text, method = cad_text(path)
            kind = "cad"
        else:
            text, method = plain_text(path)
            kind = "text"
    except Exception as exc:
        print("[read_document] %s (%d bytes): error: %s: %s"
              % (path, size, type(exc).__name__, exc))
        return 1
    print("[read_document] %s (%d bytes, %s, via %s)"
          % (path, size, kind, method))
    print(truncate(text, limit))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
