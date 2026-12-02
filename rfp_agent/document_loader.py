"""Document text extractors for National R&D reference RFPs (PDF, HWP, HWPX, DOCX, MD, TXT)."""

from __future__ import annotations

import re
import struct
import xml.etree.ElementTree as ET
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple


SUPPORTED_EXTENSIONS = (".pdf", ".hwp", ".hwpx", ".docx", ".md", ".txt")


class DocumentParseError(Exception):
    """Raised when a reference RFP file cannot be parsed."""


@dataclass
class LoadedDocument:
    source_path: str
    file_name: str
    file_type: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


def _clean_extracted_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove null bytes and stray control chars except newline/tab
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    # Normalize excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


# ----------------------------------------------------------------------
# Plain Text / Markdown
# ----------------------------------------------------------------------
def extract_text_from_plain(path: Path) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp949", "euc-kr"):
        try:
            return _clean_extracted_text(path.read_text(encoding=enc))
        except UnicodeDecodeError:
            continue
    raise DocumentParseError("텍스트 인코딩을 판별할 수 없습니다: {}".format(path.name))


# ----------------------------------------------------------------------
# DOCX (python-docx if installed, else stdlib OOXML zipfile parser)
# ----------------------------------------------------------------------
def extract_text_from_docx(path: Path) -> str:
    # 1) Try python-docx if available
    try:
        import docx  # type: ignore

        doc = docx.Document(str(path))
        blocks: List[str] = []
        for p in doc.paragraphs:
            if p.text.strip():
                blocks.append(p.text.strip())
        for tbl in doc.tables:
            for row in tbl.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                if any(cells):
                    blocks.append(" | ".join(cells))
        return _clean_extracted_text("\n".join(blocks))
    except ImportError:
        pass

    # 2) Pure-stdlib OOXML parser (preserves paragraph & table row structure)
    try:
        with zipfile.ZipFile(str(path), "r") as zf:
            if "word/document.xml" not in zf.namelist():
                raise DocumentParseError("유효한 DOCX 구조(word/document.xml)가 아닙니다.")
            xml_bytes = zf.read("word/document.xml")
    except zipfile.BadZipFile as exc:
        raise DocumentParseError("손상되었거나 유효하지 않은 DOCX 파일입니다.") from exc

    root = ET.fromstring(xml_bytes)
    blocks = []

    def _local(tag: str) -> str:
        return tag.split("}", 1)[-1] if "}" in tag else tag

    def _text_of(elem: ET.Element) -> str:
        parts: List[str] = []
        for sub in elem.iter():
            lname = _local(sub.tag)
            if lname == "t" and sub.text:
                parts.append(sub.text)
            elif lname == "tab":
                parts.append(" ")
            elif lname == "br":
                parts.append("\n")
        return "".join(parts).strip()

    body = None
    for child in root:
        if _local(child.tag) == "body":
            body = child
            break
    target = body if body is not None else root

    for child in target:
        lname = _local(child.tag)
        if lname == "p":
            txt = _text_of(child)
            if txt:
                blocks.append(txt)
        elif lname == "tbl":
            for tr in child:
                if _local(tr.tag) != "tr":
                    continue
                row_cells = []
                for tc in tr:
                    if _local(tc.tag) == "tc":
                        cell_txt = _text_of(tc).replace("\n", " ")
                        row_cells.append(cell_txt)
                if any(row_cells):
                    blocks.append(" | ".join(row_cells))

    return _clean_extracted_text("\n".join(blocks))


# ----------------------------------------------------------------------
# HWPX (OWPML zipped XML — stdlib only)
# ----------------------------------------------------------------------
def extract_text_from_hwpx(path: Path) -> str:
    try:
        with zipfile.ZipFile(str(path), "r") as zf:
            section_files = sorted(
                name
                for name in zf.namelist()
                if re.match(r"^Contents/section\d+\.xml$", name, flags=re.IGNORECASE)
            )
            if not section_files:
                raise DocumentParseError("HWPX 내부에서 Contents/section*.xml을 찾을 수 없습니다.")

            all_lines: List[str] = []
            for sec_name in section_files:
                root = ET.fromstring(zf.read(sec_name))
                all_lines.extend(_extract_hwpx_xml_lines(root))
    except zipfile.BadZipFile as exc:
        raise DocumentParseError("손상되었거나 유효하지 않은 HWPX 파일입니다.") from exc

    return _clean_extracted_text("\n".join(all_lines))


def _extract_hwpx_xml_lines(root: ET.Element) -> List[str]:
    def _local(tag: str) -> str:
        return tag.split("}", 1)[-1] if "}" in tag else tag

    lines: List[str] = []
    # Walk paragraphs; join table cells nicely when inside tr
    for elem in root.iter():
        lname = _local(elem.tag)
        if lname == "p":
            parts: List[str] = []
            for sub in elem.iter():
                sl = _local(sub.tag)
                if sl == "t" and sub.text:
                    parts.append(sub.text)
                elif sl == "tab":
                    parts.append(" ")
            text = "".join(parts).strip()
            if text:
                lines.append(text)
    return lines


# ----------------------------------------------------------------------
# HWP 5.0 Binary (OLE Compound Document via olefile)
# ----------------------------------------------------------------------
_HWP_EXTENDED_OR_INLINE_CONTROLS = frozenset(
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
)


def _decode_hwp_para_text(payload: bytes) -> str:
    """Decode HWPTAG_PARA_TEXT (tag 67) UTF-16LE payload skipping HWP control structures."""
    chars: List[str] = []
    i = 0
    n = len(payload)
    while i + 1 < n:
        code = struct.unpack_from("<H", payload, i)[0]
        if code in _HWP_EXTENDED_OR_INLINE_CONTROLS:
            if code == 9:  # TAB
                chars.append(" ")
            i += 16  # 8 UTF-16 code units
            continue
        i += 2
        if code in (10, 13):
            chars.append("\n")
        elif code in (30, 31):
            chars.append(" ")
        elif code == 24:
            chars.append("-")
        elif code >= 32:
            chars.append(chr(code))
    return "".join(chars)


def _parse_hwp_section_records(stream_bytes: bytes) -> str:
    """Parse HWP 5.0 binary records and collect all HWPTAG_PARA_TEXT (tag_id=67)."""
    pos = 0
    total = len(stream_bytes)
    paragraphs: List[str] = []

    while pos + 4 <= total:
        header = struct.unpack_from("<I", stream_bytes, pos)[0]
        pos += 4
        tag_id = header & 0x3FF
        size = (header >> 20) & 0xFFF
        if size == 0xFFF:
            if pos + 4 > total:
                break
            size = struct.unpack_from("<I", stream_bytes, pos)[0]
            pos += 4
        if pos + size > total:
            break
        payload = stream_bytes[pos : pos + size]
        pos += size

        if tag_id == 67:  # HWPTAG_PARA_TEXT
            decoded = _decode_hwp_para_text(payload).strip()
            if decoded:
                paragraphs.append(decoded)

    return "\n".join(paragraphs)


def extract_text_from_hwp(path: Path) -> str:
    # Some files saved with .hwp extension are actually HWPX (ZIP)
    if zipfile.is_zipfile(str(path)):
        return extract_text_from_hwpx(path)

    try:
        import olefile  # type: ignore
    except ImportError as exc:
        raise DocumentParseError(
            "HWP 파일 파싱을 위해 'olefile' 패키지가 필요합니다. (`pip install olefile`)"
        ) from exc

    if not olefile.isOleFile(str(path)):
        raise DocumentParseError("유효한 HWP(OLE) 또는 HWPX 파일이 아닙니다: {}".format(path.name))

    with olefile.OleFileIO(str(path)) as ole:
        # Read FileHeader flags
        is_compressed = True
        is_encrypted = False
        if ole.exists("FileHeader"):
            header_data = ole.openstream("FileHeader").read()
            if len(header_data) >= 40:
                flags = struct.unpack_from("<I", header_data, 36)[0]
                is_compressed = bool(flags & 0x01)
                is_encrypted = bool(flags & 0x02)

        if is_encrypted:
            raise DocumentParseError(
                "암호화(배포용/비밀번호 설정)된 HWP 파일은 텍스트를 추출할 수 없습니다: {}".format(path.name)
            )

        # Collect BodyText/Section0, Section1, ...
        section_entries = []
        for entry in ole.listdir():
            if len(entry) == 2 and entry[0] == "BodyText" and entry[1].startswith("Section"):
                try:
                    sec_num = int(entry[1].replace("Section", ""))
                except ValueError:
                    sec_num = 999
                section_entries.append((sec_num, entry))
        section_entries.sort(key=lambda x: x[0])

        texts: List[str] = []
        for _, entry in section_entries:
            raw = ole.openstream(entry).read()
            if is_compressed:
                try:
                    data = zlib.decompress(raw, -15)
                except zlib.error:
                    try:
                        data = zlib.decompress(raw)
                    except zlib.error:
                        continue
            else:
                data = raw
            sec_text = _parse_hwp_section_records(data)
            if sec_text.strip():
                texts.append(sec_text)

        # Fallback to PrvText preview stream if BodyText yielded nothing
        if not texts and ole.exists("PrvText"):
            prv_raw = ole.openstream("PrvText").read()
            prv_text = prv_raw.decode("utf-16le", errors="ignore")
            if prv_text.strip():
                texts.append(prv_text)

    result = _clean_extracted_text("\n".join(texts))
    if not result:
        raise DocumentParseError("HWP 파일에서 텍스트를 추출하지 못했습니다: {}".format(path.name))
    return result


# ----------------------------------------------------------------------
# PDF (pypdf / PyPDF2 / PyMuPDF / pdfplumber + stdlib fallback)
# ----------------------------------------------------------------------
def _decode_pdf_literal(raw: bytes) -> str:
    """Decode a PDF literal string inside (...) handling escape sequences & UTF-16BE."""
    out = bytearray()
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == 92 and i + 1 < n:  # backslash
            nxt = raw[i + 1]
            esc_map = {ord("n"): 10, ord("r"): 13, ord("t"): 9, ord("b"): 8, ord("f"): 12}
            if nxt in esc_map:
                out.append(esc_map[nxt])
                i += 2
            elif 48 <= nxt <= 55:  # octal
                oct_digits = raw[i + 1 : i + 4]
                m = re.match(rb"[0-7]{1,3}", oct_digits)
                if m:
                    out.append(int(m.group(0), 8) & 0xFF)
                    i += 1 + len(m.group(0))
                else:
                    i += 2
            else:
                out.append(nxt)
                i += 2
        else:
            out.append(ch)
            i += 1

    data = bytes(out)
    if data.startswith(b"\xfe\xff"):
        return data[2:].decode("utf-16be", errors="ignore")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1", errors="ignore")


def _extract_pdf_stdlib_fallback(path: Path) -> str:
    """Lightweight pure-Python PDF text extractor for uncompressed/FlateDecode text streams."""
    raw = path.read_bytes()
    streams: List[bytes] = []

    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, flags=re.DOTALL):
        chunk = match.group(1)
        try:
            decompressed = zlib.decompress(chunk)
            streams.append(decompressed)
        except zlib.error:
            streams.append(chunk)

    if not streams:
        streams = [raw]

    collected: List[str] = []
    for st in streams:
        for bt in re.finditer(rb"BT(.*?)ET", st, flags=re.DOTALL):
            block = bt.group(1)
            line_parts: List[str] = []
            # Literal strings (...)
            for lit in re.finditer(rb"\(((?:\\.|[^\\)])*)\)", block):
                txt = _decode_pdf_literal(lit.group(1)).strip()
                if txt:
                    line_parts.append(txt)
            # Hex strings <FEFF...> (common for UTF-16BE Korean text)
            for hx in re.finditer(rb"<([0-9A-Fa-f\s]{4,})>", block):
                hex_clean = re.sub(rb"\s+", b"", hx.group(1))
                if len(hex_clean) % 2 == 0:
                    try:
                        bval = bytes.fromhex(hex_clean.decode("ascii"))
                        if bval.startswith(b"\xfe\xff"):
                            decoded = bval[2:].decode("utf-16be", errors="ignore").strip()
                            if decoded:
                                line_parts.append(decoded)
                    except ValueError:
                        pass
            if line_parts:
                collected.append(" ".join(line_parts))

    return _clean_extracted_text("\n".join(collected))


def extract_text_from_pdf(path: Path) -> str:
    # 1) pypdf
    try:
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(str(path))
        pages = [(p.extract_text() or "") for p in reader.pages]
        text = _clean_extracted_text("\n\n".join(pages))
        if text:
            return text
    except ImportError:
        pass
    except Exception:
        pass

    # 2) PyPDF2
    try:
        from PyPDF2 import PdfReader as PyPDF2Reader  # type: ignore

        reader = PyPDF2Reader(str(path))
        pages = [(p.extract_text() or "") for p in reader.pages]
        text = _clean_extracted_text("\n\n".join(pages))
        if text:
            return text
    except ImportError:
        pass
    except Exception:
        pass

    # 3) PyMuPDF (fitz)
    try:
        import fitz  # type: ignore

        with fitz.open(str(path)) as doc:
            pages = [page.get_text("text") for page in doc]
        text = _clean_extracted_text("\n\n".join(pages))
        if text:
            return text
    except ImportError:
        pass
    except Exception:
        pass

    # 4) pdfplumber
    try:
        import pdfplumber  # type: ignore

        with pdfplumber.open(str(path)) as pdf:
            pages = [(page.extract_text() or "") for page in pdf.pages]
        text = _clean_extracted_text("\n\n".join(pages))
        if text:
            return text
    except ImportError:
        pass
    except Exception:
        pass

    # 5) Pure-Python fallback
    text = _extract_pdf_stdlib_fallback(path)
    if text:
        return text

    raise DocumentParseError(
        "PDF 텍스트 추출에 실패했습니다({}). 한글 CID 폰트/복합 PDF 지원을 위해 "
        "`pip install pypdf` 또는 `pip install pymupdf` 설치를 권장합니다.".format(path.name)
    )


# ----------------------------------------------------------------------
# Unified Entry Points
# ----------------------------------------------------------------------
def extract_text_from_file(path: Path) -> LoadedDocument:
    """Extract clean text from a supported National R&D RFP file."""
    path = Path(path)
    if not path.is_file():
        raise DocumentParseError("파일을 찾을 수 없습니다: {}".format(path))

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DocumentParseError(
            "지원하지 않는 파일 형식입니다: {} (지원: {})".format(
                ext, ", ".join(SUPPORTED_EXTENSIONS)
            )
        )

    if ext in (".md", ".txt"):
        text = extract_text_from_plain(path)
    elif ext == ".docx":
        text = extract_text_from_docx(path)
    elif ext == ".hwpx":
        text = extract_text_from_hwpx(path)
    elif ext == ".hwp":
        text = extract_text_from_hwp(path)
    elif ext == ".pdf":
        text = extract_text_from_pdf(path)
    else:
        raise DocumentParseError("지원하지 않는 확장자: {}".format(ext))

    if not text.strip():
        raise DocumentParseError("추출된 본문 텍스트가 비어 있습니다: {}".format(path.name))

    return LoadedDocument(
        source_path=str(path.resolve()),
        file_name=path.name,
        file_type=ext.lstrip(".").upper(),
        text=text,
        metadata={"size_bytes": path.stat().st_size, "char_count": len(text)},
    )


def load_documents_from_directory(directory: Path) -> Tuple[List[LoadedDocument], List[str]]:
    """Recursively load all supported RFP documents from a directory."""
    directory = Path(directory)
    docs: List[LoadedDocument] = []
    warnings: List[str] = []

    if not directory.is_dir():
        return docs, ["문서 폴더를 찾을 수 없습니다: {}".format(directory)]

    for file_path in sorted(directory.rglob("*")):
        if not file_path.is_file():
            continue
        if file_path.name.startswith(".") or file_path.name.startswith("~$"):
            continue
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            docs.append(extract_text_from_file(file_path))
        except Exception as exc:
            warnings.append("[{}] {}".format(file_path.name, exc))

    return docs, warnings
