#!/usr/bin/env python3
"""
build_docx_v4.py — Publication-grade Markdown -> Word DOCX builder
for RSI_Fresh_Eval_Audit_Paper_v4.docx.

Features:
- Pure-Python LaTeX -> native Word OMML (<m:oMath> / <m:oMathPara>) converter
  supporting fractions, radicals, sub/superscripts, n-ary ops (sum/prod/int),
  limLow/limUpp, accents/bars/overlines, auto-sizing delimiters, aligned
  multi-line equations / cases / matrices, Greek & math Unicode, blackboard
  bold, calligraphic, bold, upright text, and Cambria Math font properties.
- Equation numbers placed in borderless 2-column tables (no orphaned tags/periods).
- Booktabs-inspired academic tables with fixed tblGrid/tcW summing to 6.80 in,
  tblHeader repeating headers, cantSplit on all rows, smart column widths.
- US Letter, 0.85 in margins, Cambria 9.5 pt / 1.12 line spacing, justified body,
  dark-navy (#1E3A8A) / slate (#334155) / warm-amber (#FEF3C7) callouts.
- Running header & footer suppressed on page 1, native Word PAGE / NUMPAGES fields.
- Real clickable hyperlinks, 300-DPI figure embedding capped to page height,
  keep_with_next on headings, table titles, and figure images.
- Styled code blocks (#F8FAFC tint, Consolas 8.2 pt) and abstract card.
- Populates docProps/core.xml cleanly.
- Built-in forensic XML / OMML / leak / U+200B verification suite.
"""

from __future__ import annotations

import datetime as dt
import os
import re
import struct
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from xml.etree import ElementTree as ET

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from lxml import etree

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
PAPER_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_MD = PAPER_DIR / "RSI_Fresh_Eval_Audit_Paper_v4.md"
DEFAULT_OUTPUT_DOCX = PAPER_DIR / "RSI_Fresh_Eval_Audit_Paper_v4.docx"

PAGE_WIDTH_IN = 8.5
PAGE_HEIGHT_IN = 11.0
MARGIN_IN = 0.85
CONTENT_WIDTH_IN = PAGE_WIDTH_IN - 2 * MARGIN_IN  # 6.80 in
CONTENT_WIDTH_TWIPS = int(round(CONTENT_WIDTH_IN * 1440))  # 9792 twips

# Color palette
HEX_NAVY = "1E3A8A"
HEX_NAVY_DARK = "0F172A"
HEX_SLATE = "334155"
HEX_BODY = "1E293B"
HEX_MUTED = "64748B"
HEX_RULE = "CBD5E1"
HEX_RULE_LIGHT = "E2E8F0"
HEX_HEADER_BG = "F1F5F9"
HEX_ZEBRA = "F8FAFC"
HEX_CODE_BG = "F8FAFC"
HEX_LINK = "1D4ED8"
HEX_AMBER_BG = "FEF3C7"
HEX_AMBER_BORDER = "B45309"
HEX_INFO_BG = "EFF6FF"
HEX_INFO_BORDER = "1E3A8A"
HEX_ABSTRACT_BG = "F8FAFC"
HEX_WHITE = "FFFFFF"

COLOR_NAVY = RGBColor(0x1E, 0x3A, 0x8A)
COLOR_NAVY_DARK = RGBColor(0x0F, 0x17, 0x2A)
COLOR_SLATE = RGBColor(0x33, 0x41, 0x55)
COLOR_BODY = RGBColor(0x1E, 0x29, 0x3B)
COLOR_MUTED = RGBColor(0x64, 0x74, 0x8B)
COLOR_LINK = RGBColor(0x1D, 0x4E, 0xD8)
COLOR_AMBER_TEXT = RGBColor(0x78, 0x35, 0x0F)

BODY_FONT = "Cambria"
MATH_FONT = "Cambria Math"
MONO_FONT = "Consolas"
BODY_SIZE_PT = 9.5
LINE_SPACING = 1.12

# OOXML Math namespace
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
XML_NS = "http://www.w3.org/XML/1998/namespace"


def m_el(tag: str, attrib: Optional[Dict[str, str]] = None) -> etree._Element:
    el = etree.Element(f"{{{M_NS}}}{tag}", attrib or {})
    return el


def w_el(tag: str, attrib: Optional[Dict[str, str]] = None) -> etree._Element:
    el = etree.Element(f"{{{W_NS}}}{tag}", attrib or {})
    return el


# ---------------------------------------------------------------------------
# Pure-Python LaTeX -> Native Word OMML Converter
# ---------------------------------------------------------------------------

GREEK_AND_SYMBOLS: Dict[str, str] = {
    # Lowercase Greek
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ",
    "epsilon": "ϵ", "varepsilon": "ε", "zeta": "ζ", "eta": "η",
    "theta": "θ", "vartheta": "ϑ", "iota": "ι", "kappa": "κ",
    "varkappa": "ϰ", "lambda": "λ", "mu": "μ", "nu": "ν",
    "xi": "ξ", "omicron": "ο", "pi": "π", "varpi": "ϖ",
    "rho": "ρ", "varrho": "ϱ", "sigma": "σ", "varsigma": "ς",
    "tau": "τ", "upsilon": "υ", "phi": "ϕ", "varphi": "φ",
    "chi": "χ", "psi": "ψ", "omega": "ω",
    # Uppercase Greek
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ",
    "Xi": "Ξ", "Pi": "Π", "Sigma": "Σ", "Upsilon": "Υ",
    "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
    # Relations
    "le": "≤", "leq": "≤", "leqslant": "≤",
    "ge": "≥", "geq": "≥", "geqslant": "≥",
    "ne": "≠", "neq": "≠",
    "approx": "≈", "equiv": "≡", "sim": "∼", "simeq": "≃",
    "cong": "≅", "propto": "∝", "ll": "≪", "gg": "≫",
    "triangleq": "≜", "coloneqq": "≔", "asymp": "≍",
    "doteq": "≐", "prec": "≺", "preceq": "⪯", "succ": "≻", "succeq": "⪰",
    "perp": "⊥", "parallel": "∥", "mid": "∣", "nmid": "∤",
    # Binary operators
    "pm": "±", "mp": "∓", "times": "×", "cdot": "⋅", "div": "÷",
    "circ": "∘", "bullet": "∙", "oplus": "⊕", "ominus": "⊖",
    "otimes": "⊗", "odot": "⊙", "star": "∗", "ast": "∗",
    "dagger": "†", "ddagger": "‡", "setminus": "∖", "wr": "≀",
    # Set & logic
    "cap": "∩", "cup": "∪", "uplus": "⊎", "sqcap": "⊓", "sqcup": "⊔",
    "in": "∈", "notin": "∉", "ni": "∋", "owns": "∋",
    "subset": "⊂", "subseteq": "⊆", "subsetneq": "⊊",
    "supset": "⊃", "supseteq": "⊇", "supsetneq": "⊋",
    "emptyset": "∅", "varnothing": "∅",
    "land": "∧", "wedge": "∧", "lor": "∨", "vee": "∨",
    "neg": "¬", "lnot": "¬",
    "forall": "∀", "exists": "∃", "nexists": "∄",
    # Arrows
    "to": "→", "rightarrow": "→", "gets": "←", "leftarrow": "←",
    "leftrightarrow": "↔", "longrightarrow": "⟶", "longleftarrow": "⟵",
    "longleftrightarrow": "⟷",
    "Rightarrow": "⇒", "implies": "⇒", "Leftarrow": "⇐",
    "Leftrightarrow": "⇔", "iff": "⇔", "Longrightarrow": "⟹",
    "Longleftarrow": "⟸", "Longleftrightarrow": "⟺",
    "mapsto": "↦", "longmapsto": "⟼", "uparrow": "↑", "downarrow": "↓",
    "nearrow": "↗", "searrow": "↘", "rightharpoonup": "⇀",
    # Misc symbols
    "infty": "∞", "partial": "∂", "nabla": "∇", "prime": "′",
    "ell": "ℓ", "hbar": "ℏ", "Re": "ℜ", "Im": "ℑ", "aleph": "ℵ",
    "top": "⊤", "bot": "⊥", "triangle": "△", "square": "□",
    "checkmark": "✓", "angle": "∠", "degree": "°",
    "dots": "…", "ldots": "…", "cdots": "⋯", "vdots": "⋮", "ddots": "⋱",
    "langle": "⟨", "rangle": "⟩", "lfloor": "⌊", "rfloor": "⌋",
    "lceil": "⌈", "rceil": "⌉", "vert": "|", "Vert": "‖",
    "lbrace": "{", "rbrace": "}", "lbrack": "[", "rbrack": "]",
    "backslash": "\\", "pounds": "£",
    "indep": "⊥\u2009⊥", "perp": "⊥",
    # Spacing (NEVER U+200B!)
    "quad": "\u2003", "qquad": "\u2003\u2003",
    "enspace": "\u2002", "thinspace": "\u2009",
    "negthinspace": "", "hspace": "",
}

BLACKBOARD_MAP: Dict[str, str] = {
    "A": "𝔸", "B": "𝔹", "C": "ℂ", "D": "𝔻", "E": "𝔼", "F": "𝔽",
    "G": "𝔾", "H": "ℍ", "I": "𝕀", "J": "𝕁", "K": "𝕂", "L": "𝕃",
    "M": "𝕄", "N": "ℕ", "O": "𝕆", "P": "ℙ", "Q": "ℚ", "R": "ℝ",
    "S": "𝕊", "T": "𝕋", "U": "𝕌", "V": "𝕍", "W": "𝕎", "X": "𝕏",
    "Y": "𝕐", "Z": "ℤ", "1": "𝟙", "0": "𝟘",
}

CALLIGRAPHIC_MAP: Dict[str, str] = {
    "A": "𝒜", "B": "ℬ", "C": "𝒞", "D": "𝒟", "E": "ℰ", "F": "ℱ",
    "G": "𝒢", "H": "ℋ", "I": "ℐ", "J": "𝒥", "K": "𝒦", "L": "ℒ",
    "M": "ℳ", "N": "𝒩", "O": "𝒪", "P": "𝒫", "Q": "𝒬", "R": "ℛ",
    "S": "𝒮", "T": "𝒯", "U": "𝒰", "V": "𝒱", "W": "𝒲", "X": "𝒳",
    "Y": "𝒴", "Z": "𝒵",
}

UPRIGHT_OPERATORS: Dict[str, str] = {
    "log": "log", "ln": "ln", "lg": "lg", "exp": "exp",
    "sin": "sin", "cos": "cos", "tan": "tan", "cot": "cot",
    "sec": "sec", "csc": "csc", "arcsin": "arcsin", "arccos": "arccos",
    "arctan": "arctan", "sinh": "sinh", "cosh": "cosh", "tanh": "tanh",
    "det": "det", "dim": "dim", "ker": "ker", "deg": "deg",
    "gcd": "gcd", "hom": "hom", "Tr": "Tr", "tr": "tr", "diag": "diag",
    "rank": "rank", "span": "span", "sgn": "sgn", "sign": "sign",
    "Pr": "Pr", "Var": "Var", "Cov": "Cov", "Corr": "Corr",
    "SE": "SE", "SD": "SD", "CI": "CI", "IQR": "IQR", "MDE": "MDE",
    "mod": "mod", "bmod": "mod", "pmod": "mod", "erf": "erf", "erfc": "erfc",
}

LIM_OPERATORS: Dict[str, str] = {
    "min": "min", "max": "max", "sup": "sup", "inf": "inf",
    "lim": "lim", "limsup": "lim sup", "liminf": "lim inf",
    "argmin": "arg min", "argmax": "arg max", "arg": "arg",
    "plim": "plim", "esssup": "ess sup",
}

NARY_OPERATORS: Dict[str, str] = {
    "sum": "∑", "prod": "∏", "coprod": "∐",
    "int": "∫", "iint": "∬", "iiint": "∭", "oint": "∮",
    "bigcup": "⋃", "bigcap": "⋂", "bigoplus": "⨁", "bigotimes": "⨂",
    "bigvee": "⋁", "bigwedge": "⋀", "bigsqcup": "⨆",
}

ACCENT_COMBINING: Dict[str, str] = {
    "hat": "\u0302", "widehat": "\u0302",
    "tilde": "\u0303", "widetilde": "\u0303",
    "bar": "\u0304", "vec": "\u20d7",
    "dot": "\u0307", "ddot": "\u0308",
    "breve": "\u0306", "check": "\u030c",
    "acute": "\u0301", "grave": "\u0300",
}

BINARY_OR_REL_CHARS = set("=<>±∓×⋅÷≤≥≠≈≡∼≃≅∝≪≫∈∉⊂⊆⊃⊇∩∪∧∨→←↔⇒⇐⇔↦∣∥+−-")

SIZE_MODIFIERS = {
    "big", "Big", "bigg", "Bigg",
    "bigl", "Bigl", "biggl", "Biggl",
    "bigr", "Bigr", "biggr", "Biggr",
    "bigm", "Bigm", "biggm", "Biggm",
    "displaystyle", "textstyle", "scriptstyle", "scriptscriptstyle",
    "limits", "nolimits", "allowbreak",
}


class OMMLParser:
    """Recursive-descent LaTeX math parser emitting native OOXML OMML elements."""

    def __init__(self, tex: str, size_hp: int = 19, display: bool = False):
        self.tex = tex.replace("\u200b", "")
        self.n = len(self.tex)
        self.pos = 0
        self.size_hp = size_hp  # half-points (19 = 9.5 pt, 20 = 10 pt)
        self.display = display
        self.warnings: List[str] = []

    def _make_run(
        self,
        text: str,
        style: Optional[str] = None,
        normal: bool = False,
        size_hp: Optional[int] = None,
    ) -> etree._Element:
        """Create an <m:r> with Cambria Math font properties.
        style: None (default math italic for letters), 'p' (upright/roman),
               'b' (bold upright), 'bi' (bold italic), 'i' (italic).
        normal: True sets <m:nor/> (plain text run).
        """
        r = m_el("r")
        if normal or style:
            mrpr = m_el("rPr")
            if normal:
                mrpr.append(m_el("nor"))
            if style:
                sty = m_el("sty")
                sty.set(f"{{{M_NS}}}val", style)
                mrpr.append(sty)
            r.append(mrpr)
        wrpr = w_el("rPr")
        rfonts = w_el("rFonts")
        for attr in ("ascii", "hAnsi", "cs", "eastAsia"):
            rfonts.set(f"{{{W_NS}}}{attr}", MATH_FONT)
        wrpr.append(rfonts)
        sz_val = str(size_hp if size_hp is not None else self.size_hp)
        sz = w_el("sz")
        sz.set(f"{{{W_NS}}}val", sz_val)
        szcs = w_el("szCs")
        szcs.set(f"{{{W_NS}}}val", sz_val)
        wrpr.append(sz)
        wrpr.append(szcs)
        if style == "b":
            wrpr.append(w_el("b"))
        elif style == "bi":
            wrpr.append(w_el("b"))
            wrpr.append(w_el("i"))
        r.append(wrpr)
        t = m_el("t")
        if text.startswith(" ") or text.endswith(" ") or "  " in text:
            t.set(f"{{{XML_NS}}}space", "preserve")
        t.text = text
        r.append(t)
        return r

    def _skip_ws(self) -> None:
        while self.pos < self.n and self.tex[self.pos] in " \t\r\n":
            self.pos += 1

    def _read_cmd(self) -> str:
        """Assuming self.tex[self.pos] == '\\', return command name."""
        assert self.tex[self.pos] == "\\"
        self.pos += 1
        if self.pos >= self.n:
            return ""
        ch = self.tex[self.pos]
        if ch.isalpha():
            start = self.pos
            while self.pos < self.n and self.tex[self.pos].isalpha():
                self.pos += 1
            return self.tex[start:self.pos]
        self.pos += 1
        return ch

    def _read_raw_braced(self) -> str:
        """Read a {...} group as raw text (preserving inner braces)."""
        self._skip_ws()
        if self.pos >= self.n:
            return ""
        if self.tex[self.pos] != "{":
            if self.tex[self.pos] == "\\":
                start = self.pos
                self._read_cmd()
                return self.tex[start:self.pos]
            ch = self.tex[self.pos]
            self.pos += 1
            return ch
        depth = 0
        start = self.pos + 1
        while self.pos < self.n:
            c = self.tex[self.pos]
            if c == "\\" and self.pos + 1 < self.n:
                self.pos += 2
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    out = self.tex[start:self.pos]
                    self.pos += 1
                    return out
            self.pos += 1
        self.warnings.append("Unclosed brace in raw group")
        return self.tex[start:]

    def _read_delim_char(self) -> str:
        """Read a delimiter following \\left, \\right, or \\middle."""
        self._skip_ws()
        if self.pos >= self.n:
            return ""
        c = self.tex[self.pos]
        if c == ".":
            self.pos += 1
            return ""
        if c == "\\":
            cmd = self._read_cmd()
            mapping = {
                "{": "{", "}": "}", "lbrace": "{", "rbrace": "}",
                "|": "‖", "Vert": "‖", "vert": "|",
                "langle": "⟨", "rangle": "⟩",
                "lfloor": "⌊", "rfloor": "⌋",
                "lceil": "⌈", "rceil": "⌉",
                "lbrack": "[", "rbrack": "]",
                "backslash": "\\",
            }
            return mapping.get(cmd, GREEK_AND_SYMBOLS.get(cmd, cmd))
        self.pos += 1
        return c

    def _read_arg_nodes(self) -> List[etree._Element]:
        """Read a single LaTeX argument ({...} or single token) into OMML nodes."""
        self._skip_ws()
        if self.pos >= self.n:
            return []
        if self.tex[self.pos] == "{":
            raw = self._read_raw_braced()
            sub = OMMLParser(raw, size_hp=self.size_hp, display=self.display)
            nodes = sub.parse_seq()
            self.warnings.extend(sub.warnings)
            return nodes
        # Single atom
        atom = self._parse_atom()
        return atom if atom else []

    def _make_container(self, tag: str, nodes: List[etree._Element]) -> etree._Element:
        el = m_el(tag)
        for node in nodes:
            el.append(node)
        return el

    def _clean_text_group(self, raw: str) -> str:
        """Convert LaTeX inside \\text{...} to clean Unicode text."""
        s = raw.replace("\u200b", "")
        s = s.replace("\\_", "_").replace("\\%", "%").replace("\\$", "$")
        s = s.replace("\\&", "&").replace("\\#", "#").replace("\\{", "{").replace("\\}", "}")
        s = s.replace("\\,", "\u2009").replace("\\;", "\u2005").replace("\\ ", " ")
        s = s.replace("~", "\u00a0").replace("--", "–").replace("---", "—")
        s = s.replace("``", "“").replace("''", "”")
        # Expand any Greek/symbol commands that sneak inside \text{}
        def repl(m: re.Match) -> str:
            cmd = m.group(1)
            return GREEK_AND_SYMBOLS.get(cmd, cmd)
        s = re.sub(r"\\([a-zA-Z]+)", repl, s)
        s = s.replace("{", "").replace("}", "")
        return s

    def _parse_text_mixed(self, raw: str, style: Optional[str] = None, normal: bool = True) -> List[etree._Element]:
        """Handle \\text{...} that might contain inline $...$ or clean text."""
        if "$" not in raw:
            txt = self._clean_text_group(raw)
            return [self._make_run(txt, style=style, normal=normal)] if txt else []
        nodes: List[etree._Element] = []
        parts = raw.split("$")
        for i, part in enumerate(parts):
            if i % 2 == 0:
                txt = self._clean_text_group(part)
                if txt:
                    nodes.append(self._make_run(txt, style=style, normal=normal))
            else:
                sub = OMMLParser(part, size_hp=self.size_hp, display=False)
                nodes.extend(sub.parse_seq())
                self.warnings.extend(sub.warnings)
        return nodes

    def _parse_env(self, env_name: str) -> List[etree._Element]:
        """Parse \\begin{env} ... \\end{env}."""
        end_token = f"\\end{{{env_name}}}"
        idx = self.tex.find(end_token, self.pos)
        if idx == -1:
            self.warnings.append(f"Missing \\end{{{env_name}}}")
            body = self.tex[self.pos:]
            self.pos = self.n
        else:
            body = self.tex[self.pos:idx]
            self.pos = idx + len(end_token)

        # Strip optional alignment spec for array, e.g. \begin{array}{lcc}
        if env_name == "array":
            tmp = body.lstrip()
            if tmp.startswith("{"):
                depth = 0
                for j, ch in enumerate(tmp):
                    if ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            body = tmp[j + 1:]
                            break

        # Split rows on top-level \\ (not inside nested braces/env)
        rows_raw = self._split_top_level(body, "\\\\")
        rows: List[List[str]] = []
        for r in rows_raw:
            r_clean = r.strip()
            # Strip trailing [4pt] optional row spacing
            r_clean = re.sub(r"^\s*\[[^\]]*pt\]\s*", "", r_clean)
            if not r_clean:
                continue
            cols = self._split_top_level(r_clean, "&")
            rows.append([c.strip() for c in cols])

        if not rows:
            return []

        if env_name in ("aligned", "align", "align*", "eqnarray", "eqnarray*", "split"):
            # LibreOffice StarMath emits red '¿' when an aligned cell begins with '=' or '>'
            # (missing left-hand operand inside the cell). Emitting each row as a complete
            # LHS = RHS equation inside a single <m:eqArr><m:e>...</m:e></m:eqArr> row avoids
            # orphan binary operators in both Microsoft Word and LibreOffice Writer.
            eqarr = m_el("eqArr")
            for r in rows:
                full_row_tex = " ".join(c for c in r if c).strip()
                if not full_row_tex:
                    continue
                sub_p = OMMLParser(full_row_tex, size_hp=self.size_hp, display=True)
                nodes = sub_p.parse_seq()
                self.warnings.extend(sub_p.warnings)
                eqarr.append(sub_p._make_container("e", nodes))
            return [eqarr]

        max_cols = max(len(r) for r in rows)
        m_mat = m_el("m")
        mpr = m_el("mPr")
        mcs = m_el("mcs")
        if env_name in ("aligned", "align", "align*", "eqnarray", "eqnarray*", "split"):
            for ci in range(max_cols):
                mc = m_el("mc")
                mcpr = m_el("mcPr")
                count = m_el("count")
                count.set(f"{{{M_NS}}}val", "1")
                mcjc = m_el("mcJc")
                mcjc.set(f"{{{M_NS}}}val", "right" if ci % 2 == 0 else "left")
                mcpr.append(count)
                mcpr.append(mcjc)
                mc.append(mcpr)
                mcs.append(mc)
        elif env_name == "cases":
            for ci in range(max_cols):
                mc = m_el("mc")
                mcpr = m_el("mcPr")
                count = m_el("count")
                count.set(f"{{{M_NS}}}val", "1")
                mcjc = m_el("mcJc")
                mcjc.set(f"{{{M_NS}}}val", "left")
                mcpr.append(count)
                mcpr.append(mcjc)
                mc.append(mcpr)
                mcs.append(mc)
        else:
            mc = m_el("mc")
            mcpr = m_el("mcPr")
            count = m_el("count")
            count.set(f"{{{M_NS}}}val", str(max_cols))
            mcjc = m_el("mcJc")
            mcjc.set(f"{{{M_NS}}}val", "center")
            mcpr.append(count)
            mcpr.append(mcjc)
            mc.append(mcpr)
            mcs.append(mc)
        mpr.append(mcs)
        # Subtle comfortable row spacing for aligned equations
        if env_name in ("aligned", "align", "align*", "cases", "gathered"):
            r_sp = m_el("rSp")
            r_sp.set(f"{{{M_NS}}}val", "3")
            r_sp_rule = m_el("rSpRule")
            r_sp_rule.set(f"{{{M_NS}}}val", "3")
            mpr.append(r_sp_rule)
            mpr.append(r_sp)
        if env_name in ("aligned", "align", "align*", "split"):
            c_gp_rule = m_el("cGpRule")
            c_gp_rule.set(f"{{{M_NS}}}val", "3")
            c_gp = m_el("cGp")
            c_gp.set(f"{{{M_NS}}}val", "0")
            mpr.append(c_gp_rule)
            mpr.append(c_gp)
        elif env_name == "cases":
            c_gp_rule = m_el("cGpRule")
            c_gp_rule.set(f"{{{M_NS}}}val", "3")
            c_gp = m_el("cGp")
            c_gp.set(f"{{{M_NS}}}val", "10")
            mpr.append(c_gp_rule)
            mpr.append(c_gp)
        m_mat.append(mpr)

        for r in rows:
            mr = m_el("mr")
            for ci in range(max_cols):
                cell_tex = r[ci] if ci < len(r) else ""
                sub = OMMLParser(cell_tex, size_hp=self.size_hp, display=self.display)
                nodes = sub.parse_seq()
                self.warnings.extend(sub.warnings)
                mr.append(self._make_container("e", nodes))
            m_mat.append(mr)

        delim_map = {
            "cases": ("{", ""),
            "pmatrix": ("(", ")"),
            "bmatrix": ("[", "]"),
            "Bmatrix": ("{", "}"),
            "vmatrix": ("|", "|"),
            "Vmatrix": ("‖", "‖"),
        }
        if env_name in delim_map:
            beg, end = delim_map[env_name]
            return [self._wrap_delim([m_mat], beg, end)]
        return [m_mat]

    @staticmethod
    def _split_top_level(s: str, sep: str) -> List[str]:
        parts: List[str] = []
        buf: List[str] = []
        depth_b = 0
        depth_env = 0
        i = 0
        n = len(s)
        while i < n:
            if s.startswith("\\begin{", i):
                depth_env += 1
                buf.append("\\begin{")
                i += 7
                continue
            if s.startswith("\\end{", i):
                depth_env = max(0, depth_env - 1)
                buf.append("\\end{")
                i += 5
                continue
            if depth_b == 0 and depth_env == 0 and s.startswith(sep, i):
                # Do not split on escaped \&
                if sep == "&" and i > 0 and s[i - 1] == "\\":
                    buf.append(s[i])
                    i += 1
                    continue
                parts.append("".join(buf))
                buf = []
                i += len(sep)
                continue
            ch = s[i]
            if ch == "\\" and i + 1 < n and s[i + 1] in "{}&\\":
                buf.append(s[i:i + 2])
                i += 2
                continue
            if ch == "{":
                depth_b += 1
            elif ch == "}":
                depth_b = max(0, depth_b - 1)
            buf.append(ch)
            i += 1
        parts.append("".join(buf))
        return parts

    def _wrap_delim(self, nodes: List[etree._Element], beg: str, end: str) -> etree._Element:
        d = m_el("d")
        dpr = m_el("dPr")
        b_el = m_el("begChr")
        b_el.set(f"{{{M_NS}}}val", beg)
        e_el = m_el("endChr")
        e_el.set(f"{{{M_NS}}}val", end)
        grow = m_el("grow")
        grow.set(f"{{{M_NS}}}val", "1")
        dpr.append(b_el)
        dpr.append(e_el)
        dpr.append(grow)
        d.append(dpr)
        d.append(self._make_container("e", nodes))
        return d

    def _parse_left_right(self) -> List[etree._Element]:
        beg = self._read_delim_char()
        inner_nodes: List[etree._Element] = []
        end = ""
        while self.pos < self.n:
            self._skip_ws()
            if self.pos >= self.n:
                self.warnings.append("Unmatched \\left")
                break
            if self.tex.startswith("\\right", self.pos) and (
                self.pos + 6 >= self.n or not self.tex[self.pos + 6].isalpha()
            ):
                self.pos += 6
                end = self._read_delim_char()
                break
            if self.tex.startswith("\\middle", self.pos) and (
                self.pos + 7 >= self.n or not self.tex[self.pos + 7].isalpha()
            ):
                self.pos += 7
                mid = self._read_delim_char()
                if mid:
                    inner_nodes.append(self._make_run(f"\u2009{mid}\u2009", style="p"))
                continue
            atom = self._parse_atom_with_scripts()
            if atom:
                inner_nodes.extend(atom)
        return [self._wrap_delim(inner_nodes, beg, end)]

    def _parse_atom(self) -> List[etree._Element]:
        """Parse a single math atom (without trailing _ / ^ scripts)."""
        self._skip_ws()
        if self.pos >= self.n:
            return []
        ch = self.tex[self.pos]

        if ch == "{":
            raw = self._read_raw_braced()
            sub = OMMLParser(raw, size_hp=self.size_hp, display=self.display)
            nodes = sub.parse_seq()
            self.warnings.extend(sub.warnings)
            return nodes

        if ch == "}":
            self.pos += 1
            return []

        if ch == "\\":
            cmd = self._read_cmd()
            if not cmd:
                return []
            if cmd in (",",):
                return [self._make_run("\u2009", style="p")]
            if cmd in (";", ":"):
                return [self._make_run("\u2005", style="p")]
            if cmd == " ":
                return [self._make_run(" ", style="p")]
            if cmd == "!":
                return []
            if cmd in ("{", "}", "%", "$", "_", "&", "#"):
                return [self._make_run(cmd, style="p")]
            if cmd == "|":
                return [self._make_run("‖", style="p")]
            if cmd == "\\":
                return [self._make_run(" ", style="p")]
            if cmd in SIZE_MODIFIERS:
                return []
            if cmd == "left":
                return self._parse_left_right()
            if cmd in ("right", "middle"):
                # Stray \right without \left; consume delim safely
                self._read_delim_char()
                return []
            if cmd == "begin":
                env = self._read_raw_braced().strip()
                return self._parse_env(env)
            if cmd == "end":
                self._read_raw_braced()
                return []
            if cmd in ("frac", "tfrac", "dfrac", "cfrac"):
                num = self._read_arg_nodes()
                den = self._read_arg_nodes()
                f = m_el("f")
                fpr = m_el("fPr")
                ft = m_el("type")
                ft.set(f"{{{M_NS}}}val", "bar")
                fpr.append(ft)
                f.append(fpr)
                f.append(self._make_container("num", num))
                f.append(self._make_container("den", den))
                return [f]
            if cmd in ("binom", "tbinom", "dbinom"):
                top = self._read_arg_nodes()
                bot = self._read_arg_nodes()
                f = m_el("f")
                fpr = m_el("fPr")
                ft = m_el("type")
                ft.set(f"{{{M_NS}}}val", "noBar")
                fpr.append(ft)
                f.append(fpr)
                f.append(self._make_container("num", top))
                f.append(self._make_container("den", bot))
                return [self._wrap_delim([f], "(", ")")]
            if cmd == "sqrt":
                self._skip_ws()
                deg_nodes: List[etree._Element] = []
                if self.pos < self.n and self.tex[self.pos] == "[":
                    end_idx = self.tex.find("]", self.pos + 1)
                    if end_idx != -1:
                        deg_tex = self.tex[self.pos + 1:end_idx]
                        self.pos = end_idx + 1
                        sub = OMMLParser(deg_tex, size_hp=self.size_hp, display=False)
                        deg_nodes = sub.parse_seq()
                        self.warnings.extend(sub.warnings)
                arg = self._read_arg_nodes()
                rad = m_el("rad")
                radpr = m_el("radPr")
                dh = m_el("degHide")
                dh.set(f"{{{M_NS}}}val", "0" if deg_nodes else "1")
                radpr.append(dh)
                rad.append(radpr)
                rad.append(self._make_container("deg", deg_nodes))
                rad.append(self._make_container("e", arg))
                return [rad]
            if cmd in ACCENT_COMBINING:
                arg = self._read_arg_nodes()
                acc = m_el("acc")
                accpr = m_el("accPr")
                c_el = m_el("chr")
                c_el.set(f"{{{M_NS}}}val", ACCENT_COMBINING[cmd])
                accpr.append(c_el)
                acc.append(accpr)
                acc.append(self._make_container("e", arg))
                return [acc]
            if cmd in ("overline", "underline"):
                arg = self._read_arg_nodes()
                bar = m_el("bar")
                barpr = m_el("barPr")
                pos_el = m_el("pos")
                pos_el.set(f"{{{M_NS}}}val", "top" if cmd == "overline" else "bot")
                barpr.append(pos_el)
                bar.append(barpr)
                bar.append(self._make_container("e", arg))
                return [bar]
            if cmd == "overset":
                top = self._read_arg_nodes()
                base = self._read_arg_nodes()
                lu = m_el("limUpp")
                lu.append(self._make_container("e", base))
                lu.append(self._make_container("lim", top))
                return [lu]
            if cmd == "underset":
                bot = self._read_arg_nodes()
                base = self._read_arg_nodes()
                ll = m_el("limLow")
                ll.append(self._make_container("e", base))
                ll.append(self._make_container("lim", bot))
                return [ll]
            if cmd == "boxed":
                arg = self._read_arg_nodes()
                bb = m_el("borderBox")
                bb.append(self._make_container("e", arg))
                return [bb]
            if cmd in ("text", "textrm", "mbox", "hbox"):
                raw = self._read_raw_braced()
                return self._parse_text_mixed(raw, style="p", normal=True)
            if cmd == "textit":
                raw = self._read_raw_braced()
                return self._parse_text_mixed(raw, style="i", normal=True)
            if cmd == "textbf":
                raw = self._read_raw_braced()
                return self._parse_text_mixed(raw, style="b", normal=True)
            if cmd in ("mathrm", "mathsf", "mathtt", "textup"):
                raw = self._read_raw_braced()
                txt = self._clean_text_group(raw)
                return [self._make_run(txt, style="p", normal=(cmd == "mathtt"))] if txt else []
            if cmd in ("operatorname",):
                # Check optional * for limits operator
                self._skip_ws()
                is_star = False
                if self.pos < self.n and self.tex[self.pos] == "*":
                    is_star = True
                    self.pos += 1
                raw = self._read_raw_braced()
                txt = self._clean_text_group(raw)
                node = self._make_run(txt, style="p")
                if is_star:
                    # Attach marker via special tag handled in scripts logic
                    return [self._tag_limop(node)]
                return [node]
            if cmd == "mathbb":
                raw = self._read_raw_braced().strip()
                mapped = "".join(BLACKBOARD_MAP.get(c, c) for c in raw)
                return [self._make_run(mapped, style="p")]
            if cmd in ("mathcal", "mathscr"):
                raw = self._read_raw_braced().strip()
                mapped = "".join(CALLIGRAPHIC_MAP.get(c, c) for c in raw)
                return [self._make_run(mapped, style="p")]
            if cmd in ("mathbf",):
                raw = self._read_raw_braced()
                sub = OMMLParser(raw, size_hp=self.size_hp, display=self.display)
                nodes = sub.parse_seq()
                self.warnings.extend(sub.warnings)
                for nd in nodes:
                    if nd.tag == f"{{{M_NS}}}r":
                        rpr = nd.find(f"{{{M_NS}}}rPr")
                        if rpr is None:
                            rpr = m_el("rPr")
                            nd.insert(0, rpr)
                        sty = rpr.find(f"{{{M_NS}}}sty")
                        if sty is None:
                            sty = m_el("sty")
                            rpr.append(sty)
                        sty.set(f"{{{M_NS}}}val", "b")
                return nodes
            if cmd in ("boldsymbol", "bm"):
                raw = self._read_raw_braced()
                sub = OMMLParser(raw, size_hp=self.size_hp, display=self.display)
                nodes = sub.parse_seq()
                self.warnings.extend(sub.warnings)
                for nd in nodes:
                    if nd.tag == f"{{{M_NS}}}r":
                        rpr = nd.find(f"{{{M_NS}}}rPr")
                        if rpr is None:
                            rpr = m_el("rPr")
                            nd.insert(0, rpr)
                        sty = rpr.find(f"{{{M_NS}}}sty")
                        if sty is None:
                            sty = m_el("sty")
                            rpr.append(sty)
                        sty.set(f"{{{M_NS}}}val", "bi")
                return nodes
            if cmd == "mathit":
                raw = self._read_raw_braced()
                txt = self._clean_text_group(raw)
                return [self._make_run(txt, style="i")]
            if cmd == "substack":
                raw = self._read_raw_braced()
                rows = [r.strip() for r in self._split_top_level(raw, "\\\\") if r.strip()]
                mat = m_el("m")
                for row_tex in rows:
                    mr = m_el("mr")
                    sub = OMMLParser(row_tex, size_hp=max(12, self.size_hp - 4), display=False)
                    mr.append(self._make_container("e", sub.parse_seq()))
                    self.warnings.extend(sub.warnings)
                    mat.append(mr)
                return [mat]
            if cmd == "not":
                self._skip_ws()
                if self.pos < self.n and self.tex[self.pos] == "\\":
                    nxt = self._read_cmd()
                    neg_map = {
                        "in": "∉", "subset": "⊄", "subseteq": "⊈",
                        "supset": "⊅", "supseteq": "⊉", "equiv": "≢",
                        "approx": "≉", "sim": "≁", "mid": "∤", "parallel": "∦",
                    }
                    if nxt in neg_map:
                        return [self._make_run(neg_map[nxt], style="p")]
                elif self.pos < self.n and self.tex[self.pos] == "=":
                    self.pos += 1
                    return [self._make_run("≠", style="p")]
                return [self._make_run("¬", style="p")]
            if cmd in ("tag", "label", "ref", "eqref"):
                # Should already be stripped for \tag; ignore gracefully if stray
                self._read_raw_braced()
                return []
            if cmd in ("phantom", "hphantom", "vphantom"):
                self._read_raw_braced()
                return []
            if cmd in NARY_OPERATORS:
                return self._parse_nary(NARY_OPERATORS[cmd], cmd)
            if cmd in LIM_OPERATORS:
                return [self._tag_limop(self._make_run(LIM_OPERATORS[cmd], style="p"))]
            if cmd in UPRIGHT_OPERATORS:
                return [self._make_run(UPRIGHT_OPERATORS[cmd], style="p")]
            if cmd in GREEK_AND_SYMBOLS:
                sym = GREEK_AND_SYMBOLS[cmd]
                # Lowercase Greek letters are italicized in Cambria Math; uppercase & operators upright
                is_lower_greek = (
                    len(sym) == 1 and "\u03b1" <= sym <= "\u03c9"
                ) or sym in ("ϵ", "ε", "ϑ", "ϰ", "ϖ", "ϱ", "ς", "ϕ", "φ")
                return [self._make_run(sym, style=None if is_lower_greek else "p")]
            # Unknown command fallback: log warning, render upright text without backslash
            self.warnings.append(f"Unknown LaTeX command: \\{cmd}")
            return [self._make_run(cmd, style="p")]

        # Regular characters
        if ch.isdigit():
            start = self.pos
            while self.pos < self.n and (self.tex[self.pos].isdigit() or (
                self.tex[self.pos] == "." and self.pos + 1 < self.n and self.tex[self.pos + 1].isdigit()
            )):
                self.pos += 1
            return [self._make_run(self.tex[start:self.pos], style="p")]

        if ch == "-":
            self.pos += 1
            return [self._make_run("−", style="p")]

        if ch == "'":
            primes = ""
            while self.pos < self.n and self.tex[self.pos] == "'":
                primes += "′"
                self.pos += 1
            return [self._make_run(primes, style="p")]

        if ch == "~":
            self.pos += 1
            return [self._make_run("\u00a0", style="p")]

        if ch.isalpha():
            self.pos += 1
            # Single Latin variable -> default math italic
            return [self._make_run(ch, style=None)]

        # Punctuation / operators
        self.pos += 1
        return [self._make_run(ch, style="p")]

    @staticmethod
    def _tag_limop(node: etree._Element) -> etree._Element:
        node.attrib["__limop"] = "1"
        return node

    def _parse_nary(self, sym: str, cmd: str) -> List[etree._Element]:
        """Parse \\sum_{sub}^{sup} expr into <m:nary>."""
        sub_nodes: List[etree._Element] = []
        sup_nodes: List[etree._Element] = []
        # Consume optional \limits / \nolimits
        self._skip_ws()
        lim_loc = "subSup" if cmd in ("int", "iint", "iiint", "oint") or not self.display else "undOvr"
        while self.tex.startswith("\\limits", self.pos) or self.tex.startswith("\\nolimits", self.pos):
            if self.tex.startswith("\\limits", self.pos):
                lim_loc = "undOvr"
                self.pos += 7
            else:
                lim_loc = "subSup"
                self.pos += 9
            self._skip_ws()

        while True:
            self._skip_ws()
            if self.pos < self.n and self.tex[self.pos] == "_":
                self.pos += 1
                sub_nodes = self._read_arg_nodes()
            elif self.pos < self.n and self.tex[self.pos] == "^":
                self.pos += 1
                sup_nodes = self._read_arg_nodes()
            else:
                break

        # Read operand expression until a top-level binary relation/separator/end
        # Actually, standard OMML <m:nary> takes the single next term (with scripts).
        e_nodes = self._parse_atom_with_scripts()
        if not e_nodes:
            e_nodes = [self._make_run(" ", style="p")]

        nary = m_el("nary")
        npr = m_el("naryPr")
        chr_el = m_el("chr")
        chr_el.set(f"{{{M_NS}}}val", sym)
        ll_el = m_el("limLoc")
        ll_el.set(f"{{{M_NS}}}val", lim_loc)
        grow = m_el("grow")
        grow.set(f"{{{M_NS}}}val", "1")
        sh = m_el("subHide")
        sh.set(f"{{{M_NS}}}val", "0" if sub_nodes else "1")
        suph = m_el("supHide")
        suph.set(f"{{{M_NS}}}val", "0" if sup_nodes else "1")
        npr.append(chr_el)
        npr.append(ll_el)
        npr.append(grow)
        npr.append(sh)
        npr.append(suph)
        nary.append(npr)
        nary.append(self._make_container("sub", sub_nodes))
        nary.append(self._make_container("sup", sup_nodes))
        nary.append(self._make_container("e", e_nodes))
        return [nary]

    def _parse_atom_with_scripts(self) -> List[etree._Element]:
        base = self._parse_atom()
        if not base:
            return []

        is_limop = len(base) == 1 and base[0].attrib.pop("__limop", None) == "1"
        sub_nodes: Optional[List[etree._Element]] = None
        sup_nodes: Optional[List[etree._Element]] = None

        # Check optional \limits / \nolimits before scripts
        self._skip_ws()
        while self.tex.startswith("\\limits", self.pos) or self.tex.startswith("\\nolimits", self.pos):
            if self.tex.startswith("\\limits", self.pos):
                is_limop = True
                self.pos += 7
            else:
                is_limop = False
                self.pos += 9
            self._skip_ws()

        # Collect prime(s), _, ^ in any order
        while True:
            self._skip_ws()
            if self.pos >= self.n:
                break
            c = self.tex[self.pos]
            if c == "_":
                self.pos += 1
                sub_nodes = self._read_arg_nodes()
            elif c == "^":
                self.pos += 1
                sup_nodes = self._read_arg_nodes()
            elif c == "'":
                primes = ""
                while self.pos < self.n and self.tex[self.pos] == "'":
                    primes += "′"
                    self.pos += 1
                pr_node = self._make_run(primes, style="p")
                sup_nodes = (sup_nodes + [pr_node]) if sup_nodes else [pr_node]
            else:
                break

        if sub_nodes is None and sup_nodes is None:
            return base

        # Use <m:limLow>/<m:limUpp> for min/max/sup/inf/lim/argmax in display mode or min/max with sub
        if is_limop and self.display:
            cur = base
            if sub_nodes is not None:
                ll = m_el("limLow")
                ll.append(self._make_container("e", cur))
                ll.append(self._make_container("lim", sub_nodes))
                cur = [ll]
            if sup_nodes is not None:
                lu = m_el("limUpp")
                lu.append(self._make_container("e", cur))
                lu.append(self._make_container("lim", sup_nodes))
                cur = [lu]
            return cur

        if sub_nodes is not None and sup_nodes is not None:
            ss = m_el("sSubSup")
            ss.append(self._make_container("e", base))
            ss.append(self._make_container("sub", sub_nodes))
            ss.append(self._make_container("sup", sup_nodes))
            return [ss]
        if sub_nodes is not None:
            s = m_el("sSub")
            s.append(self._make_container("e", base))
            s.append(self._make_container("sub", sub_nodes))
            return [s]
        s = m_el("sSup")
        s.append(self._make_container("e", base))
        s.append(self._make_container("sup", sup_nodes or []))
        return [s]

    def parse_seq(self) -> List[etree._Element]:
        nodes: List[etree._Element] = []
        while self.pos < self.n:
            self._skip_ws()
            if self.pos >= self.n:
                break
            if self.tex[self.pos] == "}":
                self.pos += 1
                break
            # Avoid infinite loop on unknown construct
            before = self.pos
            chunk = self._parse_atom_with_scripts()
            if chunk:
                nodes.extend(chunk)
            elif self.pos == before:
                self.pos += 1
        # Strip any leftover internal __limop attrs
        for nd in nodes:
            nd.attrib.pop("__limop", None)
        return nodes


def latex_to_omath(tex: str, size_hp: int = 19, display: bool = False) -> Tuple[etree._Element, List[str]]:
    """Convert a LaTeX math string to an <m:oMath> lxml element."""
    parser = OMMLParser(tex.strip(), size_hp=size_hp, display=display)
    nodes = parser.parse_seq()
    omath = m_el("oMath")
    for nd in nodes:
        omath.append(nd)
    return omath, parser.warnings


def latex_to_omath_para(tex: str, size_hp: int = 20) -> Tuple[etree._Element, List[str]]:
    """Convert a display LaTeX math string to an <m:oMathPara> lxml element."""
    stripped = tex.strip()
    top_rows = OMMLParser._split_top_level(stripped, "\\\\")
    para = m_el("oMathPara")
    ppr = m_el("oMathParaPr")
    jc = m_el("jc")
    jc.set(f"{{{M_NS}}}val", "center")
    ppr.append(jc)
    para.append(ppr)

    all_warnings: List[str] = []
    if len(top_rows) > 1:
        omath = m_el("oMath")
        eqarr = m_el("eqArr")
        for row_tex in top_rows:
            rt = row_tex.strip()
            if not rt:
                continue
            parser = OMMLParser(rt, size_hp=size_hp, display=True)
            nodes = parser.parse_seq()
            all_warnings.extend(parser.warnings)
            eqarr.append(parser._make_container("e", nodes))
        omath.append(eqarr)
        para.append(omath)
        return para, all_warnings

    omath, warnings = latex_to_omath(stripped, size_hp=size_hp, display=True)
    para.append(omath)
    return para, warnings


def extract_eq_tag(tex: str) -> Tuple[str, Optional[str]]:
    """Extract \\tag{...} from a display math string, returning (clean_tex, label)."""
    m = re.search(r"\\tag\{([^}]*)\}", tex)
    if not m:
        return tex.strip(), None
    label = m.group(1).strip()
    clean = (tex[:m.start()] + tex[m.end():]).strip()
    # Normalize label to (label)
    if label and not (label.startswith("(") and label.endswith(")")):
        label = f"({label})"
    return clean, label


# ---------------------------------------------------------------------------
# Inline Markdown Tokenizer (Links, Bold, Italic, Code, Inline $...$ Math)
# ---------------------------------------------------------------------------

def _is_currency_dollar(text: str, pos: int) -> bool:
    """Return True if '$' at `pos` looks like a currency figure ($0, $7k, $1,500, $22k, etc.)."""
    rest = text[pos + 1:]
    if not rest:
        return True
    if re.match(r"^\d+(?:[.,]\d+)?(?:/[A-Za-z0-9]+)?\$", rest):
        return False
    # E.g. $0, $22k, $7,000, $1.5M, $100–$200, $0-budget
    m = re.match(r"^\d[\d,]*(?:\.\d+)?(?:[kKmMbB])?(?=$|[\s,;:!?)\]\–—\-+])", rest)
    if m:
        return True
    return False


def _find_closing_math_dollar(text: str, start: int) -> int:
    """Find closing unescaped '$' for inline math opening at `start`, or -1."""
    i = start + 1
    n = len(text)
    if i >= n or text[i].isspace():
        return -1
    if _is_currency_dollar(text, start):
        # Still allow real math like `$0 \le p \le 1$` or `$1 - \alpha$` or `$2 \times$`
        peek = text[start + 1:min(n, start + 60)]
        close_try = peek.find("$")
        if close_try == -1:
            return -1
        candidate = peek[:close_try]
        if not any(tok in candidate for tok in ("\\", "_", "^", "=", "<", ">", "≤", "≥", "±")):
            return -1
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "\n":
            return -1
        if ch == "$":
            prev_ch = text[i - 1]
            next_ch = text[i + 1] if i + 1 < n else ""
            if not prev_ch.isspace() and not next_ch.isdigit():
                candidate = text[start + 1:i]
                # Guard against prose accidentally spanned between two currency markers
                if len(candidate) > 180 and "\\" not in candidate:
                    return -1
                words = re.findall(r"[A-Za-z]{4,}", candidate)
                if len(words) >= 4 and "\\" not in candidate and "_" not in candidate and "^" not in candidate:
                    return -1
                return i
        i += 1
    return -1


def parse_inline_tokens(text: str) -> List[Tuple[str, str, Optional[str]]]:
    """
    Tokenize inline markdown into list of (kind, content, extra):
      kind in {'text', 'bold', 'italic', 'bold_italic', 'code', 'math', 'link', 'br'}
    """
    tokens: List[Tuple[str, str, Optional[str]]] = []
    # Sanitize U+200B proactively
    text = text.replace("\u200b", "")
    i = 0
    n = len(text)
    buf: List[str] = []

    def flush() -> None:
        if buf:
            tokens.append(("text", "".join(buf), None))
            buf.clear()

    while i < n:
        ch = text[i]

        # Escaped dollar or escaped punctuation
        if ch == "\\" and i + 1 < n and text[i + 1] in ("$", "*", "_", "`", "[", "]"):
            buf.append(text[i + 1])
            i += 2
            continue

        # Inline code `...`
        if ch == "`":
            end = text.find("`", i + 1)
            if end != -1:
                flush()
                tokens.append(("code", text[i + 1:end], None))
                i = end + 1
                continue

        # Inline math $...$
        if ch == "$":
            close = _find_closing_math_dollar(text, i)
            if close != -1:
                flush()
                tokens.append(("math", text[i + 1:close], None))
                i = close + 1
                continue

        # Markdown link [label](url)
        if ch == "[":
            close_b = text.find("]", i + 1)
            if close_b != -1 and close_b + 1 < n and text[close_b + 1] == "(":
                # Find matching ')' supporting nested parens
                depth = 1
                j = close_b + 2
                while j < n and depth > 0:
                    if text[j] == "(":
                        depth += 1
                    elif text[j] == ")":
                        depth -= 1
                    j += 1
                if depth == 0:
                    label = text[i + 1:close_b]
                    url = text[close_b + 2:j - 1].strip()
                    flush()
                    tokens.append(("link", label, url))
                    i = j
                    continue

        # Bare http(s) URL
        if text.startswith(("https://", "http://"), i) and (i == 0 or text[i - 1] in " (<[{\t\n"):
            m_url = re.match(r"https?://[^\s<>\]\"')]+", text[i:])
            if m_url:
                url = m_url.group(0).rstrip(".,;:")
                flush()
                tokens.append(("link", url, url))
                i += len(url)
                continue

        # Bold+italic ***...***
        if text.startswith("***", i):
            end = text.find("***", i + 3)
            if end != -1 and not text[i + 3:i + 4].isspace():
                flush()
                tokens.append(("bold_italic", text[i + 3:end], None))
                i = end + 3
                continue

        # Bold **...**
        if text.startswith("**", i):
            end = text.find("**", i + 2)
            if end != -1 and end > i + 2 and not text[i + 2].isspace():
                flush()
                tokens.append(("bold", text[i + 2:end], None))
                i = end + 2
                continue

        # Italic *...* (avoid matching standalone * used as bullet or multiplication)
        if ch == "*" and i + 1 < n and not text[i + 1].isspace():
            end = -1
            j = i + 1
            while j < n:
                if text[j] == "*" and not text[j - 1].isspace() and (j + 1 >= n or text[j + 1] != "*"):
                    # Avoid closing on **
                    if j + 1 < n and text[j:j + 2] == "**":
                        j += 2
                        continue
                    end = j
                    break
                j += 1
            if end != -1:
                flush()
                tokens.append(("italic", text[i + 1:end], None))
                i = end + 1
                continue

        # Underscore italic _word_ (only at word boundaries to preserve snake_case identifiers!)
        if ch == "_" and (i == 0 or not text[i - 1].isalnum()) and i + 1 < n and not text[i + 1].isspace():
            j = i + 1
            end = -1
            while j < n:
                if text[j] == "\n":
                    break
                if text[j] == "_" and not text[j - 1].isspace() and (j + 1 >= n or not text[j + 1].isalnum()):
                    end = j
                    break
                j += 1
            if end != -1 and end > i + 1:
                inner = text[i + 1:end]
                # Only treat as italic if no spaces? Actually allow phrases too if balanced!
                if "_" not in inner:
                    flush()
                    tokens.append(("italic", inner, None))
                    i = end + 1
                    continue

        # HTML <br> / <br/>
        if ch == "<" and re.match(r"^<br\s*/?>", text[i:], re.IGNORECASE):
            m = re.match(r"^<br\s*/?>", text[i:], re.IGNORECASE)
            flush()
            tokens.append(("br", "", None))
            i += len(m.group(0))
            continue

        buf.append(ch)
        i += 1

    flush()
    return tokens


# ---------------------------------------------------------------------------
# OOXML Formatting Helpers
# ---------------------------------------------------------------------------

def set_run_font(
    run,
    font_name: str = BODY_FONT,
    size_pt: float = BODY_SIZE_PT,
    color: RGBColor = COLOR_BODY,
    bold: Optional[bool] = None,
    italic: Optional[bool] = None,
    shading_hex: Optional[str] = None,
) -> None:
    run.font.name = font_name
    rpr = run._r.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("ascii", "hAnsi", "cs", "eastAsia"):
        rfonts.set(qn(f"w:{attr}"), font_name)
    run.font.size = Pt(size_pt)
    run.font.color.rgb = color
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if shading_hex:
        shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{shading_hex}"/>')
        old_shd = rpr.find(qn("w:shd"))
        if old_shd is not None:
            rpr.remove(old_shd)
        rpr.append(shd)


def set_para_borders(
    para,
    top: Optional[Tuple[str, int]] = None,
    bottom: Optional[Tuple[str, int]] = None,
    left: Optional[Tuple[str, int]] = None,
    right: Optional[Tuple[str, int]] = None,
    space: int = 4,
) -> None:
    """border tuple: (hex_color, sz_eighths_pt)."""
    ppr = para._p.get_or_add_pPr()
    pbdr = ppr.find(qn("w:pBdr"))
    if pbdr is None:
        pbdr = OxmlElement("w:pBdr")
        ppr.append(pbdr)
    for side, spec in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        if spec is None:
            continue
        color, sz = spec
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(sz))
        el.set(qn("w:space"), str(space))
        el.set(qn("w:color"), color)
        pbdr.append(el)


def set_para_shading(para, fill_hex: str) -> None:
    ppr = para._p.get_or_add_pPr()
    old = ppr.find(qn("w:shd"))
    if old is not None:
        ppr.remove(old)
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    ppr.append(shd)


def set_cell_shading(cell, fill_hex: str) -> None:
    tcpr = cell._tc.get_or_add_tcPr()
    old = tcpr.find(qn("w:shd"))
    if old is not None:
        tcpr.remove(old)
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    tcpr.append(shd)


def set_cell_margins(cell, top: int = 55, bottom: int = 55, left: int = 80, right: int = 80) -> None:
    tcpr = cell._tc.get_or_add_tcPr()
    old = tcpr.find(qn("w:tcMar"))
    if old is not None:
        tcpr.remove(old)
    tcmar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        tcmar.append(el)
    tcpr.append(tcmar)


def set_cell_borders(
    cell,
    top: Optional[Tuple[str, str, int]] = None,
    bottom: Optional[Tuple[str, str, int]] = None,
    left: Optional[Tuple[str, str, int]] = None,
    right: Optional[Tuple[str, str, int]] = None,
) -> None:
    """spec: (val, hex_color, sz_eighths_pt) e.g. ('single', '1E3A8A', 12) or ('none', 'auto', 0)."""
    tcpr = cell._tc.get_or_add_tcPr()
    old = tcpr.find(qn("w:tcBorders"))
    if old is not None:
        tcpr.remove(old)
    tcb = OxmlElement("w:tcBorders")
    for side, spec in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        if spec is None:
            continue
        val, color, sz = spec
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), val)
        el.set(qn("w:sz"), str(sz))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color)
        tcb.append(el)
    tcpr.append(tcb)


def set_table_borders_none(table) -> None:
    tblpr = table._tbl.tblPr
    old = tblpr.find(qn("w:tblBorders"))
    if old is not None:
        tblpr.remove(old)
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:bottom w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:insideH w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '</w:tblBorders>'
    )
    tblpr.append(borders)


def set_table_fixed_layout(table, col_widths_twips: Sequence[int]) -> None:
    total = sum(col_widths_twips)
    tbl = table._tbl
    tblpr = tbl.tblPr

    # tblW
    old_w = tblpr.find(qn("w:tblW"))
    if old_w is not None:
        tblpr.remove(old_w)
    tblw = OxmlElement("w:tblW")
    tblw.set(qn("w:w"), str(total))
    tblw.set(qn("w:type"), "dxa")
    tblpr.append(tblw)

    # tblLayout fixed
    old_lay = tblpr.find(qn("w:tblLayout"))
    if old_lay is not None:
        tblpr.remove(old_lay)
    lay = OxmlElement("w:tblLayout")
    lay.set(qn("w:type"), "fixed")
    tblpr.append(lay)

    # tblGrid
    old_grid = tbl.find(qn("w:tblGrid"))
    if old_grid is not None:
        tbl.remove(old_grid)
    grid = OxmlElement("w:tblGrid")
    for w in col_widths_twips:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(w))
        grid.append(gc)
    tblpr.addnext(grid)

    # tcW on every cell (handling merges if any)
    for row in table.rows:
        for idx, cell in enumerate(row.cells):
            if idx < len(col_widths_twips):
                tcpr = cell._tc.get_or_add_tcPr()
                old_tcw = tcpr.find(qn("w:tcW"))
                if old_tcw is not None:
                    tcpr.remove(old_tcw)
                tcw = OxmlElement("w:tcW")
                tcw.set(qn("w:w"), str(col_widths_twips[idx]))
                tcw.set(qn("w:type"), "dxa")
                tcpr.append(tcw)


def set_row_cant_split(row) -> None:
    trpr = row._tr.get_or_add_trPr()
    if trpr.find(qn("w:cantSplit")) is None:
        trpr.append(OxmlElement("w:cantSplit"))


def set_row_header(row) -> None:
    trpr = row._tr.get_or_add_trPr()
    if trpr.find(qn("w:tblHeader")) is None:
        trpr.append(OxmlElement("w:tblHeader"))


def add_hyperlink(para, url: str, display_text: str, size_pt: float = BODY_SIZE_PT, font_name: str = BODY_FONT) -> None:
    """Insert a clickable OOXML external hyperlink into `para`."""
    part = para.part
    r_id = part.relate_to(url, RT.HYPERLINK, is_external=True)
    hl = OxmlElement("w:hyperlink")
    hl.set(qn("r:id"), r_id)

    r = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    rfonts = OxmlElement("w:rFonts")
    for attr in ("ascii", "hAnsi", "cs", "eastAsia"):
        rfonts.set(qn(f"w:{attr}"), font_name)
    rpr.append(rfonts)

    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), str(int(round(size_pt * 2))))
    szcs = OxmlElement("w:szCs")
    szcs.set(qn("w:val"), str(int(round(size_pt * 2))))
    rpr.append(sz)
    rpr.append(szcs)

    color = OxmlElement("w:color")
    color.set(qn("w:val"), HEX_LINK)
    rpr.append(color)

    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rpr.append(u)

    r.append(rpr)
    t = OxmlElement("w:t")
    t.set(f"{{{XML_NS}}}space", "preserve")
    t.text = display_text.replace("\u200b", "")
    r.append(t)
    hl.append(r)
    para._p.append(hl)


def add_field(para, field_name: str, size_pt: float = 8.0, color: RGBColor = COLOR_MUTED, placeholder: str = "1") -> None:
    """Insert a native Word dynamic field (e.g. PAGE, NUMPAGES)."""
    def _mk_run():
        r = para.add_run()
        set_run_font(r, font_name=BODY_FONT, size_pt=size_pt, color=color)
        return r

    r1 = _mk_run()
    fc_begin = OxmlElement("w:fldChar")
    fc_begin.set(qn("w:fldCharType"), "begin")
    r1._r.append(fc_begin)

    r2 = _mk_run()
    instr = OxmlElement("w:instrText")
    instr.set(f"{{{XML_NS}}}space", "preserve")
    instr.text = f" {field_name} "
    r2._r.append(instr)

    r3 = _mk_run()
    fc_sep = OxmlElement("w:fldChar")
    fc_sep.set(qn("w:fldCharType"), "separate")
    r3._r.append(fc_sep)

    r4 = _mk_run()
    r4.text = placeholder

    r5 = _mk_run()
    fc_end = OxmlElement("w:fldChar")
    fc_end.set(qn("w:fldCharType"), "end")
    r5._r.append(fc_end)


def get_image_size_px(img_path: Path) -> Optional[Tuple[int, int]]:
    """Read PNG or JPEG pixel dimensions without requiring Pillow."""
    try:
        data = img_path.read_bytes()
        if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
            w, h = struct.unpack(">II", data[16:24])
            return w, h
    except Exception:
        return None
    return None


# ---------------------------------------------------------------------------
# Builder Class
# ---------------------------------------------------------------------------

class DocxPaperBuilder:
    def __init__(self, md_path: Path, out_path: Path):
        self.md_path = md_path
        self.out_path = out_path
        self.paper_dir = md_path.parent
        self.doc = Document()
        self.omml_warnings: List[str] = []
        self.stats = {
            "inline_math": 0,
            "display_math": 0,
            "tagged_equations": 0,
            "tables": 0,
            "figures": 0,
            "code_blocks": 0,
            "callouts": 0,
            "hyperlinks": 0,
            "references": 0,
        }
        self._configure_document()

    def _configure_document(self) -> None:
        sec = self.doc.sections[0]
        sec.page_width = Inches(PAGE_WIDTH_IN)
        sec.page_height = Inches(PAGE_HEIGHT_IN)
        sec.top_margin = Inches(MARGIN_IN)
        sec.bottom_margin = Inches(MARGIN_IN)
        sec.left_margin = Inches(MARGIN_IN)
        sec.right_margin = Inches(MARGIN_IN)
        sec.header_distance = Inches(0.42)
        sec.footer_distance = Inches(0.42)
        sec.different_first_page_header_footer = True

        # Normal style defaults
        normal = self.doc.styles["Normal"]
        normal.font.name = BODY_FONT
        normal.font.size = Pt(BODY_SIZE_PT)
        normal.font.color.rgb = COLOR_BODY
        rpr = normal.element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.insert(0, rfonts)
        for attr in ("ascii", "hAnsi", "cs", "eastAsia"):
            rfonts.set(qn(f"w:{attr}"), BODY_FONT)
        lang = OxmlElement("w:lang")
        lang.set(qn("w:val"), "en-US")
        rpr.append(lang)
        pf = normal.paragraph_format
        pf.line_spacing = LINE_SPACING
        pf.space_after = Pt(4.5)
        pf.space_before = Pt(0)
        pf.widow_control = True

        # Ensure m:mathPr defaults exist in settings.xml for crisp Word OMML rendering
        settings = self.doc.settings.element
        if settings.find(f"{{{M_NS}}}mathPr") is None:
            mpr_xml = (
                f'<m:mathPr xmlns:m="{M_NS}">'
                f'<m:mathFont m:val="{MATH_FONT}"/>'
                '<m:brkBin m:val="before"/>'
                '<m:brkBinSub m:val="--"/>'
                '<m:smallFrac m:val="0"/>'
                '<m:dispDef/>'
                '<m:lMargin m:val="0"/>'
                '<m:rMargin m:val="0"/>'
                '<m:defJc m:val="centerGroup"/>'
                '<m:wrapIndent m:val="1440"/>'
                '<m:intLim m:val="subSup"/>'
                '<m:naryLim m:val="undOvr"/>'
                '</m:mathPr>'
            )
            settings.append(parse_xml(mpr_xml))

    def _setup_headers_footers(self, short_title: str, version_label: str, author_short: str) -> None:
        sec = self.doc.sections[0]
        # Suppress first page header/footer explicitly
        sec.first_page_header.is_linked_to_previous = False
        sec.first_page_footer.is_linked_to_previous = False
        for p in sec.first_page_header.paragraphs:
            p.text = ""
        for p in sec.first_page_footer.paragraphs:
            p.text = ""

        # Running Header (pages 2+)
        hdr = sec.header
        hdr.is_linked_to_previous = False
        hp = hdr.paragraphs[0]
        hp.paragraph_format.space_before = Pt(0)
        hp.paragraph_format.space_after = Pt(2)
        # Right-aligned tab stop at CONTENT_WIDTH_IN
        hp.paragraph_format.tab_stops.add_tab_stop(Inches(CONTENT_WIDTH_IN), WD_ALIGN_PARAGRAPH.RIGHT)
        r_left = hp.add_run(short_title)
        set_run_font(r_left, font_name=BODY_FONT, size_pt=7.8, color=COLOR_MUTED, italic=True)
        r_tab = hp.add_run("\t")
        set_run_font(r_tab, font_name=BODY_FONT, size_pt=7.8, color=COLOR_MUTED)
        r_right = hp.add_run(version_label)
        set_run_font(r_right, font_name=BODY_FONT, size_pt=7.8, color=COLOR_MUTED)
        set_para_borders(hp, bottom=(HEX_RULE, 4), space=3)

        # Running Footer (pages 2+)
        ftr = sec.footer
        ftr.is_linked_to_previous = False
        fp = ftr.paragraphs[0]
        fp.paragraph_format.space_before = Pt(2)
        fp.paragraph_format.space_after = Pt(0)
        fp.paragraph_format.tab_stops.add_tab_stop(Inches(CONTENT_WIDTH_IN), WD_ALIGN_PARAGRAPH.RIGHT)
        set_para_borders(fp, top=(HEX_RULE, 4), space=3)
        rf_left = fp.add_run(author_short)
        set_run_font(rf_left, font_name=BODY_FONT, size_pt=7.8, color=COLOR_MUTED)
        rf_tab = fp.add_run("\tPage ")
        set_run_font(rf_tab, font_name=BODY_FONT, size_pt=7.8, color=COLOR_MUTED)
        add_field(fp, "PAGE", size_pt=7.8, color=COLOR_MUTED, placeholder="2")
        rf_of = fp.add_run(" of ")
        set_run_font(rf_of, font_name=BODY_FONT, size_pt=7.8, color=COLOR_MUTED)
        add_field(fp, "NUMPAGES", size_pt=7.8, color=COLOR_MUTED, placeholder="18")

    def _populate_core_properties(
        self,
        title: str,
        subject: str,
        author: str,
        keywords: str,
    ) -> None:
        cp = self.doc.core_properties
        cp.title = title
        cp.subject = subject
        cp.author = author
        cp.keywords = keywords
        cp.comments = "Built natively with python-docx + OOXML OMML (build_docx_v4.py)."
        cp.category = "Academic Preprint / Methodology & Audit Study"
        now = dt.datetime.now(dt.timezone.utc)
        cp.created = now
        cp.modified = now
        cp.revision = 4

    def _render_inline(
        self,
        para,
        text: str,
        size_pt: float = BODY_SIZE_PT,
        color: RGBColor = COLOR_BODY,
        base_bold: bool = False,
        base_italic: bool = False,
        code_size_offset: float = -1.1,
    ) -> None:
        tokens = parse_inline_tokens(text)
        size_hp = int(round(size_pt * 2))
        for kind, content, extra in tokens:
            if kind == "text":
                r = para.add_run(content)
                set_run_font(r, font_name=BODY_FONT, size_pt=size_pt, color=color, bold=base_bold, italic=base_italic)
            elif kind == "bold":
                self._render_inline(para, content, size_pt=size_pt, color=color, base_bold=True, base_italic=base_italic, code_size_offset=code_size_offset)
            elif kind == "italic":
                self._render_inline(para, content, size_pt=size_pt, color=color, base_bold=base_bold, base_italic=True, code_size_offset=code_size_offset)
            elif kind == "bold_italic":
                self._render_inline(para, content, size_pt=size_pt, color=color, base_bold=True, base_italic=True, code_size_offset=code_size_offset)
            elif kind == "code":
                r = para.add_run(content)
                set_run_font(
                    r,
                    font_name=MONO_FONT,
                    size_pt=max(6.8, size_pt + code_size_offset),
                    color=COLOR_NAVY_DARK,
                    bold=base_bold,
                    italic=False,
                    shading_hex="F1F5F9",
                )
            elif kind == "math":
                omath, warns = latex_to_omath(content, size_hp=size_hp, display=False)
                self.omml_warnings.extend([f"[inline: {content[:50]}] {w}" for w in warns])
                para._p.append(omath)
                self.stats["inline_math"] += 1
            elif kind == "link":
                url = extra or content
                # If label itself contains backticks or formatting, strip backticks cleanly
                disp = content.replace("`", "")
                if url.startswith(("http://", "https://", "mailto:")):
                    add_hyperlink(para, url, disp, size_pt=size_pt, font_name=BODY_FONT)
                    self.stats["hyperlinks"] += 1
                else:
                    r = para.add_run(disp)
                    set_run_font(r, font_name=BODY_FONT, size_pt=size_pt, color=COLOR_LINK, bold=base_bold, italic=base_italic)
            elif kind == "br":
                r = para.add_run()
                r.add_break()

    def _add_display_equation(self, raw_tex: str) -> None:
        clean_tex, eq_tag = extract_eq_tag(raw_tex)
        self.stats["display_math"] += 1
        eq_size_hp = 20  # 10 pt display math

        if eq_tag:
            self.stats["tagged_equations"] += 1
            tbl = self.doc.add_table(rows=1, cols=2)
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            tbl.autofit = False
            set_table_borders_none(tbl)
            col_w = [CONTENT_WIDTH_TWIPS - 960, 960]  # 6.13 in equation, 0.67 in tag
            set_table_fixed_layout(tbl, col_w)
            row = tbl.rows[0]
            set_row_cant_split(row)

            c_eq, c_tag = row.cells[0], row.cells[1]
            c_eq.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            c_tag.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(c_eq, top=60, bottom=60, left=100, right=40)
            set_cell_margins(c_tag, top=60, bottom=60, left=20, right=40)

            p_eq = c_eq.paragraphs[0]
            p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_eq.paragraph_format.space_before = Pt(2)
            p_eq.paragraph_format.space_after = Pt(2)
            p_eq.paragraph_format.line_spacing = 1.08
            omath_para, warns = latex_to_omath_para(clean_tex, size_hp=eq_size_hp)
            self.omml_warnings.extend([f"[display {eq_tag}: {clean_tex[:60]}] {w}" for w in warns])
            p_eq._p.append(omath_para)

            p_tag = c_tag.paragraphs[0]
            p_tag.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            p_tag.paragraph_format.space_before = Pt(0)
            p_tag.paragraph_format.space_after = Pt(0)
            r_tag = p_tag.add_run(eq_tag)
            set_run_font(r_tag, font_name=BODY_FONT, size_pt=9.5, color=COLOR_SLATE)

            # Tiny spacer paragraph after equation table
            sp = self.doc.add_paragraph()
            sp.paragraph_format.space_before = Pt(0)
            sp.paragraph_format.space_after = Pt(3)
            sp.paragraph_format.line_spacing = Pt(2)
        else:
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(5)
            p.paragraph_format.space_after = Pt(5)
            p.paragraph_format.keep_together = True
            p.paragraph_format.line_spacing = 1.08
            omath_para, warns = latex_to_omath_para(clean_tex, size_hp=eq_size_hp)
            self.omml_warnings.extend([f"[display: {clean_tex[:60]}] {w}" for w in warns])
            p._p.append(omath_para)

    def _add_callout_box(self, lines: List[str], kind: str = "amber", title: Optional[str] = None) -> None:
        """Render an abstract card, warm-amber callout, or info callout as a clean single-cell box."""
        self.stats["callouts"] += 1
        if kind == "abstract":
            bg, bdr, bdr_sz, txt_color = HEX_ABSTRACT_BG, HEX_NAVY, 20, COLOR_BODY
            outer_bdr = ("single", HEX_RULE_LIGHT, 4)
        elif kind == "info":
            bg, bdr, bdr_sz, txt_color = HEX_INFO_BG, HEX_INFO_BORDER, 20, COLOR_BODY
            outer_bdr = ("single", "BFDBFE", 4)
        else:
            bg, bdr, bdr_sz, txt_color = HEX_AMBER_BG, HEX_AMBER_BORDER, 20, COLOR_BODY
            outer_bdr = ("single", "FDE68A", 4)

        tbl = self.doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        set_table_borders_none(tbl)
        set_table_fixed_layout(tbl, [CONTENT_WIDTH_TWIPS])
        row = tbl.rows[0]
        set_row_cant_split(row)
        cell = row.cells[0]
        set_cell_shading(cell, bg)
        set_cell_borders(
            cell,
            top=outer_bdr,
            bottom=outer_bdr,
            left=("single", bdr, bdr_sz),
            right=outer_bdr,
        )
        set_cell_margins(cell, top=110, bottom=110, left=160, right=150)

        first = True
        if title:
            pt = cell.paragraphs[0]
            first = False
            pt.alignment = WD_ALIGN_PARAGRAPH.LEFT
            pt.paragraph_format.space_before = Pt(0)
            pt.paragraph_format.space_after = Pt(3)
            rt = pt.add_run(title)
            set_run_font(
                rt,
                font_name=BODY_FONT,
                size_pt=9.5 if kind == "abstract" else 9.0,
                color=COLOR_NAVY if kind in ("abstract", "info") else COLOR_AMBER_TEXT,
                bold=True,
            )

        for idx, line in enumerate(lines):
            p = cell.paragraphs[0] if first else cell.add_paragraph()
            first = False
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if kind == "abstract" else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(3.2 if idx < len(lines) - 1 else 0)
            p.paragraph_format.line_spacing = 1.10
            self._render_inline(
                p,
                line,
                size_pt=8.9 if kind == "abstract" else 8.7,
                color=txt_color,
            )

        sp = self.doc.add_paragraph()
        sp.paragraph_format.space_before = Pt(0)
        sp.paragraph_format.space_after = Pt(4)
        sp.paragraph_format.line_spacing = Pt(2)

    def _add_code_block(self, code_lines: List[str]) -> None:
        self.stats["code_blocks"] += 1
        # Wrap in a shaded single-cell box; allow splitting only if very tall (>38 lines)
        tbl = self.doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        set_table_borders_none(tbl)
        set_table_fixed_layout(tbl, [CONTENT_WIDTH_TWIPS])
        row = tbl.rows[0]
        if len(code_lines) <= 38:
            set_row_cant_split(row)
        cell = row.cells[0]
        set_cell_shading(cell, HEX_CODE_BG)
        set_cell_borders(
            cell,
            top=("single", HEX_RULE, 4),
            bottom=("single", HEX_RULE, 4),
            left=("single", HEX_SLATE, 16),
            right=("single", HEX_RULE, 4),
        )
        set_cell_margins(cell, top=85, bottom=85, left=130, right=110)

        for idx, line in enumerate(code_lines):
            p = cell.paragraphs[0] if idx == 0 else cell.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.08
            r = p.add_run(line.replace("\u200b", "") if line else " ")
            set_run_font(r, font_name=MONO_FONT, size_pt=8.2, color=COLOR_NAVY_DARK)

        sp = self.doc.add_paragraph()
        sp.paragraph_format.space_before = Pt(0)
        sp.paragraph_format.space_after = Pt(4)
        sp.paragraph_format.line_spacing = Pt(2)

    def _compute_col_widths(self, headers: List[str], rows: List[List[str]]) -> List[int]:
        ncols = len(headers)
        if ncols == 1:
            return [CONTENT_WIDTH_TWIPS]

        def visual_len(s: str) -> float:
            # Strip markdown markers and URLs inside [label](url)
            s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
            s = re.sub(r"[`*_]", "", s)
            s = re.sub(r"\$([^$]+)\$", lambda m: "X" * max(2, int(len(m.group(1)) * 0.55)), s)
            return max(3.0, float(len(s.strip())))

        scores = []
        for ci in range(ncols):
            hlen = visual_len(headers[ci])
            vals = [visual_len(r[ci]) for r in rows if ci < len(r)]
            p90 = sorted(vals)[int(len(vals) * 0.85)] if vals else hlen
            mx = max(vals) if vals else hlen
            # Blend p90 and header length with mild cap so one verbose cell doesn't starve siblings
            eff = max(hlen * 1.15, min(mx, p90 * 1.05))
            # Soft sublinear weighting gives short ID cols room while keeping prose cols spacious
            scores.append(max(5.0, eff) ** 0.72)

        # Ensure short label/status/file columns fit their longest unbroken word (Tables 4A/4B/B.1/C.1)
        def max_word_len(col_idx: int) -> int:
            texts = [headers[col_idx]] + [r[col_idx] for r in rows if col_idx < len(r)]
            mw = 0
            for t in texts:
                clean = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
                clean = re.sub(r"[`*$\\{}]", " ", clean)
                for w in clean.split():
                    if len(w) <= 22:
                        mw = max(mw, len(w))
            return mw

        total_score = sum(scores)
        min_w = int(CONTENT_WIDTH_TWIPS * (0.065 if ncols >= 7 else 0.085))
        # ~92 twips per char at 8 pt table font covers Hyperagents/HumanEval+/Quarantined/run_simulations.py
        widths = []
        for ci, s in enumerate(scores):
            base_w = max(min_w, int(CONTENT_WIDTH_TWIPS * (s / total_score)))
            hdr_l = headers[ci].lower()
            if ncols <= 6 and any(k in hdr_l for k in ("system", "status", "category", "class", "file", "item", "source", "benchmark")):
                word_floor = int(min(CONTENT_WIDTH_TWIPS * 0.25, max(min_w, max_word_len(ci) * 86 + 180)))
                base_w = max(base_w, word_floor)
            widths.append(base_w)

        # Re-normalize to exact CONTENT_WIDTH_TWIPS
        diff = CONTENT_WIDTH_TWIPS - sum(widths)
        # Adjust widest columns first so narrow columns stay readable
        order = sorted(range(ncols), key=lambda i: widths[i], reverse=True)
        step = 1 if diff > 0 else -1
        idx = 0
        while diff != 0:
            c = order[idx % ncols]
            if step < 0 and widths[c] <= min_w:
                idx += 1
                continue
            widths[c] += step
            diff -= step
            idx += 1
        return widths

    def _add_table(self, header: List[str], alignments: List[str], rows: List[List[str]]) -> None:
        self.stats["tables"] += 1
        ncols = len(header)
        col_widths = self._compute_col_widths(header, rows)

        # Adapt font size gracefully for dense tables
        if ncols >= 11:
            font_pt = 6.7
            pad_lr = 34
            pad_tb = 36
        elif ncols >= 8:
            font_pt = 7.2
            pad_lr = 48
            pad_tb = 40
        elif ncols >= 6:
            font_pt = 7.8
            pad_lr = 62
            pad_tb = 46
        else:
            font_pt = 8.4
            pad_lr = 80
            pad_tb = 54

        tbl = self.doc.add_table(rows=1 + len(rows), cols=ncols)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        set_table_borders_none(tbl)
        set_table_fixed_layout(tbl, col_widths)

        align_map = {
            "left": WD_ALIGN_PARAGRAPH.LEFT,
            "center": WD_ALIGN_PARAGRAPH.CENTER,
            "right": WD_ALIGN_PARAGRAPH.RIGHT,
        }

        # Header row
        hdr_row = tbl.rows[0]
        set_row_header(hdr_row)
        set_row_cant_split(hdr_row)
        for ci, htext in enumerate(header):
            cell = hdr_row.cells[ci]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_shading(cell, HEX_HEADER_BG)
            set_cell_margins(cell, top=pad_tb + 14, bottom=pad_tb + 14, left=pad_lr, right=pad_lr)
            set_cell_borders(
                cell,
                top=("single", HEX_NAVY, 12),      # 1.5 pt booktabs top rule
                bottom=("single", HEX_SLATE, 8),   # 1.0 pt midrule
                left=("none", "auto", 0),
                right=("none", "auto", 0),
            )
            p = cell.paragraphs[0]
            p.alignment = align_map.get(alignments[ci] if ci < len(alignments) else "left", WD_ALIGN_PARAGRAPH.LEFT)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.06
            self._render_inline(
                p,
                htext.strip(),
                size_pt=font_pt,
                color=COLOR_NAVY_DARK,
                base_bold=True,
                code_size_offset=-0.7,
            )

        # Data rows
        for ri, rdata in enumerate(rows):
            row = tbl.rows[ri + 1]
            set_row_cant_split(row)
            is_last = (ri == len(rows) - 1)
            bg = HEX_ZEBRA if ri % 2 == 1 else HEX_WHITE
            for ci in range(ncols):
                cell = row.cells[ci]
                cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
                set_cell_shading(cell, bg)
                set_cell_margins(cell, top=pad_tb, bottom=pad_tb, left=pad_lr, right=pad_lr)
                set_cell_borders(
                    cell,
                    top=("none", "auto", 0),
                    bottom=("single", HEX_NAVY, 12) if is_last else ("single", HEX_RULE_LIGHT, 4),
                    left=("none", "auto", 0),
                    right=("none", "auto", 0),
                )
                p = cell.paragraphs[0]
                p.alignment = align_map.get(alignments[ci] if ci < len(alignments) else "left", WD_ALIGN_PARAGRAPH.LEFT)
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.06
                val = rdata[ci].strip() if ci < len(rdata) else ""
                self._render_inline(
                    p,
                    val,
                    size_pt=font_pt,
                    color=COLOR_BODY,
                    code_size_offset=-0.7,
                )

        sp = self.doc.add_paragraph()
        sp.paragraph_format.space_before = Pt(0)
        sp.paragraph_format.space_after = Pt(4.5)
        sp.paragraph_format.line_spacing = Pt(2)

    def _add_figure(self, alt_text: str, rel_path: str, caption_override: Optional[str] = None) -> None:
        img_path = (self.paper_dir / rel_path).resolve()
        if not img_path.exists():
            raise FileNotFoundError(f"Missing figure image: {img_path}")
        self.stats["figures"] += 1

        target_w_in = 6.50
        max_h_in = 7.90
        dims = get_image_size_px(img_path)
        if dims and dims[0] > 0:
            aspect = dims[1] / dims[0]
            if target_w_in * aspect > max_h_in:
                target_w_in = max_h_in / aspect

        p_img = self.doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(6)
        p_img.paragraph_format.space_after = Pt(3)
        p_img.paragraph_format.keep_with_next = True
        run = p_img.add_run()
        run.add_picture(str(img_path), width=Inches(target_w_in))

        cap_text = (caption_override or alt_text).strip()
        p_cap = self.doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if len(cap_text) > 105 else WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.left_indent = Inches(0.12)
        p_cap.paragraph_format.right_indent = Inches(0.12)
        p_cap.paragraph_format.space_before = Pt(1)
        p_cap.paragraph_format.space_after = Pt(8)
        p_cap.paragraph_format.line_spacing = 1.08

        # Format bold "Figure N." prefix cleanly if present
        m_fig = re.match(r"^(Figure\s+\d+\.?\s*[:.]?\s*)(.*)$", cap_text, re.DOTALL)
        if m_fig:
            prefix, rest = m_fig.group(1), m_fig.group(2)
            rp = p_cap.add_run(prefix)
            set_run_font(rp, font_name=BODY_FONT, size_pt=8.4, color=COLOR_NAVY, bold=True, italic=False)
            self._render_inline(p_cap, rest, size_pt=8.4, color=COLOR_SLATE, base_italic=True)
        else:
            self._render_inline(p_cap, cap_text, size_pt=8.4, color=COLOR_SLATE, base_italic=True)

    def _add_heading(self, level: int, text: str) -> None:
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.widow_control = True

        if level == 2:
            p.paragraph_format.space_before = Pt(13)
            p.paragraph_format.space_after = Pt(4.5)
            set_para_borders(p, bottom=(HEX_RULE, 6), space=2)
            self._render_inline(p, text, size_pt=12.0, color=COLOR_NAVY, base_bold=True, code_size_offset=-1.5)
        elif level == 3:
            p.paragraph_format.space_before = Pt(9.5)
            p.paragraph_format.space_after = Pt(3.0)
            self._render_inline(p, text, size_pt=10.3, color=COLOR_SLATE, base_bold=True, code_size_offset=-1.3)
        else:
            p.paragraph_format.space_before = Pt(6.5)
            p.paragraph_format.space_after = Pt(2.0)
            self._render_inline(p, text, size_pt=9.5, color=COLOR_SLATE, base_bold=True, base_italic=True, code_size_offset=-1.0)

    def _add_horizontal_rule(self) -> None:
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.line_spacing = Pt(2)
        set_para_borders(p, bottom=(HEX_RULE, 6), space=1)

    def _parse_frontmatter(self, lines: List[str]) -> Tuple[int, Dict[str, str]]:
        """Extract title, subtitle, and metadata lines before Abstract / first H2."""
        meta = {
            "title": "",
            "subtitle": "",
            "author": "",
            "affiliation": "",
            "email_orcid": "",
            "version_date": "",
            "repo_osf": "",
        }
        raw_meta_lines: List[str] = []
        frontmatter_callouts: List[str] = []
        i = 0
        n = len(lines)
        while i < n:
            s = lines[i].strip()
            if s.startswith("## Abstract") or (s.startswith("## ") and i > 2 and "1." in s[:8]):
                break
            if s.startswith("# ") and not meta["title"]:
                meta["title"] = s[2:].strip()
            elif s.startswith("## ") and not meta["subtitle"] and "abstract" not in s.lower():
                meta["subtitle"] = s[3:].strip()
            elif s in ("---", "***", "___"):
                pass
            elif s.startswith(">"):
                frontmatter_callouts.append(s[1:].lstrip())
            elif s:
                raw_meta_lines.append(s)
            i += 1

        # Render elegant title block
        # Top navy accent bar
        bar = self.doc.add_paragraph()
        bar.paragraph_format.space_before = Pt(0)
        bar.paragraph_format.space_after = Pt(10)
        bar.paragraph_format.line_spacing = Pt(2)
        set_para_borders(bar, top=(HEX_NAVY, 24), space=1)

        if meta["title"]:
            p_t = self.doc.add_paragraph()
            p_t.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_t.paragraph_format.space_before = Pt(2)
            p_t.paragraph_format.space_after = Pt(4)
            p_t.paragraph_format.line_spacing = 1.12
            p_t.paragraph_format.keep_with_next = True
            self._render_inline(p_t, meta["title"], size_pt=17.5, color=COLOR_NAVY_DARK, base_bold=True)

        if meta["subtitle"]:
            p_st = self.doc.add_paragraph()
            p_st.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_st.paragraph_format.space_before = Pt(0)
            p_st.paragraph_format.space_after = Pt(9)
            p_st.paragraph_format.line_spacing = 1.12
            p_st.paragraph_format.left_indent = Inches(0.25)
            p_st.paragraph_format.right_indent = Inches(0.25)
            p_st.paragraph_format.keep_with_next = True
            self._render_inline(p_st, meta["subtitle"], size_pt=10.6, color=COLOR_SLATE, base_italic=True)

        # Render metadata lines cleanly centered
        for idx, mline in enumerate(raw_meta_lines):
            # Capture author / date clues for core.xml & running headers
            plain = re.sub(r"[*_`]", "", mline)
            if idx == 0 or plain.lower().startswith("author"):
                meta["author"] = plain
            if any(k in plain.lower() for k in ("december", "2026", "version", "v4")):
                meta["version_date"] = plain
            p_m = self.doc.add_paragraph()
            p_m.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_m.paragraph_format.space_before = Pt(0.5)
            p_m.paragraph_format.space_after = Pt(2.0 if idx < len(raw_meta_lines) - 1 else 6)
            p_m.paragraph_format.line_spacing = 1.12
            is_author_line = (idx == 0 and "author" not in plain.lower() and "http" not in plain.lower() and len(plain) < 60)
            self._render_inline(
                p_m,
                mline,
                size_pt=10.2 if is_author_line else 8.4,
                color=COLOR_NAVY_DARK if is_author_line else COLOR_MUTED,
                base_bold=is_author_line,
                code_size_offset=-0.5,
            )

        self._add_horizontal_rule()
        if frontmatter_callouts:
            self._add_callout_box(frontmatter_callouts, kind="amber")
        return i, meta

    @staticmethod
    def _is_table_sep(line: str) -> bool:
        s = line.strip()
        if not ("|" in s and "-" in s):
            return False
        cells = [c.strip() for c in s.strip("|").split("|")]
        return all(re.match(r"^:?-{2,}:?$", c) for c in cells if c != "")

    @staticmethod
    def _split_table_row(line: str) -> List[str]:
        s = line.strip()
        if s.startswith("|"):
            s = s[1:]
        if s.endswith("|"):
            s = s[:-1]
        # Split on '|' that is NOT escaped as \| and NOT inside $...$ math (e.g. \mid or |x|)
        cells: List[str] = []
        buf: List[str] = []
        in_math = False
        in_code = False
        i = 0
        n = len(s)
        while i < n:
            ch = s[i]
            if ch == "\\" and i + 1 < n and s[i + 1] == "|":
                buf.append("|")
                i += 2
                continue
            if ch == "`" and not in_math:
                in_code = not in_code
            elif ch == "$" and not in_code and (i == 0 or s[i - 1] != "\\"):
                in_math = not in_math
            if ch == "|" and not in_math and not in_code:
                cells.append("".join(buf).strip())
                buf = []
                i += 1
                continue
            buf.append(ch)
            i += 1
        cells.append("".join(buf).strip())
        return cells

    @staticmethod
    def _parse_alignments(sep_line: str) -> List[str]:
        cells = [c.strip() for c in sep_line.strip().strip("|").split("|")]
        aligns = []
        for c in cells:
            if c.startswith(":") and c.endswith(":"):
                aligns.append("center")
            elif c.endswith(":"):
                aligns.append("right")
            else:
                aligns.append("left")
        return aligns

    def build(self) -> Dict[str, int]:
        raw_text = self.md_path.read_text(encoding="utf-8").replace("\u200b", "")
        lines = raw_text.splitlines()
        i, meta = self._parse_frontmatter(lines)

        # Configure running header/footer & core XML metadata
        title_clean = re.sub(r"[*_`]", "", meta["title"]).strip() or "How Much of Recursive Self-Improvement Survives Fresh Evaluation?"
        short_title = title_clean if len(title_clean) <= 68 else title_clean[:65].rstrip() + "…"
        author_clean = re.sub(r"^Author:\s*", "", meta["author"], flags=re.IGNORECASE).strip() or "Independent Researcher"
        # Trim parenthetical email/ORCID for running footer
        author_short = author_clean.split(",")[0].split("|")[0].split("·")[0].strip()
        if len(author_short) > 48:
            author_short = author_short[:45].rstrip() + "…"
        version_label = "Preprint v4 · December 2026"
        self._setup_headers_footers(short_title, version_label, f"{author_short} · RSI Fresh-Eval Audit (v4)")
        self._populate_core_properties(
            title=title_clean,
            subject=re.sub(r"[*_`]", "", meta["subtitle"]).strip() or "Audit Methodology, Simulation Study, and Evidence Synthesis for Recursive Self-Improvement",
            author=author_short,
            keywords="recursive self-improvement, RSI, fresh evaluation, adaptive data analysis, benchmark contamination, audit harness, winner's curse, Monte Carlo simulation",
        )

        in_abstract = False
        abstract_lines: List[str] = []
        in_references = False
        n = len(lines)

        while i < n:
            raw = lines[i]
            s = raw.strip()

            # Blank line
            if not s:
                if in_abstract and abstract_lines:
                    abstract_lines.append("")
                i += 1
                continue

            # Fenced code block ```...```
            if s.startswith("```"):
                i += 1
                code_lines: List[str] = []
                while i < n and not lines[i].strip().startswith("```"):
                    code_lines.append(lines[i])
                    i += 1
                if i < n:
                    i += 1  # consume closing ```
                self._add_code_block(code_lines)
                continue

            # Display math block $$...$$ (single line or multi-line)
            if s.startswith("$$"):
                if s.endswith("$$") and len(s) > 4:
                    tex = s[2:-2].strip()
                    i += 1
                else:
                    buf = [s[2:]]
                    i += 1
                    while i < n:
                        cur = lines[i]
                        if "$$" in cur:
                            pos = cur.find("$$")
                            buf.append(cur[:pos])
                            i += 1
                            break
                        buf.append(cur)
                        i += 1
                    tex = "\n".join(buf).strip()
                self._add_display_equation(tex)
                continue

            # Horizontal rule
            if re.match(r"^([-*_])\1{2,}\s*$", s):
                if in_abstract:
                    cleaned = [ln for ln in abstract_lines if ln != ""]
                    if cleaned:
                        self._add_callout_box(cleaned, kind="abstract", title="Abstract")
                    abstract_lines.clear()
                    in_abstract = False
                else:
                    self._add_horizontal_rule()
                i += 1
                continue

            # Headings
            if s.startswith("## "):
                if in_abstract:
                    cleaned = [ln for ln in abstract_lines if ln != ""]
                    if cleaned:
                        self._add_callout_box(cleaned, kind="abstract", title="Abstract")
                    abstract_lines.clear()
                    in_abstract = False
                htext = s[3:].strip()
                if htext.lower() == "abstract":
                    in_abstract = True
                    i += 1
                    continue
                in_references = ("references" in htext.lower() or "bibliography" in htext.lower())
                self._add_heading(2, htext)
                i += 1
                continue

            if s.startswith("### "):
                if in_abstract:
                    cleaned = [ln for ln in abstract_lines if ln != ""]
                    if cleaned:
                        self._add_callout_box(cleaned, kind="abstract", title="Abstract")
                    abstract_lines.clear()
                    in_abstract = False
                self._add_heading(3, s[4:].strip())
                i += 1
                continue

            if s.startswith("#### "):
                self._add_heading(4, s[5:].strip())
                i += 1
                continue

            # Abstract body collection
            if in_abstract:
                abstract_lines.append(s)
                i += 1
                continue

            # Figure ![alt](path) + optional italic caption line right after
            m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", s)
            if m_img:
                alt_text, rel_path = m_img.group(1), m_img.group(2).strip()
                cap_override = None
                # Look ahead (skipping at most 1 blank line) for *Figure N. ...* or Figure N. ...
                j = i + 1
                while j < n and not lines[j].strip():
                    j += 1
                if j < n:
                    nxt = lines[j].strip()
                    if re.match(r"^\*{0,2}Figure\s+\d+", nxt, re.IGNORECASE):
                        # Strip wrapping *...* if present
                        if nxt.startswith("*") and nxt.endswith("*") and not nxt.startswith("**"):
                            cap_override = nxt[1:-1].strip()
                        else:
                            cap_override = nxt
                        i = j + 1
                    else:
                        i += 1
                else:
                    i += 1
                self._add_figure(alt_text, rel_path, caption_override=cap_override)
                continue

            # Markdown table
            if "|" in s and i + 1 < n and self._is_table_sep(lines[i + 1]):
                header = self._split_table_row(s)
                aligns = self._parse_alignments(lines[i + 1])
                i += 2
                rows: List[List[str]] = []
                while i < n and lines[i].strip() and "|" in lines[i]:
                    rows.append(self._split_table_row(lines[i]))
                    i += 1
                self._add_table(header, aligns, rows)
                continue

            # Blockquote / Callout > ...
            if s.startswith(">"):
                q_lines: List[str] = []
                while i < n and lines[i].strip().startswith(">"):
                    q_lines.append(lines[i].strip()[1:].lstrip())
                    i += 1
                # Detect [!NOTE] / [!IMPORTANT] / [!WARNING] / [!TIP] / Key Finding
                callout_kind = "amber"
                callout_title = None
                if q_lines:
                    m_alert = re.match(r"^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*(.*)$", q_lines[0], re.IGNORECASE)
                    if m_alert:
                        atype = m_alert.group(1).upper()
                        callout_kind = "info" if atype in ("NOTE", "TIP") else "amber"
                        callout_title = atype.title()
                        rest = m_alert.group(2).strip()
                        q_lines = ([rest] if rest else []) + q_lines[1:]
                    elif re.match(r"^\*\*(Key Finding|Note|Takeaway|Scope Note|Epistemic)", q_lines[0], re.IGNORECASE):
                        callout_kind = "info"
                # Join non-empty paragraphs
                cleaned_q = [ln for ln in q_lines if ln]
                if cleaned_q:
                    self._add_callout_box(cleaned_q, kind=callout_kind, title=callout_title)
                continue

            # Bullet list item
            m_ul = re.match(r"^(\s*)([-*+])\s+(.*)$", raw)
            if m_ul:
                indent_spaces = len(m_ul.group(1).expandtabs(4))
                level = min(2, indent_spaces // 2)
                item_text = m_ul.group(3).strip()
                p = self.doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                left_in = 0.26 + 0.20 * level
                p.paragraph_format.left_indent = Inches(left_in)
                p.paragraph_format.first_line_indent = Inches(-0.14)
                p.paragraph_format.space_before = Pt(0.5)
                p.paragraph_format.space_after = Pt(2.4)
                p.paragraph_format.line_spacing = LINE_SPACING
                bullet_char = "•" if level == 0 else ("◦" if level == 1 else "▪")
                rb = p.add_run(f"{bullet_char}\t")
                set_run_font(rb, font_name=BODY_FONT, size_pt=BODY_SIZE_PT, color=COLOR_NAVY if level == 0 else COLOR_SLATE, bold=(level == 0))
                p.paragraph_format.tab_stops.add_tab_stop(Inches(left_in), WD_ALIGN_PARAGRAPH.LEFT)
                self._render_inline(p, item_text, size_pt=BODY_SIZE_PT, color=COLOR_BODY)
                i += 1
                continue

            # Numbered list item
            m_ol = re.match(r"^(\s*)(\d+)\.\s+(.*)$", raw)
            if m_ol and not in_references:
                indent_spaces = len(m_ol.group(1).expandtabs(4))
                level = min(2, indent_spaces // 2)
                num_str = m_ol.group(2)
                item_text = m_ol.group(3).strip()
                p = self.doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                left_in = 0.30 + 0.20 * level
                p.paragraph_format.left_indent = Inches(left_in)
                p.paragraph_format.first_line_indent = Inches(-0.19)
                p.paragraph_format.space_before = Pt(0.5)
                p.paragraph_format.space_after = Pt(2.4)
                p.paragraph_format.line_spacing = LINE_SPACING
                rn = p.add_run(f"{num_str}.\t")
                set_run_font(rn, font_name=BODY_FONT, size_pt=BODY_SIZE_PT, color=COLOR_NAVY, bold=True)
                p.paragraph_format.tab_stops.add_tab_stop(Inches(left_in), WD_ALIGN_PARAGRAPH.LEFT)
                self._render_inline(p, item_text, size_pt=BODY_SIZE_PT, color=COLOR_BODY)
                i += 1
                continue

            # Table caption detection (keep_with_next!) — require bold **Table ... or Table X [—:.]
            is_table_caption = bool(
                re.match(r"^\*\*Table\s+[A-Z0-9]+(?:\.[A-Z0-9]+)?\b", s)
                or re.match(r"^Table\s+[A-Z0-9]+(?:\.[A-Z0-9]+)?\s*[—:\.]", s)
            )
            is_fig_caption_standalone = bool(re.match(r"^\*{0,2}Figure\s+\d+\s*[—:\.]", s))

            # Collect consecutive prose lines belonging to same paragraph
            para_lines = [s]
            i += 1
            while i < n:
                nxt = lines[i].strip()
                if (
                    not nxt
                    or nxt.startswith(("#", "$$", "```", ">", "!["))
                    or re.match(r"^([-*_])\1{2,}\s*$", nxt)
                    or re.match(r"^(\s*)([-*+]|\d+\.)\s+", lines[i])
                    or ("|" in nxt and i + 1 < n and self._is_table_sep(lines[i + 1]))
                ):
                    break
                if in_references and re.match(r"^(\[\d+\]|\d+\.\s+|[A-Z][A-Za-zÀ-ÿ'\-]+,)", nxt):
                    break
                para_lines.append(nxt)
                i += 1

            full_para = " ".join(para_lines)
            p = self.doc.add_paragraph()

            if is_table_caption:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.space_before = Pt(8.5)
                p.paragraph_format.space_after = Pt(3.0)
                p.paragraph_format.keep_with_next = True
                p.paragraph_format.line_spacing = 1.08
                cap_body = full_para.strip()
                outer_bold = False
                if cap_body.startswith("**") and cap_body.endswith("**") and cap_body.count("**") == 2:
                    cap_body = cap_body[2:-2].strip()
                    outer_bold = True
                m_tc = re.match(r"^(\*{0,2}Table\s+[A-Z0-9]+(?:\.[A-Z0-9]+)?\.?\*{0,2}\s*[—:\.]?\s*)(.*)$", cap_body)
                if m_tc:
                    lead = m_tc.group(1).replace("**", "").replace("*", "")
                    rl = p.add_run(lead)
                    set_run_font(rl, font_name=BODY_FONT, size_pt=8.9, color=COLOR_NAVY, bold=True)
                    self._render_inline(p, m_tc.group(2), size_pt=8.9, color=COLOR_SLATE, base_bold=outer_bold)
                else:
                    self._render_inline(p, cap_body, size_pt=8.9, color=COLOR_SLATE, base_bold=outer_bold)
            elif is_fig_caption_standalone:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.space_after = Pt(7)
                self._render_inline(p, full_para, size_pt=8.4, color=COLOR_SLATE, base_italic=True)
            elif in_references and re.match(r"^\s*(\[\d+\]|\d+\.)", full_para):
                # Reference entry with hanging indent, left-aligned (avoids URL stretch!)
                self.stats["references"] += 1
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.left_indent = Inches(0.28)
                p.paragraph_format.first_line_indent = Inches(-0.28)
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(3.2)
                p.paragraph_format.line_spacing = 1.08
                self._render_inline(p, full_para, size_pt=8.6, color=COLOR_BODY, code_size_offset=-0.8)
            elif in_references:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(4.0)
                p.paragraph_format.line_spacing = 1.08
                self._render_inline(p, full_para, size_pt=8.8, color=COLOR_SLATE)
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(4.5)
                p.paragraph_format.line_spacing = LINE_SPACING
                self._render_inline(p, full_para, size_pt=BODY_SIZE_PT, color=COLOR_BODY)

        # Flush abstract if file ended unexpectedly
        if in_abstract and abstract_lines:
            cleaned = [ln for ln in abstract_lines if ln != ""]
            if cleaned:
                self._add_callout_box(cleaned, kind="abstract", title="Abstract")

        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(str(self.out_path))
        return self.stats


# ---------------------------------------------------------------------------
# Automated Forensic XML / OMML QA Verification
# ---------------------------------------------------------------------------

def verify_docx(docx_path: Path) -> Tuple[bool, List[str]]:
    report: List[str] = []
    ok = True
    size_bytes = docx_path.stat().st_size
    report.append(f"DOCX size: {size_bytes:,} bytes ({size_bytes / 1024:.1f} KB)")

    with zipfile.ZipFile(docx_path, "r") as zf:
        names = zf.namelist()
        # 1. XML well-formedness for every .xml / .rels file
        xml_files = [n for n in names if n.endswith((".xml", ".rels"))]
        bad_xml = []
        for xf in xml_files:
            try:
                ET.fromstring(zf.read(xf))
            except Exception as exc:
                bad_xml.append(f"{xf}: {exc}")
        if bad_xml:
            ok = False
            report.append(f"FAIL XML well-formedness: {bad_xml}")
        else:
            report.append(f"PASS XML well-formedness: {len(xml_files)}/{len(xml_files)} files valid")

        # 2. Parse word/document.xml with lxml for counts & leaks
        doc_xml = zf.read("word/document.xml")
        root = etree.fromstring(doc_xml)
        ns = {"m": M_NS, "w": W_NS}

        n_omath = len(root.findall(".//m:oMath", ns))
        n_omath_para = len(root.findall(".//m:oMathPara", ns))
        n_frac = len(root.findall(".//m:f", ns))
        n_rad = len(root.findall(".//m:rad", ns))
        n_sub = len(root.findall(".//m:sSub", ns))
        n_sup = len(root.findall(".//m:sSup", ns))
        n_subsup = len(root.findall(".//m:sSubSup", ns))
        n_nary = len(root.findall(".//m:nary", ns))
        n_acc = len(root.findall(".//m:acc", ns))
        n_delim = len(root.findall(".//m:d", ns))
        n_mat = len(root.findall(".//m:m", ns))
        n_limlow = len(root.findall(".//m:limLow", ns))
        n_tables = len(root.findall(".//w:tbl", ns))
        n_tbl_header = len(root.findall(".//w:tblHeader", ns))
        n_cant_split = len(root.findall(".//w:cantSplit", ns))
        n_keep_next = len(root.findall(".//w:keepNext", ns))
        n_hyperlinks = len(root.findall(".//w:hyperlink", ns))
        media_files = sorted([n for n in names if n.startswith("word/media/")])

        report.append(
            f"OMML nodes: <m:oMath>={n_omath}, <m:oMathPara>={n_omath_para} "
            f"(f={n_frac}, rad={n_rad}, sSub={n_sub}, sSup={n_sup}, sSubSup={n_subsup}, "
            f"nary={n_nary}, acc={n_acc}, d={n_delim}, m={n_mat}, limLow={n_limlow})"
        )
        report.append(
            f"Layout XML: <w:tbl>={n_tables}, <w:tblHeader>={n_tbl_header}, "
            f"<w:cantSplit>={n_cant_split}, <w:keepNext>={n_keep_next}, "
            f"<w:hyperlink>={n_hyperlinks}, media={len(media_files)} {media_files}"
        )

        # 3. Text leak checks across ALL <w:t> and <m:t> nodes
        wt_texts = [t.text or "" for t in root.findall(".//w:t", ns)]
        mt_texts = [t.text or "" for t in root.findall(".//m:t", ns)]
        all_text = "\n".join(wt_texts + mt_texts)

        zwsp_count = all_text.count("\u200b")
        leak_patterns = {
            r"\\frac\b": "raw \\frac",
            r"\\sqrt\b": "raw \\sqrt",
            r"\\tag\b": "raw \\tag",
            r"\$\$": "raw $$",
            r"\*\*": "raw **",
            r"\\mathbb\b": "raw \\mathbb",
            r"\\mathcal\b": "raw \\mathcal",
            r"\\begin\{aligned\}": "raw \\begin{aligned}",
            r"\\end\{aligned\}": "raw \\end{aligned}",
            r"\\text\{": "raw \\text{",
            r"\$\d+(?:[.,]\d+)?(?:/[A-Za-z0-9]+)?\$": "unparsed $num$ math",
        }
        leaks = {}
        for pat, label in leak_patterns.items():
            hits = re.findall(pat, all_text)
            if hits:
                leaks[label] = len(hits)

        if zwsp_count == 0:
            report.append("PASS U+200B count: 0")
        else:
            ok = False
            report.append(f"FAIL U+200B count: {zwsp_count}")

        if not leaks:
            report.append("PASS Raw LaTeX/Markdown leaks: 0")
        else:
            ok = False
            report.append(f"FAIL Raw LaTeX/Markdown leaks: {leaks}")

        # 4. Check header/footer PAGE and NUMPAGES fields
        hf_text = ""
        for n in names:
            if n.startswith(("word/header", "word/footer")) and n.endswith(".xml"):
                hf_text += zf.read(n).decode("utf-8", errors="ignore")
        has_page = " PAGE " in hf_text
        has_numpages = " NUMPAGES " in hf_text
        report.append(f"Header/Footer dynamic fields: PAGE={has_page}, NUMPAGES={has_numpages}")
        if not (has_page and has_numpages):
            ok = False

        # 5. Check docProps/core.xml
        if "docProps/core.xml" in names:
            core = zf.read("docProps/core.xml").decode("utf-8", errors="ignore")
            has_title = "<dc:title>" in core and "</dc:title>" in core
            has_creator = "<dc:creator>" in core and "</dc:creator>" in core
            report.append(f"core.xml populated: title={has_title}, creator={has_creator}")
        else:
            ok = False
            report.append("FAIL docProps/core.xml missing")

        # 6. StarMath / LibreOffice OMML safety checks
        orphan_ops = 0
        for om in root.findall(".//m:oMath", ns):
            mt_all = "".join(t.text or "" for t in om.findall(".//m:t", ns)).strip()
            if mt_all and mt_all[0] in ("=", ">", "<"):
                orphan_ops += 1
        sub_int_hits = 0
        for sub_el in root.findall(".//m:sub", ns):
            st = "".join(t.text or "" for t in sub_el.findall(".//m:t", ns)).strip()
            if st == "int":
                sub_int_hits += 1
        if orphan_ops == 0 and sub_int_hits == 0:
            report.append("PASS StarMath OMML safety: orphan_leading_ops=0, bare_sub_int=0")
        else:
            ok = False
            report.append(f"FAIL StarMath OMML safety: orphan_leading_ops={orphan_ops}, bare_sub_int={sub_int_hits}")

        # 7. Optional headless LibreOffice PDF visual-regression gate
        import shutil, subprocess, tempfile
        lo_bin = shutil.which("libreoffice") or shutil.which("soffice")
        pt_bin = shutil.which("pdftotext")
        if lo_bin and pt_bin:
            with tempfile.TemporaryDirectory() as td:
                subprocess.run(
                    [lo_bin, "--headless", "--convert-to", "pdf", "--outdir", td, str(docx_path)],
                    check=True,
                    env={**os.environ, "HOME": "/tmp"},
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                pdf_p = Path(td) / (docx_path.stem + ".pdf")
                txt_out = subprocess.check_output([pt_bin, str(pdf_p), "-"], text=True, errors="replace")
                bad_inv_q = txt_out.count("¿")
                bad_int = txt_out.count("∫")
                if bad_inv_q == 0 and bad_int == 0:
                    report.append("PASS LibreOffice PDF visual-regression: ¿=0, ∫=0")
                else:
                    ok = False
                    report.append(f"FAIL LibreOffice PDF visual-regression: ¿={bad_inv_q}, ∫={bad_int}")
        else:
            report.append("SKIP LibreOffice PDF visual-regression (libreoffice/pdftotext not installed in VM)")

    return ok, report


def main() -> int:
    md_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_INPUT_MD
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUTPUT_DOCX
    if not md_path.exists():
        print(f"ERROR: Input markdown not found: {md_path}", file=sys.stderr)
        return 1

    builder = DocxPaperBuilder(md_path, out_path)
    stats = builder.build()
    print("=== Build Stats ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    if builder.omml_warnings:
        print(f"=== OMML Warnings ({len(builder.omml_warnings)}) ===")
        for w in builder.omml_warnings[:30]:
            print(f"  - {w}")
    else:
        print("=== OMML Warnings: 0 ===")

    ok, report = verify_docx(out_path)
    print("=== Forensic DOCX Verification ===")
    for line in report:
        print(f"  {line}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
