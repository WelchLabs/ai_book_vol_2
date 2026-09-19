"""Render chapter notebooks to book-styled SVG, plus extracted output images.

Everything is laid out with explicit coordinates in SVG user units, so a
rendered section drops straight into the book layout. Design notes:

  * text is measured, wrapped, and never allowed to run past the page width
  * whitespace is preserved (`xml:space` + non-breaking spaces), so code and
    repr output keep their indentation in every renderer
  * fonts are declared as stacks, so a machine without Menlo still gets a
    monospace face instead of silently falling back to a proportional one
  * colors come from the Volume II palette below, not from a Pygments theme
  * LaTeX is typeset by matplotlib's mathtext and drawn as outlines, so an
    equation looks the same everywhere and needs no math font installed

CLI:

    python tools/converter.py --out-dir build            # every chapter
    python tools/converter.py --notebook path/to/nb.ipynb --out-dir build
"""

import argparse
import base64
import io
import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from pygments.lexers import PythonLexer, TextLexer, get_lexer_by_name
from pygments.token import Token
from pygments.util import ClassNotFound

try:
    from PIL import Image
except ImportError:  # image sizing falls back to declared/default dimensions
    Image = None


# --------------------------------------------------------------------------
# Palette (Guide to AI Vol II colors)
# --------------------------------------------------------------------------

CHILL_BROWN = '#948979'
CHILL_BROWN_DARK = '#6B6456'
GOLD_BROWN = '#5C4F35'
DARK_BROWN = '#4A453A'
FRESH_TAN = '#CAC4BC'
PALE_TAN = '#EFE5D1'
POSTER_RED = '#ED1C24'
POSTER_AQUA = '#033235'
SLATE = '#3D5C6F'
YELLOW = '#FFD35A'
YELLOW_DARK = '#CCAD55'
BLUE = '#223F99'
GREEN = '#00A14B'
PURPLE = '#5C4C99'
LIGHT_PURPLE = '#9F91C5'
DEEP_PURPLE = '#794391'
LEAF_GREEN = '#419C52'
ORANGE = '#dd6e30'
BRICK = '#d73b2f'
SKY = '#2aa4dd'
PINK = '#ed3a95'
WHITE = '#ffffff'

PAGE_BG = WHITE
# PALE_TAN at full strength reads as a block of color next to the page; lifted
# most of the way to white it still separates input from prose without shouting.
PALE_TAN_LIGHT = '#F8F3EA'
CODE_BG = PALE_TAN_LIGHT
CODE_BORDER = CHILL_BROWN
# Jupyter tells input from output by prompt color: In is blue, Out is red.
# Same convention, drawn in Vol II blue and brick rather than Jupyter's own.
PROMPT_IN_COLOR = BLUE
PROMPT_OUT_COLOR = BRICK
BODY_COLOR = DARK_BROWN
RULE_COLOR = FRESH_TAN

# Syntax colors, keyed by Pygments token type. Lookups walk up the token
# hierarchy, so listing a parent covers all of its children.
TOKEN_STYLES = {
    Token: (DARK_BROWN, False, False),
    Token.Text: (DARK_BROWN, False, False),
    Token.Whitespace: (DARK_BROWN, False, False),
    Token.Error: (BRICK, False, False),
    Token.Comment: (CHILL_BROWN, False, True),
    Token.Comment.Preproc: (DEEP_PURPLE, False, False),
    Token.Keyword: (PURPLE, False, False),
    Token.Keyword.Constant: (DEEP_PURPLE, False, False),
    Token.Keyword.Namespace: (PURPLE, False, False),
    Token.Operator: (CHILL_BROWN_DARK, False, False),
    Token.Operator.Word: (PURPLE, False, False),
    Token.Punctuation: (CHILL_BROWN_DARK, False, False),
    Token.Name: (DARK_BROWN, False, False),
    Token.Name.Builtin: (SLATE, False, False),
    Token.Name.Builtin.Pseudo: (SLATE, False, True),
    Token.Name.Function: (BLUE, False, False),
    Token.Name.Function.Magic: (BLUE, False, False),
    Token.Name.Class: (POSTER_AQUA, True, False),
    Token.Name.Decorator: (DEEP_PURPLE, False, False),
    Token.Name.Namespace: (BLUE, False, False),
    Token.Name.Exception: (BRICK, False, False),
    Token.Name.Constant: (DEEP_PURPLE, False, False),
    Token.Literal.String: (LEAF_GREEN, False, False),
    Token.Literal.String.Doc: (LEAF_GREEN, False, True),
    Token.Literal.String.Interpol: (GOLD_BROWN, False, False),
    Token.Literal.String.Escape: (GREEN, False, False),
    Token.Literal.Number: (ORANGE, False, False),
    Token.Generic.Emph: (DARK_BROWN, False, True),
    Token.Generic.Strong: (DARK_BROWN, True, False),
}
MAGIC_COLOR = DEEP_PURPLE      # %matplotlib, !pip install, ...
STDERR_COLOR = '#8a5a4a'       # warnings: readable, not alarm-red
TRACEBACK_COLOR = BRICK
# Jupyter tints the whole stderr/traceback block rather than only its text.
STDERR_BG = BRICK
STDERR_BG_OPACITY = 0.07

# --------------------------------------------------------------------------
# Typography / layout
# --------------------------------------------------------------------------

MONO_FONT = "Menlo, 'DejaVu Sans Mono', Consolas, 'Courier New', monospace"
SANS_FONT = "'Helvetica Neue', Helvetica, Arial, sans-serif"
MATH_FONT = "'STIX Two Math', 'Latin Modern Math', Georgia, 'Times New Roman', serif"

MONO_ADVANCE = 0.6             # Menlo advance width, in em
PAGE_WIDTH = 900
PAGE_MARGIN = 24
PROMPT_GUTTER = 78             # space reserved for "In [12]:"
CODE_FONT_SIZE = 12
OUTPUT_FONT_SIZE = 11
MARKDOWN_FONT_SIZE = 12.5
CODE_LINE_HEIGHT = 1.45
OUTPUT_LINE_HEIGHT = 1.42
TEXT_LINE_HEIGHT = 1.55
CODE_PAD_X = 12
CODE_PAD_Y = 9
CELL_SPACING = 18
BLOCK_SPACING = 9
MAX_OUTPUT_LINES = 60          # per output; longer output is elided
MAX_IMAGE_HEIGHT = 900

XML_SPACE = '{http://www.w3.org/XML/1998/namespace}space'
NBSP = ' '
SVG_NS = 'http://www.w3.org/2000/svg'
XLINK_NS = 'http://www.w3.org/1999/xlink'

ANSI_RE = re.compile(r'\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)')

# matplotlib/IPython repr noise that adds nothing next to the figure itself
REPR_NOISE_RE = re.compile(
    r'^(?:\[?<(?:Figure size [^>]*|matplotlib\.[^>]*|[\w.]+ object at 0x[0-9a-fA-F]+)>\]?'
    r'|Text\(.*\)'
    r'|\[?<[\w.]+\.[\w.]+ (?:object )?at 0x[0-9a-fA-F]+>\]?)$'
)

# Helvetica advance widths (per 1000 em) for proportional text measurement.
_HELVETICA_WIDTHS = {
    ' ': 278, '!': 278, '"': 355, '#': 556, '$': 556, '%': 889, '&': 667, "'": 191,
    '(': 333, ')': 333, '*': 389, '+': 584, ',': 278, '-': 333, '.': 278, '/': 278,
    ':': 278, ';': 278, '<': 584, '=': 584, '>': 584, '?': 556, '@': 1015,
    '[': 278, '\\': 278, ']': 278, '^': 469, '_': 556, '`': 333,
    '{': 334, '|': 260, '}': 334, '~': 584,
}
_HELVETICA_WIDTHS.update({c: 556 for c in '0123456789'})
_HELVETICA_WIDTHS.update(dict(zip(
    'ABCDEFGHIJKLMNOPQRSTUVWXYZ',
    [667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833,
     722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611])))
_HELVETICA_WIDTHS.update(dict(zip(
    'abcdefghijklmnopqrstuvwxyz',
    [556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833,
     556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500])))


WRAP_EPSILON = 0.5   # sub-pixel slack, so rounding never forces a break


class Run:
    """A styled span of text on one line."""

    __slots__ = ('text', 'fill', 'bold', 'italic', 'font', 'size', 'chip', 'math')

    def __init__(self, text, fill=None, bold=False, italic=False, font=None,
                 size=None, chip=False, math=None):
        self.text = text
        self.fill = fill
        self.bold = bold
        self.italic = italic
        self.font = font
        self.size = size
        self.chip = chip
        # A MathArt when this run is a typeset equation. `text` then holds the
        # unicode fallback, which is what wrapping counts words with.
        self.math = math

    def copy(self, text):
        return Run(text, self.fill, self.bold, self.italic, self.font, self.size,
                   self.chip, self.math)

    def __repr__(self):  # pragma: no cover - debugging aid
        return f'Run({self.text!r}, {self.fill})'


# --------------------------------------------------------------------------
# Measurement + wrapping
# --------------------------------------------------------------------------

def mono_width(text, font_size):
    return len(text) * font_size * MONO_ADVANCE


def sans_width(text, font_size, bold=False):
    total = 0
    for ch in text:
        total += _HELVETICA_WIDTHS.get(ch, 600)
    width = total / 1000.0 * font_size
    return width * 1.04 if bold else width


def run_width(run, default_size, default_mono=False):
    size = run.size or default_size
    if run.math is not None:
        return math_metrics(run.math, size * MATH_INLINE_SCALE)[0]
    if run.font == MONO_FONT or (run.font is None and default_mono):
        return mono_width(run.text, size)
    return sans_width(run.text, size, run.bold)


def _split_run(run, text_a, text_b):
    return run.copy(text_a), run.copy(text_b)


def wrap_runs(runs, max_width, default_size, default_mono=False, hanging_indent=0.0):
    """Greedy word wrap over styled runs. Returns [(indent, [Run, ...]), ...]."""
    lines = []
    current = []
    used = 0.0
    indent = 0.0
    budget = max_width

    def flush():
        nonlocal current, used, indent, budget
        lines.append((indent, current))
        current = []
        used = 0.0
        indent = hanging_indent
        budget = max(max_width - hanging_indent, max_width * 0.4)

    for run in runs:
        # split into words while keeping the spaces that follow them; an
        # equation is a single word, since there is nowhere sane to break it
        pieces = [run.text] if run.math is not None else re.findall(r'\S+\s*|\s+', run.text)
        for piece in pieces:
            w = run_width(run.copy(piece), default_size, default_mono)
            if used + w > budget + WRAP_EPSILON and current:
                # trailing space on a broken line is free, drop it
                stripped = piece.rstrip()
                if stripped:
                    flush()
                    piece_run = run.copy(piece)
                    w = run_width(piece_run, default_size, default_mono)
                else:
                    continue
            if w > budget + WRAP_EPSILON and not current and run.math is None:
                # single token wider than the line: hard-break it
                text = piece
                while text:
                    per_char = run_width(run.copy(text), default_size, default_mono) / max(len(text), 1)
                    take = max(int((budget - used) / max(per_char, 0.01)), 1)
                    head, text = text[:take], text[take:]
                    current.append(run.copy(head))
                    used += run_width(run.copy(head), default_size, default_mono)
                    if text:
                        flush()
                continue
            current.append(run.copy(piece))
            used += w
    lines.append((indent, current))
    return [(ind, rs) for ind, rs in lines if rs or len(lines) == 1]


def wrap_code_lines(lines, max_chars):
    """Wrap lexed code lines to `max_chars`, marking continuations.

    Returns [(runs, is_continuation), ...].
    """
    out = []
    for runs in lines:
        text = ''.join(r.text for r in runs)
        if len(text) <= max_chars:
            out.append((runs, False))
            continue
        indent = len(text) - len(text.lstrip(' '))
        pad = min(indent + 4, max(max_chars - 20, 0))
        first = True
        pending = list(runs)
        while pending:
            budget = max_chars if first else max(max_chars - pad, 20)
            line, rest, used = [], [], 0
            for run in pending:
                if used >= budget:
                    rest.append(run)
                    continue
                room = budget - used
                if len(run.text) <= room:
                    line.append(run)
                    used += len(run.text)
                else:
                    head, tail = _split_run(run, run.text[:room], run.text[room:])
                    line.append(head)
                    used = budget
                    if tail.text:
                        rest.append(tail)
            if not first and pad:
                line.insert(0, Run(' ' * pad, DARK_BROWN))
            out.append((line, not first))
            first = False
            pending = rest
    return out


# --------------------------------------------------------------------------
# SVG primitives
# --------------------------------------------------------------------------

def _el(parent, tag, **attrs):
    el = ET.SubElement(parent, tag) if parent is not None else ET.Element(tag)
    for key, value in attrs.items():
        if value is None:
            continue
        el.set(key.replace('__', ':').replace('_', '-'), str(value))
    return el


def add_rect(parent, x, y, width, height, fill, *, opacity=None, stroke=None,
             stroke_opacity=None, stroke_width=1, rx=None):
    return _el(parent, 'rect', x=round(x, 2), y=round(y, 2),
               width=round(max(width, 0), 2), height=round(max(height, 0), 2),
               fill=fill, fill_opacity=opacity, stroke=stroke,
               stroke_opacity=stroke_opacity,
               stroke_width=stroke_width if stroke else None, rx=rx)


def _tint_behind(group, x, y, width, height):
    """Put a tinted band under text already drawn into `group`, Jupyter-style."""
    rect = add_rect(group, x, y, width, height, STDERR_BG, opacity=STDERR_BG_OPACITY)
    group.remove(rect)
    group.insert(0, rect)
    return rect


def add_line(parent, x1, y1, x2, y2, stroke, width=1, opacity=None):
    return _el(parent, 'line', x1=round(x1, 2), y1=round(y1, 2),
               x2=round(x2, 2), y2=round(y2, 2), stroke=stroke,
               stroke_width=width, stroke_opacity=opacity)


def add_text_line(parent, x, y, runs, *, font=SANS_FONT, size=12, fill=BODY_COLOR,
                  mono=False, anchor=None, opacity=None):
    """Draw one line of text made of styled runs. Whitespace is preserved."""
    if isinstance(runs, str):
        runs = [Run(runs)]
    runs = [r for r in runs if r.text or r.math is not None]
    if not runs:
        return None
    if any(r.math is not None for r in runs):
        # Equations are outlines, not glyphs, so the line has to be positioned
        # by hand rather than left to the renderer's own advance.
        return _add_line_with_math(parent, x, y, runs, font=font, size=size,
                                   fill=fill, mono=mono, anchor=anchor,
                                   opacity=opacity)
    base_font = MONO_FONT if mono else font
    text_el = _el(parent, 'text', x=round(x, 2), y=round(y, 2),
                  font_family=base_font, font_size=f'{size}px', fill=fill,
                  text_anchor=anchor, opacity=opacity)
    text_el.set(XML_SPACE, 'preserve')
    for run in runs:
        body = run.text.replace('\t', '    ')
        if mono or run.font == MONO_FONT:
            body = body.replace(' ', NBSP)
        tspan = _el(text_el, 'tspan')
        tspan.set(XML_SPACE, 'preserve')
        if run.fill:
            tspan.set('fill', run.fill)
        if run.bold:
            tspan.set('font-weight', 'bold')
        if run.italic:
            tspan.set('font-style', 'italic')
        if run.font and run.font != base_font:
            tspan.set('font-family', run.font)
        if run.size and run.size != size:
            tspan.set('font-size', f'{run.size}px')
        tspan.text = body
    return text_el


def _add_line_with_math(parent, x, y, runs, *, font, size, fill, mono, anchor, opacity):
    """Draw a line mixing text and typeset equations, advancing x by hand."""
    widths = [run_width(run, size, mono) for run in runs]
    if anchor == 'middle':
        x -= sum(widths) / 2
    elif anchor == 'end':
        x -= sum(widths)
    group = _el(parent, 'g', opacity=opacity)
    cursor = x
    batch = []

    def flush():
        nonlocal cursor, batch
        if batch:
            add_text_line(group, cursor, y, batch, font=font, size=size,
                          fill=fill, mono=mono)
            cursor += sum(run_width(run, size, mono) for run in batch)
            batch = []

    for run in runs:
        if run.math is None:
            batch.append(run)
            continue
        flush()
        cursor += add_math(group, run.math, cursor, y,
                           (run.size or size) * MATH_INLINE_SCALE, run.fill or fill)
    flush()
    return group


# --------------------------------------------------------------------------
# Notebook parsing
# --------------------------------------------------------------------------

def _joined(value):
    if isinstance(value, list):
        return ''.join(value)
    return value or ''


def clean_terminal_text(text):
    """Strip ANSI escapes and apply carriage returns, the way a terminal would."""
    text = ANSI_RE.sub('', text)
    text = text.replace('\r\n', '\n')
    lines = []
    for line in text.split('\n'):
        if '\r' in line:
            line = line.split('\r')[-1]
        lines.append(line.replace('\t', '    ').rstrip())
    return '\n'.join(lines)


def _is_repr_noise(text):
    return bool(REPR_NOISE_RE.match(text.strip()))


def extract_outputs(cell, keep_reprs=False):
    """Normalize a code cell's outputs into render items."""
    items = []
    for output in cell.get('outputs', []):
        otype = output.get('output_type')
        if otype == 'stream':
            text = clean_terminal_text(_joined(output.get('text', '')))
            if text.strip():
                items.append({
                    'kind': 'text',
                    'content': text.rstrip('\n'),
                    'stream': output.get('name', 'stdout'),
                })
            continue
        if otype == 'error':
            traceback = [clean_terminal_text(line) for line in output.get('traceback', [])]
            body = '\n'.join(traceback).strip()
            if not body:
                body = f"{output.get('ename', 'Error')}: {output.get('evalue', '')}".strip()
            items.append({'kind': 'error', 'content': body,
                          'execute_result': False})
            continue
        if otype not in ('display_data', 'execute_result'):
            continue

        data = output.get('data', {})
        is_result = otype == 'execute_result'
        # richest representation wins, exactly like the notebook front end
        if 'image/svg+xml' in data:
            items.append({'kind': 'image', 'format': 'svg',
                          'data': _joined(data['image/svg+xml']),
                          'execute_result': is_result})
        elif 'image/png' in data:
            items.append({'kind': 'image', 'format': 'png',
                          'data': re.sub(r'\s+', '', _joined(data['image/png'])),
                          'execute_result': is_result})
        elif 'image/jpeg' in data:
            items.append({'kind': 'image', 'format': 'jpeg',
                          'data': re.sub(r'\s+', '', _joined(data['image/jpeg'])),
                          'execute_result': is_result})
        elif 'text/plain' in data:
            text = clean_terminal_text(_joined(data['text/plain'])).rstrip('\n')
            if text.strip() and (keep_reprs or not _is_repr_noise(text)):
                items.append({'kind': 'text', 'content': text, 'stream': 'stdout',
                              'execute_result': is_result})
    return items


def cell_source(cell):
    source = cell.get('source')
    if source is None:
        source = cell.get('input', '')      # nbformat 3
    return _joined(source).strip('\n')


def notebook_lexer(notebook):
    language = (notebook.get('metadata', {})
                .get('kernelspec', {})
                .get('language')
                or notebook.get('metadata', {})
                .get('language_info', {})
                .get('name')
                or 'python')
    if language.lower().startswith('python'):
        return PythonLexer(stripnl=False, ensurenl=False)
    try:
        return get_lexer_by_name(language, stripnl=False, ensurenl=False)
    except ClassNotFound:
        return TextLexer(stripnl=False, ensurenl=False)


# --------------------------------------------------------------------------
# Code rendering
# --------------------------------------------------------------------------

def _token_style(ttype):
    while ttype is not None:
        if ttype in TOKEN_STYLES:
            return TOKEN_STYLES[ttype]
        ttype = ttype.parent
    return (DARK_BROWN, False, False)


def lex_code_lines(code, lexer):
    """Lex source into [[Run, ...], ...], one list per physical line."""
    lines = [[]]
    try:
        tokens = list(lexer.get_tokens(code))
    except Exception:  # a lexer blowing up must not lose the source
        tokens = [(Token.Text, code)]
    for ttype, value in tokens:
        fill, bold, italic = _token_style(ttype)
        parts = value.split('\n')
        for i, part in enumerate(parts):
            if i:
                lines.append([])
            if part:
                lines[-1].append(Run(part.replace('\t', '    '), fill, bold, italic))
    while len(lines) > 1 and not any(r.text.strip() for r in lines[-1]):
        lines.pop()
    # IPython magics and shell escapes are not Python; recolor whole line
    for runs in lines:
        text = ''.join(r.text for r in runs).lstrip()
        if text[:1] in ('%', '!') or text[:2] == '%%':
            for run in runs:
                run.fill = MAGIC_COLOR
                run.italic = False
    return lines


def render_code_block(parent, code, x, y, width, lexer, font_size=CODE_FONT_SIZE,
                      background=True):
    """Draw a code block. Returns its height."""
    lines = lex_code_lines(code, lexer)
    inner_width = width - 2 * CODE_PAD_X
    max_chars = max(int(inner_width / (font_size * MONO_ADVANCE)), 20)
    wrapped = wrap_code_lines(lines, max_chars)
    step = font_size * CODE_LINE_HEIGHT
    height = 2 * CODE_PAD_Y + (len(wrapped) - 1) * step + font_size * 1.2

    if background:
        # Jupyter's input cell is a flat, square-cornered, fully opaque box.
        add_rect(parent, x, y, width, height, CODE_BG,
                 stroke=CODE_BORDER, stroke_opacity=0.45)
    baseline = y + CODE_PAD_Y + font_size * 0.95
    for i, (runs, continuation) in enumerate(wrapped):
        line_y = baseline + i * step
        if continuation:
            add_text_line(parent, x + CODE_PAD_X - 8, line_y, [Run('↳', CHILL_BROWN)],
                          size=font_size * 0.8, mono=True, fill=CHILL_BROWN, opacity=0.7)
        add_text_line(parent, x + CODE_PAD_X, line_y, runs, size=font_size,
                      mono=True, fill=DARK_BROWN)
    return height


def render_output_text(parent, text, x, y, width, font_size=OUTPUT_FONT_SIZE,
                       color=BODY_COLOR, max_lines=MAX_OUTPUT_LINES):
    """Draw monospaced output text, preserving indentation. Returns height."""
    max_chars = max(int(width / (font_size * MONO_ADVANCE)), 20)
    source_lines = text.split('\n')
    elided = 0
    if max_lines and len(source_lines) > max_lines:
        head = max_lines * 2 // 3
        tail = max_lines - head
        elided = len(source_lines) - max_lines
        source_lines = source_lines[:head] + ['…'] + source_lines[-tail:]

    display = []
    for line in source_lines:
        if len(line) <= max_chars:
            display.append((line, False))
            continue
        indent = len(line) - len(line.lstrip(' '))
        pad = min(indent + 2, max(max_chars - 20, 0))
        first = True
        while line:
            budget = max_chars if first else max(max_chars - pad, 20)
            display.append(((line[:budget] if first else ' ' * pad + line[:budget]), not first))
            line = line[budget:]
            first = False

    step = font_size * OUTPUT_LINE_HEIGHT
    for i, (line, _) in enumerate(display):
        add_text_line(parent, x, y + font_size * 0.95 + i * step, line,
                      size=font_size, mono=True, fill=color)
    height = len(display) * step
    if elided:
        note = f'… {elided} more line{"s" if elided != 1 else ""} not shown'
        add_text_line(parent, x, y + font_size * 0.95 + height, [Run(note, CHILL_BROWN, italic=True)],
                      size=font_size * 0.9, font=SANS_FONT, fill=CHILL_BROWN)
        height += step
    return height


# --------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------

_LENGTH_RE = re.compile(r'^\s*([0-9.]+)\s*(px|pt|pc|in|cm|mm|em|ex|%)?\s*$')
_UNIT_SCALE = {None: 1.0, 'px': 1.0, 'pt': 96 / 72, 'pc': 16.0, 'in': 96.0,
               'cm': 96 / 2.54, 'mm': 96 / 25.4, 'em': 16.0, 'ex': 8.0}


def _parse_length(value):
    if value is None:
        return None
    match = _LENGTH_RE.match(str(value))
    if not match or match.group(2) == '%':
        return None
    return float(match.group(1)) * _UNIT_SCALE[match.group(2)]


def raster_size(b64_data):
    """True pixel size of a base64 PNG/JPEG, or None."""
    if Image is None:
        return None
    try:
        with Image.open(io.BytesIO(base64.b64decode(b64_data))) as img:
            return img.size
    except Exception:
        return None


def svg_size(svg_text, root=None):
    if root is None:
        try:
            root = ET.fromstring(_strip_doctype(svg_text))
        except ET.ParseError:
            return None
    width = _parse_length(root.get('width'))
    height = _parse_length(root.get('height'))
    if width and height:
        return width, height
    viewbox = root.get('viewBox')
    if viewbox:
        parts = re.split(r'[\s,]+', viewbox.strip())
        if len(parts) == 4:
            try:
                return float(parts[2]), float(parts[3])
            except ValueError:
                pass
    return None


def _strip_doctype(text):
    text = re.sub(r'<\?xml[^>]*\?>', '', text, count=1)
    text = re.sub(r'<!DOCTYPE[^>[]*(\[[^]]*\])?>', '', text, count=1)
    return text.strip()


def _strip_namespaces(elem):
    for node in elem.iter():
        if isinstance(node.tag, str) and node.tag.startswith('{'):
            node.tag = node.tag.split('}', 1)[1]
        for key in list(node.attrib):
            if key.startswith('{'):
                uri, local = key[1:].split('}', 1)
                value = node.attrib.pop(key)
                if uri == XLINK_NS and local == 'href':
                    node.set('href', value)
                    node.set('xlink:href', value)
                elif uri != 'http://www.w3.org/XML/1998/namespace':
                    node.set(local, value)
                else:
                    node.set(f'xml:{local}', value)
    return elem


def _uniquify_ids(elem, prefix):
    ids = {node.get('id') for node in elem.iter() if node.get('id')}
    ids.discard(None)
    if not ids:
        return
    mapping = {old: f'{prefix}{old}' for old in ids}
    pattern = re.compile(r'#(' + '|'.join(re.escape(i) for i in ids) + r')\b')
    for node in elem.iter():
        node_id = node.get('id')
        if node_id in mapping:
            node.set('id', mapping[node_id])
        for key, value in list(node.attrib.items()):
            if '#' in value:
                node.set(key, pattern.sub(lambda m: '#' + mapping[m.group(1)], value))


def render_image(parent, item, x, y, max_width, index='o0_'):
    """Draw one output image scaled into `max_width`. Returns height."""
    fmt = item['format']
    if fmt == 'svg':
        try:
            root = ET.fromstring(_strip_doctype(item['data']))
        except ET.ParseError:
            return _render_broken_image(parent, x, y, max_width, 'unparseable SVG output')
        _strip_namespaces(root)
        _uniquify_ids(root, f'i{index}')
        size = svg_size(item['data'], root) or (max_width, max_width * 0.6)
        width, height = _fit(size, max_width)
        if not root.get('viewBox'):
            root.set('viewBox', f'0 0 {size[0]} {size[1]}')
        root.set('x', str(round(x, 2)))
        root.set('y', str(round(y, 2)))
        root.set('width', str(round(width, 2)))
        root.set('height', str(round(height, 2)))
        root.set('preserveAspectRatio', 'xMinYMin meet')
        parent.append(root)
        return height

    size = raster_size(item['data'])
    if size is None:
        if Image is not None:
            return _render_broken_image(parent, x, y, max_width,
                                        f'{fmt.upper()} output could not be decoded')
        size = (max_width, max_width * 0.6)   # no Pillow: trust the data, guess the box
    width, height = _fit(size, max_width)
    img = _el(parent, 'image', x=round(x, 2), y=round(y, 2),
              width=round(width, 2), height=round(height, 2),
              preserveAspectRatio='xMinYMin meet')
    href = f"data:image/{'jpeg' if fmt in ('jpeg', 'jpg') else fmt};base64,{item['data']}"
    img.set('href', href)
    img.set('xlink:href', href)
    return height


def _fit(size, max_width, max_height=MAX_IMAGE_HEIGHT):
    width, height = size
    if width <= 0 or height <= 0:
        return max_width, max_width * 0.6
    scale = min(max_width / width, 1.0)
    if height * scale > max_height:
        scale = max_height / height
    return width * scale, height * scale


def _render_broken_image(parent, x, y, width, message):
    height = 60
    add_rect(parent, x, y, width, height, PALE_TAN, opacity=0.6,
             stroke=CHILL_BROWN, stroke_opacity=0.5, rx=3)
    add_text_line(parent, x + 10, y + height / 2 + 4, [Run(message, CHILL_BROWN_DARK, italic=True)],
                  size=11, font=SANS_FONT, fill=CHILL_BROWN_DARK)
    return height


# --------------------------------------------------------------------------
# Light LaTeX prettifying (no TeX engine; just enough for book prose)
# --------------------------------------------------------------------------

_GREEK = ['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'varepsilon', 'zeta', 'eta',
          'theta', 'vartheta', 'iota', 'kappa', 'lambda', 'mu', 'nu', 'xi', 'pi',
          'rho', 'sigma', 'tau', 'upsilon', 'phi', 'varphi', 'chi', 'psi', 'omega']
_GREEK_CHARS = 'αβγδεεζηθθικλμνξπρστυφφχψω'
_LATEX_SYMBOLS = {fr'\{name}': char for name, char in zip(_GREEK, _GREEK_CHARS)}
_LATEX_SYMBOLS.update({fr'\{name.capitalize()}': char for name, char in
                       zip(['gamma', 'delta', 'theta', 'lambda', 'xi', 'pi', 'sigma',
                            'phi', 'psi', 'omega'], 'ΓΔΘΛΞΠΣΦΨΩ')})
_LATEX_SYMBOLS.update({
    r'\cdot': '·', r'\times': '×', r'\div': '÷', r'\pm': '±', r'\mp': '∓',
    r'\leq': '≤', r'\le': '≤', r'\geq': '≥', r'\ge': '≥', r'\neq': '≠', r'\ne': '≠',
    r'\approx': '≈', r'\equiv': '≡', r'\propto': '∝', r'\infty': '∞',
    r'\rightarrow': '→', r'\to': '→', r'\leftarrow': '←', r'\Rightarrow': '⇒',
    r'\mapsto': '↦', r'\sum': '∑', r'\prod': '∏', r'\int': '∫', r'\partial': '∂',
    r'\nabla': '∇', r'\sqrt': '√', r'\in': '∈', r'\notin': '∉', r'\subset': '⊂',
    r'\cup': '∪', r'\cap': '∩', r'\forall': '∀', r'\exists': '∃', r'\angle': '∠',
    r'\ldots': '…', r'\dots': '…', r'\cdots': '⋯', r'\pmod': 'mod ', r'\bmod': 'mod ',
    r'\quad': '  ', r'\qquad': '    ', r'\left': '', r'\right': '', r'\!': '',
    r'\,': ' ', r'\;': ' ', r'\:': ' ', r'\ ': ' ', r'\%': '%', r'\&': '&',
})
_SUPERSCRIPTS = dict(zip('0123456789+-=()ni', '⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ'))
_SUBSCRIPTS = dict(zip('0123456789+-=()aeijklmnoprstuvx',
                       '₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ'))


def _script(text, table):
    if text and all(ch in table for ch in text):
        return ''.join(table[ch] for ch in text)
    return None


def prettify_latex(text):
    """Turn simple LaTeX into readable unicode. Anything exotic is left alone."""
    if '\\' not in text and '^' not in text and '_' not in text:
        return text
    out = text
    for token in sorted(_LATEX_SYMBOLS, key=len, reverse=True):
        out = out.replace(token, _LATEX_SYMBOLS[token])
    out = re.sub(r'\\(?:text|mathrm|mathbf|mathit|mathbb|mathsf|mathtt|operatorname|mathcal|boldsymbol)\s*\{([^{}]*)\}',
                 r'\1', out)

    def _sup(match):
        body = match.group(1) if match.group(1) is not None else match.group(2)
        return _script(body, _SUPERSCRIPTS) or f'^{body}'

    def _sub(match):
        body = match.group(1) if match.group(1) is not None else match.group(2)
        return _script(body, _SUBSCRIPTS) or f'_{body}'

    for _ in range(3):   # innermost braces resolve first, so repeat for nesting
        previous = out
        out = re.sub(r'\^\{([^{}]*)\}|\^(\w)', _sup, out)
        out = re.sub(r'_\{([^{}]*)\}|_(\w)', _sub, out)
        out = re.sub(r'\\(?:d?frac|tfrac)\s*\{([^{}]*)\}\s*\{([^{}]*)\}', r'(\1)/(\2)', out)
        out = re.sub(r'\\sqrt\s*\{([^{}]*)\}', '\u221a(\\1)', out)
        if out == previous:
            break
    out = re.sub(r'\\([A-Za-z]+)', r'\1', out)       # unknown commands: drop the slash
    out = out.replace('\\', '').replace('{', '').replace('}', '')
    return re.sub(r'  +', ' ', out).strip()


# --------------------------------------------------------------------------
# Math: real TeX layout, drawn as outlines
# --------------------------------------------------------------------------
#
# matplotlib's mathtext is a TeX layout engine with no TeX install behind it,
# so rendering needs one wheel rather than a whole distribution. It hands back
# glyph outlines, which is what keeps the SVG self-contained: an equation does
# not depend on a math font being present wherever the page is opened. When
# matplotlib is missing, or a snippet uses something mathtext does not know,
# `prettify_latex` still covers it -- an equation never fails a render.

MATH_FONTSET = 'cm'          # Computer Modern: the face a TeX-set book wears
MATH_UNIT = 100.0            # every snippet is laid out once at this size
MATH_INLINE_SCALE = 1.06     # inline math, against the surrounding text size
MATH_DISPLAY_SCALE = 1.25    # display math, against the body size

try:
    import matplotlib

    matplotlib.rcParams['mathtext.fontset'] = MATH_FONTSET
    from matplotlib.font_manager import FontProperties
    from matplotlib.mathtext import MathTextParser
    from matplotlib.path import Path as MplPath
    from matplotlib.textpath import TextPath

    _MATH_PROP = FontProperties(size=MATH_UNIT)
    _MATH_PARSER = MathTextParser('path')
    _MATH_SEGMENTS = {MplPath.MOVETO: ('M', 1), MplPath.LINETO: ('L', 1),
                      MplPath.CURVE3: ('Q', 2), MplPath.CURVE4: ('C', 3)}
except Exception:            # pragma: no cover - matplotlib is optional
    _MATH_PARSER = None


class MathArt:
    """A TeX snippet laid out at MATH_UNIT, as one SVG path on a baseline.

    The outline is already in SVG's y-down space with the baseline at y=0, so
    drawing is a translate to the baseline plus a uniform scale to the wanted
    font size.
    """

    __slots__ = ('d', 'width', 'height', 'depth')

    def __init__(self, d, width, height, depth):
        self.d = d                # SVG path data
        self.width = width        # advance width, not the ink box
        self.height = height      # ascent + depth
        self.depth = depth        # how far below the baseline it reaches

    @property
    def ascent(self):
        return self.height - self.depth


def _path_data(path):
    """A matplotlib Path as SVG path data, flipped into SVG's y-down space."""
    out = []
    for verts, code in path.iter_segments():
        if code == MplPath.CLOSEPOLY:
            out.append('Z')
            continue
        letter, count = _MATH_SEGMENTS[code]
        # One decimal at MATH_UNIT is a thousandth of an em: far finer than any
        # size an equation is drawn at, and a good deal less path data.
        out.append(letter + ' '.join(f'{verts[2 * i]:.1f} {-verts[2 * i + 1]:.1f}'
                                     for i in range(count)))
    return ''.join(out)


# mathtext has no \big family and no environments, so a snippet is rewritten
# until it parses: first as written, then with sized delimiters turned into
# auto-sized ones, then with the sizing dropped altogether.
_ROW_PAD_RE = re.compile(r'(\\\\)\s*\[[^\]]*\]')
_SIZED_DELIM_RE = re.compile(r'\\(?:bigg?|Bigg?)([lrm])?\s*(\\[A-Za-z]+|\\[{}|]|[()\[\]|.])')
_OPEN_DELIMS = {'(', '[', r'\{', r'\langle', r'\lfloor', r'\lceil', r'\lvert', r'\lVert'}
_CLOSE_DELIMS = {')', ']', r'\}', r'\rangle', r'\rfloor', r'\rceil', r'\rvert', r'\rVert'}


def _pair_sized_delims(tex):
    def replace(match):
        side, delim = match.group(1), match.group(2)
        if side == 'l' or (side is None and delim in _OPEN_DELIMS):
            return r'\left' + delim
        if side == 'r' or (side is None and delim in _CLOSE_DELIMS):
            return r'\right' + delim
        return delim
    return _SIZED_DELIM_RE.sub(replace, tex)


def _drop_sized_delims(tex):
    return _SIZED_DELIM_RE.sub(lambda m: m.group(2), tex)


# Row-stacked environments become \substack inside auto-sized delimiters:
# mathtext knows both, so it sizes the braces and brackets itself.
_ENV_RE = re.compile(r'\\begin\{([A-Za-z]+\*?)\}(.*?)\\end\{\1\}', re.S)
_ENV_DELIMS = {
    'cases': (r'\{', '.'),
    'matrix': ('.', '.'), 'bmatrix': ('[', ']'), 'pmatrix': ('(', ')'),
    'vmatrix': ('|', '|'), 'Vmatrix': (r'\|', r'\|'), 'Bmatrix': (r'\{', r'\}'),
    'aligned': ('.', '.'), 'align': ('.', '.'), 'align*': ('.', '.'),
    'split': ('.', '.'), 'gathered': ('.', '.'), 'gather': ('.', '.'),
    'array': ('.', '.'),
}


def _expand_environments(tex):
    """Rewrite \\begin{cases}/{bmatrix}/... into stacked rows mathtext can set."""
    def replace(match):
        name, body = match.group(1), match.group(2)
        if name not in _ENV_DELIMS:
            return match.group(0)
        left, right = _ENV_DELIMS[name]
        if name == 'array':                     # drop the column spec, keep the rows
            body = re.sub(r'^\s*\{[^{}]*\}', '', body)
        rows = [row.strip() for row in re.split(r'\\\\', body)]
        # a lambda, so the replacement is taken literally rather than as a
        # backreference template
        rows = [re.sub(r'\s*&\s*', lambda _: r' \;\; ', row) for row in rows if row]
        if not rows:
            return ''
        return r'\left' + left + r'\substack{' + r' \\ '.join(rows) + r'}\right' + right
    previous = None
    while previous != tex:                      # innermost environments first
        previous, tex = tex, _ENV_RE.sub(replace, tex)
    return tex


_FRAC_RE = re.compile(r'\\frac(?![A-Za-z])')


def _tex_variants(tex, display):
    """The snippet, then progressively plainer rewrites of it."""
    tex = _ROW_PAD_RE.sub(r'\1', tex.strip().strip('$').strip())
    tex = ' '.join(tex.split())
    if display:
        # mathtext always sets \frac in text style; on its own line TeX would
        # set it full size, which is what \dfrac asks for.
        tex = _FRAC_RE.sub(r'\\dfrac', tex)
    seen = []
    for candidate in (tex, _expand_environments(tex),
                      _pair_sized_delims(_expand_environments(tex)),
                      _drop_sized_delims(_expand_environments(tex))):
        if candidate and candidate not in seen:
            seen.append(candidate)
    return seen


_MATH_CACHE = {}


def render_math(latex, display=False):
    """Lay a LaTeX snippet out at MATH_UNIT. Returns a MathArt, or None."""
    if _MATH_PARSER is None or not latex.strip():
        return None
    key = (latex, display)
    if key in _MATH_CACHE:
        return _MATH_CACHE[key]
    art = None
    for candidate in _tex_variants(latex, display):
        source = f'${candidate}$'
        try:
            parse = _MATH_PARSER.parse(source, dpi=72, prop=_MATH_PROP)
            path = TextPath((0, 0), source, size=MATH_UNIT, prop=_MATH_PROP)
        except Exception:
            continue
        data = _path_data(path)
        if not data:
            continue
        art = MathArt(data, parse.width, parse.height, parse.depth)
        break
    _MATH_CACHE[key] = art
    return art


def math_metrics(art, size):
    """(width, ascent, depth) of `art` drawn at `size`."""
    scale = size / MATH_UNIT
    return art.width * scale, art.ascent * scale, art.depth * scale


def add_math(parent, art, x, baseline_y, size, fill):
    """Draw `art` with its baseline on `baseline_y`. Returns its drawn width."""
    scale = size / MATH_UNIT
    group = _el(parent, 'g', fill=fill,
                transform=f'translate({round(x, 2)} {round(baseline_y, 2)}) '
                          f'scale({scale:.5f})')
    _el(group, 'path', d=art.d)
    return art.width * scale


# --------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------

INLINE_RE = re.compile(
    r'(?P<code>`+[^`]+`+)'
    r'|(?P<math>\$[^$\n]+\$)'
    r'|(?P<bold>\*\*[^*\n]+\*\*|__[^_\n]+__)'
    r'|(?P<italic>\*[^*\n]+\*|(?<![\w_])_[^_\n]+_(?![\w_]))'
    r'|(?P<link>\[[^\]\n]*\]\([^)\s]+\))'
    r'|(?P<bare>https?://\S+)'
)


def parse_inline(text, size, color=BODY_COLOR):
    """Turn inline markdown into styled runs."""
    runs = []
    pos = 0
    for match in INLINE_RE.finditer(text):
        if match.start() > pos:
            runs.append(Run(text[pos:match.start()], color, size=size))
        kind = match.lastgroup
        body = match.group()
        if kind == 'code':
            runs.append(Run(body.strip('`'), GOLD_BROWN, font=MONO_FONT, size=size * 0.92, chip=True))
        elif kind == 'math':
            latex = body.strip('$')
            # `text` is the unicode fallback either way: it is what wrapping
            # measures against when there is no typeset art to measure.
            art = render_math(latex)
            runs.append(Run(prettify_latex(latex), GOLD_BROWN, italic=art is None,
                            font=MATH_FONT, size=size, math=art))
        elif kind in ('bold', 'italic'):
            # Re-parse the emphasized span: an equation stays an equation when it
            # is wrapped in ** or *, rather than falling through as literal '$x$'.
            for run in parse_inline(body.strip('*_'), size, color):
                run.bold = run.bold or kind == 'bold'
                run.italic = run.italic or kind == 'italic'
                runs.append(run)
        elif kind == 'link':
            label, _, url = body[1:].partition('](')
            runs.append(Run(label, SKY, size=size))
            runs.append(Run(f' ({url.rstrip(")")})', CHILL_BROWN, size=size * 0.9))
        else:
            runs.append(Run(body, SKY, size=size))
        pos = match.end()
    if pos < len(text):
        runs.append(Run(text[pos:], color, size=size))
    return runs or [Run(text, color, size=size)]


def _table_cells(line):
    line = line.strip()
    if line.startswith('|'):
        line = line[1:]
    if line.endswith('|'):
        line = line[:-1]
    return [cell.strip() for cell in line.split('|')]


def parse_markdown_blocks(text):
    """Split markdown into renderable blocks."""
    blocks = []
    lines = text.split('\n')
    i = 0
    paragraph = []

    def flush_paragraph():
        if paragraph:
            blocks.append({'type': 'paragraph', 'text': ' '.join(paragraph).strip()})
            paragraph.clear()

    while i < len(lines):
        raw = lines[i].rstrip()
        stripped = raw.strip()

        fence = re.match(r'^(```+|~~~+)\s*(\w+)?', stripped)
        if fence:
            flush_paragraph()
            marker = fence.group(1)[0] * 3
            body = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith(marker):
                body.append(lines[i])
                i += 1
            i += 1
            blocks.append({'type': 'code', 'lang': fence.group(2) or '', 'text': '\n'.join(body)})
            continue

        if stripped.startswith('$$'):
            flush_paragraph()
            body = [stripped[2:]] if stripped != '$$' else []
            if not stripped.endswith('$$') or stripped == '$$':
                i += 1
                while i < len(lines) and '$$' not in lines[i]:
                    body.append(lines[i].strip())
                    i += 1
                if i < len(lines):
                    body.append(lines[i].replace('$$', '').strip())
            else:
                body = [stripped.strip('$')]
            i += 1
            blocks.append({'type': 'math', 'text': ' '.join(p for p in body if p).strip()})
            continue

        if not stripped:
            flush_paragraph()
            i += 1
            continue

        if re.match(r'^(-{3,}|\*{3,}|_{3,})$', stripped):
            flush_paragraph()
            blocks.append({'type': 'hr'})
            i += 1
            continue

        image = re.match(r'^!\[([^\]]*)\]\(([^)\s]+)(?:\s+"[^"]*")?\)$', stripped)
        if image:
            flush_paragraph()
            blocks.append({'type': 'image', 'alt': image.group(1), 'src': image.group(2)})
            i += 1
            continue

        heading = re.match(r'^(#{1,6})\s+(.*)$', stripped)
        if heading:
            flush_paragraph()
            blocks.append({'type': 'heading', 'level': len(heading.group(1)),
                           'text': heading.group(2).strip().strip('*').strip()})
            i += 1
            continue

        if '|' in stripped and i + 1 < len(lines) and re.match(
                r'^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$', lines[i + 1]):
            flush_paragraph()
            header = _table_cells(stripped)
            i += 2
            rows = []
            while i < len(lines) and '|' in lines[i] and lines[i].strip():
                rows.append(_table_cells(lines[i]))
                i += 1
            blocks.append({'type': 'table', 'header': header, 'rows': rows})
            continue

        bullet = re.match(r'^(\s*)([-*+])\s+(.*)$', raw)
        ordered = re.match(r'^(\s*)(\d+)[.)]\s+(.*)$', raw)
        if bullet or ordered:
            flush_paragraph()
            match = bullet or ordered
            depth = len(match.group(1).replace('\t', '  ')) // 2
            marker = '•' if bullet else f'{match.group(2)}.'
            body = [match.group(3).strip()]
            i += 1
            # fold continuation lines into the item
            while i < len(lines):
                nxt = lines[i]
                if not nxt.strip():
                    break
                if re.match(r'^\s*([-*+]|\d+[.)])\s+', nxt) or re.match(r'^\s*#{1,6}\s', nxt):
                    break
                if nxt.strip().startswith('```'):
                    break
                body.append(nxt.strip())
                i += 1
            blocks.append({'type': 'list', 'depth': depth, 'marker': marker,
                           'text': ' '.join(body).strip()})
            continue

        if stripped.startswith('>'):
            flush_paragraph()
            body = [stripped.lstrip('> ').strip()]
            i += 1
            while i < len(lines) and lines[i].strip().startswith('>'):
                body.append(lines[i].strip().lstrip('> ').strip())
                i += 1
            blocks.append({'type': 'quote', 'text': ' '.join(body).strip()})
            continue

        paragraph.append(stripped)
        i += 1

    flush_paragraph()
    return blocks


HEADING_STYLES = {
    1: {'size': 21, 'color': POSTER_AQUA, 'bold': True, 'space_before': 6, 'space_after': 10, 'rule': True},
    2: {'size': 17, 'color': POSTER_AQUA, 'bold': True, 'space_before': 10, 'space_after': 7, 'rule': True},
    3: {'size': 14.5, 'color': GOLD_BROWN, 'bold': True, 'space_before': 8, 'space_after': 5},
    4: {'size': 13, 'color': CHILL_BROWN_DARK, 'bold': True, 'space_before': 6, 'space_after': 4},
    5: {'size': 12.5, 'color': CHILL_BROWN_DARK, 'bold': True, 'space_before': 5, 'space_after': 3},
    6: {'size': 12.5, 'color': CHILL_BROWN, 'bold': True, 'space_before': 5, 'space_after': 3},
}


def _draw_wrapped(parent, runs, x, y, width, size, line_height=TEXT_LINE_HEIGHT,
                  hanging_indent=0.0, color=BODY_COLOR):
    """Wrap and draw proportional text. Returns height."""
    lines = wrap_runs(runs, width, size, hanging_indent=hanging_indent)
    step = size * line_height
    cursor = y
    for indent, line_runs in lines:
        # A line is normally `step` tall with the baseline 0.95em down; an
        # equation taller than that pushes the line open rather than colliding
        # with its neighbors.
        ascent, descent = size * 0.95, step - size * 0.95
        for run in line_runs:
            if run.math is not None:
                _, math_ascent, math_depth = math_metrics(
                    run.math, (run.size or size) * MATH_INLINE_SCALE)
                ascent = max(ascent, math_ascent)
                descent = max(descent, math_depth)
        add_text_line(parent, x + indent, cursor + ascent, line_runs,
                      size=size, font=SANS_FONT, fill=color)
        cursor += ascent + descent
    return cursor - y


_IMAGE_MIME = {'.png': 'png', '.jpg': 'jpeg', '.jpeg': 'jpeg', '.gif': 'gif',
               '.svg': 'svg', '.webp': 'webp'}


def resolve_markdown_image(src, attachments, base_dir):
    """Turn a markdown image source into a render item, or None."""
    if src.startswith('attachment:'):
        data = (attachments or {}).get(src.split(':', 1)[1], {})
        for mime, payload in data.items():
            fmt = mime.split('/')[-1].replace('+xml', '')
            return {'kind': 'image', 'format': fmt,
                    'data': _joined(payload) if fmt == 'svg' else re.sub(r'\s+', '', _joined(payload))}
        return None
    if re.match(r'^[a-z]+://', src) or src.startswith('//'):
        return None                                    # remote: nothing to embed
    if base_dir is None:
        return None
    path = (Path(base_dir) / src).resolve()
    fmt = _IMAGE_MIME.get(path.suffix.lower())
    if not fmt or not path.is_file():
        return None
    if fmt == 'svg':
        return {'kind': 'image', 'format': 'svg', 'data': path.read_text(encoding='utf-8')}
    return {'kind': 'image', 'format': fmt,
            'data': base64.b64encode(path.read_bytes()).decode('ascii')}


def render_table(parent, block, x, y, width, size):
    """Draw a pipe table. Columns are sized to their content, then fit to width."""
    header, rows = block['header'], block['rows']
    n_cols = max([len(header)] + [len(r) for r in rows]) or 1
    pad = 10

    def cells(row):
        return (row + [''] * n_cols)[:n_cols]

    inner = []
    for col in range(n_cols):
        widest = sans_width(cells(header)[col], size, bold=True)
        for row in rows:
            widest = max(widest, sans_width(cells(row)[col], size))
        inner.append(widest)
    total = sum(w + pad * 2 for w in inner) or 1
    if total > width:
        scale = width / total
        inner = [max(w * scale, size * 3) for w in inner]
    natural = [w + pad * 2 for w in inner]
    offsets, run_x = [], 0.0
    for w in natural:
        offsets.append(run_x)
        run_x += w

    step = size * 1.45
    cursor = y

    def draw_row(row, bold):
        nonlocal cursor
        heights = []
        for col, cell in enumerate(cells(row)):
            runs = parse_inline(cell, size, DARK_BROWN if bold else BODY_COLOR)
            for run in runs:
                run.bold = run.bold or bold
            lines = wrap_runs(runs, inner[col], size)
            for line_no, (_, line_runs) in enumerate(lines):
                add_text_line(parent, x + offsets[col] + pad,
                              cursor + size * 0.95 + line_no * step, line_runs,
                              size=size, font=SANS_FONT,
                              fill=DARK_BROWN if bold else BODY_COLOR)
            heights.append(len(lines) * step)
        cursor += max(heights or [step]) + 4

    add_line(parent, x, cursor, x + sum(natural), cursor, RULE_COLOR, 1)
    cursor += 6
    draw_row(header, True)
    add_line(parent, x, cursor, x + sum(natural), cursor, CHILL_BROWN, 1, opacity=0.6)
    cursor += 6
    for row in rows:
        draw_row(row, False)
    cursor += 2
    add_line(parent, x, cursor, x + sum(natural), cursor, RULE_COLOR, 1)
    return cursor - y


def render_markdown(parent, text, x, y, width, lexer, base_size=MARKDOWN_FONT_SIZE,
                    attachments=None, base_dir=None, image_index=0):
    """Draw a markdown cell. Returns its height."""
    cursor = y
    after_rule = False
    for block in parse_markdown_blocks(text):
        kind = block['type']
        if kind == 'hr' and after_rule:
            continue                      # '---' right under a heading we already ruled
        after_rule = False

        if kind == 'heading':
            style = HEADING_STYLES.get(block['level'], HEADING_STYLES[6])
            cursor += style['space_before']
            size = style['size']
            runs = parse_inline(block['text'], size, style['color'])
            for run in runs:
                run.bold = run.bold or style['bold']
                if run.fill == BODY_COLOR:
                    run.fill = style['color']
            cursor += _draw_wrapped(parent, runs, x, cursor, width, size,
                                    line_height=1.3, color=style['color'])
            if style.get('rule'):
                cursor += 5
                add_line(parent, x, cursor, x + width, cursor, RULE_COLOR, 1)
                after_rule = True
            cursor += style['space_after']

        elif kind == 'paragraph':
            cursor += _draw_wrapped(parent, parse_inline(block['text'], base_size),
                                    x, cursor, width, base_size)
            cursor += BLOCK_SPACING

        elif kind == 'list':
            indent = 16 + block['depth'] * 18
            marker_color = CHILL_BROWN if block['marker'] == '•' else CHILL_BROWN_DARK
            add_text_line(parent, x + block['depth'] * 18, cursor + base_size * 0.95,
                          [Run(block['marker'], marker_color)], size=base_size,
                          font=SANS_FONT, fill=marker_color)
            cursor += _draw_wrapped(parent, parse_inline(block['text'], base_size),
                                    x + indent, cursor, width - indent, base_size)
            cursor += 4

        elif kind == 'code':
            block_lexer = lexer
            if block['lang']:
                try:
                    block_lexer = get_lexer_by_name(block['lang'], stripnl=False, ensurenl=False)
                except ClassNotFound:
                    block_lexer = lexer
            cursor += BLOCK_SPACING * 0.5
            cursor += render_code_block(parent, block['text'], x, cursor, width,
                                        block_lexer, font_size=base_size * 0.9)
            cursor += BLOCK_SPACING

        elif kind == 'math':
            cursor += 6
            art = render_math(block['text'], display=True)
            if art is None:
                runs = [Run(prettify_latex(block['text']), GOLD_BROWN, italic=True,
                            font=MATH_FONT, size=base_size * 1.1)]
                add_text_line(parent, x + width / 2, cursor + base_size * 1.1, runs,
                              size=base_size * 1.1, font=MATH_FONT, fill=GOLD_BROWN,
                              anchor='middle')
                cursor += base_size * 1.1 * 1.6 + 6
            else:
                math_size = base_size * MATH_DISPLAY_SCALE
                art_width, ascent, depth = math_metrics(art, math_size)
                if art_width > width:          # a long line shrinks to the column
                    math_size *= width / art_width
                    art_width, ascent, depth = math_metrics(art, math_size)
                add_math(parent, art, x + (width - art_width) / 2, cursor + ascent,
                         math_size, GOLD_BROWN)
                cursor += ascent + depth + 12

        elif kind == 'quote':
            start = cursor
            height = _draw_wrapped(parent, parse_inline(block['text'], base_size, CHILL_BROWN_DARK),
                                   x + 14, cursor, width - 14, base_size, color=CHILL_BROWN_DARK)
            add_line(parent, x + 3, start, x + 3, start + height, FRESH_TAN, 3)
            cursor += height + BLOCK_SPACING

        elif kind == 'image':
            item = resolve_markdown_image(block['src'], attachments, base_dir)
            cursor += 4
            if item is None:
                label = block['alt'] or block['src']
                cursor += _render_broken_image(parent, x, cursor, width,
                                               f'image not embedded: {label}')
            else:
                image_index += 1
                try:
                    cursor += render_image(parent, item, x, cursor, width, f'm{image_index}_')
                except Exception as exc:
                    cursor += _render_broken_image(parent, x, cursor, width,
                                                   f'image failed to render: {exc}')
            if block['alt']:
                cursor += 6
                cursor += _draw_wrapped(parent, [Run(block['alt'], CHILL_BROWN, italic=True,
                                                     size=base_size * 0.9)],
                                        x, cursor, width, base_size * 0.9, color=CHILL_BROWN)
            cursor += BLOCK_SPACING

        elif kind == 'table':
            cursor += BLOCK_SPACING * 0.5
            cursor += render_table(parent, block, x, cursor, width, base_size)
            cursor += BLOCK_SPACING

        elif kind == 'hr':
            cursor += 5
            add_line(parent, x, cursor, x + width, cursor, RULE_COLOR, 1)
            cursor += BLOCK_SPACING

    return cursor - y


# --------------------------------------------------------------------------
# Cell rendering
# --------------------------------------------------------------------------

class Renderer:
    def __init__(self, notebook, width=PAGE_WIDTH, font_size=CODE_FONT_SIZE,
                 keep_reprs=False, max_output_lines=MAX_OUTPUT_LINES,
                 show_prompts=True, base_dir=None):
        self.notebook = notebook
        self.base_dir = base_dir
        self.width = width
        self.font_size = font_size
        self.keep_reprs = keep_reprs
        self.max_output_lines = max_output_lines
        self.show_prompts = show_prompts
        self.lexer = notebook_lexer(notebook)
        self.margin = PAGE_MARGIN
        self.gutter = PROMPT_GUTTER if show_prompts else 0
        self.content_x = self.margin + self.gutter
        self.content_width = width - self.content_x - self.margin
        self._image_index = 0

    # -- prompts ----------------------------------------------------------
    def _prompt(self, parent, label, y, size, color=PROMPT_IN_COLOR):
        """Draw one right-aligned `In [n]:` / `Out[n]:` prompt in the gutter."""
        if not self.show_prompts:
            return
        add_text_line(parent, self.content_x - 12, y, [Run(label, color)],
                      size=size * 0.92, mono=True, fill=color, anchor='end')

    # -- cells ------------------------------------------------------------
    def render_cell(self, parent, cell, y):
        cell_type = cell.get('cell_type')
        if cell_type == 'markdown':
            text = cell_source(cell)
            if not text.strip():
                return 0
            group = _el(parent, 'g')
            self._image_index += 1
            height = render_markdown(group, text, self.content_x, y,
                                     self.content_width, self.lexer,
                                     attachments=cell.get('attachments'),
                                     base_dir=self.base_dir,
                                     image_index=self._image_index)
            return height + CELL_SPACING * 0.5
        if cell_type != 'code':
            return 0

        code = cell_source(cell)
        outputs = extract_outputs(cell, self.keep_reprs)
        if not code.strip() and not outputs:
            return 0

        group = _el(parent, 'g')
        cursor = y
        count = cell.get('execution_count')
        number = count if count is not None else ' '
        in_label = f'In [{number}]:'
        out_label = f'Out[{number}]:'

        if code.strip():
            self._prompt(group, in_label, cursor + CODE_PAD_Y + self.font_size * 0.95,
                         self.font_size, PROMPT_IN_COLOR)
            cursor += render_code_block(group, code, self.content_x, cursor,
                                        self.content_width, self.lexer, self.font_size)

        if outputs:
            cursor += 8
            prompt_drawn = False
            for item in outputs:
                if item.get('execute_result') and not prompt_drawn:
                    self._prompt(group, out_label, cursor + OUTPUT_FONT_SIZE * 0.95,
                                 OUTPUT_FONT_SIZE, PROMPT_OUT_COLOR)
                    prompt_drawn = True
                if item['kind'] == 'text':
                    stderr = item.get('stream') == 'stderr'
                    color = STDERR_COLOR if stderr else BODY_COLOR
                    if stderr:
                        # Jupyter tints the stderr block across the full cell
                        # width and insets the text, same as the input box.
                        band = _el(group, 'g')
                        height = render_output_text(
                            band, item['content'], self.content_x + CODE_PAD_X,
                            cursor + CODE_PAD_Y, self.content_width - 2 * CODE_PAD_X,
                            color=color, max_lines=self.max_output_lines)
                        _tint_behind(band, self.content_x, cursor,
                                     self.content_width, height + 2 * CODE_PAD_Y)
                        cursor += height + 2 * CODE_PAD_Y
                    else:
                        cursor += render_output_text(
                            group, item['content'], self.content_x, cursor,
                            self.content_width, color=color,
                            max_lines=self.max_output_lines)
                    cursor += 6
                elif item['kind'] == 'error':
                    band = _el(group, 'g')
                    height = render_output_text(
                        band, item['content'], self.content_x + CODE_PAD_X,
                        cursor + CODE_PAD_Y, self.content_width - 2 * CODE_PAD_X,
                        color=TRACEBACK_COLOR, max_lines=self.max_output_lines)
                    _tint_behind(band, self.content_x, cursor,
                                 self.content_width, height + 2 * CODE_PAD_Y)
                    cursor += height + 2 * CODE_PAD_Y + 6
                elif item['kind'] == 'image':
                    self._image_index += 1
                    try:
                        height = render_image(group, item, self.content_x, cursor,
                                              self.content_width, f'o{self._image_index}_')
                    except Exception as exc:
                        height = _render_broken_image(group, self.content_x, cursor,
                                                      self.content_width,
                                                      f'image failed to render: {exc}')
                    cursor += height + 10

        return cursor - y + CELL_SPACING

    # -- documents --------------------------------------------------------
    def render_cells(self, cells, output_path):
        svg = ET.Element('svg')
        svg.set('xmlns', SVG_NS)
        svg.set('xmlns:xlink', XLINK_NS)
        background = add_rect(svg, 0, 0, self.width, 10, PAGE_BG)

        cursor = self.margin
        drawn = 0
        for index, cell in enumerate(cells):
            try:
                height = self.render_cell(svg, cell, cursor)
            except Exception as exc:  # one bad cell must not lose the notebook
                height = _render_broken_image(
                    svg, self.content_x, cursor, self.content_width,
                    f'cell {index} failed to render: {exc}') + CELL_SPACING
                print(f'  [warn] cell {index} failed to render: {exc!r}')
            if height:
                drawn += 1
                cursor += height
        if not drawn:
            return None

        total_height = round(cursor - CELL_SPACING * 0.5 + self.margin, 2)
        background.set('height', str(total_height))
        svg.set('width', f'{self.width}px')
        svg.set('height', f'{total_height}px')
        svg.set('viewBox', f'0 0 {self.width} {total_height}')

        xml = '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(svg, encoding='unicode')
        if output_path:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(xml, encoding='utf-8')
        return xml


# --------------------------------------------------------------------------
# Sectioning
# --------------------------------------------------------------------------

def _heading_level(cell):
    """Top heading level of a markdown cell, ignoring fenced code."""
    if cell.get('cell_type') != 'markdown':
        return None
    in_fence = False
    for line in cell_source(cell).split('\n'):
        stripped = line.strip()
        if stripped.startswith('```') or stripped.startswith('~~~'):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = re.match(r'^(#{1,6})\s+\S', stripped)
        if match:
            return len(match.group(1))
    return None


def _section_title(cell):
    for line in cell_source(cell).split('\n'):
        match = re.match(r'^\s*#{1,6}\s+(.*)$', line)
        if match:
            title = match.group(1).strip().strip('*').strip()
            return re.sub(r'`', '', title) or 'untitled'
    return 'untitled'


def sanitize_filename(name):
    name = re.sub(r'[<>:"/\\|?*$]', '', name)
    name = re.sub(r'\s+', '_', name.strip())
    name = re.sub(r'[^\w\-.]+', '', name)
    name = re.sub(r'_+', '_', name).strip('_.')
    return name[:50] or 'section'


def split_sections(cells, max_level=2):
    """Split cells at headings of level <= max_level."""
    sections = []
    current = {'title': 'introduction', 'cells': []}
    for cell in cells:
        level = _heading_level(cell)
        if level is not None and level <= max_level:
            if current['cells']:
                sections.append(current)
            current = {'title': _section_title(cell), 'cells': [cell]}
        else:
            current['cells'].append(cell)
    if current['cells']:
        sections.append(current)
    return sections


# --------------------------------------------------------------------------
# Image extraction
# --------------------------------------------------------------------------

def extract_and_save_output_images(notebook_path, output_dir='output_images', image_prefix='img'):
    """Write every raster/SVG output to its own file. Returns the paths."""
    with open(notebook_path, 'r', encoding='utf-8') as f:
        notebook = json.load(f)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved = []
    counter = 0
    for cell_idx, cell in enumerate(notebook.get('cells', [])):
        if cell.get('cell_type') != 'code':
            continue
        for output in cell.get('outputs', []):
            if output.get('output_type') not in ('display_data', 'execute_result'):
                continue
            data = output.get('data', {})
            try:
                if 'image/png' in data:
                    payload = base64.b64decode(re.sub(r'\s+', '', _joined(data['image/png'])))
                    path = out / f'{image_prefix}_{counter:03d}_cell{cell_idx:02d}.png'
                    path.write_bytes(payload)          # keep the original bytes
                elif 'image/jpeg' in data:
                    payload = base64.b64decode(re.sub(r'\s+', '', _joined(data['image/jpeg'])))
                    path = out / f'{image_prefix}_{counter:03d}_cell{cell_idx:02d}.jpg'
                    path.write_bytes(payload)
                elif 'image/svg+xml' in data:
                    payload = _joined(data['image/svg+xml'])
                    ET.fromstring(_strip_doctype(payload))   # skip unparseable SVG
                    path = out / f'{image_prefix}_{counter:03d}_cell{cell_idx:02d}.svg'
                    path.write_text(payload, encoding='utf-8')
                else:
                    continue
            except Exception as exc:
                print(f'  [warn] cell {cell_idx}: could not save image ({exc!r})')
                continue
            saved.append(str(path))
            counter += 1
    return saved


# --------------------------------------------------------------------------
# Notebook entry points
# --------------------------------------------------------------------------

def load_notebook(notebook_path):
    with open(notebook_path, 'r', encoding='utf-8') as f:
        notebook = json.load(f)
    if 'cells' not in notebook and 'worksheets' in notebook:   # nbformat 3
        notebook['cells'] = [cell for sheet in notebook['worksheets']
                             for cell in sheet.get('cells', [])]
    return notebook


def process_jupyter_notebook(notebook_path, output_path='notebook.svg', width=PAGE_WIDTH,
                             font_size=CODE_FONT_SIZE, split=True, keep_reprs=False,
                             max_output_lines=MAX_OUTPUT_LINES, section_level=2):
    """Render a notebook to one SVG, or to one SVG per section.

    Returns a list of written paths.
    """
    notebook = load_notebook(notebook_path)
    cells = notebook.get('cells', [])
    output_path = Path(output_path)
    if output_path.suffix == '.svg':
        out_dir, base = output_path.parent, output_path.stem
    else:
        out_dir, base = output_path, Path(notebook_path).stem
    out_dir.mkdir(parents=True, exist_ok=True)

    def renderer():
        return Renderer(notebook, width=width, font_size=font_size,
                        keep_reprs=keep_reprs, max_output_lines=max_output_lines,
                        base_dir=Path(notebook_path).parent)

    if not split:
        target = out_dir / f'{base}.svg'
        return [str(target)] if renderer().render_cells(cells, target) else []

    written = []
    sections = split_sections(cells, section_level)
    for number, section in enumerate(sections):
        name = sanitize_filename(section['title'])
        target = out_dir / f'{base}_{number:02d}_{name}.svg'
        if renderer().render_cells(section['cells'], target):
            written.append(str(target))
    return written


def process_jupyter_notebook_with_png_extraction(notebook_path, output_path='notebook.svg',
                                                 extract_images=True, image_output_dir=None,
                                                 **kwargs):
    svg_paths = process_jupyter_notebook(notebook_path, output_path, **kwargs)
    result = {'svg_paths': svg_paths, 'image_paths': []}
    if extract_images:
        if image_output_dir is None:
            base = Path(output_path)
            image_output_dir = (base.parent if base.suffix == '.svg' else base) / 'images'
        result['image_paths'] = extract_and_save_output_images(notebook_path, image_output_dir)
    return result


# --------------------------------------------------------------------------
# Batch rendering
# --------------------------------------------------------------------------

def discover_notebooks(chapters_dir):
    # Notebooks live at the chapter root. Search the whole chapter anyway, so a
    # notebook tucked in a subfolder is still rendered instead of silently skipped.
    chapters_dir = Path(chapters_dir)
    return sorted(p for p in chapters_dir.glob('*/**/*.ipynb')
                  if not any(part.startswith('.')                  # .ipynb_checkpoints, etc
                             for part in p.relative_to(chapters_dir).parts))


def output_dir_for(notebook_path, chapters_dir, out_dir):
    notebook_path = Path(notebook_path)
    chapter = notebook_path.relative_to(Path(chapters_dir)).parts[0]
    return Path(out_dir) / chapter / notebook_path.stem


def _clean_target(target):
    """Drop stale renders so renamed sections do not linger in the output."""
    if not target.exists():
        return
    for path in list(target.glob('*.svg')) + list(target.glob('index.json')):
        path.unlink()
    images = target / 'images'
    if images.exists():
        for path in images.iterdir():
            if path.is_file():
                path.unlink()


def render_notebook(notebook_path, target, **kwargs):
    target = Path(target)
    _clean_target(target)
    target.mkdir(parents=True, exist_ok=True)
    result = process_jupyter_notebook_with_png_extraction(notebook_path, target, **kwargs)
    manifest = {
        'notebook': str(notebook_path),
        'sections': [Path(p).name for p in result['svg_paths']],
        'images': [Path(p).name for p in result['image_paths']],
    }
    (target / 'index.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return result


def render_all(chapters_dir, out_dir, **kwargs):
    chapters_dir = Path(chapters_dir)
    notebooks = discover_notebooks(chapters_dir)
    if not notebooks:
        print(f'No notebooks found under {chapters_dir}/*/**/*.ipynb')
    n_ok = n_failed = 0
    for notebook in notebooks:
        target = output_dir_for(notebook, chapters_dir, out_dir)
        try:
            result = render_notebook(notebook, target, **kwargs)
            n_ok += 1
            print(f'[ok] {notebook} -> {target} '
                  f'({len(result["svg_paths"])} svg, {len(result["image_paths"])} images)')
        except Exception as exc:
            n_failed += 1
            print(f'[FAIL] {notebook}: {exc!r}')
    return n_ok, n_failed


def main(argv=None):
    parser = argparse.ArgumentParser(description='Render chapter notebooks to SVG + PNG')
    parser.add_argument('--chapters-dir', default='chapters')
    parser.add_argument('--out-dir', default='build')
    parser.add_argument('--notebook', help='render a single notebook instead of every chapter')
    parser.add_argument('--width', type=int, default=PAGE_WIDTH, help='page width in SVG units')
    parser.add_argument('--max-width', type=int, dest='width',
                        help=argparse.SUPPRESS)  # back-compat alias for --width
    parser.add_argument('--font-size', type=float, default=CODE_FONT_SIZE)
    parser.add_argument('--section-level', type=int, default=2,
                        help='split into files at headings up to this level (0 = single file)')
    parser.add_argument('--max-output-lines', type=int, default=MAX_OUTPUT_LINES,
                        help='elide text output longer than this (0 = never)')
    parser.add_argument('--keep-reprs', action='store_true',
                        help='keep <Figure size ...> style repr text next to figures')
    parser.add_argument('--no-images', action='store_true', help='skip PNG extraction')
    args = parser.parse_args(argv)

    options = {
        'width': args.width,
        'font_size': args.font_size,
        'split': args.section_level > 0,
        'section_level': max(args.section_level, 1),
        'max_output_lines': args.max_output_lines,
        'keep_reprs': args.keep_reprs,
        'extract_images': not args.no_images,
    }

    if args.notebook:
        notebook = Path(args.notebook)
        target = Path(args.out_dir) / notebook.stem
        try:
            result = render_notebook(notebook, target, **options)
        except Exception as exc:
            print(f'[FAIL] {notebook}: {exc!r}')
            return 1
        print(f'[ok] {notebook} -> {target} '
              f'({len(result["svg_paths"])} svg, {len(result["image_paths"])} images)')
        return 0

    n_ok, n_failed = render_all(args.chapters_dir, args.out_dir, **options)
    print(f'Rendered {n_ok} notebook(s), {n_failed} failure(s).')
    return 1 if n_failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
