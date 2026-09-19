"""Self-tests for the notebook renderer: python tools/test_converter.py

Plain asserts, no test framework, so CI needs nothing beyond the render deps.
"""

import json
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import converter as c  # noqa: E402


def code_cell(source, outputs=None, count=1):
    return {'cell_type': 'code', 'execution_count': count, 'metadata': {},
            'source': source, 'outputs': outputs or []}


def md_cell(source):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': source}


def notebook(cells):
    return {'cells': cells, 'nbformat': 4, 'nbformat_minor': 5,
            'metadata': {'kernelspec': {'language': 'python', 'name': 'python3'}}}


def test_terminal_cleanup():
    esc = '\x1b'
    text = f'{esc}[32mgreen{esc}[0m\nstep 1\rstep 2\ttabbed\n'
    assert c.clean_terminal_text(text) == 'green\nstep 2    tabbed\n'
    assert c.clean_terminal_text('plain') == 'plain'


def test_repr_noise_filter():
    cell = code_cell('fig', [{'output_type': 'execute_result', 'execution_count': 1,
                              'metadata': {},
                              'data': {'text/plain': '<Figure size 640x480 with 1 Axes>',
                                       'image/png': 'iVBOR'}}])
    items = c.extract_outputs(cell)
    assert [i['kind'] for i in items] == ['image'], items
    text_only = code_cell('x', [{'output_type': 'execute_result', 'execution_count': 1,
                                 'metadata': {},
                                 'data': {'text/plain': '<Figure size 640x480 with 0 Axes>'}}])
    assert c.extract_outputs(text_only) == []
    assert c.extract_outputs(text_only, keep_reprs=True)[0]['kind'] == 'text'


def test_html_falls_back_to_plain():
    cell = code_cell('df', [{'output_type': 'execute_result', 'execution_count': 1,
                             'metadata': {},
                             'data': {'text/html': '<table/>', 'text/plain': '   a  b'}}])
    items = c.extract_outputs(cell)
    assert items[0]['kind'] == 'text' and items[0]['content'] == '   a  b'


def test_error_output():
    esc = '\x1b'
    cell = code_cell('boom()', [{'output_type': 'error', 'ename': 'ValueError',
                                 'evalue': 'boom',
                                 'traceback': [f'{esc}[0;31mValueError{esc}[0m: boom']}])
    items = c.extract_outputs(cell)
    assert items[0]['kind'] == 'error' and items[0]['content'] == 'ValueError: boom'


def test_code_lexing_and_magics():
    lines = c.lex_code_lines('%matplotlib inline\nx = 1  # note\n', c.PythonLexer())
    assert ''.join(r.text for r in lines[0]) == '%matplotlib inline'
    assert all(r.fill == c.MAGIC_COLOR for r in lines[0])
    assert any(r.fill == c.CHILL_BROWN and r.italic for r in lines[1]), lines[1]


def test_code_wrapping_keeps_every_character():
    source = 'x = ' + ' + '.join(f'name_{i}' for i in range(60))
    lines = c.lex_code_lines(source, c.PythonLexer())
    wrapped = c.wrap_code_lines(lines, 40)
    assert len(wrapped) > 1
    joined = ''.join(''.join(r.text for r in runs).strip() if cont else ''.join(r.text for r in runs)
                     for runs, cont in wrapped)
    assert joined.replace(' ', '') == source.replace(' ', '')


def test_wrap_runs_does_not_split_on_rounding():
    text = 'top-1'
    width = c.sans_width(text, 12.5, bold=True)
    run = c.Run(text, size=12.5, bold=True)
    assert len(c.wrap_runs([run], width - 1e-12, 12.5)) == 1


def test_markdown_blocks():
    blocks = c.parse_markdown_blocks(
        '# Title\n---\nBody **text**.\n\n- item one\n- item two\n\n'
        '| a | b |\n|---|---|\n| 1 | 2 |\n\n```python\nx = 1\n```\n'
        '> quoted\n\n![alt](attachment:x.png)\n')
    kinds = [b['type'] for b in blocks]
    assert kinds == ['heading', 'hr', 'paragraph', 'list', 'list', 'table',
                     'code', 'quote', 'image'], kinds
    assert blocks[5]['header'] == ['a', 'b'] and blocks[5]['rows'] == [['1', '2']]
    assert blocks[8]['src'] == 'attachment:x.png'


def test_latex_prettifier():
    assert c.prettify_latex(r'\cos(x)^2 + \alpha_1') == 'cos(x)² + α₁'
    assert c.prettify_latex(r'\frac{a}{b}') == '(a)/(b)'
    assert c.prettify_latex('no latex here') == 'no latex here'


def test_math_is_typeset_when_mathtext_is_available():
    if c._MATH_PARSER is None:
        return                                  # no matplotlib: fallback only
    art = c.render_math(r'\cos(x)')
    assert art is not None and art.d.startswith('M')
    assert art.width > 0 and art.ascent > 0
    # \big/\Big and \begin{...} are TeX, not mathtext; both are rewritten
    assert c.render_math(r'\Big[ x \Big]') is not None
    assert c.render_math(r'\begin{cases} a & b \\ c & d \end{cases}') is not None
    assert c.render_math(r'\begin{bmatrix} a \\[6pt] b \end{bmatrix}') is not None
    assert c.render_math(r'\nosuchcommand{x}') is None       # nonsense stays None


def test_math_inside_emphasis_still_typesets():
    for src, bold, italic in [(r'**bold $\theta$ here**', True, False),
                              (r'*"quoted $\theta$ here"*', False, True)]:
        runs = c.parse_inline(src, 10)
        assert sum(r.text == '\u03b8' for r in runs) == 1, [r.text for r in runs]
        assert all(r.bold is bold and r.italic is italic for r in runs), src
        assert '$' not in ''.join(r.text for r in runs), src
    # emphasis with no math still collapses to plain styled text
    plain = c.parse_inline('*italic no math*', 10)
    assert [r.text for r in plain] == ['italic no math'] and plain[0].italic


def test_math_reaches_the_svg_and_still_wraps():
    cells = [md_cell('# Math\n\nInline $\\cos(x)$ here.\n\n$$\n\\cos(x+y)\n$$\n')]
    renderer = c.Renderer(notebook(cells))
    xml = renderer.render_cells(cells, None)
    root = ET.fromstring(xml[xml.index('<svg'):])
    paths = root.findall('.//{http://www.w3.org/2000/svg}path')
    if c._MATH_PARSER is None:
        assert 'cos(x)' in xml                  # unicode fallback still shows
    else:
        assert len(paths) >= 2, len(paths)      # one outline per equation
    # an equation is one word: it is never broken across lines
    run = c.Run('cos(x)', math=c.render_math(r'\cos(x)'))
    lines = c.wrap_runs([c.Run('word ' * 40), run], 100, 12)
    assert sum(1 for _, rs in lines for r in rs if r.math is not None) == 1 or \
        c._MATH_PARSER is None


def test_section_split_ignores_fenced_headings():
    cells = [md_cell('# Intro'), code_cell('a = 1'),
             md_cell('```\n## not a heading\n```'),
             md_cell('## Real Section'), code_cell('b = 2')]
    sections = c.split_sections(cells)
    assert [s['title'] for s in sections] == ['Intro', 'Real Section'], sections
    assert c.sanitize_filename('3.1 When Deep/Learning "Stopped"') == '3.1_When_DeepLearning_Stopped'


def test_bad_cell_does_not_lose_the_notebook():
    broken = {'cell_type': 'code', 'execution_count': 1, 'metadata': {},
              'source': 'ok = 1', 'outputs': [{'output_type': 'display_data',
                                               'data': {'image/png': 'not base64 !!'},
                                               'metadata': {}}]}
    renderer = c.Renderer(notebook([broken, code_cell('after = 2')]))
    xml = renderer.render_cells([broken, code_cell('after = 2')], None)
    assert xml and 'after' in xml
    ET.fromstring(xml[xml.index('<svg'):])


def test_end_to_end_render():
    esc = '\x1b'
    cells = [
        md_cell('# Chapter\nIntro paragraph with `code`.'),
        code_cell('import numpy as np\n\n\ndef f(x):\n    return x  # comment',
                  [{'output_type': 'stream', 'name': 'stdout', 'text': 'a\n  indented\n'},
                   {'output_type': 'stream', 'name': 'stderr', 'text': f'{esc}[33mwarn{esc}[0m\n'}]),
        md_cell('## Second Section'),
        code_cell('g()', [{'output_type': 'display_data', 'metadata': {}, 'data': {
            'image/svg+xml': '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="50">'
                             '<rect id="r" width="10" height="10"/></svg>'}}]),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'nb.ipynb'
        path.write_text(json.dumps(notebook(cells)), encoding='utf-8')
        result = c.render_notebook(path, Path(tmp) / 'out')
        names = [Path(p).name for p in result['svg_paths']]
        assert names == ['nb_00_Chapter.svg', 'nb_01_Second_Section.svg'], names
        first = (Path(tmp) / 'out' / names[0]).read_text(encoding='utf-8')
        root = ET.fromstring(first[first.index('<svg'):])
        assert root.get('width') == f'{c.PAGE_WIDTH}px'
        assert 'xml:space="preserve"' in first          # indentation survives
        assert '  indented' in first          # ... including in output text
        second = (Path(tmp) / 'out' / names[1]).read_text(encoding='utf-8')
        assert re.search(r'id="io\d+_r"', second)       # embedded SVG ids are namespaced
        manifest = json.loads((Path(tmp) / 'out' / 'index.json').read_text())
        assert manifest['sections'] == names


def test_discovery_finds_both_chapter_layouts():
    with tempfile.TemporaryDirectory() as tmp:
        chapters = Path(tmp) / 'chapters'
        loose = chapters / '02-rl' / 'rl_1.ipynb'                  # the convention
        nested = chapters / '07-grokking' / 'notebooks' / 'train.ipynb'  # still found
        hidden = chapters / '02-rl' / '.ipynb_checkpoints' / 'rl_1-checkpoint.ipynb'
        for path in (nested, loose, hidden):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('{}', encoding='utf-8')
        found = c.discover_notebooks(chapters)
        assert found == [loose, nested], found
        assert c.output_dir_for(loose, chapters, 'build') == Path('build/02-rl/rl_1')
        assert c.output_dir_for(nested, chapters, 'build') == Path('build/07-grokking/train')


def test_stale_output_is_cleaned():
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / 'out'
        (target / 'images').mkdir(parents=True)
        stale = target / 'nb_00_Old_Name.svg'
        stale.write_text('<svg/>', encoding='utf-8')
        path = Path(tmp) / 'nb.ipynb'
        path.write_text(json.dumps(notebook([md_cell('# New Name'), code_cell('x = 1')])),
                        encoding='utf-8')
        c.render_notebook(path, target)
        assert not stale.exists()
        assert (target / 'nb_00_New_Name.svg').exists()


def main():
    tests = [value for name, value in sorted(globals().items()) if name.startswith('test_')]
    failures = 0
    for test in tests:
        try:
            test()
            print(f'  ok   {test.__name__}')
        except Exception as exc:
            failures += 1
            print(f'  FAIL {test.__name__}: {exc!r}')
    print(f'{len(tests) - failures}/{len(tests)} passed')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
