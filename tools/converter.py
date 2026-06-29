import os
import json
import re
import base64
import io
import xml.etree.ElementTree as ET
from pathlib import Path
from pygments import highlight
from pygments.lexers import PythonLexer
from pygments.formatters import SvgFormatter
from pygments.styles import get_style_by_name
from PIL import Image
CHILL_BROWN = '#948979'
SOLARIZED_BACKGROUND_COLOR = '#fdf4e0'
CELL_WIDTH = 800
CANVAS_WIDTH = 950
OUTPUT_FONT_SIZE = 11

def wrap_text(text, max_chars_per_line=80, font_size=12):
    if not text:
        return text
    lines = text.split('\n')
    wrapped_lines = []
    for line in lines:
        if len(line) <= max_chars_per_line:
            wrapped_lines.append(line)
        else:
            words = line.split(' ')
            current_line = ''
            for word in words:
                if len(current_line + ' ' + word) > max_chars_per_line:
                    if current_line:
                        wrapped_lines.append(current_line)
                        current_line = word
                    else:
                        while len(word) > max_chars_per_line:
                            wrapped_lines.append(word[:max_chars_per_line])
                            word = word[max_chars_per_line:]
                        current_line = word
                elif current_line:
                    current_line += ' ' + word
                else:
                    current_line = word
            if current_line:
                wrapped_lines.append(current_line)
    return '\n'.join(wrapped_lines)

def extract_cell_data(cell):
    if cell.get('cell_type') == 'code':
        source = cell.get('source', [])
        if isinstance(source, list):
            code = ''.join(source)
        else:
            code = source
        execution_count = cell.get('execution_count')
        outputs = cell.get('outputs', [])
        output_items = []
        for output in outputs:
            if 'data' in output:
                if 'text/plain' in output['data']:
                    plain_text = output['data']['text/plain']
                    if isinstance(plain_text, list):
                        text_content = ''.join(plain_text)
                    else:
                        text_content = plain_text
                    output_items.append({'type': 'text', 'content': text_content.rstrip()})
                if 'image/png' in output['data']:
                    png_data = output['data']['image/png']
                    png_data = ''.join(png_data.split()) if isinstance(png_data, str) else png_data
                    output_items.append({'type': 'image', 'format': 'png', 'data': png_data})
                if 'image/jpeg' in output['data']:
                    jpeg_data = output['data']['image/jpeg']
                    jpeg_data = ''.join(jpeg_data.split()) if isinstance(jpeg_data, str) else jpeg_data
                    output_items.append({'type': 'image', 'format': 'jpeg', 'data': jpeg_data})
                if 'image/svg+xml' in output['data']:
                    svg_data = output['data']['image/svg+xml']
                    if isinstance(svg_data, list):
                        svg_data = ''.join(svg_data)
                    output_items.append({'type': 'image', 'format': 'svg', 'data': svg_data})
            elif 'text' in output:
                text_content = output['text']
                if isinstance(text_content, list):
                    text_content = ''.join(text_content)
                output_items.append({'type': 'text', 'content': text_content.rstrip()})
        return (code.strip(), output_items, execution_count)
    elif cell.get('cell_type') == 'markdown':
        source = cell.get('source', [])
        if isinstance(source, list):
            markdown_text = ''.join(source)
        else:
            markdown_text = source
        return (markdown_text.strip(), None, None)
    return (None, None, None)

def get_image_dimensions(image_data, image_format, max_width=CELL_WIDTH):
    if image_format == 'svg':
        try:
            width_match = re.search('width=["\\\'](\\d+(?:\\.\\d+)?)', image_data)
            height_match = re.search('height=["\\\'](\\d+(?:\\.\\d+)?)', image_data)
            if width_match and height_match:
                width = float(width_match.group(1))
                height = float(height_match.group(1))
                if width > max_width:
                    scale = max_width / width
                    width = max_width
                    height = height * scale
                return (int(width), int(height))
        except:
            pass
    default_width = min(400, max_width)
    default_height = 300
    return (default_width, default_height)

def create_image_element(image_data, image_format, x, y, max_width=CELL_WIDTH):
    width, height = get_image_dimensions(image_data, image_format, max_width)
    if image_format == 'svg':
        try:
            group = ET.Element('g')
            group.set('transform', f'translate({x}, {y})')
            svg_root = ET.fromstring(image_data)
            svg_root.set('width', str(width))
            svg_root.set('height', str(height))
            group.append(svg_root)
            return (group, width, height)
        except ET.ParseError:
            rect = ET.Element('rect')
            rect.set('x', str(x))
            rect.set('y', str(y))
            rect.set('width', str(width))
            rect.set('height', str(height))
            rect.set('fill', '#f0f0f0')
            rect.set('stroke', '#ccc')
            rect.set('stroke-width', '1')
            return (rect, width, height)
    else:
        img = ET.Element('image')
        img.set('x', str(x))
        img.set('y', str(y))
        img.set('width', str(width))
        img.set('height', str(height))
        mime_type = f'image/{image_format}'
        data_url = f'data:{mime_type};base64,{image_data}'
        img.set('href', data_url)
        return (img, width, height)

def simple_markdown_to_text(markdown_text):
    lines = markdown_text.split('\n')
    styled_lines = []
    for line in lines:
        line = line.strip()
        if line.startswith('# '):
            styled_lines.append((line[2:], {'type': 'h1', 'weight': 'bold', 'size': 18}))
        elif line.startswith('## '):
            styled_lines.append((line[3:], {'type': 'h2', 'weight': 'bold', 'size': 16}))
        elif line.startswith('### '):
            styled_lines.append((line[4:], {'type': 'h3', 'weight': 'bold', 'size': 14}))
        elif line.startswith('#### '):
            styled_lines.append((line[5:], {'type': 'h4', 'weight': 'bold', 'size': 13}))
        elif '**' in line:
            cleaned_line = line.replace('**', '')
            styled_lines.append((cleaned_line, {'type': 'bold', 'weight': 'bold', 'size': 12}))
        elif '*' in line and '**' not in line:
            cleaned_line = line.replace('*', '')
            styled_lines.append((cleaned_line, {'type': 'italic', 'style': 'italic', 'size': 12}))
        elif line.startswith('```'):
            continue
        elif line == '':
            styled_lines.append(('', {'type': 'empty', 'size': 12}))
        else:
            styled_lines.append((line, {'type': 'normal', 'size': 12}))
    return styled_lines

def create_text_element(text, x, y, font_family='Menlo', font_size=12, fill='black', font_weight='normal', font_style='normal'):
    text_elem = ET.Element('text')
    text_elem.set('x', str(x))
    text_elem.set('y', str(y))
    text_elem.set('font-family', font_family)
    text_elem.set('font-size', f'{font_size}px')
    text_elem.set('fill', fill)
    text_elem.set('font-weight', font_weight)
    if font_style != 'normal':
        text_elem.set('font-style', font_style)
    text_elem.text = text if text else ' '
    return text_elem

def create_multiline_text(text, x, y, font_family='Menlo', font_size=12, fill='black', line_height=1.4, max_width=None):
    if max_width:
        chars_per_line = int(max_width / (font_size * 0.6))
        text = wrap_text(text, max_chars_per_line=chars_per_line, font_size=font_size)
    lines = text.split('\n')
    text_group = ET.Element('g')
    for i, line in enumerate(lines):
        text_elem = create_text_element(line if line.strip() else ' ', x, y + i * font_size * line_height, font_family, font_size, fill)
        text_group.append(text_elem)
    return (text_group, len(lines) * font_size * line_height)

def create_markdown_cell_svg_group(cell_data, y_offset, font_family='Menlo', max_width=800):
    markdown_text, _, _ = extract_cell_data(cell_data)
    if markdown_text is None:
        return (None, 0)
    cell_group = ET.Element('g')
    margin = 20
    line_height = 1.5
    cell_spacing = 15
    styled_lines = simple_markdown_to_text(markdown_text)
    current_y = y_offset
    for text, style in styled_lines:
        font_size = style.get('size', 12)
        font_weight = style.get('weight', 'normal')
        font_style = style.get('style', 'normal')
        markdown_font = 'system-ui, -apple-system, sans-serif' if style['type'].startswith('h') else font_family
        text_elem = create_text_element(text, margin, current_y + font_size, markdown_font, font_size, '#333', font_weight, font_style)
        cell_group.append(text_elem)
        current_y += font_size * line_height
        if style['type'].startswith('h'):
            current_y += font_size * 0.3
    cell_height = current_y - y_offset + cell_spacing
    return (cell_group, cell_height)

def create_cell_svg_group(cell_data, y_offset, font_family='Menlo', font_size=12, max_width=800):
    if cell_data.get('cell_type') == 'markdown':
        return create_markdown_cell_svg_group(cell_data, y_offset, font_family, max_width)
    code, output_items, execution_count = extract_cell_data(cell_data)
    if code is None:
        return (None, 0)
    lexer = PythonLexer()
    formatter = SvgFormatter(style='solarized-light', fontfamily=font_family, fontsize=f'{font_size}px', linenos=False, noclasses=True, nobackground=True)
    code_svg = highlight(code, lexer, formatter)
    code_root = ET.fromstring(code_svg)
    cell_group = ET.Element('g')
    margin = 20
    execution_count_width = 60
    cell_padding = 12
    line_height = 1.4
    cell_spacing = 10
    code_lines = len(code.split('\n'))
    code_height = code_lines * font_size * line_height
    current_y = y_offset
    exec_count_text = f"[{execution_count or ' '}]:"
    exec_count_elem = create_text_element(exec_count_text, margin, current_y + font_size, font_family, font_size, CHILL_BROWN, 'normal')
    cell_group.append(exec_count_elem)
    code_x = margin + execution_count_width
    code_y = current_y
    code_width = min(max_width - code_x - margin, max(400, len(max(code.split('\n'), key=len)) * font_size * 0.6))
    input_bg = ET.Element('rect')
    input_bg.set('x', str(code_x - cell_padding))
    input_bg.set('y', str(code_y - cell_padding // 2))
    input_bg.set('width', str(CELL_WIDTH))
    input_bg.set('height', str(code_height + cell_padding))
    input_bg.set('fill', SOLARIZED_BACKGROUND_COLOR)
    input_bg.set('stroke', CHILL_BROWN)
    input_bg.set('opacity', '0.2')
    input_bg.set('stroke-width', '1')
    cell_group.append(input_bg)
    code_group = ET.Element('g')
    code_group.set('transform', f'translate({code_x}, {code_y})')
    for elem in code_root:
        if elem.tag.endswith('g') or elem.tag.endswith('text'):
            code_group.append(elem)
    cell_group.append(code_group)
    input_output_spacing = cell_padding
    current_y += code_height + input_output_spacing
    if output_items:
        output_exec_count = create_text_element(exec_count_text, margin, current_y + OUTPUT_FONT_SIZE, font_family, OUTPUT_FONT_SIZE, CHILL_BROWN, 'normal')
        cell_group.append(output_exec_count)
        for output_item in output_items:
            if output_item['type'] == 'text':
                available_width = CELL_WIDTH - cell_padding * 2
                output_group, output_height = create_multiline_text(output_item['content'], code_x, current_y + OUTPUT_FONT_SIZE, font_family, OUTPUT_FONT_SIZE, '#333', max_width=available_width)
                cell_group.append(output_group)
                current_y += output_height + cell_padding
            elif output_item['type'] == 'image':
                image_elem, img_width, img_height = create_image_element(output_item['data'], output_item['format'], code_x, current_y + cell_padding, max_width=CELL_WIDTH - cell_padding * 2)
                cell_group.append(image_elem)
                current_y += img_height + cell_padding * 2
    cell_height = current_y - y_offset
    cell_height += cell_spacing
    return (cell_group, cell_height)

def process_jupyter_notebook(notebook_path, output_path='notebook.svg', font_family='Menlo', font_size=12, max_width=900, split_sections=False):
    with open(notebook_path, 'r', encoding='utf-8') as f:
        notebook = json.load(f)
    if not split_sections:
        return _create_single_svg(notebook, output_path, font_family, font_size, max_width)
    return _create_section_svgs(notebook, output_path, font_family, font_size, max_width)

def _is_section_header(cell):
    if cell.get('cell_type') != 'markdown':
        return False
    markdown_text, _, _ = extract_cell_data(cell)
    if not markdown_text:
        return False
    lines = markdown_text.strip().split('\n')
    for line in lines:
        line = line.strip()
        if line.startswith('## ') and (not line.startswith('### ')):
            return True
        if line.startswith('# ') and (not line.startswith('## ')):
            return True
    return False

def _get_section_name(cell):
    markdown_text, _, _ = extract_cell_data(cell)
    if not markdown_text:
        return 'untitled'
    lines = markdown_text.strip().split('\n')
    for line in lines:
        line = line.strip()
        if line.startswith('# '):
            return line[2:].strip()
        elif line.startswith('## '):
            return line[3:].strip()
    return 'untitled'

def _sanitize_filename(name):
    name = re.sub('[<>:"/\\\\|?*]', '_', name)
    name = name.replace(' ', '_')
    name = re.sub('_+', '_', name)
    name = name.strip('_')
    name = name[:50]
    return name or 'section'

def _create_section_svgs(notebook, output_path, font_family, font_size, max_width):
    cells = notebook.get('cells', [])
    if not cells:
        print('No cells found in notebook')
        return []
    output_dir = os.path.dirname(output_path) if os.path.dirname(output_path) else '.'
    base_name = os.path.splitext(os.path.basename(output_path))[0]
    sections = []
    current_section_cells = []
    current_section_name = 'introduction'
    section_counter = 0
    for i, cell in enumerate(cells):
        if _is_section_header(cell):
            if current_section_cells:
                sections.append({'name': current_section_name, 'cells': current_section_cells.copy(), 'number': section_counter})
                section_counter += 1
            current_section_name = _get_section_name(cell)
            current_section_cells = [cell]
        else:
            current_section_cells.append(cell)
    if current_section_cells:
        sections.append({'name': current_section_name, 'cells': current_section_cells.copy(), 'number': section_counter})
    if not sections:
        print('No sections found - creating single file')
        return _create_single_svg(notebook, output_path, font_family, font_size, max_width)
    svg_contents = []
    created_files = []
    for section in sections:
        safe_name = _sanitize_filename(section['name'])
        section_filename = f"{base_name}_{section['number']:02d}_{safe_name}.svg"
        section_path = os.path.join(output_dir, section_filename)
        svg_content = _create_svg_from_cells(section['cells'], section_path, font_family, font_size, max_width)
        if svg_content:
            svg_contents.append(svg_content)
            created_files.append(section_path)
    print(f'Created {len(created_files)} section SVGs:')
    for file_path in created_files:
        print(f'  - {file_path}')
    return svg_contents

def _create_svg_from_cells(cells, output_path, font_family, font_size, max_width):
    svg = ET.Element('svg')
    svg.set('xmlns', 'http://www.w3.org/2000/svg')
    margin = 20
    current_y = margin
    actual_width = 0
    processed_cell_count = 0
    for cell in cells:
        cell_type = cell.get('cell_type')
        if cell_type == 'code':
            code, _, _ = extract_cell_data(cell)
            if code and code.strip():
                processed_cell_count += 1
                cell_group, cell_height = create_cell_svg_group(cell, current_y, font_family, font_size, max_width)
                if cell_group is not None:
                    svg.append(cell_group)
                    current_y += cell_height
                    code_lines = code.split('\n')
                    max_line_length = max((len(line) for line in code_lines)) if code_lines else 0
                    estimated_width = margin + 60 + max_line_length * font_size * 0.6 + 40
                    actual_width = max(actual_width, min(estimated_width, max_width))
        elif cell_type == 'markdown':
            markdown_text, _, _ = extract_cell_data(cell)
            if markdown_text and markdown_text.strip():
                processed_cell_count += 1
                cell_group, cell_height = create_markdown_cell_svg_group(cell, current_y, font_family, max_width)
                if cell_group is not None:
                    svg.append(cell_group)
                    current_y += cell_height
                    lines = markdown_text.split('\n')
                    max_line_length = max((len(line) for line in lines)) if lines else 0
                    estimated_width = margin + max_line_length * 8 + 40
                    actual_width = max(actual_width, min(estimated_width, max_width))
    if processed_cell_count == 0:
        print(f'No content found for section: {output_path}')
        return None
    total_height = current_y + margin
    final_width = max(CANVAS_WIDTH, actual_width)
    svg.set('width', f'{final_width}px')
    svg.set('height', f'{total_height}px')
    svg.set('viewBox', f'0 0 {final_width} {total_height}')
    overall_bg = ET.Element('rect')
    overall_bg.set('x', '0')
    overall_bg.set('y', '0')
    overall_bg.set('width', str(final_width))
    overall_bg.set('height', str(total_height))
    overall_bg.set('fill', '#ffffff')
    svg.insert(0, overall_bg)
    svg_string = ET.tostring(svg, encoding='unicode')
    svg_string = '<?xml version="1.0" encoding="UTF-8"?>\n' + svg_string
    output_dir = os.path.dirname(output_path) if os.path.dirname(output_path) else '.'
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(svg_string)
    return svg_string

def _create_single_svg(notebook, output_path, font_family, font_size, max_width):
    svg = ET.Element('svg')
    svg.set('xmlns', 'http://www.w3.org/2000/svg')
    margin = 20
    current_y = margin
    actual_width = 0
    processed_cell_count = 0
    for i, cell in enumerate(notebook.get('cells', [])):
        cell_type = cell.get('cell_type')
        if cell_type == 'code':
            code, _, _ = extract_cell_data(cell)
            if code and code.strip():
                processed_cell_count += 1
                cell_group, cell_height = create_cell_svg_group(cell, current_y, font_family, font_size, max_width)
                if cell_group is not None:
                    svg.append(cell_group)
                    current_y += cell_height
                    code_lines = code.split('\n')
                    max_line_length = max((len(line) for line in code_lines)) if code_lines else 0
                    estimated_width = margin + 60 + max_line_length * font_size * 0.6 + 40
                    actual_width = max(actual_width, min(estimated_width, max_width))
        elif cell_type == 'markdown':
            markdown_text, _, _ = extract_cell_data(cell)
            if markdown_text and markdown_text.strip():
                processed_cell_count += 1
                cell_group, cell_height = create_markdown_cell_svg_group(cell, current_y, font_family, max_width)
                if cell_group is not None:
                    svg.append(cell_group)
                    current_y += cell_height
                    lines = markdown_text.split('\n')
                    max_line_length = max((len(line) for line in lines)) if lines else 0
                    estimated_width = margin + max_line_length * 8 + 40
                    actual_width = max(actual_width, min(estimated_width, max_width))
    if processed_cell_count == 0:
        print('No code or markdown cells found in notebook')
        return None
    total_height = current_y + margin
    final_width = max(CANVAS_WIDTH, actual_width)
    svg.set('width', f'{final_width}px')
    svg.set('height', f'{total_height}px')
    svg.set('viewBox', f'0 0 {final_width} {total_height}')
    overall_bg = ET.Element('rect')
    overall_bg.set('x', '0')
    overall_bg.set('y', '0')
    overall_bg.set('width', str(final_width))
    overall_bg.set('height', str(total_height))
    overall_bg.set('fill', '#ffffff')
    svg.insert(0, overall_bg)
    svg_string = ET.tostring(svg, encoding='unicode')
    svg_string = '<?xml version="1.0" encoding="UTF-8"?>\n' + svg_string
    output_dir = os.path.dirname(output_path) if os.path.dirname(output_path) else '.'
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(svg_string)
    print(f'Combined notebook SVG saved to: {output_path}')
    print(f'Processed {processed_cell_count} cells (code and markdown)')
    return svg_string

def extract_and_save_output_images(notebook_path, output_dir='output_images', image_prefix='img'):
    with open(notebook_path, 'r', encoding='utf-8') as f:
        notebook = json.load(f)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    saved_images = []
    image_counter = 0
    for cell_idx, cell in enumerate(notebook.get('cells', [])):
        if cell.get('cell_type') == 'code':
            outputs = cell.get('outputs', [])
            for output_idx, output in enumerate(outputs):
                if output.get('output_type') in ['display_data', 'execute_result']:
                    data = output.get('data', {})
                    for mime_type in ['image/png', 'image/jpeg', 'image/jpg']:
                        if mime_type in data:
                            image_data = data[mime_type]
                            if isinstance(image_data, list):
                                image_data = ''.join(image_data)
                            try:
                                image_bytes = base64.b64decode(image_data)
                                image = Image.open(io.BytesIO(image_bytes))
                                extension = 'png'
                                filename = f'{image_prefix}_{image_counter:03d}_cell{cell_idx}.{extension}'
                                filepath = os.path.join(output_dir, filename)
                                if image.mode in ('RGBA', 'LA', 'P'):
                                    image.save(filepath, 'PNG')
                                else:
                                    if image.mode != 'RGB':
                                        image = image.convert('RGB')
                                    image.save(filepath, 'PNG')
                                saved_images.append(filepath)
                                image_counter += 1
                                print(f'Saved image: {filepath}')
                            except Exception as e:
                                print(f'Failed to process image in cell {cell_idx}, output {output_idx}: {e}')
    print(f'Extracted {len(saved_images)} images to {output_dir}')
    return saved_images

def process_jupyter_notebook_with_png_extraction(notebook_path, output_path='notebook.svg', font_family='Menlo', font_size=12, max_width=900, split_sections=False, extract_images=True, image_output_dir=None):
    svg_result = process_jupyter_notebook(notebook_path, output_path, font_family, font_size, max_width, split_sections)
    result = {'svg_content': svg_result, 'image_paths': []}
    if extract_images:
        if image_output_dir is None:
            svg_dir = os.path.dirname(output_path) if os.path.dirname(output_path) else '.'
            svg_base = os.path.splitext(os.path.basename(output_path))[0]
            image_output_dir = os.path.join(svg_dir, f'{svg_base}_images')
        image_paths = extract_and_save_output_images(notebook_path, image_output_dir)
        result['image_paths'] = image_paths
    return result
import argparse

def discover_notebooks(chapters_dir):
    chapters_dir = Path(chapters_dir)
    return sorted((p for p in chapters_dir.glob('*/notebooks/*.ipynb') if '.ipynb_checkpoints' not in p.parts))

def output_dir_for(notebook_path, chapters_dir, out_dir):
    notebook_path = Path(notebook_path)
    chapters_dir = Path(chapters_dir)
    chapter = notebook_path.relative_to(chapters_dir).parts[0]
    return Path(out_dir) / chapter / notebook_path.stem

def render_all(chapters_dir, out_dir, max_width=650):
    chapters_dir = Path(chapters_dir)
    n_ok = n_failed = 0
    for nb in discover_notebooks(chapters_dir):
        target = output_dir_for(nb, chapters_dir, out_dir)
        target.mkdir(parents=True, exist_ok=True)
        out_path = str(target) + '/'
        try:
            process_jupyter_notebook_with_png_extraction(str(nb), out_path, split_sections=True, max_width=max_width)
            extract_and_save_output_images(str(nb), out_path)
            n_ok += 1
            print(f'[ok] {nb} -> {target}')
        except Exception as exc:
            n_failed += 1
            print(f'[FAIL] {nb}: {exc!r}')
    return (n_ok, n_failed)

def main(argv=None):
    parser = argparse.ArgumentParser(description='Render chapter notebooks to SVG + PNG')
    parser.add_argument('--chapters-dir', default='chapters')
    parser.add_argument('--out-dir', default='build')
    parser.add_argument('--max-width', type=int, default=650)
    args = parser.parse_args(argv)
    n_ok, n_failed = render_all(args.chapters_dir, args.out_dir, args.max_width)
    print(f'Rendered {n_ok} notebook(s), {n_failed} failure(s).')
    return 1 if n_failed else 0
if __name__ == '__main__':
    raise SystemExit(main())
