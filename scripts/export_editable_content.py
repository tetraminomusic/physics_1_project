"""Extract the editable report/deck model from the canonical PDF builder.

Text, captions, tables and numeric results remain single-sourced.
"""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    tree = ast.parse((ROOT/'scripts'/'build_documents.py').read_text())
    results = json.loads((ROOT/'output'/'data'/'results.json').read_text())
    passed = 82
    blocks = []
    class Doc:
        def __init__(self, *a, **kw): pass
        def build(self, story, **kw): blocks.extend(story)
    env = {'OUT': ROOT/'output', 'A4': (595.2756, 841.8898), 'footer': None,
           'styles': {'HeadingRU': 'heading', 'SubRU': 'subheading'},
           'Paragraph': lambda text, style: dict(kind=style, text=text),
           'paragraph': lambda text, small=False: dict(kind='caption' if small else 'paragraph', text=text),
           'table': lambda rows, widths=None: dict(kind='table', rows=rows, widths=widths),
           'image': lambda name, width=490: dict(kind='image', name=name, width=width),
           'Spacer': lambda *args: dict(kind='spacer'),
           'PageBreak': lambda: dict(kind='pagebreak'), 'SimpleDocTemplate': Doc}
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'make_report')
    exec(compile(ast.Module(body=[fn], type_ignores=[]), '<canonical-report>', 'exec'), env)
    env['make_report'](results, passed)
    slides = [dict(number=1, title='Струна гитары и рояля', text='Изгибная жёсткость, численная дисперсия и звук', image='string', note='Как отличить физическую негармоничность от ошибки численного метода? 40 секунд.')]
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'make_slides')
    for node in fn.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == 'slide':
            args = [eval(compile(ast.Expression(arg), '<canonical-slide>', 'eval'), {'r': results, 'passed': passed}) for arg in node.value.args]
            number, title, text, image, note = args
            slides.append(dict(number=number, title=title, text=text, image=image, note=note))
    output = ROOT/'tmp'/'editable'/'content.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(report=blocks, slides=slides), ensure_ascii=False, indent=2))
    print('Exported', len(blocks), 'report blocks and', len(slides), 'slides')


if __name__ == '__main__':
    main()
