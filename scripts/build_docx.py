"""Editable Word report from the canonical report content (no PDF screenshots)."""
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
import json
import re
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]


class Runs(HTMLParser):
    def __init__(self, paragraph):
        super().__init__()
        self.p, self.flags = paragraph, set()
    def handle_starttag(self, tag, attrs):
        if tag == 'br': self.p.add_run().add_break()
        else: self.flags.add(tag)
    def handle_endtag(self, tag): self.flags.discard(tag)
    def handle_data(self, data):
        run = self.p.add_run(data)
        run.bold = 'b' in self.flags
        run.italic = 'i' in self.flags
        run.font.subscript = 'sub' in self.flags
        run.font.superscript = 'sup' in self.flags or 'super' in self.flags


def rich(p, text):
    Runs(p).feed(text)


def main():
    blocks = json.loads((ROOT/'tmp'/'editable'/'content.json').read_text())['report']
    doc = Document()
    section = doc.sections[0]
    # Preserve the A4 format of the existing report.
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.left_margin = section.right_margin = Cm(1.55)
    section.top_margin, section.bottom_margin = Cm(1.8), Cm(1.6)
    section.header_distance = section.footer_distance = Cm(.7)
    normal = doc.styles['Normal']
    normal.font.name, normal.font.size = 'Arial', Pt(10.5)
    normal.font.color.rgb = RGBColor(20, 34, 53)
    normal.paragraph_format.line_spacing = 1.14
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.widow_control = True
    for name, size in [('Title', 22), ('Heading 1', 19), ('Heading 2', 12)]:
        s = doc.styles[name]
        s.font.name, s.font.size, s.font.bold = 'Arial', Pt(size), True
        s.font.color.rgb = RGBColor(0, 0, 0)
        s.paragraph_format.space_before = Pt(6 if name == 'Heading 2' else 0)
        s.paragraph_format.space_after = Pt(10)
        s.paragraph_format.keep_with_next = True
        ppr = s.element.find(qn('w:pPr'))
        if ppr is not None:
            for b in list(ppr.findall(qn('w:pBdr'))): ppr.remove(b)
    cap = doc.styles['Caption']
    cap.font.name, cap.font.size = 'Arial', Pt(9)
    cap.font.italic = False
    cap.font.color.rgb = RGBColor(82, 96, 116)
    cap.paragraph_format.space_after = Pt(8)
    hp = section.header.paragraphs[0]
    hp.text = 'Струна гитары и рояля / А2 / Вычислительная механика'
    hp.style = doc.styles['Normal']
    for run in hp.runs:
        run.font.size = Pt(8)
        run.font.color.rgb = RGBColor(0, 0, 0)
    fp = section.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    fp.add_run('Страница ')
    field = OxmlElement('w:fldSimple')
    field.set(qn('w:instr'), 'PAGE')
    fp._p.append(field)
    for run in fp.runs: run.font.size = Pt(8)
    figure_no, first_title = 0, True
    for block in blocks:
        kind = block['kind']
        if kind == 'heading':
            text = block['text'].replace(':', '')
            p = doc.add_paragraph(style='Title' if first_title else 'Heading 1')
            p.add_run(text)
            if first_title:
                doc.add_paragraph('Автор: ____________________    Группа: ____________')
            first_title = False
        elif kind == 'subheading':
            doc.add_paragraph(block['text'], style='Heading 2')
        elif kind == 'pagebreak':
            doc.add_page_break()
        elif kind == 'spacer':
            pass
        elif kind == 'paragraph':
            rich(doc.add_paragraph(), block['text'])
        elif kind == 'caption':
            p = doc.add_paragraph(style='Caption')
            rich(p, f'Рисунок {figure_no}. '+block['text'])
        elif kind == 'image':
            figure_no += 1
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_after = Pt(3)
            p.add_run().add_picture(str(ROOT/'output'/'figures'/f'{block["name"]}.png'), width=Cm(17.2))
            doc.inline_shapes[-1]._inline.docPr.set('descr', block['name'].replace('_', ' '))
        elif kind == 'table':
            rows = block['rows']
            widths = block['widths'] or [490/len(rows[0])]*len(rows[0])
            t = doc.add_table(rows=0, cols=len(rows[0]))
            t.alignment, t.autofit = WD_TABLE_ALIGNMENT.CENTER, False
            for col, width in zip(t.columns, widths): col.width = Cm(17.6*width/sum(widths))
            for i, row in enumerate(rows):
                cells = t.add_row().cells
                trpr = t.rows[-1]._tr.get_or_add_trPr()
                trpr.append(OxmlElement('w:cantSplit'))
                if i == 0: trpr.append(OxmlElement('w:tblHeader'))
                for j, (cell, value) in enumerate(zip(cells, row)):
                    cell.width = Cm(17.6*widths[j]/sum(widths))
                    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                    props = cell._tc.get_or_add_tcPr()
                    shade = OxmlElement('w:shd')
                    shade.set(qn('w:fill'), 'E6EEF5' if i == 0 else 'FFFFFF')
                    props.append(shade)
                    borders = OxmlElement('w:tcBorders')
                    for edge in ['top', 'left', 'bottom', 'right']:
                        b = OxmlElement('w:'+edge)
                        for k, v in [('val', 'single'), ('sz', '4'), ('color', 'D9D9D9')]: b.set(qn('w:'+k), v)
                        borders.append(b)
                    props.append(borders)
                    margins = OxmlElement('w:tcMar')
                    for edge in ['top', 'bottom', 'left', 'right']:
                        el = OxmlElement('w:'+edge); el.set(qn('w:w'), '95'); el.set(qn('w:type'), 'dxa'); margins.append(el)
                    props.append(margins)
                    p = cell.paragraphs[0]
                    p.paragraph_format.space_after = Pt(2)
                    p.paragraph_format.line_spacing = 1.05
                    if j: p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    rich(p, str(value))
                    for run in p.runs:
                        run.font.size = Pt(9)
                        run.font.color.rgb = RGBColor(0, 0, 0)
                        if i == 0: run.bold = True
            doc.add_paragraph().paragraph_format.space_after = Pt(1)
    doc.core_properties.title = 'Струна гитары и рояля Изгибная жёсткость и звук'
    doc.core_properties.subject = 'Учебный проект А2 по вычислительной механике'
    doc.core_properties.author = ''
    output = ROOT/'output'/'editable'/'string_project_report.docx'
    doc.save(output)
    print(output)


if __name__ == '__main__': main()
