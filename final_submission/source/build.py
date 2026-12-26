"""Render the editable and submission versions of the defense materials."""

from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image as PillowImage
from docx import Document
from docx.shared import Inches
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Pt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from report_content import REPO, report_pages
from slides_content import SLIDES


OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parent
ART = OUT / 'source' / 'figures'
ART.mkdir(exist_ok=True)
TEAM = ['Kuralbay Yersultan', 'Murataly Margulan', 'Mubarak Nurlybay']
INK, GREEN, PAPER, LIGHT, MUTED = '#192F2B', '#167565', '#FAF9F6', '#E5EDE7', '#4B625B'
ORANGE, GRAY = '#A15D35', '#72847E'
WIDTH, HEIGHT = A4


def load(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


manifest = load('frontend/research-data/dynamic-experiments.json')
experiments = manifest['experiments']
metrics = {
    'static': load('project/models/static/metadata.json')['test_metrics'],
    'full': experiments['full']['evaluations'][0],
    'shared': experiments['shared']['evaluations'][0],
    'new': experiments['lopo-new8']['ranking'][0],
    'webcam': manifest['webcam']['external-new8'],
    'jz': load('project/experiments/motion_letters_jz_balanced_v1/report.json'),
}
assert (metrics['full']['correct'], metrics['full']['samples']) == (172, 183)
assert (metrics['webcam']['completed'], metrics['webcam']['known']['attempts']) == (38, 32)
assert metrics['webcam']['known']['outcomes'] == {'correct': 27, 'rejected_known': 3, 'wrong_or_extra_word': 2}
assert metrics['jz']['test']['correct'] == 2


def figures():
    fig, ax = plt.subplots(figsize=(11.6, 3.8))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 116), ylim=(0, 38))
    ax.axis('off')
    def box(x, y, w, h, heading, body, fill=LIGHT):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.35,rounding_size=.8',
                                    facecolor=fill, edgecolor='#B9CEC4'))
        ax.text(x+w/2,y+h-3,heading,ha='center',va='top',color=INK,weight='bold',fontsize=11)
        ax.text(x+w/2,y+h-7,body,ha='center',va='top',color=INK,fontsize=9,linespacing=1.35)
    def arrow(x, y, xx, yy):
        ax.annotate('', (xx, yy), (x, y), arrowprops=dict(arrowstyle='->', color=GREEN, lw=1.8))
    box(2, 15, 18, 15, 'Webcam', 'Start on user action\nOne isolated sign')
    box(25, 15, 27, 15, 'Browser', 'MediaPipe landmarks\nTimed clip or live event\nVideo stays in the tab')
    box(59, 15, 27, 15, 'Local Python API', 'Validate landmark event\nStatic or temporal classifier\nLabel, choices or retry')
    box(94, 15, 20, 15, 'Interface', 'Editable transcript\nAcademy feedback')
    for start, end in [(20,25),(52,59),(86,94)]:
        arrow(start,22.5,end,22.5)
    box(59, 1, 27, 10, 'Model artifacts', 'Versioned local checkpoints', '#F2F2EB')
    arrow(72.5,11,72.5,15)
    fig.savefig(ART/'architecture.png', dpi=200, facecolor=PAPER)
    plt.close(fig)

    rows = experiments['lopo-new8']['ranking']
    fig, ax = plt.subplots(figsize=(8.7, 2.25))
    fig.subplots_adjust(left=.19, right=.94, top=.90, bottom=.30)
    ax.barh([row['model'] for row in rows], [100*row['f1_macro'] for row in rows],
            color=[GREEN, GRAY], height=.44)
    for i,row in enumerate(rows):
        ax.text(100*row['f1_macro']+1.5, i, f'{row["f1_macro"]:.2%}', va='center', color=INK, weight='bold')
    ax.invert_yaxis()
    ax.set(xlim=(0,100),xlabel='Mean macro F1 (%)')
    ax.set_axisbelow(True)
    ax.grid(axis='x', linewidth=.55, alpha=.3)
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.tick_params(length=0, colors=INK)
    ax.set_facecolor(PAPER)
    fig.savefig(ART/'lopo.png', dpi=200, facecolor=PAPER)
    plt.close(fig)

    counts = metrics['webcam']['known']['outcomes']
    fig, ax = plt.subplots(figsize=(8.0, 2.65))
    fig.subplots_adjust(left=.18, right=.97, top=.92, bottom=.30)
    for i, (label, key, color) in enumerate([
        ('Correct','correct',GREEN), ('Wrong','wrong_or_extra_word',ORANGE), ('Rejected','rejected_known',GRAY),
    ]):
        value = counts[key]
        ax.barh(i, value, color=color, height=.52)
        ax.text(value+.6, i, str(value), va='center', color=INK, weight='bold', fontsize=12)
    ax.set(yticks=range(3), yticklabels=['Correct','Wrong','Rejected'], xlim=(0,32), xlabel='Prompted sign windows')
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis='x', linewidth=.55, alpha=.3)
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.tick_params(length=0, colors=INK)
    ax.set_facecolor(PAPER)
    fig.savefig(ART/'webcam.png', dpi=200, facecolor=PAPER)
    plt.close(fig)


def report():
    styles = {
        'title': ParagraphStyle('title', fontName='Helvetica-Bold', fontSize=30, leading=35, textColor=colors.HexColor(INK), spaceAfter=20),
        'section': ParagraphStyle('section', fontName='Helvetica-Bold', fontSize=24, leading=29, textColor=colors.HexColor(INK), spaceAfter=16),
        'h': ParagraphStyle('h', fontName='Helvetica-Bold', fontSize=13, leading=17, textColor=colors.HexColor(GREEN), spaceBefore=11, spaceAfter=5),
        'p': ParagraphStyle('p', fontName='Helvetica', fontSize=11.3, leading=17.3, textColor=colors.HexColor(INK), spaceAfter=9),
        'caption': ParagraphStyle('caption', fontName='Helvetica-Oblique', fontSize=9.5, leading=12, textColor=colors.HexColor(MUTED), spaceBefore=5, spaceAfter=9),
        'cell': ParagraphStyle('cell', fontName='Helvetica', fontSize=9.5, leading=12, textColor=colors.HexColor(INK)),
        'thead': ParagraphStyle('thead', fontName='Helvetica-Bold', fontSize=9.5, leading=12, textColor=colors.white),
    }
    pdf = SimpleDocTemplate(str(OUT/'SignBridge_Report.pdf'), pagesize=A4, title='SignBridge AI — Final Report',
                            author=', '.join(TEAM), leftMargin=49, rightMargin=49, topMargin=63, bottomMargin=50)
    width = pdf.width-12
    doc = Document()
    doc.sections[0].top_margin = Inches(.75)
    story = [Spacer(1, 106), Paragraph('MACHINE LEARNING SYSTEM DESIGN · FINAL REPORT', styles['h']),
             Spacer(1, 20), Paragraph('SignBridge AI', styles['title']),
             Paragraph('Landmark-based static and dynamic ASL recognition for interactive learning', styles['section']),
             Spacer(1, 42), Paragraph('<br/>'.join(TEAM), styles['p'])]
    doc.add_heading('SignBridge AI', 0)
    doc.add_paragraph('Landmark-based static and dynamic ASL recognition for interactive learning')
    doc.add_paragraph('Machine Learning System Design · Final Report')
    doc.add_paragraph('\n'.join(TEAM))
    for page, (title, blocks) in enumerate(report_pages(metrics), 2):
        story.extend([PageBreak(), Paragraph(f'{page-1:02d}  {escape(title)}', styles['section'])])
        doc.add_page_break()
        doc.add_heading(title, 1)
        for kind, *data in blocks:
            if kind in ('h','p'):
                story.append(Paragraph(escape(data[0]), styles[kind]))
                doc.add_heading(data[0], 2) if kind == 'h' else doc.add_paragraph(data[0])
            elif kind == 'link':
                caption, url = data
                story.append(Paragraph(f'{escape(caption)}<br/><link color="{GREEN}" href="{url}">{escape(url)}</link>', styles['p']))
                doc.add_paragraph(f'{caption}\n{url}')
            elif kind == 'table':
                caption, rows, proportions = data
                story.append(Paragraph(escape(caption), styles['caption']))
                table = Table([[Paragraph(escape(cell), styles['cell' if i else 'thead']) for cell in row]
                               for i,row in enumerate(rows)], colWidths=[width*f for f in proportions])
                table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor(GREEN)),
                    ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor(LIGHT)]),
                    ('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]))
                story.append(table)
                doc.add_paragraph(caption, 'Caption')
                word_table = doc.add_table(rows=0, cols=len(rows[0]))
                word_table.style = 'Light Shading Accent 1'
                for row in rows:
                    for cell, content in zip(word_table.add_row().cells, row):
                        cell.text = content
            elif kind == 'fig':
                path, caption = data
                with PillowImage.open(ART/path) as source_image:
                    figure_height = width * source_image.height / source_image.width
                image = Image(str(ART/path), width=width, height=figure_height)
                story.extend([Spacer(1, 7), image, Paragraph(escape(caption), styles['caption'])])
                doc.add_picture(str(ART/path), width=Inches(6.1))
                doc.add_paragraph(caption, 'Caption')

    def page_footer(canvas, current):
        canvas.setFillColor(colors.HexColor(MUTED))
        canvas.setFont('Helvetica', 9)
        canvas.drawString(49, HEIGHT-38, 'SIGNBRIDGE AI   /   MACHINE LEARNING SYSTEM DESIGN')
        canvas.drawRightString(WIDTH-49, 31, str(current.page))
        canvas.setStrokeColor(colors.HexColor(LIGHT))
        canvas.line(49, 44, WIDTH-49, 44)
    pdf.build(story, onFirstPage=page_footer, onLaterPages=page_footer)
    doc.save(OUT/'SignBridge_Report.docx')


def presentation():
    width, height = 960, 540
    deck = Presentation()
    deck.slide_width, deck.slide_height = Pt(width), Pt(height)
    pdf = Canvas(str(OUT/'SignBridge_Presentation.pdf'), pagesize=(width,height))
    pdf.setTitle('SignBridge AI — Defense')

    def rgb(h):
        return RGBColor.from_string(h.lstrip('#').upper())

    for data in SLIDES:
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = rgb(PAPER)
        pdf.setFillColor(colors.HexColor(PAPER))
        pdf.rect(0,0,width,height,stroke=0,fill=1)
        def box(x,y,w,h,color):
            shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Pt(x), Pt(y), Pt(w), Pt(h))
            shape.fill.solid()
            shape.fill.fore_color.rgb = rgb(color)
            shape.line.fill.background()
            pdf.setFillColor(colors.HexColor(color))
            pdf.rect(x,height-y-h,w,h,stroke=0,fill=1)
        def text(x,y,w,h,value,size,bold=False,color=INK):
            frame = slide.shapes.add_textbox(Pt(x),Pt(y),Pt(w),Pt(h)).text_frame
            frame.word_wrap = True
            frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = Pt(0)
            for i,line in enumerate(value.splitlines()):
                p = frame.paragraphs[0] if not i else frame.add_paragraph()
                p.text = line
                p.font.name, p.font.size, p.font.bold, p.font.color.rgb = 'Arial', Pt(size), bold, rgb(color)
            style = ParagraphStyle('slide',fontName='Helvetica-Bold' if bold else 'Helvetica', fontSize=size,
                                   leading=size*1.24,textColor=colors.HexColor(color))
            para = Paragraph(escape(value).replace('\n','<br/>'), style)
            _, rendered = para.wrap(w,h)
            assert rendered <= h + 1, (data['title'], value, rendered, h)
            para.drawOn(pdf,x,height-y-rendered)
        def picture(name,x,y,w,h):
            path=ART/name
            with PillowImage.open(path) as image:
                scale=min(w/image.width,h/image.height)
                iw,ih=image.width*scale,image.height*scale
            x,y=x+(w-iw)/2,y+(h-ih)/2
            slide.shapes.add_picture(str(path),Pt(x),Pt(y),width=Pt(iw),height=Pt(ih))
            pdf.drawImage(str(path),x,height-y-ih,iw,ih)

        text(48,34,864,22,data['tag'],14,True,GREEN)
        if data['kind']=='cover':
            text(48,114,864,83,data['title'],65,True)
            text(48,207,750,90,data['subtitle'],29)
            box(48,316,864,1,GREEN)
            text(48,346,864,95,'\n'.join(TEAM),19,True)
            text(48,480,864,24,'Machine Learning System Design · Final defense',16,color=MUTED)
        else:
            text(48,72,864,76,data['title'],39,True)
            box(48,158,864,1,'#B9CEC4')
            if data['kind']=='columns':
                for i,(heading,body) in enumerate(data['columns']):
                    x=48+296*i
                    box(x,194,272,242,LIGHT)
                    text(x+19,214,234,68,heading,23,True,GREEN)
                    text(x+19,286,234,130,body,18)
            elif data['kind']=='figure':
                picture(data['picture'],50,176,860,286)
            else:
                text(53,205,325,63,'27 / 32',46,True,GREEN)
                text(53,276,325,55,'known signs correct\n29 / 32 accepted',21)
                text(53,365,325,55,'1 / 3 other motions accepted\n0 / 3 idle windows accepted',16)
                picture(data['picture'],390,184,520,265)
                text(48,446,864,28,'Separate benchmarks   ·   Static images 820 / 838   ·   Full-vocabulary clips 172 / 183',
                     15,True,GREEN)
            text(48,478,864,43,data['footer'],15,color=MUTED)
        i=len(deck.slides)-1
        owner=TEAM[0 if i<3 else 1 if i<6 else 2] if i<8 else 'Backup'
        slide.notes_slide.notes_text_frame.text = f'{owner} | {data["tag"]}\n\n{data["note"]}'
        pdf.showPage()
    pdf.save()
    deck.save(OUT/'SignBridge_Presentation.pptx')


if __name__ == '__main__':
    figures()
    report()
    presentation()
