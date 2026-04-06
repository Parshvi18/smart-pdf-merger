"""
output.py — Generate the final merged PDF from markdown text
Uses reportlab to produce a clean, professional PDF output.
"""

from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
import io


def markdown_to_pdf(merged_text: str, title: str = "Smart Merged Document") -> bytes:
    """
    Convert a Markdown-formatted merged document into a downloadable PDF.
    Handles ##/### headings, bullet points, and plain paragraphs.
    """
    buffer = io.BytesIO()
    doc    = SimpleDocTemplate(
        buffer,
        pagesize     = letter,
        rightMargin  = inch,
        leftMargin   = inch,
        topMargin    = inch,
        bottomMargin = inch,
        title        = title,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "DocTitle", parent=styles["Title"],
        fontSize=22, textColor=colors.HexColor("#4f46e5"),
        spaceAfter=20, alignment=1,
    )
    h1_style = ParagraphStyle(
        "H1", parent=styles["Heading1"],
        fontSize=16, textColor=colors.HexColor("#1e1b4b"),
        spaceAfter=10, spaceBefore=20,
    )
    h2_style = ParagraphStyle(
        "H2", parent=styles["Heading2"],
        fontSize=13, textColor=colors.HexColor("#3730a3"),
        spaceAfter=8, spaceBefore=14,
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["Normal"],
        fontSize=10, leading=16, spaceAfter=6,
    )
    bullet_style = ParagraphStyle(
        "Bullet", parent=styles["Normal"],
        fontSize=10, leading=15,
        leftIndent=24, bulletIndent=12,
        spaceAfter=4,
    )

    story = [
        Paragraph(title, title_style),
        HRFlowable(width="100%", thickness=1, color=colors.HexColor("#6366f1"), spaceAfter=16),
    ]

    for line in merged_text.split("\n"):
        s = line.strip()
        if not s:
            story.append(Spacer(1, 0.07 * inch))
        elif s.startswith("## "):
            story.append(Paragraph(s[3:], h1_style))
        elif s.startswith("### "):
            story.append(Paragraph(s[4:], h2_style))
        elif s.startswith("# "):
            story.append(Paragraph(s[2:], h1_style))
        elif s.startswith("- ") or s.startswith("* "):
            content = s[2:].replace("**", "").replace("`", "")
            story.append(Paragraph(f"&bull;&nbsp;&nbsp;{content}", bullet_style))
        elif s.startswith("---"):
            story.append(HRFlowable(width="100%", thickness=0.5,
                                    color=colors.HexColor("#d1d5db"), spaceAfter=8))
        else:
            clean = s.replace("**", "").replace("__", "").replace("`", "")
            if clean:
                story.append(Paragraph(clean, body_style))

    doc.build(story)
    buffer.seek(0)
    return buffer.read()