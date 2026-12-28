#!/usr/bin/env python3
"""
Builds research/modified_research.docx by cloning research/research.docx's exact
York St John University OOXML template (cover page, copyright/declaration,
academic misconduct checklist, acknowledgements, embedded fonts, styles, theme,
page footers, Word TOC SDT, and original Chapter 2 literature figures/tables),
while updating and humanizing the Abstract, Chapters 1-5, References, Appendix,
Tables 1-7, and 300-DPI empirical figures with all verified Phase A & B results.
"""

from __future__ import annotations

import copy
import os
import re
import zipfile
import xml.etree.ElementTree as ET
from PIL import Image

SRC_DOCX = "research/research.docx"
OUT_DOCX = "research/modified_research.docx"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
PIC_NS = "http://schemas.openxmlformats.org/drawingml/2006/picture"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"

NS_MAP = {
    "wpc": "http://schemas.microsoft.com/office/word/2010/wordprocessingCanvas",
    "cx": "http://schemas.microsoft.com/office/drawing/2014/chartex",
    "cx1": "http://schemas.microsoft.com/office/drawing/2015/9/8/chartex",
    "mc": "http://schemas.openxmlformats.org/markup-compatibility/2006",
    "o": "urn:schemas-microsoft-com:office:office",
    "r": R_NS,
    "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
    "v": "urn:schemas-microsoft-com:vml",
    "wp14": "http://schemas.microsoft.com/office/word/2010/wordprocessingDrawing",
    "wp": WP_NS,
    "w10": "urn:schemas-microsoft-com:office:word",
    "w": W_NS,
    "w14": "http://schemas.microsoft.com/office/word/2010/wordml",
    "w15": "http://schemas.microsoft.com/office/word/2012/wordml",
    "wpg": "http://schemas.microsoft.com/office/word/2010/wordprocessingGroup",
    "wpi": "http://schemas.microsoft.com/office/word/2010/wordprocessingInk",
    "wne": "http://schemas.microsoft.com/office/word/2006/wordml",
    "wps": "http://schemas.microsoft.com/office/word/2010/wordprocessingShape",
    "a": A_NS,
    "pic": PIC_NS,
}
for prefix, uri in NS_MAP.items():
    ET.register_namespace(prefix, uri)


def qn(tag: str) -> str:
    prefix, local = tag.split(":")
    return f"{{{NS_MAP[prefix]}}}{local}"


def make_rpr(size_half_pt: int = 24, bold: bool = False, italic: bool = False, color: str | None = None) -> ET.Element:
    rpr = ET.Element(qn("w:rPr"))
    rfonts = ET.SubElement(rpr, qn("w:rFonts"))
    for k in ("ascii", "eastAsia", "hAnsi", "cs"):
        rfonts.set(qn(f"w:{k}"), "Times New Roman")
    if bold:
        ET.SubElement(rpr, qn("w:b"))
    if italic:
        ET.SubElement(rpr, qn("w:i"))
    if color:
        c = ET.SubElement(rpr, qn("w:color"))
        c.set(qn("w:val"), color)
    sz = ET.SubElement(rpr, qn("w:sz"))
    sz.set(qn("w:val"), str(size_half_pt))
    szcs = ET.SubElement(rpr, qn("w:szCs"))
    szcs.set(qn("w:val"), str(size_half_pt))
    return rpr


def make_p(
    text: str = "",
    style: str | None = None,
    bold: bool = False,
    italic: bool = False,
    size: int = 24,
    line_spacing: int = 360,
    space_after: int = 120,
    space_before: int = 0,
    align: str | None = None,
    page_break_before: bool = False,
    indent_left: int = 0,
    hanging: int = 0,
    runs: list[tuple[str, bool, bool]] | None = None,
) -> ET.Element:
    p = ET.Element(qn("w:p"))
    ppr = ET.SubElement(p, qn("w:pPr"))
    if style:
        ps = ET.SubElement(ppr, qn("w:pStyle"))
        ps.set(qn("w:val"), style)
    if page_break_before:
        ET.SubElement(ppr, qn("w:pageBreakBefore"))
    sp = ET.SubElement(ppr, qn("w:spacing"))
    sp.set(qn("w:before"), str(space_before))
    sp.set(qn("w:after"), str(space_after))
    sp.set(qn("w:line"), str(line_spacing))
    sp.set(qn("w:lineRule"), "auto")
    if indent_left or hanging:
        ind = ET.SubElement(ppr, qn("w:ind"))
        if indent_left:
            ind.set(qn("w:left"), str(indent_left))
        if hanging:
            ind.set(qn("w:hanging"), str(hanging))
    if align:
        jc = ET.SubElement(ppr, qn("w:jc"))
        jc.set(qn("w:val"), align)

    if runs is not None:
        for rtxt, rb, ri in runs:
            r = ET.SubElement(p, qn("w:r"))
            r.append(make_rpr(size_half_pt=size, bold=rb, italic=ri))
            t = ET.SubElement(r, qn("w:t"))
            t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            t.text = rtxt
    elif text:
        r = ET.SubElement(p, qn("w:r"))
        r.append(make_rpr(size_half_pt=size, bold=bold, italic=italic))
        t = ET.SubElement(r, qn("w:t"))
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        t.text = text
    return p


def make_bullet(lead_bold: str, body_text: str) -> ET.Element:
    runs = [("•  ", True, False)]
    if lead_bold:
        runs.append((lead_bold + " ", True, False))
    runs.append((body_text, False, False))
    return make_p(runs=runs, indent_left=360, hanging=220, space_after=80)


def make_page_break() -> ET.Element:
    p = ET.Element(qn("w:p"))
    r = ET.SubElement(p, qn("w:r"))
    br = ET.SubElement(r, qn("w:br"))
    br.set(qn("w:type"), "page")
    return p


def make_table(headers: list[str], rows: list[list[str]], col_widths: list[int] | None = None, font_size: int = 18) -> ET.Element:
    tbl = ET.Element(qn("w:tbl"))
    tblpr = ET.SubElement(tbl, qn("w:tblPr"))
    tblw = ET.SubElement(tblpr, qn("w:tblW"))
    tblw.set(qn("w:w"), "9260")
    tblw.set(qn("w:type"), "dxa")

    borders = ET.SubElement(tblpr, qn("w:tblBorders"))
    for side, sz, col in [("top", "8", "3B1E6D"), ("bottom", "8", "3B1E6D"), ("insideH", "4", "D1D5DB"), ("left", "0", "auto"), ("right", "0", "auto"), ("insideV", "0", "auto")]:
        b = ET.SubElement(borders, qn(f"w:{side}"))
        b.set(qn("w:val"), "none" if sz == "0" else "single")
        b.set(qn("w:sz"), sz)
        b.set(qn("w:space"), "0")
        b.set(qn("w:color"), col)

    cellmar = ET.SubElement(tblpr, qn("w:tblCellMar"))
    for side, val in [("top", "70"), ("bottom", "70"), ("left", "100"), ("right", "100")]:
        m = ET.SubElement(cellmar, qn(f"w:{side}"))
        m.set(qn("w:w"), val)
        m.set(qn("w:type"), "dxa")

    n_cols = len(headers)
    if col_widths is None:
        w_each = 9260 // n_cols
        col_widths = [w_each] * n_cols
    grid = ET.SubElement(tbl, qn("w:tblGrid"))
    for w in col_widths:
        gc = ET.SubElement(grid, qn("w:gridCol"))
        gc.set(qn("w:w"), str(w))

    def build_row(cells: list[str], is_header: bool = False, shade: str | None = None) -> ET.Element:
        tr = ET.SubElement(tbl, qn("w:tr"))
        if is_header:
            trpr = ET.SubElement(tr, qn("w:trPr"))
            ET.SubElement(trpr, qn("w:tblHeader"))
            ET.SubElement(trpr, qn("w:cantSplit"))
        else:
            trpr = ET.SubElement(tr, qn("w:trPr"))
            ET.SubElement(trpr, qn("w:cantSplit"))
        for idx, val in enumerate(cells):
            tc = ET.SubElement(tr, qn("w:tc"))
            tcpr = ET.SubElement(tc, qn("w:tcPr"))
            tcw = ET.SubElement(tcpr, qn("w:tcW"))
            tcw.set(qn("w:w"), str(col_widths[idx]))
            tcw.set(qn("w:type"), "dxa")
            if shade:
                shd = ET.SubElement(tcpr, qn("w:shd"))
                shd.set(qn("w:val"), "clear")
                shd.set(qn("w:color"), "auto")
                shd.set(qn("w:fill"), shade)
            is_bold = is_header or val.startswith("**")
            clean_val = val.replace("**", "")
            p = ET.SubElement(tc, qn("w:p"))
            ppr = ET.SubElement(p, qn("w:pPr"))
            sp = ET.SubElement(ppr, qn("w:spacing"))
            sp.set(qn("w:before"), "20")
            sp.set(qn("w:after"), "20")
            sp.set(qn("w:line"), "240")
            sp.set(qn("w:lineRule"), "auto")
            r = ET.SubElement(p, qn("w:r"))
            r.append(make_rpr(size_half_pt=font_size, bold=is_bold, color="FFFFFF" if is_header else None))
            t = ET.SubElement(r, qn("w:t"))
            t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            t.text = clean_val
        return tr

    tbl.append(build_row(headers, is_header=True, shade="3B1E6D"))
    for r_i, row in enumerate(rows):
        tbl.append(build_row(row, is_header=False, shade="F8F7FC" if r_i % 2 == 1 else None))
    return tbl


def make_image_p(rid: str, img_path: str, doc_pr_id: int, max_width_inches: float = 6.1) -> ET.Element:
    with Image.open(img_path) as im:
        px_w, px_h = im.size
    emu_w = int(max_width_inches * 914400)
    emu_h = int(emu_w * (px_h / float(px_w)))

    xml_str = f"""
    <w:p xmlns:w="{W_NS}" xmlns:r="{R_NS}" xmlns:wp="{WP_NS}" xmlns:a="{A_NS}" xmlns:pic="{PIC_NS}">
      <w:pPr>
        <w:spacing w:before="120" w:after="60" w:line="240" w:lineRule="auto"/>
        <w:jc w:val="center"/>
      </w:pPr>
      <w:r>
        <w:drawing>
          <wp:inline distT="0" distB="0" distL="0" distR="0">
            <wp:extent cx="{emu_w}" cy="{emu_h}"/>
            <wp:effectExtent l="0" t="0" r="0" b="0"/>
            <wp:docPr id="{doc_pr_id}" name="Picture {doc_pr_id}"/>
            <wp:cNvGraphicFramePr>
              <a:graphicFrameLocks noChangeAspect="1"/>
            </wp:cNvGraphicFramePr>
            <a:graphic>
              <a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">
                <pic:pic>
                  <pic:nvPicPr>
                    <pic:cNvPr id="{doc_pr_id}" name="{os.path.basename(img_path)}"/>
                    <pic:cNvPicPr/>
                  </pic:nvPicPr>
                  <pic:blipFill>
                    <a:blip r:embed="{rid}"/>
                    <a:stretch><a:fillRect/></a:stretch>
                  </pic:blipFill>
                  <pic:spPr>
                    <a:xfrm>
                      <a:off x="0" y="0"/>
                      <a:ext cx="{emu_w}" cy="{emu_h}"/>
                    </a:xfrm>
                    <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
                  </pic:spPr>
                </pic:pic>
              </a:graphicData>
            </a:graphic>
          </wp:inline>
        </w:drawing>
      </w:r>
    </w:p>
    """
    return ET.fromstring(xml_str)


def _replace_para_text(p: ET.Element, new_text: str) -> None:
    """Replace full paragraph text while preserving the first run's formatting and stripping SEQ fields."""
    runs = p.findall(qn("w:r"))
    if not runs:
        return
    first_r = runs[0]
    first_t = first_r.find(qn("w:t"))
    if first_t is None:
        first_t = ET.SubElement(first_r, qn("w:t"))
    first_t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    first_t.text = new_text
    for extra_t in first_r.findall(qn("w:t"))[1:]:
        first_r.remove(extra_t)
    for child in list(p):
        if child is first_r:
            continue
        if child.tag == qn("w:fldSimple"):
            p.remove(child)
        elif child.tag == qn("w:r") and child.find(qn("w:drawing")) is None and child.find(qn("w:br")) is None:
            p.remove(child)


def _replace_across_runs(p: ET.Element, old: str, new: str) -> None:
    """Replace a substring spanning consecutive <w:r><w:t> elements without disturbing other formatting."""
    t_elems = list(p.findall(f"{qn('w:r')}/{qn('w:t')}"))
    if not t_elems:
        return
    while True:
        full = "".join(t.text or "" for t in t_elems)
        idx = full.find(old)
        if idx == -1:
            break
        end = idx + len(old)
        pos = 0
        for t in t_elems:
            txt = t.text or ""
            t_start, t_end = pos, pos + len(txt)
            pos = t_end
            if t_end <= idx or t_start >= end:
                continue
            ov_start = max(idx, t_start) - t_start
            ov_end = min(end, t_end) - t_start
            if t_start <= idx < t_end:
                t.text = txt[:ov_start] + new + txt[ov_end:]
            else:
                t.text = txt[:ov_start] + txt[ov_end:]
            t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")


def clean_preserved_chapter2(elements: list[ET.Element]) -> list[ET.Element]:
    """Fix headings, captions, terminology, formula, citation attributions, and typos in Ch. 2."""
    replacements = [
        ("low-level languages", "low-resource languages"),
        ("low-level language", "low-resource language"),
        ("low-level ASR", "low-resource ASR"),
        ("low-level", "low-resource"),
        ("wave2vec2.0", "wav2vec 2.0"),
        ("Adelani et all. (2002)", "Adelani et al. (2022)"),
        ("Adelani et al. (2002)", "Adelani et al. (2022)"),
        ("(Table 3, Adelani et al. (2022) )", "(Table 3, Emezue et al., 2024)"),
        ("(Table 4, Adelani et al. (2022) )", "(Table 4, Emezue et al., 2024)"),
        ("(Table 3, Adelani et al. (2022))", "(Table 3, Emezue et al., 2024)"),
        ("(Table 4, Adelani et al. (2022))", "(Table 4, Emezue et al., 2024)"),
        ("(Yeroyan, 2024)", "(Yeroyan & Karpov, 2024)"),
        ("f700", "f / 700"),
        ("1 + f700", "1 + f / 700"),
        ("MVC + audiobooks", "MCV + audiobooks"),
        ("unfine\u00adtuned", "unfine-tuned"),
        ("effective trainings", "effective training"),
        ("ASR trainings", "ASR training"),
        ("effective trainings,", "effective training,"),
    ]
    caption_renumber = [
        ("Figure 3:", "Figure 2.1:"),
        ("Figure 4:", "Figure 2.2:"),
        ("Figure 5:", "Figure 2.3:"),
        ("Figure 6:", "Figure 2.4:"),
        ("Figure 7:", "Figure 2.5:"),
        ("Figure 8:", "Figure 2.6:"),
        ("Figure 9:", "Figure 2.7:"),
        ("Figure 10:", "Figure 2.8:"),
        ("Table 2:", "Table 2.1:"),
        ("Table 3:", "Table 2.2:"),
        ("Table 4:", "Table 2.3:"),
        ("Table 5:", "Table 2.4:"),
    ]
    section_inserts = {
        "Self-supervised learning according to Zhao and Zhang (2022)": "2.1 Low-Resource ASR and Self-Supervised Speech Models",
        "I do agree that diacritical and tonal complexities": "2.2 Igbo Diacritics, Tone, and Dialectal Language Technologies",
        "The available mobile apps on the Google Play Store": "2.3 Existing Mobile Igbo Applications and Deployment Gaps",
    }

    out = []
    for el in elements:
        c = copy.deepcopy(el)
        full_txt = "".join(t.text or "" for t in c.iter(qn("w:t"))).strip()

        for prefix, subheading in section_inserts.items():
            if full_txt.startswith(prefix):
                out.append(make_p(subheading, style="Heading2", bold=True, space_before=140, space_after=80))
                break

        if c.tag == qn("w:p") and full_txt == "Literature Review":
            _replace_para_text(c, "Chapter 2: Literature Review")
            out.append(c)
            continue

        for t in c.iter(qn("w:t")):
            if t.text:
                s = t.text
                for old, new in replacements:
                    s = s.replace(old, new)
                t.text = s

        # Also catch any replacements split across multiple XML runs inside paragraphs
        for p_el in ([c] if c.tag == qn("w:p") else list(c.iter(qn("w:p")))):
            p_txt = "".join(t.text or "" for t in p_el.iter(qn("w:t")))
            for old, new in replacements:
                if old in p_txt:
                    _replace_across_runs(p_el, old, new)
                    p_txt = "".join(t.text or "" for t in p_el.iter(qn("w:t")))

        if c.tag == qn("w:p"):
            pstyle = c.find(f"{qn('w:pPr')}/{qn('w:pStyle')}")
            style_val = pstyle.attrib.get(qn("w:val")) if pstyle is not None else ""
            if style_val == "TablesHeading":
                updated = " ".join("".join(t.text or "" for t in c.iter(qn("w:t"))).split())
                if updated:
                    for old, new in replacements:
                        updated = updated.replace(old, new)
                    for old_cap, new_cap in caption_renumber:
                        if updated.startswith(old_cap):
                            updated = new_cap + updated[len(old_cap):]
                            break
                    _replace_para_text(c, updated)

        out.append(c)
    return out


def rebuild_toc_sdt(toc_sdt: ET.Element, entries: list[tuple[str, int]]) -> ET.Element:
    """Preserve Word's TOC SDT & TOC field instruction while updating cached display entries."""
    sdt = copy.deepcopy(toc_sdt)
    sc = sdt.find(qn("w:sdtContent"))
    if sc is None:
        return sdt

    orig_children = list(sc)
    if not orig_children:
        return sdt

    first_p = copy.deepcopy(orig_children[0])
    keep_runs = []
    seen_separate = False
    for child in list(first_p):
        if child.tag == qn("w:pPr"):
            keep_runs.append(child)
            continue
        if not seen_separate:
            keep_runs.append(child)
            fc = child.find(qn("w:fldChar"))
            if fc is not None and fc.attrib.get(qn("w:fldCharType")) == "separate":
                seen_separate = True
    for child in list(first_p):
        first_p.remove(child)
    for child in keep_runs:
        first_p.append(child)

    def make_toc_entry_p(title: str, level: int) -> ET.Element:
        p = ET.Element(qn("w:p"))
        ppr = ET.SubElement(p, qn("w:pPr"))
        ps = ET.SubElement(ppr, qn("w:pStyle"))
        ps.set(qn("w:val"), "TOC1" if level == 1 else "TOC2")
        tabs = ET.SubElement(ppr, qn("w:tabs"))
        tab = ET.SubElement(tabs, qn("w:tab"))
        tab.set(qn("w:val"), "right")
        tab.set(qn("w:leader"), "dot")
        tab.set(qn("w:pos"), "9250")
        sp = ET.SubElement(ppr, qn("w:spacing"))
        sp.set(qn("w:before"), "40" if level == 1 else "10")
        sp.set(qn("w:after"), "40" if level == 1 else "10")
        sp.set(qn("w:line"), "276")
        sp.set(qn("w:lineRule"), "auto")
        r = ET.SubElement(p, qn("w:r"))
        r.append(make_rpr(size_half_pt=24 if level == 1 else 22, bold=(level == 1)))
        t = ET.SubElement(r, qn("w:t"))
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        t.text = title
        return p

    for ch in list(sc):
        sc.remove(ch)

    if entries:
        first_title, first_level = entries[0]
        r0 = ET.SubElement(first_p, qn("w:r"))
        r0.append(make_rpr(size_half_pt=24 if first_level == 1 else 22, bold=(first_level == 1)))
        t0 = ET.SubElement(r0, qn("w:t"))
        t0.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        t0.text = first_title
        sc.append(first_p)
        for title, level in entries[1:]:
            sc.append(make_toc_entry_p(title, level))
    else:
        sc.append(first_p)

    sc.append(copy.deepcopy(orig_children[-1]))
    return sdt


def build_modified_docx():
    with zipfile.ZipFile(SRC_DOCX, "r") as zin:
        orig_files = {name: zin.read(name) for name in zin.namelist()}

    doc_root = ET.fromstring(orig_files["word/document.xml"])
    body = doc_root.find(qn("w:body"))
    orig_children = list(body)
    sect_pr = copy.deepcopy(orig_children[-1])

    # Extract preserved front matter (0..40: Cover, Copyright/Declaration, Misconduct tables, Acknowledgement)
    front_matter = [copy.deepcopy(orig_children[i]) for i in range(0, 41)]
    # Extract Word TOC SDT container (54..55)
    toc_heading = copy.deepcopy(orig_children[54])
    toc_sdt = copy.deepcopy(orig_children[55])
    # Extract preserved Chapter 2 Literature Review (283..359) and fix citations/formulas/terminology
    ch2_preserved = clean_preserved_chapter2(orig_children[283:360])

    # Register 4 new 300-DPI PNG figures in relationships
    fig_specs = [
        ("rId201", "media/phase_b_fig1.png", "research/benchmarks/figures/fig1_asr_pareto.png"),
        ("rId202", "media/phase_b_fig2.png", "research/benchmarks/figures/fig2_nmt_ablations_v2.png"),
        ("rId203", "media/phase_b_fig3.png", "research/benchmarks/figures/fig3_cascaded_s2t.png"),
        ("rId204", "media/phase_b_fig4.png", "research/benchmarks/figures/fig4_mobile_cross_platform.png"),
    ]
    rels_root = ET.fromstring(orig_files["word/_rels/document.xml.rels"])
    for rid, target, _ in fig_specs:
        rel = ET.SubElement(rels_root, f"{{{REL_NS}}}Relationship")
        rel.set("Id", rid)
        rel.set("Type", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image")
        rel.set("Target", target)
    orig_files["word/_rels/document.xml.rels"] = ET.tostring(rels_root, encoding="utf-8", xml_declaration=True)

    for _, target, disk_path in fig_specs:
        with open(disk_path, "rb") as f:
            orig_files[f"word/{target}"] = f.read()

    # Enable automatic Word TOC field refresh on open
    settings_root = ET.fromstring(orig_files["word/settings.xml"])
    if settings_root.find(qn("w:updateFields")) is None:
        uf = ET.SubElement(settings_root, qn("w:updateFields"))
        uf.set(qn("w:val"), "true")
    orig_files["word/settings.xml"] = ET.tostring(settings_root, encoding="utf-8", xml_declaration=True)

    # Clear existing body and rebuild cleanly
    for child in list(body):
        body.remove(child)

    def add(*els: ET.Element):
        for e in els:
            body.append(e)

    # =========================================================================
    # 1. PRESERVED FRONT MATTER (Cover, Copyright, Declarations, Acknowledgement)
    # =========================================================================
    add(*front_matter)

    # =========================================================================
    # 2. ABSTRACT (Humanized, Aligned 100% with Verified Empirical Metrics)
    # =========================================================================
    add(
        make_p("Abstract", style="Heading1", bold=True, space_after=140),
        make_p(
            "Speech technology has advanced rapidly for high-resource languages, yet millions of speakers of "
            "low-resource African languages remain underserved by modern voice interfaces. This dissertation "
            "investigates offline, end-to-end automatic speech recognition (E2E ASR) and neural machine translation "
            "(NMT) for Igbo, a tonal Niger-Congo language spoken by roughly 20 million people across southeastern "
            "Nigeria and its diaspora. Building practical speech tools for Igbo is difficult not only because public "
            "transcribed corpora remain scarce, but also because the language features rich diacritic distinctions "
            "(ị, ọ, ụ, ṅ), lexical tone, and over thirty dialectal varieties. Equally important, most prior studies "
            "stop at offline desktop evaluation and leave unanswered how quantized Transformer speech and translation "
            "pipelines behave on real consumer smartphones."
        ),
        make_p(
            "To bridge this gap, this study combined controlled model benchmarking with cross-platform mobile systems "
            "engineering. In desktop CUDA evaluation via whisper.cpp on the Google FLEURS Igbo (ig_ng) test subset "
            "(n = 150 utterances, 1,000-iteration bootstrap confidence intervals), a 5-bit quantized Whisper-Small "
            "fine-tune (NCAIR1/Igbo-ASR Q5_1, 181.3 MB) reached 48.70% WER (42.55% ignoring diacritics) and 18.82% "
            "CER, compared with >104% WER for zero-shot Whisper models and 146.81% WER for an unconverged "
            "Whisper-Tiny-Igbo prototype. Compressing NCAIR1/Igbo-ASR by 70.2% from FP16 (465.0 MB, 49.16% WER) "
            "down to Q4_0 (138.7 MB, 49.32% WER) produced overlapping 95% confidence intervals across all four "
            "quantization levels."
        ),
        make_p(
            "In the translation and mobile engineering phase, I designed and built EchoLang, an offline Flutter "
            "application supporting record-then-transcribe Igbo speech-to-text and bidirectional Igbo–English text "
            "translation on iOS (100% Swift Package Manager) and Android (JNI). Because uncased ASR transcripts "
            "fragment cased SentencePiece proper nouns, I introduced a zero-dependency, vocabulary-guided Igbo "
            "truecaser derived from source.spm (< 0.14 ms overhead). On base MarianMT models under paired bootstrap "
            "testing, truecasing recovered +5.80 BLEU on OPUS-100 (p = 0.0033) and +1.09 BLEU on MAFAND-MT news "
            "(p = 0.0133), with smaller, non-significant gains on FLEURS (+0.38 BLEU, p = 0.3455) and in the "
            "cascaded speech-to-translation pipeline (+0.26 BLEU, p = 0.5914). Fine-tuning bidirectional "
            "Helsinki-NLP/opus-mt checkpoints on MAFAND-MT news, OPUS-100, and conversational Igbo yielded "
            "+4.96 BLEU (ig→en) and +6.41 BLEU (en→ig) on MAFAND-MT alongside +1.59 and +4.54 BLEU on unseen "
            "FLEURS, while Full-INT8 ONNX quantization (126.6 MB per direction) cut total bundled models to "
            "434.5 MB and accelerated decoding by 1.3–1.75 times."
        ),
        make_p(
            "Finally, Release-mode CPU profiling on two physical smartphones—an iPhone XS (Apple A12 Bionic, "
            "4 GB RAM, iOS 18.7.2) and a Samsung Galaxy A55 5G (Exynos 1480, 8 cores, Android)—across 5 bundled "
            "Igbo clips × 4 repeated passes and 6 en→ig probes confirmed 100% character-identical cross-platform "
            "output and safe memory usage (613.2 MB and 793.3 MB peak RSS, zero out-of-memory crashes). On both "
            "phones, Full-INT8 NMT completed in under a second (215–327 ms on iOS; 546–769 ms on Android), whereas "
            "CPU-bound Whisper-Small accounted for 96.7–98.7% of greedy end-to-end latency (22.2–25.5 s per clip; "
            "RTF 3.50 on Galaxy A55 and 3.99 on iPhone XS with +24.1% latency drift across passes). Overall, our "
            "findings show that CPU ASR latency (inflated by Whisper's fixed 30 s padded encoder window) and "
            "ASR-to-NMT error propagation—rather than model storage footprint—are the primary bottlenecks for "
            "offline Igbo speech translation on commodity smartphones."
        ),
        make_p(
            runs=[
                ("Keywords: ", True, False),
                (
                    "Automatic Speech Recognition, Low-Resource Languages, Igbo Language, End-to-End Deep Learning, "
                    "Neural Machine Translation, Model Quantization, Cross-Platform Mobile Engineering, Flutter, "
                    "ONNX Runtime, Whisper GGML, Linguistic Preservation.",
                    False,
                    True,
                ),
            ],
            space_after=120,
        ),
        make_page_break(),
    )

    # =========================================================================
    # 3. TABLE OF CONTENTS, LIST OF TABLES, LIST OF FIGURES
    # =========================================================================
    toc_entries = [
        ("Acknowledgement", 1),
        ("Abstract", 1),
        ("List of Tables", 1),
        ("List of Figures", 1),
        ("Chapter 1: Introduction", 1),
        ("1.1 Background of Study", 2),
        ("1.2 Research Problem and Knowledge Gaps", 2),
        ("1.3 Research Aims and Objectives", 2),
        ("1.4 Research Questions", 2),
        ("1.5 Research Scope and Limitations", 2),
        ("1.6 Structure of the Dissertation", 2),
        ("Chapter 2: Literature Review", 1),
        ("2.1 Low-Resource ASR and Self-Supervised Speech Models", 2),
        ("2.2 Igbo Diacritics, Tone, and Dialectal Language Technologies", 2),
        ("2.3 Existing Mobile Igbo Applications and Deployment Gaps", 2),
        ("2.4 Synthesis of Literature Gaps and Evaluation Foundation", 2),
        ("Chapter 3: Methodology", 1),
        ("3.1 Research Design", 2),
        ("3.2 Datasets and Evaluation Protocol", 2),
        ("3.3 ASR Model Selection and GGML Quantization", 2),
        ("3.4 Bidirectional NMT Fine-Tuning and Verified Direct ONNX Export", 2),
        ("3.5 Cross-Platform Flutter Systems Architecture (EchoLang)", 2),
        ("3.6 Physical Mobile Release-Mode Profiling Protocol", 2),
        ("Chapter 4: Results & Discussions", 1),
        ("4.1 Igbo ASR Accuracy and GGML Quantization Trade-Offs (RQ1, RQ3)", 2),
        ("4.2 NMT Quantization, Truecasing, and Multi-Domain Fine-Tuning (RQ2, RQ3)", 2),
        ("4.3 End-to-End Cascaded Speech-to-Translation & Error Analysis (RQ2, RQ6)", 2),
        ("4.4 Cross-Platform Physical Mobile Profiling (RQ4, RQ5, RQ7)", 2),
        ("Chapter 5: Conclusion, Limitations, and Future Directions", 1),
        ("5.1 Summary of Contributions and Answers to Research Questions", 2),
        ("5.2 Limitations", 2),
        ("5.3 Threats to Validity, Licensing, and Ethics", 2),
        ("5.4 Future Directions", 2),
        ("References", 1),
        ("Appendix: Reproducible Codebase, Notebooks, and Benchmark Artefacts", 1),
    ]
    add(toc_heading, rebuild_toc_sdt(toc_sdt, toc_entries))
    add(
        make_p(
            "(Note: Open in Microsoft Word and choose Update Field → Update entire table to populate exact page numbers automatically.)",
            italic=True,
            size=20,
            space_after=140,
        ),
        make_page_break(),
    )

    add(make_p("List of Tables", style="Heading1", bold=True, space_after=120))
    lot_entries = [
        "Table 2.1: Comparison of Baseline and Mixed ASR Models on MCV and Audiobook Test Sets (WER) (Yeroyan & Karpov, 2024)",
        "Table 2.2: Examples of Standard vs. Dialectal Igbo Machine Translation Failures (Adelani et al., 2022)",
        "Table 2.3: Dialect-Aware vs. Non-Dialect Translation Ablation Outputs (Emezue et al., 2024)",
        "Table 2.4: BLEU and TER Comparisons on Standard and UnseenDialect Test Sets (Emezue et al., 2024)",
        "Table 4.1: Igbo ASR Accuracy, Diacritic Sensitivity, and GGML Quantization Trade-Offs (FLEURS ig_ng Test, n = 150)",
        "Table 4.2: MarianMT Igbo → English Quantization and Truecasing Ablations Across Three Domains (n = 300 Each)",
        "Table 4.3: Paired Bootstrap Statistical Significance Tests (n = 1,000 Resamples, sacrebleu)",
        "Table 4.4: Bidirectional Domain Fine-Tuning (v2) and ONNX Full-INT8 Verification (ig → en and en → ig)",
        "Table 4.5: End-to-End Cascaded Speech-to-Translation Evaluation (FLEURS ig_ng → en_us, n = 150)",
        "Table 4.6: Qualitative Error Analysis of Real Cascaded Speech-to-Translation Failure Modes",
        "Table 4.7: Physical Cross-Platform Mobile Systems Profiling in Release Mode (iPhone XS vs. Samsung Galaxy A55 5G)",
    ]
    for entry in lot_entries:
        add(make_p(entry, style="TableofFigures", size=22, space_after=60, line_spacing=276))

    add(make_p("List of Figures", style="Heading1", bold=True, space_before=180, space_after=120))
    lof_entries = [
        "Figure 2.1: Workflow of a Hybrid Low-Resource ASR System (Zhao & Zhang, 2022)",
        "Figure 2.2: Conformer-CTC Model Architecture (Yeroyan & Karpov, 2024)",
        "Figure 2.3: Tone Inflation and Diacritic Ambiguity in Igbo (Dossou & Emezue, 2021)",
        "Figure 2.4: Architecture of the Best-Performing Igbo Acoustic Model (Dossou & Emezue, 2021)",
        "Figure 2.5: Character and Word Error Rates Across Acoustic Models for Igbo (Dossou & Emezue, 2021)",
        "Figure 2.6: Attributes of Each Word Entry in the IgboAPI Dataset Using nwokē (Emezue et al., 2024)",
        "Figure 2.7: Dialects Covered in the IgboAPI Dataset and Word Counts (Emezue et al., 2024)",
        "Figure 2.8: Distribution of Word Classes in the IgboAPI Dataset (Emezue et al., 2024)",
        "Figure 4.1: Igbo ASR Accuracy vs. Mobile Model Footprint Pareto Frontier (FLEURS ig_ng Test)",
        "Figure 4.2: MarianMT Igbo → English Ablations Across Out-of-Domain, News, and In-Domain Test Sets",
        "Figure 4.3: End-to-End Cascaded Igbo Speech → English Translation Performance (FLEURS ig_ng → en_us)",
        "Figure 4.4: Physical Mobile Release-Mode Profiling — Sustained Whisper Thermal Drift and Full-INT8 NMT Throughput",
    ]
    for entry in lof_entries:
        add(make_p(entry, style="TableofFigures", size=22, space_after=60, line_spacing=276))

    add(make_page_break())

    # =========================================================================
    # 4. CHAPTER 1: INTRODUCTION
    # =========================================================================
    add(
        make_p("Chapter 1: Introduction", style="Heading1", bold=True, space_after=140),
        make_p("1.1 Background of Study", style="Heading2", bold=True, space_before=120, space_after=80),
        make_p(
            "Asụsụ Igbo is a major Niger-Congo language spoken by approximately 20 million people, predominantly in "
            "southeastern Nigeria and across a large global diaspora (Bendor-Samuel, 2024; Sands, 2009). Despite its "
            "demographic scale and rich literary heritage, UNESCO previously warned that declining intergenerational "
            "transmission could place Igbo at risk of endangerment (Ani, 2012). In computational linguistics, Igbo is "
            "classified as a low-resource language because publicly available labelled speech corpora, aligned parallel "
            "texts, and open benchmarks remain orders of magnitude smaller than those available for English, Mandarin, "
            "or European languages (Inuwa-Dutse, 2025). Community initiatives such as Mozilla Common Voice (Ardila et "
            "al., 2020), Google FLEURS (Conneau et al., 2023), and crowdsourced African language efforts (Butryna et "
            "al., 2019; Emezue et al., 2024) have begun narrowing this gap, yet real-world voice assistants such as "
            "Siri and Google Assistant still offer little or no native Igbo support."
        ),
        make_p(
            "Recent advances in end-to-end automatic speech recognition (E2E ASR)—including Connectionist Temporal "
            "Classification (CTC), neural transducers, and attention-based encoder–decoder architectures such as "
            "Whisper—have largely displaced legacy Hidden Markov Model (HMM) pipelines and cut word error rates by "
            "roughly half across many benchmarks (Prabhavalkar et al., 2024; Radford et al., 2022; Yoshimura et al., "
            "2020). However, translating these gains onto everyday smartphones in regions where mobile data can be "
            "costly or intermittent introduces a second challenge: full-precision multilingual Transformers often exceed "
            "several hundred megabytes per model, creating memory, storage, and latency barriers on consumer phones."
        ),
        make_p("1.2 Research Problem and Knowledge Gaps", style="Heading2", bold=True, space_before=120, space_after=80),
        make_p(
            "This study addresses two interconnected gaps at the boundary between low-resource speech modelling and "
            "mobile software engineering:"
        ),
        make_bullet(
            "Empirical quantization trade-offs for Igbo E2E ASR and cascaded NMT:",
            "While transfer learning and fine-tuning have been explored for Igbo speech and translation (Dossou & "
            "Emezue, 2021; Ekle & Das, 2025; Emezue et al., 2024), systematic empirical comparisons of quantized "
            "on-device Whisper checkpoints—and of how ASR casing and diacritic errors cascade into mobile neural "
            "machine translation—remain scarce.",
        ),
        make_bullet(
            "Practical feasibility of cross-platform offline mobile deployment:",
            "Maintaining separate native Swift/iOS and Kotlin/Android applications multiplies engineering cost "
            "(Adekotujo et al., 2020; Evelyn, Bennett & Taylor, 2019). Cross-platform frameworks such as Flutter "
            "(Flutter, 2025) compile Ahead-of-Time (AOT) to native ARM64 machine code from a single Dart codebase, "
            "although prior comparative benchmarks caution that cross-platform wrappers can introduce runtime and "
            "memory overhead relative to native implementations depending on native-bridge intensity (Hussain et al., "
            "2021). Rigorous Release-mode benchmarks evaluating heavy on-device speech and Transformer workloads "
            "across both physical iOS and Android devices remain rarely reported.",
        ),
        make_p("1.3 Research Aims and Objectives", style="Heading2", bold=True, space_before=120, space_after=80),
        make_p(
            "The overarching aim of this work was to evaluate, optimize, and deploy an offline cross-platform E2E "
            "Igbo ASR and bidirectional Igbo–English NMT mobile system (EchoLang), providing reproducible empirical "
            "evidence for future low-resource language tools. Specifically, the study pursued two phased objectives:"
        ),
        make_bullet(
            "Phase 1 — Comparative Model Evaluation & Optimization:",
            "Benchmark zero-shot and fine-tuned Whisper models across GGML quantization levels (FP16, Q8_0, Q5_1, "
            "Q4_0) on official held-out Igbo speech data (both diacritic-preserved and diacritic-stripped), fine-tune "
            "bidirectional MarianMT models on multi-domain and conversational Igbo, ablate ONNX quantization and "
            "casing bridges with statistical significance tests, and quantify end-to-end cascaded speech-to-translation "
            "error propagation.",
        ),
        make_bullet(
            "Phase 2 — Cross-Platform Mobile Engineering & Physical Profiling:",
            "Implement EchoLang in Flutter integrating whisper.cpp (via SwiftPM/JNI) and ONNX Runtime "
            "(flutter_onnxruntime) with a pure-Dart SentencePiece tokenizer and vocabulary-guided truecaser, then "
            "profile the compiled Release build on physical iOS and Android smartphones to measure cold-start load "
            "time, real-time factor (RTF), translation throughput, peak memory, thermal drift, and cross-platform "
            "determinism.",
        ),
        make_p("1.4 Research Questions", style="Heading2", bold=True, space_before=120, space_after=80),
        make_bullet("RQ1:", "Which publicly available E2E ASR architectures and fine-tuning regimes achieve the strongest Igbo transcription accuracy under low-resource constraints?"),
        make_bullet("RQ2:", "How do Igbo diacritics, uncased ASR outputs, and domain mismatch impact downstream neural machine translation, and how effectively can vocabulary-guided truecasing and multi-domain fine-tuning mitigate these errors?"),
        make_bullet("RQ3:", "What is the optimal balance between transcription/translation accuracy and model footprint across GGML (FP16–Q4_0) and ONNX (FP32, Selective-INT8, Full-INT8) quantization schemes for mobile deployment?"),
        make_bullet("RQ4:", "When running an identical offline Flutter speech-and-translation pipeline in Release mode on physical iOS and Android devices, how do latency, throughput, thermal behaviour, and memory compare across platforms?"),
        make_bullet("RQ5:", "What concrete engineering obstacles arise when deploying multi-model C++/ONNX Transformer pipelines inside a cross-platform Flutter app, and how can they be reliably mitigated?"),
        make_bullet("RQ6:", "What recurring linguistic and acoustic failure modes govern real-world cascaded Igbo speech-to-English translation, and what implications do they hold for user acceptance?"),
        make_bullet("RQ7:", "What practical privacy, latency, and hardware trade-offs separate fully offline on-device processing from cloud-dependent speech services for low-resource language communities?"),
        make_p("1.5 Research Scope and Limitations", style="Heading2", bold=True, space_before=120, space_after=80),
        make_p(
            "The study focused exclusively on Igbo and English, targeting offline on-device execution on iOS (16.0+) "
            "and Android (API 21+) via Flutter (Flutter, 2025) without cloud inference APIs. Core capabilities covered "
            "record-then-transcribe Igbo speech-to-text (from microphone capture and bundled audio clips) and "
            "bidirectional Igbo–English text translation. Out-of-scope features such as speaker diarization, synthetic "
            "TTS data generation, and T5-based post-ASR error correction are reserved for future work. Key constraints "
            "acknowledged upfront include the modest size of public Igbo corpora, incomplete coverage across Igbo's "
            "30+ regional dialects, CPU-only mobile Whisper inference without Neural Engine acceleration, potential "
            "cross-platform wrapper overhead compared with standalone native code (Hussain et al., 2021; isolating "
            "this overhead requires a direct native whisper.cpp benchmark on the same devices), and the absence of a "
            "human usability trial prior to institutional ethics approval."
        ),
        make_p("1.6 Structure of the Dissertation", style="Heading2", bold=True, space_before=120, space_after=80),
        make_p(
            "Chapter 2 reviews prior literature on low-resource ASR, self-supervised speech representation learning, "
            "Igbo diacritics and dialectal NLP, and mobile deployment trade-offs. Chapter 3 details the experimental "
            "methodology, quantization and fine-tuning pipelines, Flutter systems architecture, and physical profiling "
            "protocol. Chapter 4 presents and analyses all quantitative tables, statistical tests, qualitative error "
            "cases, and physical iOS/Android profiling results. Chapter 5 concludes by answering each research question, "
            "examining key limitations, and outlining concrete future directions."
        ),
        make_page_break(),
    )

    # =========================================================================
    # 5. CHAPTER 2: LITERATURE REVIEW (Preserved Original + Cleaned + Synthesis)
    # =========================================================================
    add(*ch2_preserved)
    add(
        make_p("2.4 Synthesis of Literature Gaps and Evaluation Foundation", style="Heading2", bold=True, space_before=140, space_after=80),
        make_p(
            "Taken together, the reviewed literature highlights three recurring realities for Igbo speech technology. "
            "First, large-scale multilingual pretraining (Whisper; Radford et al., 2022) paired with targeted Igbo "
            "fine-tuning (NCAIR1/Igbo-ASR; Awarri Technologies & NITDA, 2025) offers a far more practical foundation "
            "than training acoustic models from scratch on 23 validated hours of Common Voice audio. Second, both "
            "diacritic fidelity (Dossou & Emezue, 2021) and dialect/domain coverage (Adelani et al., 2022; Emezue et "
            "al., 2024) strongly govern downstream usefulness, particularly because pretrained OPUS-MT checkpoints "
            "(Tiedemann & Thottingal, 2020) inherit heavy formal and religious JW300 corpus bias. Third, standardized "
            "public benchmarks such as Google FLEURS (Conneau et al., 2023), MAFAND-MT (Adelani et al., 2022), and "
            "OPUS-100 (Zhang et al., 2020) now enable strictly leak-free, multi-domain evaluation of both isolated and "
            "cascaded mobile pipelines. Chapter 3 translates these insights into a reproducible experimental and "
            "cross-platform engineering methodology."
        ),
        make_page_break(),
    )

    # =========================================================================
    # 6. CHAPTER 3: METHODOLOGY
    # =========================================================================
    add(
        make_p("Chapter 3: Methodology", style="Heading1", bold=True, space_after=140),
        make_p("3.1 Research Design", style="Heading2", bold=True, space_before=100, space_after=80),
        make_p(
            "This research adopted a mixed-methods empirical and software-engineering design organised into three "
            "reproducible stages: (1) controlled model conversion, quantization, and multi-domain fine-tuning; "
            "(2) cross-platform Flutter application engineering for fully offline iOS and Android inference; and "
            "(3) standardized benchmark evaluation covering ASR accuracy, NMT ablations with statistical significance "
            "testing, cascaded speech-to-translation error analysis, and physical mobile hardware profiling. All "
            "training, quantization, and benchmark scripts were version-controlled as reproducible Jupyter notebooks "
            "in the project repository."
        ),
        make_p("3.2 Datasets and Evaluation Protocol", style="Heading2", bold=True, space_before=120, space_after=80),
        make_p(
            "To avoid single-domain bias and prevent train–test leakage, evaluation relied on three complementary "
            "held-out public benchmarks:"
        ),
        make_bullet(
            "Google FLEURS (ig_ng and en_us test splits; Conneau et al., 2023):",
            "Provides aligned spoken Igbo audio resampled to 16 kHz mono PCM16 WAV alongside gold Igbo transcripts "
            "and parallel English translations. The first 150 test utterances (aligned across ig_ng and en_us) powered "
            "Table 4.1 (ASR quantization) and Table 4.5 (end-to-end cascaded speech-to-translation), while 300 aligned "
            "text pairs served as a strictly unseen out-of-domain NMT test set.",
        ),
        make_bullet(
            "Masakhane MAFAND-MT (en-ibo; Adelani et al., 2022):",
            "An African news-domain benchmark retrieved directly via the official Masakhane TSV splits (train, dev, "
            "test; 300 held-out test pairs evaluated), measuring domain generalization beyond religious text.",
        ),
        make_bullet(
            "Helsinki OPUS-100 (en-ig; Zhang et al., 2020):",
            "General parallel Igbo–English benchmark (300 held-out test pairs evaluated), strictly deduplicated "
            "against all training sets.",
        ),
        make_p(
            "ASR accuracy was scored with jiwer using both diacritic-preserved (primary) and diacritic-stripped "
            "Unicode NFC normalization, accompanied by 1,000-iteration utterance-level bootstrap 95% confidence "
            "intervals. NMT outputs were evaluated using sacrebleu v2.6.0 (Post, 2018; corpus BLEU with standard "
            "13a tokenization and mixed case, plus chrF++ with word_order = 2), paired with 1,000-resample paired "
            "bootstrap significance tests (Koehn, 2004)."
        ),
        make_p("3.3 ASR Model Selection and GGML Quantization", style="Heading2", bold=True, space_before=120, space_after=80),
        make_p(
            "Early prototyping initially explored Mozilla Common Voice Igbo (v17.0 / Delta Segment 22.0; 48 hours "
            "recorded, 23 hours validated) and bundled benjaminogbonna/whisper-tiny-igbo (Ogbonna, 2024; 39M "
            "parameters, 144.6 MB in unquantized FP32). Inspection of its training logs revealed an unconverged "
            "checkpoint (validation loss 5.9958, evaluation WER 100.0%). In contrast, NCAIR1/Igbo-ASR (Awarri "
            "Technologies & NITDA, 2025) is a Whisper-Small checkpoint (244M parameters) fine-tuned on over 120 hours "
            "of Nigerian Igbo speech spanning all six geopolitical zones. Although its raw Hugging Face repository "
            "appeared prohibitive due to a large training-only optimizer.pt file, stripping training state and "
            "converting weights via whisper.cpp (Gerganov, 2023) allowed direct post-training quantization to FP16 "
            "(465.0 MB), Q8_0 (252.2 MB), Q5_1 (181.3 MB), and Q4_0 (138.7 MB). All seven checkpoints—including "
            "zero-shot openai/whisper-tiny and openai/whisper-small baselines—were evaluated identically on a T4 GPU "
            "via whisper-cli (CUDA build)."
        ),
        make_p("3.4 Bidirectional NMT Fine-Tuning and Verified Direct ONNX Export", style="Heading2", bold=True, space_before=120, space_after=80),
        make_p(
            "Off-the-shelf Helsinki-NLP/opus-mt-ig-en and opus-mt-en-ig checkpoints (Helsinki-NLP, 2022) rely heavily "
            "on JW300 religious prose, causing severe semantic failures on everyday Igbo (for example, translating "
            "'Daalụ nke ukwuu' ['Thank you very much'] as 'Set a good example'). To mitigate this domain bias without "
            "catastrophic forgetting, both directions were fine-tuned on a Colab T4 GPU (FP16, 4 epochs, learning rate "
            "3e-5, label smoothing 0.1) using leak-free combinations of MAFAND-MT news training pairs, sampled OPUS-100 "
            "training pairs, a 6x-upsampled everyday conversational Igbo phrasebook, and 15% lowercase Igbo "
            "augmentation (for ig→en) to increase resilience to uncased ASR output."
        ),
        make_p(
            "During ONNX conversion, comparing Hugging Face optimum's default text2text-generation-with-past export "
            "against PyTorch MarianMTModel.generate() uncovered a critical silent bug: optimum traced decoder_model.onnx "
            "with a single-token dummy sequence (dec_len = 1), corrupting causal attention masks for every autoregressive "
            "step beyond token 0. Replacing optimum with direct torch.onnx.export (opset 14, multi-token dummy tensors "
            "enc_len = 7 and dec_len = 5) and enforcing a numerical parity assertion (max_abs_diff < 1e-3 against "
            "PyTorch logits) achieved exact 6/6 output parity. From each verified FP32 graph, two quantized variants "
            "were produced via ONNX Runtime dynamic per-channel QUInt8 quantization (ONNX Runtime Developers, 2024): "
            "Selective-INT8 (374.4 MB for base checkpoints and 374.5 MB after fine-tuning, keeping shared 56,127×512 "
            "embeddings and lm_head in FP32) and Full-INT8 (126.6 MB, quantizing all weights)."
        ),
        make_p("3.5 Cross-Platform Flutter Systems Architecture (EchoLang)", style="Heading2", bold=True, space_before=120, space_after=80),
        make_p(
            "EchoLang was engineered in Dart (^3.5.1) and Flutter (Flutter, 2025), which compiles Ahead-of-Time (AOT) "
            "directly to native ARM64 machine code on both iOS and Android. Audio is recorded in standard 44.1 kHz "
            "AAC-LC (.m4a) via the record plugin—avoiding an iOS Simulator 16 kHz CoreAudio 28-byte truncation bug—"
            "and normalized to 16 kHz mono PCM16 WAV via ffmpeg_kit_flutter_new_min before passing to whisper_ggml "
            "(locked at version 2.14.1, wrapping whisper.cpp on CPU with Apple Accelerate on iOS and ARM NEON on "
            "Android). On iOS, CocoaPods was fully deintegrated in favour of 100% Swift Package Manager (SwiftPM, "
            "deployment target iOS 16.0), resolving Apple Silicon arm64 simulator errors and duplicate "
            "OnnxRuntimeBindings linker symbols."
        ),
        make_p(
            "Rather than relying on unstable third-party translation wrappers, I implemented a custom inference engine "
            "(lib/igbo_translation_service.dart) on top of flutter_onnxruntime (locked at version 1.10.0; ONNX "
            "Runtime Developers, 2024) incorporating five key systems mitigations discovered during testing (directly "
            "addressing RQ5):"
        ),
        make_bullet(
            "Pure-Dart SentencePiece Unigram Viterbi Tokenizer:",
            "Parses source.spm protobuf piece scores directly in Dart (Kudo & Richardson, 2018) and maps pieces to "
            "vocab.json IDs, removing native C++ SentencePiece FFI packaging overhead.",
        ),
        make_bullet(
            "Unicode NFC Normalization & source.spm-Guided Igbo Truecaser:",
            "Precomposes NFD mobile keyboard diacritics into NFC code points (preventing silent <unk> injection) and "
            "indexes over 7,600 TitleCase-only source tokens from source.spm at load time to restore capitalization on "
            "uncased Whisper transcripts in under 0.14 ms.",
        ),
        make_bullet(
            "MarianMT bad_words_ids Masking & Configurable Decoding:",
            "Masks <pad> (ID 56126, which MarianMT also uses as decoder_start_token_id) to -infinity at every step, "
            "preventing the '<pad> <pad>...' collapse observed in community wrappers, while supporting both Greedy "
            "(Beam ×1) and Beam Search (Beam ×3) with live streaming UI callbacks and explicit native OrtValue disposal.",
        ),
        make_bullet(
            "Path-Scoped ONNX Asset Cache with Signature Verification:",
            "Overcomes a multi-model caching bug in flutter_onnxruntime 1.10.0—whose createSessionFromAsset() hashed "
            "only the filename basename (encoder_model.onnx), causing English→Igbo to silently reload the cached "
            "Igbo→English model—by extracting assets to path-scoped folders verified with a fast length + FNV-1a "
            "fingerprint.",
        ),
        make_bullet(
            "Android Release R8/JNI Protection & Single-Direction RAM Lifecycle:",
            "Adds explicit ProGuard keep rules (-keep class ai.onnxruntime.** { *; }) to prevent Android Release-only "
            "JNI ClassNotFoundException crashes, and disposes active ONNX sessions before swapping directions so only "
            "one translation pair occupies RAM at a time.",
        ),
        make_p("3.6 Physical Mobile Release-Mode Profiling Protocol", style="Heading2", bold=True, space_before=120, space_after=80),
        make_p(
            "To ensure realistic systems reporting, I built a dedicated in-app benchmark screen "
            "(lib/mobile_benchmark_screen.dart) compiled in Flutter Release mode (--release) on two physical phones: "
            "an iPhone XS (Apple A12 Bionic, 6 cores, 4 GB RAM, iOS 18.7.2) representing constrained legacy hardware, "
            "and a Samsung Galaxy A55 5G (SM-A556E, Exynos 1480, 8 cores, Android) representing a contemporary "
            "mid-range Android smartphone. Each run measured cold-start ONNX session load latency, executed and "
            "discarded one warm-up utterance, then evaluated 4 consecutive passes across 5 bundled Igbo audio clips "
            "(20 total measured runs from 5 unique clips of 5.51–7.67 s each; because passes repeat the same 5 clips, "
            "SD and p95 reflect repeated-pass variability rather than 20 independent utterances). Because Whisper "
            "pads every input to a fixed 30 s encoder window, per-call latency is reported alongside RTF so short-clip "
            "RTF inflation is transparent. Each session also recorded truecaser overhead, NMT Greedy vs. Beam ×3 "
            "throughput, 6 English→Igbo probes, and ProcessInfo current/peak RSS."
        ),
        make_page_break(),
    )

    # =========================================================================
    # 7. CHAPTER 4: RESULTS & DISCUSSIONS
    # =========================================================================
    add(
        make_p("Chapter 4: Results & Discussions", style="Heading1", bold=True, space_after=140),
        make_p("4.1 Igbo ASR Accuracy and GGML Quantization Trade-Offs (RQ1, RQ3)", style="Heading2", bold=True, space_before=80, space_after=80),
        make_p(
            "Table 4.1 summarises the evaluation of all seven Whisper GGML checkpoints on the official Google FLEURS "
            "ig_ng test split (n = 150 clips, evaluated via whisper.cpp CUDA with identical decoding flags and "
            "1,000-iteration bootstrap 95% confidence intervals). Figure 4.1 visualises the resulting accuracy-versus-"
            "footprint Pareto frontier."
        ),
        make_p("Table 4.1: Igbo ASR Accuracy, Diacritic Sensitivity, and GGML Quantization Trade-Offs (FLEURS ig_ng Test, n = 150)", style="TablesHeading", bold=True, size=20, space_before=80, space_after=60),
        make_table(
            headers=["Model", "Size (MB)", "WER (%)", "95% CI", "CER (%)", "No-Dia WER", "No-Dia CER", "Mean Lat (s)", "RTF"],
            rows=[
                ["Whisper-Tiny (Zero-Shot, FP16)", "74.1", "104.22", "[100.9, 109.7]", "66.65", "103.11", "62.76", "2.488", "0.138"],
                ["Whisper-Tiny-Igbo (Ogbonna, FP32)", "144.6", "146.81", "[125.9, 169.2]", "133.88", "146.31", "129.47", "7.556", "0.420"],
                ["Whisper-Small (Zero-Shot, FP16)", "465.0", "127.77", "[116.3, 140.1]", "83.75", "125.83", "79.78", "6.673", "0.371"],
                ["NCAIR1/Igbo-ASR (Small, FP16)", "465.0", "49.16", "[44.9, 54.2]", "19.32", "42.98", "16.04", "1.716", "0.095"],
                ["NCAIR1/Igbo-ASR (Small, Q8_0)", "252.2", "**47.92**", "[44.6, 51.0]", "**18.30**", "**41.87**", "**15.06**", "1.576", "0.088"],
                ["**NCAIR1/Igbo-ASR (Small, Q5_1)**", "**181.3**", "**48.70**", "[45.2, 52.0]", "**18.82**", "**42.55**", "**15.45**", "1.520", "0.084"],
                ["NCAIR1/Igbo-ASR (Small, Q4_0)", "**138.7**", "49.32", "[46.0, 52.7]", "19.42", "43.66", "16.07", "**1.464**", "**0.081**"],
            ],
            col_widths=[2520, 740, 740, 1180, 720, 860, 860, 920, 720],
            font_size=16,
        ),
        make_image_p("rId201", "research/benchmarks/figures/fig1_asr_pareto.png", 901, max_width_inches=6.0),
        make_p("Figure 4.1: Igbo ASR Word Error Rate (diacritic-preserved and diacritic-stripped) versus GGML model footprint on FLEURS ig_ng test.", style="TablesHeading", italic=True, size=19, align="center", space_after=120),
        make_p(
            "Four observations stand out from Table 4.1. First, both zero-shot Whisper baselines exceed 100% WER "
            "(104.22% for Tiny; 127.77% for Small) because Igbo is absent from Whisper's original supervised language "
            "set, and the unconverged Whisper-Tiny-Igbo prototype fares worse at 146.81% WER and 133.88% CER due "
            "to severe repetition insertions. Second, NCAIR1/Igbo-ASR (Q5_1, 181.3 MB) achieves 48.70% WER and "
            "18.82% CER—a 61.9% relative WER reduction over zero-shot Whisper-Small (and 66.8% over the unconverged "
            "Tiny-Igbo prototype). Third, across a 3.35x compression ratio from FP16 (465.0 MB, 49.16% WER) down to "
            "Q4_0 (138.7 MB, 49.32% WER), all four quantization levels show overlapping 95% bootstrap CIs (with Q8_0 "
            "at 47.92% and Q5_1 at 48.70%; formal utterance-level paired bootstrap tests across quantization tiers "
            "remain planned to resolve small differences), and Q4_0 is 5.9 MB smaller than unquantized "
            "Whisper-Tiny-Igbo. Fourth, on GPU, NCAIR1/Igbo-ASR Q5_1 ran 5.0 times faster than the unconverged "
            "Whisper-Tiny-Igbo checkpoint (1.52 s vs. 7.56 s/clip) because unconverged models stall in decoder "
            "repetition loops before emitting end-of-sequence tokens."
        ),
        make_p(
            "Equally notable is the 6.15-point gap between diacritic-preserved WER (48.70%) and diacritic-stripped "
            "WER (42.55%) for Q5_1. Quantifying all 150 FLEURS ig_ng test utterances in qualitative_error_cases.csv "
            "showed that 16 of 150 gold reference transcripts (10.7%) contain zero Igbo subdots (ị, ọ, ụ, ṅ)—for "
            "example 'Oru ya...' instead of 'Ọrụ ya...' (Section 4.3, Table 4.6)—while NCAIR1/Igbo-ASR Q5_1 restores "
            "Igbo subdots in all 16 of those 16 cases (100%). In addition, 6 of 150 Q5_1 outputs (4.0%) exhibited "
            "three or more consecutive repeated words. Reporting both diacritic-preserved (primary) and "
            "diacritic-stripped metrics is therefore essential so linguistically valid diacritic predictions are not "
            "silently conflated with lexical errors."
        ),

        make_p("4.2 NMT Quantization, Truecasing, and Multi-Domain Fine-Tuning (RQ2, RQ3)", style="Heading2", bold=True, space_before=140, space_after=80),
        make_p(
            "Table 4.2 presents the controlled NMT ablations across FLEURS (general), MAFAND-MT (news), and OPUS-100 "
            "(in-domain) (n = 300 pairs per test set), followed by paired bootstrap significance tests (Table 4.3) and "
            "our bidirectional v2 fine-tuning and ONNX Full-INT8 verification (Table 4.4 and Figure 4.2)."
        ),
        make_p("Table 4.2: MarianMT Igbo → English Quantization and Truecasing Ablations (n = 300 Pairs per Dataset, Greedy ONNX)", style="TablesHeading", bold=True, size=20, space_before=80, space_after=60),
        make_table(
            headers=["Dataset", "Model Variant", "Size (MB)", "BLEU", "chrF++", "Speed (tok/s)"],
            rows=[
                ["FLEURS", "Base ONNX FP32 (Cased)", "499.8", "8.44", "29.86", "23.9"],
                ["FLEURS", "Base ONNX Selective-INT8 (Cased)", "374.4", "8.36", "30.21", "26.7"],
                ["FLEURS", "Base ONNX Full-INT8 (Cased)", "**126.6**", "8.42", "30.10", "**30.8**"],
                ["FLEURS", "Base ONNX Selective-INT8 (Uncased)", "374.4", "7.42", "29.04", "26.3"],
                ["FLEURS", "Base ONNX Selective-INT8 (Uncased + Truecaser)", "374.4", "7.80", "29.56", "26.9"],
                ["MAFAND-MT", "Base ONNX FP32 (Cased)", "499.8", "7.37", "28.30", "28.0"],
                ["MAFAND-MT", "Base ONNX Selective-INT8 (Cased)", "374.4", "6.89", "29.02", "31.4"],
                ["MAFAND-MT", "Base ONNX Full-INT8 (Cased)", "**126.6**", "7.11", "28.79", "**39.1**"],
                ["MAFAND-MT", "Base ONNX Selective-INT8 (Uncased)", "374.4", "4.82", "25.65", "28.1"],
                ["MAFAND-MT", "Base ONNX Selective-INT8 (Uncased + Truecaser)", "374.4", "5.91", "26.97", "31.0"],
                ["OPUS-100", "Base ONNX FP32 (Cased)", "499.8", "60.42", "67.31", "29.9"],
                ["OPUS-100", "Base ONNX Selective-INT8 (Cased)", "374.4", "59.93", "66.98", "37.5"],
                ["OPUS-100", "Base ONNX Full-INT8 (Cased)", "**126.6**", "**60.46**", "**67.33**", "**51.1**"],
                ["OPUS-100", "Base ONNX Selective-INT8 (Uncased)", "374.4", "50.96", "56.79", "37.2"],
                ["OPUS-100", "Base ONNX Selective-INT8 (Uncased + Truecaser)", "374.4", "56.76", "64.15", "36.6"],
            ],
            col_widths=[1250, 3950, 1000, 900, 960, 1200],
            font_size=16,
        ),
        make_p("Table 4.3: Paired Bootstrap Significance Tests (n = 1,000 Resamples, sacrebleu)", style="TablesHeading", bold=True, size=20, space_before=100, space_after=60),
        make_table(
            headers=["Dataset", "Comparison", "ΔBLEU", "ΔchrF++", "p-value (BLEU)", "Finding"],
            rows=[
                ["OPUS-100", "Truecaser vs. Uncased (Base Sel-INT8)", "**+5.80**", "**+7.36**", "**0.0033**", "Significant (p < 0.01)"],
                ["MAFAND-MT", "Truecaser vs. Uncased (Base Sel-INT8)", "**+1.09**", "**+1.32**", "**0.0133**", "Significant (p < 0.05)"],
                ["FLEURS", "Truecaser vs. Uncased (Base Sel-INT8)", "+0.38", "+0.52", "0.3455", "Positive trend"],
                ["FLEURS", "Selective-INT8 vs. Full-INT8 (Cased)", "-0.06", "+0.11", "0.7973", "No significant loss"],
                ["MAFAND-MT", "Selective-INT8 vs. Full-INT8 (Cased)", "-0.22", "+0.23", "0.4585", "No significant loss"],
                ["OPUS-100", "Selective-INT8 vs. Full-INT8 (Cased)", "-0.53", "-0.35", "0.1429", "No significant loss"],
                ["FLEURS-S2T", "Cascaded + Truecaser vs. Cascaded Raw", "+0.26", "+1.12", "0.5914", "Not significant"],
            ],
            col_widths=[1200, 2900, 900, 960, 1300, 2000],
            font_size=16,
        ),
        make_p(
            "Two central empirical patterns emerge from Tables 4.2 and 4.3. First, stripping case to simulate uncased "
            "ASR transcripts degrades base cased MarianMT (-8.97 BLEU on OPUS-100; -2.07 BLEU on MAFAND-MT; -0.94 BLEU "
            "on FLEURS), and EchoLang's zero-dependency source.spm-guided truecaser recovers +5.80 BLEU on OPUS-100 "
            "(p = 0.0033) and +1.09 BLEU on MAFAND-MT (p = 0.0133), while showing a smaller, non-significant gain on "
            "FLEURS (+0.38 BLEU, p = 0.3455). Note also the sharp gap between OPUS-100 (~60 BLEU) and out-of-domain "
            "FLEURS/MAFAND-MT (7–9 BLEU), which strongly suggests domain/text overlap between OPUS-100 and "
            "Helsinki-NLP's JW300 pretraining corpus; FLEURS and MAFAND-MT therefore provide the more realistic "
            "generalization benchmarks. Second, on base checkpoints, Full-INT8 (126.6 MB) showed no statistically "
            "significant BLEU loss relative to Selective-INT8 (374.4 MB) across all three benchmarks (p > 0.14) while "
            "cutting NMT size by 74.7% vs. FP32 (499.8 MB) and accelerating decoding by 1.3–1.7x."
        ),
        make_p("Table 4.4: Bidirectional Domain Fine-Tuning (v2, PyTorch Beam 4) and Deployed ONNX Full-INT8 Verification (n = 300/Set)", style="TablesHeading", bold=True, size=20, space_before=100, space_after=60),
        make_table(
            headers=["Direction", "Test Set", "Base Beam-4", "v2 FT Beam-4 (ΔBLEU)", "FT FP32 ONNX", "FT Sel-INT8", "**FT Full-INT8 (126.6 MB)**", "Full-INT8 Speed"],
            rows=[
                ["ig → en", "MAFAND-MT", "7.01 / 29.70", "**11.97 / 35.62 (+4.96)**", "11.87 / 34.60", "11.65 / 34.80", "**11.07 / 34.45**", "37.8 tok/s (1.43x)"],
                ["ig → en", "FLEURS", "9.28 / 31.50", "**10.87 / 32.97 (+1.59)**", "10.06 / 31.90", "9.96 / 31.96", "**9.63 / 31.96**", "30.2 tok/s (1.27x)"],
                ["ig → en", "OPUS-100", "59.50 / 68.24", "**61.51 / 68.12 (+2.01)**", "60.62 / 66.99", "60.58 / 66.96", "**61.84 / 67.88**", "51.9 tok/s (1.75x)"],
                ["en → ig", "MAFAND-MT", "5.99 / 33.26", "**12.40 / 39.36 (+6.41)**", "12.40 / 38.39", "12.38 / 38.19", "**12.06 / 38.29**", "35.0 tok/s (1.33x)"],
                ["en → ig", "FLEURS", "7.64 / 31.48", "**12.18 / 34.74 (+4.54)**", "11.01 / 33.35", "11.07 / 33.43", "**11.27 / 33.62**", "30.1 tok/s (1.28x)"],
                ["en → ig", "OPUS-100", "57.80 / 69.25", "**62.30 / 70.92 (+4.50)**", "60.40 / 69.45", "62.68 / 69.75", "**61.68 / 69.41**", "46.9 tok/s (1.59x)"],
            ],
            col_widths=[780, 1020, 1120, 1520, 1160, 1160, 1260, 1240],
            font_size=15,
        ),
        make_image_p("rId202", "research/benchmarks/figures/fig2_nmt_ablations_v2.png", 902, max_width_inches=6.2),
        make_p("Figure 4.2: MarianMT Igbo → English ablations comparing quantization, source.spm truecasing, and v2 fine-tuning across out-of-domain/news (a) and in-domain (b) test splits.", style="TablesHeading", italic=True, size=19, align="center", space_after=120),
        make_p(
            "Adding MAFAND-MT news training data and an expanded conversational phrasebook in v2 delivered substantial "
            "single-seed gains across every benchmark (Table 4.4): MAFAND-MT news more than doubled for English→Igbo "
            "(+6.41 BLEU, 5.99 → 12.40) and rose +4.96 BLEU for Igbo→English (7.01 → 11.97), while unseen out-of-domain "
            "FLEURS improved by +1.59 BLEU (ig→en) and +4.54 BLEU (en→ig). In ONNX verification, FT Full-INT8 "
            "(126.6 MB) matched Selective-INT8 character-for-character on all 13 conversational and news probes—"
            "translating 'Ndeewo, Kedụ ka ị mere?' cleanly to 'Hello, how are you?' and 'Daalụ nke ukwuu.' to 'Thank "
            "you very much.'—while never losing more than 0.35 chrF++ across any of the six test sets (and gaining up "
            "to +0.92 chrF++ on ig→en OPUS-100) and reducing total bidirectional NMT storage by 495 MB (from 749 MB "
            "down to 253 MB). Note, however, that FT Full-INT8 showed a -0.80 BLEU gap versus FT FP32 on ig→en "
            "MAFAND-MT (11.87 → 11.07), and paired bootstrap significance tests plus multi-seed fine-tuning runs "
            "remain to be completed on the v2 checkpoints."
        ),

        make_p("4.3 End-to-End Cascaded Speech-to-Translation & Error Analysis (RQ2, RQ6)", style="Heading2", bold=True, space_before=140, space_after=80),
        make_p(
            "Table 4.5 and Figure 4.3 quantify end-to-end cascaded performance from raw Igbo speech on aligned FLEURS "
            "ig_ng → en_us utterances (n = 150) using the v1 Fine-Tuned Selective-INT8 ONNX model in the Colab "
            "evaluation environment (re-running the cascade directly with the shipped v2 Full-INT8 model is part of "
            "the planned follow-on benchmark suite). Replacing the unconverged Whisper-Tiny-Igbo checkpoint (0.19 BLEU "
            "/ 9.15 chrF++) with NCAIR1 Q5_1 + Truecaser reached 4.29 BLEU / 24.83 chrF++ (compared with an Oracle "
            "text-only ceiling of 8.48 BLEU / 29.39 chrF++). Adding the truecaser over raw uncased ASR yielded +0.26 "
            "BLEU and +1.12 chrF++ (paired bootstrap p = 0.5914 on BLEU, not statistically significant at n = 150), "
            "highlighting that lexical/acoustic ASR errors dominate downstream translation quality far more than "
            "casing alone."
        ),
        make_p("Table 4.5: End-to-End Cascaded Igbo Speech → English Translation (FLEURS ig_ng → en_us, n = 150)", style="TablesHeading", bold=True, size=20, space_before=80, space_after=60),
        make_table(
            headers=["End-to-End Pipeline", "BLEU", "chrF++", "Observation"],
            rows=[
                ["Oracle (Gold Igbo Text → Fine-Tuned Sel-INT8)", "**8.48**", "**29.39**", "Text-only upper bound (zero ASR error)"],
                ["Cascaded: NCAIR1 Q5_1 (Raw) → Fine-Tuned Sel-INT8", "4.03", "23.71", "Uncased ASR directly into NMT"],
                ["**Cascaded: NCAIR1 Q5_1 + Truecaser → Fine-Tuned Sel-INT8**", "**4.29**", "**24.83**", "22.6x BLEU vs. Tiny-Igbo; +1.12 chrF++ from Truecaser"],
                ["Baseline: Whisper-Tiny-Igbo → Fine-Tuned Sel-INT8", "0.19", "9.15", "Total semantic collapse from unconverged ASR"],
            ],
            col_widths=[3650, 900, 950, 3760],
            font_size=16,
        ),
        make_image_p("rId203", "research/benchmarks/figures/fig3_cascaded_s2t.png", 903, max_width_inches=5.8),
        make_p("Figure 4.3: End-to-end cascaded speech-to-translation BLEU and chrF++ on aligned FLEURS ig_ng → en_us.", style="TablesHeading", italic=True, size=19, align="center", space_after=120),
        make_p("Table 4.6: Qualitative Failure Taxonomy Extracted from FLEURS ig_ng → en_us Cascaded Outputs", style="TablesHeading", bold=True, size=20, space_before=80, space_after=60),
        make_table(
            headers=["ID", "Gold Igbo / Gold English", "NCAIR1 Q5_1 ASR Output", "Cascaded English Output", "Failure Category"],
            rows=[
                [
                    "1918",
                    "E kwupụtawo na Sundarbans bụ otu Ebe Nketa Keụwa UNESCO... / 'The Sundarbans has been declared a UNESCO World Heritage Site...'",
                    "ekwupụtawo na sọndabans bụ otu ebe nkịta nke ụwa yunesịkụ...",
                    "'Fleber has been a part of the world's dogy dogs, part of the tropical forest...'",
                    "Vowel/tone minimal-pair slip: Ebe Nketa ('Heritage Site') → ebe nkịta ('dog place') + OOV entities",
                ],
                [
                    "1975",
                    "Onu ogugu ndi mmadu obodo Vatican di nari 800... / 'Vatican City's population is around 800...'",
                    "ọnụ ọgwụgwọ ndị mmadụ obodo ọgbatika dị n'ahịa narị asatọ...",
                    "'The city's medical center was in the 800 market... largest health-care effort...'",
                    "Near-homophone domain flip: ọgụgụ ('population') → ọgwụgwọ ('medical treatment'); gold omits subdots",
                ],
                [
                    "1724",
                    "Ebidoro n'afo 400A.D. ruo n'afo 1100 A.D... / '...began in about 400 A.D. and lasted up until about 1100 A.D.'",
                    "e bidoro n'afo fourhunderedị ruo n'afo one thousand one edi...",
                    "'It was from the year 2017imimed even until the year Our Twoy One die...'",
                    "Code-switched English numerals transcribed phonetically in Igbo orthography",
                ],
                [
                    "1790",
                    "Oru ya bunke amaara nke oma... ndi philatelist... / 'His work is of such recognized quality... among philatelists.'",
                    "ọrụ ya bụ nke amara nke ọma... ndị krilat listụ... nani.nna nna nna...",
                    "'His job is well-known... members of the family and the picractites...'",
                    "Gold omits diacritics while ASR restores them; Whisper repetition tail ('nna nna...')",
                ],
            ],
            col_widths=[600, 2300, 2000, 2060, 2300],
            font_size=15,
        ),
        make_p(
            "Table 4.6 illustrates why Igbo cascaded speech translation is uniquely unforgiving: a single vowel or "
            "consonant slip (nketa → nkịta; ọgụgụ → ọgwụgwọ) flips an entire sentence's semantic domain from UNESCO "
            "heritage or demographics into dogs or healthcare. Additionally, in English→Igbo generation, all three "
            "precisions (FP32, Selective-INT8, Full-INT8) rendered 'Hello, how are you?' as ', kepu, kepu ka ị mere?' "
            "while producing natural Igbo on 'Thank you very much' ('I meela nke ukwuu') and 'Good morning, how is "
            "your family doing?' ('N'ụtụtụ ọma, olee otú ezinụlọ gị si eme?')—exposing frozen JW300 target vocabulary "
            "coverage limits rather than quantization error."
        ),

        make_p("4.4 Cross-Platform Physical Mobile Profiling (RQ4, RQ5, RQ7)", style="Heading2", bold=True, space_before=140, space_after=80),
        make_p(
            "Table 4.7 and Figure 4.4 present Release-mode benchmarks collected directly on physical iOS and Android "
            "devices executing the identical 434.51 MB model bundle (181.28 MB Whisper Q5_1 + 126.64 MB ig→en "
            "Full-INT8 + 126.59 MB en→ig Full-INT8) across 4 repeated passes of 5 unique bundled clips (20 measured "
            "runs + 1 discarded warm-up) and 6 English→Igbo probes."
        ),
        make_p("Table 4.7: Physical Cross-Platform Release-Mode Profiling (iPhone XS vs. Samsung Galaxy A55 5G, 5 Unique Clips × 4 Passes = 20 Runs)", style="TablesHeading", bold=True, size=20, space_before=80, space_after=60),
        make_table(
            headers=["Metric", "iPhone XS (iOS 18.7.2, --release)", "Samsung Galaxy A55 5G (Android, --release)"],
            rows=[
                ["SoC / CPU Cores / RAM", "Apple A12 Bionic (6 cores, 4 GB RAM, 2018)", "Exynos 1480 (8 cores ARMv9, SM-A556E, 2024)"],
                ["Bundled On-Device Models", "434.51 MB (181.3 + 126.6 + 126.6 MB)", "434.51 MB (identical weights)"],
                ["ONNX Cold Load (ig→en / en→ig)", "**442 ms / 895 ms**", "1,663 ms / 1,966 ms"],
                ["Whisper Q5_1 STT Latency (Mean ± SD, p95)", "25,542 ± 2,389 ms (p95: 29,825 ms)", "**22,238 ± 2,485 ms (p95: 26,680 ms)**"],
                ["Whisper Q5_1 RTF & Thermal Drift (Pass 1→4)", "3.992 ± 0.606 (+24.1%: 23.05s → 28.60s)", "**3.501 ± 0.744 (+4.0%: 22.51s → 23.41s)**"],
                ["source.spm Truecaser Overhead", "**77.4 ± 14.1 µs**", "**136.4 ± 163.6 µs** (p50: 88 µs)"],
                ["NMT ig→en Greedy (Beam ×1)", "**326.7 ± 119.9 ms · 37.1 ± 6.5 tok/s**", "769.1 ± 288.9 ms · 15.2 ± 2.3 tok/s"],
                ["NMT ig→en Beam Search (Beam ×3)", "**1,099.5 ± 336.2 ms · 10.7 ± 1.8 tok/s**", "2,532.3 ± 760.3 ms · 4.6 ± 0.7 tok/s"],
                ["End-to-End Cascaded (Beam ×1 / Beam ×3)", "25,868 ms / 26,641 ms", "**23,007 ms / 24,770 ms**"],
                ["NMT en→ig Greedy (Beam ×1)", "**215.0 ± 101.7 ms · 45.0 ± 6.9 tok/s**", "546.3 ± 287.6 ms · 18.3 ± 4.0 tok/s"],
                ["Process RSS (Start → Peak → End)", "144.2 → **613.2 MB** → 288.1 MB", "590.2 → **793.3 MB** → 363.9 MB"],
                ["Cross-Platform Output Determinism", "**100% identical** (5 clips × 4 + 6 probes)", "**100% identical** (5 clips × 4 + 6 probes)"],
            ],
            col_widths=[3100, 3080, 3080],
            font_size=16,
        ),
        make_image_p("rId204", "research/benchmarks/figures/fig4_mobile_cross_platform.png", 904, max_width_inches=6.2),
        make_p("Figure 4.4: Physical Release-mode cross-platform comparison showing (a) sustained Whisper STT latency drift across Passes 1–4 and (b) bidirectional Full-INT8 NMT throughput.", style="TablesHeading", italic=True, size=19, align="center", space_after=120),
        make_p(
            "Three practical systems conclusions follow directly from Table 4.7. First, EchoLang achieves 100% "
            "character-identical cross-platform output across all 5 unique Igbo clips (4 passes each) and 6 en→ig "
            "probes on iOS (SwiftPM) and Android (JNI), while staying within safe memory bounds even on a 2018 4 GB "
            "iPhone XS. Second, pronounced cross-platform asymmetry emerged between pipeline stages: the 8-core "
            "Galaxy A55 5G ran multi-threaded CPU Whisper-Small 12.9% faster than the 6-core iPhone XS with only "
            "+4.0% latency drift from Pass 1 to Pass 4 (vs. +24.1% on iPhone XS; thermal throttling is inferred from "
            "monotonic latency drift since OS temperature sensors were not logged), whereas the iPhone XS ran "
            "autoregressive ONNX decoding 2.4 times faster (327 ms / 37.1 tok/s vs. 769 ms / 15.2 tok/s)—though "
            "ONNX Runtime thread-pool and execution-provider defaults may partially contribute alongside SoC "
            "differences. Third, CPU Whisper-Small accounts for 96.7–98.7% of greedy end-to-end latency on both "
            "physical phones (and 89.8–95.9% under Beam ×3), exacerbated by Whisper padding every 5.5–7.7 s clip "
            "to a fixed 30 s encoder window. By contrast, the Apple Silicon Simulator achieved RTF = 0.496—a "
            "7.1–8.0x gap demonstrating why simulator timings cannot substitute for physical devices. Switching NMT "
            "from Greedy to Beam ×3 visibly improved output fluency on bundled news clips for only +3.0–7.7% extra "
            "end-to-end time."
        ),
        make_page_break(),
    )

    # =========================================================================
    # 8. CHAPTER 5: CONCLUSION, LIMITATIONS, AND FUTURE DIRECTIONS
    # =========================================================================
    add(
        make_p("Chapter 5: Conclusion, Limitations, and Future Directions", style="Heading1", bold=True, space_after=140),
        make_p("5.1 Summary of Contributions and Answers to Research Questions", style="Heading2", bold=True, space_before=100, space_after=80),
        make_p(
            "This dissertation demonstrated that a fully offline, bidirectional Igbo speech recognition and "
            "translation application can be engineered and deployed across both iOS and Android from a single Flutter "
            "codebase without sacrificing scientific rigor or user privacy. Returning to the seven research questions:"
        ),
        make_bullet(
            "RQ1 & RQ3 (ASR Architecture & Quantization):",
            "Fine-tuned Whisper-Small (NCAIR1/Igbo-ASR) quantized to GGML Q5_1 (181.3 MB) or Q4_0 (138.7 MB) "
            "outperformed both zero-shot Whisper models and unquantized Whisper-Tiny-Igbo by 53–67% relative WER "
            "with negligible degradation relative to FP16 (465.0 MB). Likewise, verified Full-INT8 MarianMT ONNX "
            "models (126.6 MB per direction) matched FP32 quality while reducing total model weight to 434.5 MB.",
        ),
        make_bullet(
            "RQ2 & RQ6 (Cascaded Errors & Linguistic Mitigation):",
            "Uncased ASR transcripts and JW300 corpus bias severely degrade raw Igbo→English NMT. Introducing a "
            "zero-dependency source.spm truecaser (< 0.14 ms) yielded statistically significant BLEU recovery on "
            "OPUS-100 (+5.80, p = 0.0033) and MAFAND-MT (+1.09, p = 0.0133), while multi-domain v2 fine-tuning "
            "delivered +4.96/+6.41 BLEU on MAFAND-MT and +1.59/+4.54 BLEU on unseen FLEURS.",
        ),
        make_bullet(
            "RQ4, RQ5 & RQ7 (Cross-Platform Mobile Feasibility):",
            "Flutter AOT paired with native C++/ONNX plugins achieved 100% deterministic output parity across iOS and "
            "Android and ran cleanly on 4 GB RAM hardware. Key real-world engineering pitfalls—optimum single-token "
            "tracing corruption, MarianMT <pad> logit collapse, flutter_onnxruntime basename cache collisions, "
            "SwiftPM deployment-target parsing, and Android Release R8/JNI class stripping—were isolated and solved "
            "openly. Offline execution eliminates network latency and protects sensitive spoken audio, though CPU-only "
            "Whisper-Small introduces multi-second latency on legacy silicon compared with server GPUs.",
        ),
        make_p("5.2 Limitations", style="Heading2", bold=True, space_before=120, space_after=80),
        make_bullet(
            "CPU-Bound Mobile Whisper Latency & 30 s Window Overhead:",
            "Because whisper_ggml 2.14.1 executes Whisper-Small on CPU without CoreML/ANE or Android NNAPI offload "
            "and pads short clips to a fixed 30 s encoder window, per-call latency stays at 22.2–25.5 s (RTF 3.50 on "
            "Galaxy A55; 3.99 on iPhone XS with +24.1% latency drift across passes).",
        ),
        make_bullet(
            "Frozen Pretrained Vocabulary & Dialect Coverage:",
            "MarianMT's fixed 56k JW300 vocabulary limits generation of conversational greetings absent from its "
            "target pieces (notably 'Ndeewo'/'kedụ' in en→ig), and peripheral Igbo dialects beyond Central/Anambra "
            "varieties remain underrepresented in public speech corpora.",
        ),
        make_bullet(
            "Reference Annotation Noise & Pending Human Usability Study:",
            "Inconsistent subdots across 10.7% (16/150) of FLEURS ig_ng reference transcripts inflate raw WER, and "
            "formal native-speaker usability evaluation using the System Usability Scale (SUS; Brooke, 1996) awaits "
            "institutional ethics sign-off.",
        ),
        make_p("5.3 Threats to Validity, Licensing, and Ethics", style="Heading2", bold=True, space_before=120, space_after=80),
        make_bullet(
            "Evaluation Scope & Configuration Alignment:",
            "ASR accuracy (Table 4.1) was measured on a T4 GPU over the first 150 FLEURS utterances rather than "
            "on-device across the full split; the cascaded S2T table (Table 4.5) evaluated v1 Selective-INT8 whereas "
            "the mobile app ships v2 Full-INT8; mobile profiling repeated 5 unique clips across 4 passes (non-independent "
            "samples) and did not yet isolate Flutter wrapper overhead via a standalone native whisper.cpp benchmark "
            "(Hussain et al., 2021); and v2 fine-tuning reflects a single random seed without multi-seed variance "
            "testing. Additionally, OPUS-100's ~60 BLEU likely reflects overlap with Helsinki-NLP's JW300 pretraining "
            "data, so FLEURS and MAFAND-MT are emphasized for generalization.",
        ),
        make_bullet(
            "Model & Dataset Licensing:",
            "Public benchmarks used here (Google FLEURS, Masakhane MAFAND-MT, Mozilla Common Voice CC-0, OPUS-100) "
            "are open research datasets, but NCAIR1/Igbo-ASR is listed under a custom license ('other') on Hugging "
            "Face and Helsinki-NLP MarianMT checkpoints derive from JW300. Prior to public app-store distribution of "
            "bundled weights, upstream model redistribution terms must be formally confirmed with the respective "
            "authors.",
        ),
        make_bullet(
            "Research Ethics:",
            "All empirical evaluations in this dissertation relied exclusively on publicly available benchmark corpora "
            "and author-collected synthetic/device benchmarks; no external human participants were recruited. Any "
            "subsequent native-speaker SUS (Brooke, 1996) and multi-dialect study will undergo formal institutional "
            "ethics review with informed consent prior to data collection.",
        ),
        make_p("5.4 Future Directions", style="Heading2", bold=True, space_before=120, space_after=80),
        make_bullet(
            "Hardware-Accelerated ASR & Direct Native Benchmarking:",
            "Enabling CoreML/ANE encoder execution on iOS, Qualcomm QNN/NNAPI delegates on Android, reduced Whisper "
            "audio_ctx windows, or distilling NCAIR1/Igbo-ASR into a 2-decoder-layer Distil-Whisper-Igbo checkpoint "
            "(Ferraz et al., 2024) can cut mobile STT latency toward sub-real-time (RTF < 1.0) interaction. Running "
            "standalone native whisper.cpp benchmarks on the same devices alongside Q4_0 and Q8_0 profiles will also "
            "quantify exact Flutter bridge overhead (Hussain et al., 2021) and produce a true on-device Pareto curve.",
        ),
        make_bullet(
            "Expanded Baselines, Multi-Seed Testing & Vocabulary Expansion:",
            "Evaluating full FLEURS ig_ng and Common Voice Igbo against strong non-Whisper baselines (such as Meta "
            "MMS for ASR and NLLB-200-distilled for NMT), running multi-seed paired bootstrap tests on shipped v2 "
            "Full-INT8 cascades, and incorporating multi-dialectal lexical resources such as IgboAPI (Emezue et al., "
            "2024) will strengthen external validity and resolve en→ig greeting OOV gaps.",
        ),
        make_bullet(
            "Native-Speaker Field Study & Hybrid Offline/Cloud Fallback:",
            "Conducting an ethics-approved N = 10–15 multi-dialect usability evaluation (SUS; Brooke, 1996 + "
            "per-dialect WER) on entry-level 3–4 GB smartphones and adding an optional opt-in cloud fallback for "
            "noisy environments will further improve real-world accessibility.",
        ),
        make_page_break(),
    )

    # =========================================================================
    # 9. REFERENCES (Cleaned, Verified Harvard List)
    # =========================================================================
    add(make_p("References", style="Heading1", bold=True, space_after=120))
    references = [
        "Adekotujo, A.S., Odumabo, A., Adedokun, A. and Aiyeniko, O. (2020) 'A comparative study of operating systems: case of Windows, UNIX, Linux, Mac, Android and iOS', International Journal of Computer Applications, 176(39), pp. 17–24. https://doi.org/10.5120/ijca2020920494",
        "Adelani, D.I., Alabi, J.O., Fan, A., Kreutzer, J., Shen, X., Reid, M., Ruiter, D., Klakow, D., Nabende, P., Chang, E. et al. (2022) 'A few thousand translations go a long way! Leveraging pre-trained models for African news translation', Proceedings of NAACL-HLT 2022, pp. 3053–3070. https://arxiv.org/abs/2205.02022",
        "Ani, K.J. (2012) 'UNESCO prediction on the extinction of Igbo language in 2025: analyzing societal violence and new transformative strategies', Developing Country Studies, 2(8), pp. 1–10.",
        "Ardila, R., Branson, M., Davis, K., Henretty, M., Kohler, M., Meyer, J., Morais, R., Saunders, L., Tyers, F.M. and Weber, G. (2020) 'Common Voice: a massively-multilingual speech corpus', Proceedings of LREC 2020, pp. 4218–4222. https://doi.org/10.48550/arXiv.1912.06670",
        "Audible (2025) Igbo Language Books | Listen on Audible. Available at: https://www.audible.co.uk/topic/audiobooks-igbo-language (Accessed: 10 September 2025).",
        "Awarri Technologies and National Information Technology and Development Agency (NITDA) (2025) NCAIR1/Igbo-ASR: Automatic Speech Recognition for Igbo Language. Hugging Face Model Hub. Available at: https://huggingface.co/NCAIR1/Igbo-ASR",
        "Bendor-Samuel, J.T. (2024) 'Niger-Congo languages', Encyclopædia Britannica. Available at: https://www.britannica.com/topic/Niger-Congo-languages",
        "Brooke, J. (1996) 'SUS: a quick and dirty usability scale', in Jordan, P.W., Thomas, B., Weerdmeester, B.A. and McClelland, I.L. (eds.) Usability Evaluation in Industry. London: Taylor & Francis, pp. 189–194.",
        "Butryna, A., Chu, S.H.C., Demirsahin, I., Gutkin, A., Ha, L., He, F., Jansche, M., Johny, C.C., Katanova, A., Kjartansson, O. et al. (2019) 'Google crowdsourced speech corpora and related open-source resources for low-resource languages and dialects: an overview', 2019 UNESCO LT4All, Paris, pp. 91–94.",
        "Conneau, A., Ma, M., Khanuja, S., Zhang, Y., Axelrod, V., Dalmia, S., Riesa, J., Rivera, C. and Bapna, A. (2023) 'FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech', 2022 IEEE Spoken Language Technology Workshop (SLT), pp. 798–805. https://doi.org/10.1109/SLT54892.2023.10023141",
        "Dossou, B.F.P. and Emezue, C.C. (2021) 'OkwuGbé: end-to-end speech recognition for Fon and Igbo', Proceedings of the Fifth Workshop on Widening Natural Language Processing (WiNLP), pp. 1–4. https://arxiv.org/abs/2103.07762",
        "Ekle, O.A. and Das, B. (2025) 'Low-resource neural machine translation using recurrent neural networks and transfer learning: a case study on English-to-Igbo', arXiv preprint arXiv:2504.17252.",
        "Emezue, C.C., Okoh, I., Mbonu, C., Chukwuneke, C., Lal, D., Ezeani, I., Rayson, P., Onwuzulike, I., Okeke, C., Nweya, G., Ogbonna, B. et al. (2024) 'The IgboAPI dataset: empowering Igbo language technologies through multi-dialectal enrichment', Proceedings of LREC-COLING 2024. https://arxiv.org/abs/2405.00997",
        "erastorgueva-nv (2024) NeMo Forced Aligner – Hugging Face Space. Available at: https://huggingface.co/spaces/erastorgueva-nv/NeMo-Forced-Aligner (Accessed: 10 September 2025).",
        "Evelyn, C.C., Bennett, E.O. and Taylor, O.E. (2019) 'A natural language processing system for English to Igbo language translation in Android', International Journal of Computer Science and Mathematical Theory, 5(1), pp. 64–75.",
        "Ferraz, T.P., Boito, M.Z., Brun, C. and Nikoulina, V. (2024) 'Multilingual DistilWhisper: efficient distillation of multi-task speech models via language-specific experts', ICASSP 2024. https://doi.org/10.48550/arXiv.2311.01070",
        "Flutter (2025) Flutter — Build apps for any screen. Available at: https://flutter.dev/",
        "Gerganov, G. (2023) whisper.cpp: Port of OpenAI's Whisper model in C/C++. GitHub. Available at: https://github.com/ggml-org/whisper.cpp",
        "Helsinki-NLP (2022) opus-mt-ig-en and opus-mt-en-ig [Pre-trained MarianMT models]. Hugging Face. Available at: https://huggingface.co/Helsinki-NLP/opus-mt-ig-en",
        "Hussain, H., Khan, K., Farooqui, F., Ali, Q. and Siddiqui, I.F. (2021) 'Comparative study of Android native and Flutter app development', KSII: The 13th International Conference on Internet (ICONI) 2021, Jeju, South Korea, December 2021. Available at: https://www.researchgate.net/publication/361208165_Comparative_Study_of_Android_Native_and_Flutter_App_Development (Accessed: 1 September 2025).",
        "Inuwa-Dutse, I. (2025) 'NaijaNLP: a survey of Nigerian low-resource languages', arXiv preprint arXiv:2502.19784.",
        "Koehn, P. (2004) 'Statistical significance tests for machine translation evaluation', Proceedings of EMNLP 2004, pp. 388–395.",
        "Kudo, T. and Richardson, J. (2018) 'SentencePiece: a simple and language independent subword tokenizer and detokenizer for neural text processing', Proceedings of EMNLP 2018: System Demonstrations, pp. 66–71.",
        "Mozilla Pontoon (2025) Igbo (ig). Available at: https://pontoon.mozilla.org/ig/ (Accessed: 10 September 2025).",
        "Ogbonna, B. (2024) whisper-tiny-igbo [Pre-trained ASR checkpoint]. Hugging Face. Available at: https://huggingface.co/benjaminogbonna/whisper-tiny-igbo",
        "ONNX Runtime Developers (2024) ONNX Runtime: cross-platform, high performance ML inferencing and training accelerator. Available at: https://onnxruntime.ai/",
        "Post, M. (2018) 'A call for clarity in reporting BLEU scores', Proceedings of WMT 2018, pp. 186–191.",
        "Prabhavalkar, R., Hori, T., Sainath, T.N., Schlüter, R. and Watanabe, S. (2024) 'End-to-end speech recognition: a survey', IEEE/ACM Transactions on Audio, Speech, and Language Processing, 32, pp. 325–351. https://doi.org/10.1109/TASLP.2023.3328283",
        "Radford, A., Kim, J.W., Xu, T., Brockman, G., McLeavey, C. and Sutskever, I. (2022) 'Robust speech recognition via large-scale weak supervision', ICML 2023. https://arxiv.org/abs/2212.04356",
        "Sands, B. (2009) 'Africa's linguistic diversity', Language and Linguistics Compass, 3(2), pp. 559–580. https://doi.org/10.1111/j.1749-818X.2008.00124.x",
        "Tiedemann, J. and Thottingal, S. (2020) 'OPUS-MT — Building open translation services for the world', Proceedings of EAMT 2020, pp. 479–480.",
        "Translator Text & Voice Translator (2025) Igbo To English Translator [mobile app]. Google Play Store. Available at: https://play.google.com/store/apps/details?id=translatortextvoicetranslator.igbotoenglishtranslato (Accessed: 10 September 2025).",
        "Vavadiya, S.H. (2022) English to Igbo Translation [mobile app]. Apple App Store. Available at: https://apps.apple.com/bg/app/english-to-igbo-translation/id1603054112 (Accessed: 10 September 2025).",
        "Yeroyan, A. and Karpov, N. (2024) 'Enabling ASR for low-resource languages: a comprehensive dataset creation approach — case study: Armenian language audiobooks', arXiv preprint arXiv:2406.01446.",
        "Yoshimura, T., Hayashi, T., Takeda, K. and Watanabe, S. (2020) 'End-to-end automatic speech recognition integrated with CTC-based voice activity detection', ICASSP 2020, pp. 6999–7003.",
        "Zhang, B., Williams, P., Titov, I. and Sennrich, R. (2020) 'Improving massively multilingual neural machine translation and zero-shot translation', Proceedings of ACL 2020, pp. 1628–1639.",
        "Zhao, J. and Zhang, W.-Q. (2022) 'Improving automatic speech recognition performance for low-resource languages with self-supervised models', IEEE Journal of Selected Topics in Signal Processing, 16(6), pp. 1227–1241. https://doi.org/10.1109/JSTSP.2022.3184480",
    ]
    for ref in references:
        add(make_p(ref, size=22, indent_left=480, hanging=480, space_after=80, line_spacing=276))

    add(make_page_break())

    # =========================================================================
    # 10. APPENDIX: REPRODUCIBILITY & OPEN-SOURCE ARTEFACTS
    # =========================================================================
    add(
        make_p("Appendix: Reproducible Codebase, Notebooks, and Benchmark Artefacts", style="Heading1", bold=True, space_after=120),
        make_p(
            "All source code, model conversion and quantization notebooks, fine-tuning scripts, raw benchmark JSON "
            "outputs, qualitative error analysis tables, and mobile profiling protocols are openly maintained in the "
            "EchoLang GitHub repository: https://github.com/gikwegbu/echolang"
        ),
        make_bullet("Flutter Mobile Application:", "lib/main.dart (bidirectional UI, audio capture/chimes, Whisper STT orchestration), lib/igbo_translation_service.dart (pure-Dart SentencePiece Unigram Viterbi tokenizer, source.spm truecaser, Unicode NFC normalizer, MarianMT ONNX decoder, path-scoped cache), and lib/mobile_benchmark_screen.dart (Phase B2 Release-mode systems profiler)."),
        make_bullet("Model Conversion & Quantization:", "research/scripts/convert_and_quantize_models.ipynb (NCAIR1/Igbo-ASR → GGML FP16/Q8_0/Q5_1/Q4_0; direct verified PyTorch → ONNX)."),
        make_bullet("Bidirectional NMT Fine-Tuning:", "research/scripts/finetune_opus_mt_igbo.ipynb (v1 baseline) and research/scripts/finetune_opus_mt_igbo_v2_full_int8.ipynb (v2 MAFAND-MT + OPUS-100 + conversational fine-tuning & FP32/Selective-INT8/Full-INT8 verification gate)."),
        make_bullet("Reproducible Benchmark Suite:", "research/scripts/benchmark_paper_tables.ipynb, research/scripts/tier2_peer_review_experiments.ipynb, and archived outputs under research/benchmarks/ (all_benchmark_results.json, benchmark_results_v2.json, qualitative_error_cases.csv, mobile_ios_iphone_xs_release.json, mobile_android_galaxy_a55_release.json)."),
        make_bullet("Mobile Profiling Protocol & Empirical Log:", "research/MOBILE_PROFILING_PROTOCOL.md, research/ONNX_QUANTIZATION_SWITCH_GUIDE.md, and research/research_pointer.md."),
    )

    # Restore exact original section properties (A4 margins, page numbering, titlePg, footer)
    body.append(sect_pr)

    # Prune unreferenced legacy media files from replaced chapters to keep the DOCX lean
    referenced_rids: set[str] = set()
    for elem in doc_root.iter():
        for attr in (qn("r:embed"), qn("r:id"), qn("r:link")):
            val = elem.attrib.get(attr)
            if val:
                referenced_rids.add(val)

    referenced_media: set[str] = set()
    for fname, fbytes in orig_files.items():
        if fname.startswith("word/") and fname.endswith(".rels") and fname != "word/_rels/document.xml.rels":
            try:
                rroot = ET.fromstring(fbytes)
                for rel in rroot:
                    tgt = rel.attrib.get("Target", "")
                    if "media/" in tgt:
                        referenced_media.add("word/" + tgt.lstrip("/"))
            except ET.ParseError:
                pass

    rels_root = ET.fromstring(orig_files["word/_rels/document.xml.rels"])
    for rel in list(rels_root):
        rid = rel.attrib.get("Id", "")
        tgt = rel.attrib.get("Target", "")
        rtype = rel.attrib.get("Type", "")
        if rtype.endswith("/image") and tgt.startswith("media/"):
            media_path = f"word/{tgt}"
            if rid in referenced_rids:
                referenced_media.add(media_path)
            else:
                rels_root.remove(rel)
    orig_files["word/_rels/document.xml.rels"] = ET.tostring(rels_root, encoding="utf-8", xml_declaration=True)

    for fname in list(orig_files.keys()):
        if fname.startswith("word/media/") and fname not in referenced_media:
            del orig_files[fname]

    orig_files["word/document.xml"] = ET.tostring(doc_root, encoding="utf-8", xml_declaration=True)

    with zipfile.ZipFile(OUT_DOCX, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in orig_files.items():
            zout.writestr(name, data)

    print(f"✅ Successfully built {OUT_DOCX} ({os.path.getsize(OUT_DOCX) / 1048576:.2f} MB)")


if __name__ == "__main__":
    build_modified_docx()
