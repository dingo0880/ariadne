"""Ariadne 학술제 발표 8장 (11/30). 11/28 원본 pptx를 고쳐 만든다.

python build.py <원본.pptx> <출력.pptx> <이미지 폴더>
"""
import copy
import io
import sys
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_TICK_LABEL_POSITION, XL_TICK_MARK
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

SRC, OUT, IMG = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])

ACC = "0033CC"   # FDP 발표의 서명색 (탭, 선, 섹션 이름)
S1, S2, YEL, RED = "006BA2", "3EBCD2", "EBB434", "E3120B"
INK, MUTED, LINE, PANEL, HI = "0D0D0D", "595959", "D5DCE1", "F2F5F7", "E6F2F6"

prs = Presentation(SRC)
old = {i + 1: s for i, s in enumerate(prs.slides)}


def P(v):
    return Emu(int(round(v * 12700)))


def rgb(h):
    return RGBColor.from_string(h)


def _rpr(r, size, bold, color):
    rPr = r._r.get_or_add_rPr()
    for k in list(rPr):
        rPr.remove(k)
    for k in list(rPr.attrib):
        del rPr.attrib[k]
    rPr.set("lang", "ko-KR")
    rPr.set("altLang", "en-US")
    rPr.set("sz", str(int(round(size * 100))))
    rPr.set("b", "1" if bold else "0")
    sf = etree.SubElement(rPr, qn("a:solidFill"))
    etree.SubElement(sf, qn("a:srgbClr")).set("val", color)
    for tag, face in (("a:latin", "Work Sans"), ("a:ea", "Noto Sans KR"), ("a:cs", "Noto Sans KR")):
        etree.SubElement(rPr, qn(tag)).set("typeface", face)


def _fill_tf(tf, paras, size, bold, color, align, gap):
    if isinstance(paras, str):
        paras = [paras]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        if gap and i < len(paras) - 1:
            p.space_after = Pt(gap)
        runs = [para] if isinstance(para, (str, tuple)) else para
        for run in runs:
            t, o = (run, {}) if isinstance(run, str) else run
            r = p.add_run()
            r.text = t
            _rpr(r, o.get("size", size), o.get("bold", bold), o.get("color", color))


def text(slide, x, y, w, h, paras, size=10, bold=False, color=INK, align="l", anchor="t", gap=0, name=None):
    tb = slide.shapes.add_textbox(P(x), P(y), P(w), P(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    _fill_tf(tf, paras, size, bold, color, align, gap)
    if name:
        tb.name = name
    return tb


def set_text(shape, paras, size=None, bold=None, color=None, align=None, gap=0):
    """기존 글상자의 글만 바꾼다. 크기·굵기·색은 첫 글자에서 가져온다."""
    tf = shape.text_frame
    p0 = tf.paragraphs[0]
    r0 = p0.runs[0] if p0.runs else None
    size = size or (r0.font.size.pt if r0 is not None and r0.font.size else 11)
    bold = (bool(r0.font.bold) if r0 is not None else False) if bold is None else bold
    if color is None:
        try:
            color = str(r0.font.color.rgb)
        except Exception:
            color = INK
    al = {PP_ALIGN.RIGHT: "r", PP_ALIGN.CENTER: "c"}.get(p0.alignment, "l") if align is None else align
    txBody = tf._txBody
    for p in list(txBody.findall(qn("a:p")))[1:]:
        txBody.remove(p)
    for r in list(p0._p):
        if r.tag in (qn("a:r"), qn("a:br"), qn("a:fld")):
            p0._p.remove(r)
    if isinstance(paras, str):
        paras = [paras]
    first = paras[0]
    runs = [first] if isinstance(first, (str, tuple)) else first
    end = p0._p.find(qn("a:endParaRPr"))
    for run in runs:
        t, o = (run, {}) if isinstance(run, str) else run
        r = p0.add_run()
        r.text = t
        _rpr(r, o.get("size", size), o.get("bold", bold), o.get("color", color))
        if end is not None:
            p0._p.remove(r._r)
            end.addprevious(r._r)
    if len(paras) > 1:
        _fill_tf_more(tf, paras[1:], size, bold, color, al, gap)
        if gap:
            p0.space_after = Pt(gap)


def _fill_tf_more(tf, paras, size, bold, color, align, gap):
    for i, para in enumerate(paras):
        p = tf.add_paragraph()
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        if gap and i < len(paras) - 1:
            p.space_after = Pt(gap)
        runs = [para] if isinstance(para, (str, tuple)) else para
        for run in runs:
            t, o = (run, {}) if isinstance(run, str) else run
            r = p.add_run()
            r.text = t
            _rpr(r, o.get("size", size), o.get("bold", bold), o.get("color", color))


def _plain(shape):
    st = shape._element.find(qn("p:style"))
    if st is not None:
        shape._element.remove(st)


def box(slide, x, y, w, h, fill=None, line=None, lw=0.75, shape=MSO_SHAPE.RECTANGLE, name=None):
    s = slide.shapes.add_shape(shape, P(x), P(y), P(w), P(h))
    _plain(s)
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = P(lw)
    else:
        s.line.fill.background()
    if name:
        s.name = name
    return s


def hline(slide, x, y, w, color=LINE, lw=0.75):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, P(x), P(y), P(x + w), P(y))
    _plain(c)
    c.line.color.rgb = rgb(color)
    c.line.width = P(lw)
    return c


def arrow(slide, x, y):
    return box(slide, x, y, 14, 10, fill=MUTED, shape=MSO_SHAPE.RIGHT_ARROW)


def badge(slide, x, y, label, fill):
    box(slide, x, y, 58, 18, fill=fill)
    text(slide, x, y + 2, 58, 14, label, size=9.5, bold=True, color="FFFFFF", align="c")


def legend(slide, x, y, items, gap=18):
    for label, color in items:
        box(slide, x, y + 3, 10, 10, fill=color)
        w = 10 * len(label) + 14
        text(slide, x + 15, y, w, 16, label, size=10)
        x += 15 + w + gap


def shape_named(slide, name):
    for s in slide.shapes:
        if s.name == name:
            return s
    raise KeyError(name)


def drop(slide, *names):
    for n in names:
        el = shape_named(slide, n)._element
        el.getparent().remove(el)


def move(slide, name, dx=0, dy=0, x=None, y=None, w=None, h=None):
    s = shape_named(slide, name)
    if x is not None:
        s.left = P(x)
    if y is not None:
        s.top = P(y)
    s.left += P(dx) if dx else 0
    s.top += P(dy) if dy else 0
    if w is not None:
        s.width = P(w)
    if h is not None:
        s.height = P(h)
    return s


def sign(slide, section):
    """빨간 서명을 FDP 파랑으로 바꾸고 섹션 이름을 적는다."""
    for s in slide.shapes:
        if s.name in ("Red tab", "Red rule"):
            s.fill.solid()
            s.fill.fore_color.rgb = rgb(ACC)
            s.name = s.name.replace("Red", "Accent")
        elif s.name == "Section name":
            set_text(s, section, size=14, bold=True, color=ACC)


def set_title(slide, title):
    set_text(slide.shapes.title, title, size=26, bold=True, color=INK)


def new_slide(section, title):
    layout = old[2].slide_layout
    s = prs.slides.add_slide(layout)
    for ph in list(s.placeholders):
        ph._element.getparent().remove(ph._element)
    for nm in ("Title 1", "Accent tab", "Accent rule", "Section name", "Slide Number 6"):
        s.shapes._spTree.append(copy.deepcopy(shape_named(old[2], nm)._element))
    sign(s, section)
    set_title(s, title)
    return s


def chart_fonts(chart, size=11):
    chart.font.size = Pt(size)
    chart.font.color.rgb = rgb(INK)
    chart.font.name = "Work Sans"
    d = chart._chartSpace.find(qn("c:txPr")).find(".//" + qn("a:defRPr"))
    for tag in ("a:ea", "a:cs"):
        if d.find(qn(tag)) is None:
            etree.SubElement(d, qn(tag)).set("typeface", "Noto Sans KR")


def stacked(slide, x, y, w, h, cats, rows, label_size=10):
    """성공·사망·시간 초과 100% 누적 가로 막대 (%)."""
    cd = CategoryChartData(number_format="0.0")
    cd.categories = cats
    for i, name in enumerate(("성공", "사망", "시간 초과")):
        cd.add_series(name, [r[i] for r in rows])
    gf = slide.shapes.add_chart(XL_CHART_TYPE.BAR_STACKED_100, P(x), P(y), P(w), P(h), cd)
    ch = gf.chart
    ch.has_legend = False
    ch.has_title = False
    plot = ch.plots[0]
    plot.gap_width = 40
    plot.overlap = 100
    plot.has_data_labels = True
    for s, col, fc in zip(plot.series, (S1, RED, YEL), ("FFFFFF", "FFFFFF", INK)):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = rgb(col)
        s.format.line.color.rgb = rgb("FFFFFF")
        s.format.line.width = P(1)
        dl = s.data_labels
        dl.number_format = '[<4]"";0.0'
        dl.number_format_is_linked = False
        dl.position = XL_LABEL_POSITION.CENTER
        dl.show_value = True
        dl.font.size = Pt(label_size)
        dl.font.bold = True
        dl.font.color.rgb = rgb(fc)
    ca = ch.category_axis
    ca.reverse_order = True
    ca.major_tick_mark = XL_TICK_MARK.NONE
    ca.format.line.color.rgb = rgb(INK)
    ca.format.line.width = P(1)
    ca.tick_labels.font.size = Pt(11)
    va = ch.value_axis
    va.has_major_gridlines = False
    va.visible = False
    va.maximum_scale = 1.0
    chart_fonts(ch)
    return gf


# ------------------------------------------------------------------ 그림
pics = {}
for sh in old[4].shapes:
    if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
        pics[sh.name] = (sh.image.blob, sh.crop_left, sh.crop_right, sh.crop_top, sh.crop_bottom)
SCEN_PIC = {"후퇴/전진": "Picture 12", "화생방": "Picture 17", "시가전": "Picture 22", "방사능": "Picture 27",
            "건물 통과 (CQB)": "Picture 32", "건물 화재": "Picture 37"}


def scen_pic(slide, name, x, y, w, h):
    blob, cl, cr, ct, cb = pics[SCEN_PIC[name]]
    p = slide.shapes.add_picture(io.BytesIO(blob), P(x), P(y), P(w), P(h))
    p.crop_left, p.crop_right, p.crop_top, p.crop_bottom = cl, cr, ct, cb
    return p


pubg = Image.open(IMG / "pubg_oracle.png").convert("RGB").crop((36, 100, 896, 960))
pubg_buf = io.BytesIO()
pubg.save(pubg_buf, format="PNG")

# ------------------------------------------------------------------ 1 표지
NOTES = {}
NOTES[1] = (old[1].notes_slide.notes_text_frame.text.rsplit("\n", 1)[0]
            + "\n오늘은 위험을 성분으로 나눠 만든 여섯 시나리오에서, 규칙과 강화학습을 같은 판에서 비교한 결과를 말씀드리겠습니다.")

# ------------------------------------------------------------------ 2 배경
s2 = old[2]
sign(s2, "배경 · 최근 전쟁 양상과 연구 질문")
set_text(shape_named(s2, "TextBox 6"), "최근 전쟁 양상")
set_text(shape_named(s2, "TextBox 11"), "드론 · 지뢰 · 매복 적 · 보이지 않는 오염")
set_text(shape_named(s2, "TextBox 46"), [[("연구 목적   ", {"color": RED}),
                                          ("위험을 성분으로 나눈 같은 판에서 고르는 방법만 바꿔, 생존을 가르는 정보와 학습의 한계를 확인",
                                           {"color": INK})]], size=12, bold=True)
qs = [("TextBox 48", "TextBox 49", "Q1 생존을 가르는 정보",
       "가는 길의 위험과 다음 선택지(H1) 중 생존을 가르는 정보"),
      ("TextBox 51", "TextBox 52", "Q2 성공·사망 트레이드오프",
       "학습(PPO)에 따른 성공·사망·시간 초과의 변화"),
      ("TextBox 54", "TextBox 55", "Q3 처음 보는 조합",
       "학습하지 않은 위험 성분 조합과 실제 경기 기록 판에서의 유지 여부")]
for head, body, a, b in qs:
    set_text(shape_named(s2, head), a)
    set_text(shape_named(s2, body), b)
NOTES[2] = """먼저 배경입니다. 최근 전쟁에서는 가까이 가기 전에는 보이지 않는 위협이 크게 늘었습니다. 2025년 우크라이나 전선에서는 양측 하루 전투 손실의 70~80%가 드론에 의한 것으로 추정됩니다. 드론뿐 아니라 지뢰, 매복한 적, 보이지 않는 오염도 가까이 가야 알 수 있습니다.

이런 상황에는 세 가지 공통점이 있습니다. 위협이 가까이 가야 보이고, 안전한 지대가 시간이 지나며 줄어들고, 멈춰서 기다릴 수 없습니다.

이 조건에서 가장 위험한 것은 막다른 상태입니다. 지금은 살아 있지만, 숨은 위협과 앞으로의 전개를 모두 아는 오라클이 계산해도 남은 시간 안에 목표까지 살아서 갈 길이 없는 상태입니다.

오른쪽 기존 연구들은 막다른 상태, 안전한 탐색, 숨은 막힘을 각각 다뤘지만, 숨은 위협과 시간 제한, 막다른 상태 판정을 한 환경에서 함께 다루지는 않았습니다.

그래서 세 가지를 물었습니다. 첫째, 생존을 가르는 정보는 가는 길의 위험인가, 다음 선택지인가. 둘째, 강화학습은 성공과 사망, 시간 초과를 어떻게 바꾸는가. 셋째, 그 판단이 학습하지 않은 위험 성분의 조합과 실제 경기 기록으로 만든 판에서도 유지되는가입니다."""

# ------------------------------------------------------------------ 3 성분과 조합 (새로)
s3 = new_slide("성분과 조합", "위험을 이름이 아닌 성분으로, 시나리오 6종은 성분의 조합")
text(s3, 48, 124, 352, 16, "위험 성분 5축 · 모든 위험을 같은 엔진이 처리", size=11, bold=True, color=MUTED)
hline(s3, 48, 142, 352, color=INK)
axes = [("보이나", "보임 · 가까이 가야 보임 · 안 보임"),
        ("모양", "점 · 퍼짐(농도) · 전역"),
        ("움직임", "고정 · 번짐 · 이동 · 일정대로"),
        ("피해", "즉사 · 확률적 치명 · 누적 · 길 막힘 · 감속"),
        ("발생", "처음부터 · 정해진 시각 · 조건에 따라 · 예고")]
for i, (k, v) in enumerate(axes):
    y = 148 + i * 28
    text(s3, 48, y + 5, 70, 18, k, size=11.5, bold=True)
    text(s3, 120, y + 6, 280, 18, v, size=10)
    hline(s3, 48, y + 28, 352)
box(s3, 48, 296, 352, 92, fill=PANEL)
text(s3, 60, 304, 330, 16, "성분으로 읽은 위험", size=11, bold=True)
text(s3, 60, 324, 330, 62,
     [[("지뢰  ", {"bold": True}), "안 보임 · 점 · 고정 · 즉사 · 처음부터"],
      [("방사능 낙진  ", {"bold": True}), "안 보임 · 퍼짐 · 번짐(바람) · 누적 · 처음부터"],
      [("공격 드론  ", {"bold": True}), "안 보임 · 점 · 이동 · 확률적 치명 · 조건 발생"]],
     size=9.5, gap=4)
text(s3, 48, 396, 352, 44,
     "관측에는 위험·시나리오 이름 없이 성분별 채널로만 입력 → 처음 보는 조합도 같은 입력으로 판단",
     size=10, color=INK)

cols = [(430, "학습 조합 · PPO가 학습한 시나리오"), (677, "시험 조합 · 처음 보는 성분 조합 포함")]
for x, label in cols:
    text(s3, x, 124, 235, 16, label, size=11, bold=True, color=MUTED)
    hline(s3, x, 142, 235, color=INK)
scen = [  # (열, 행, 이름, 태그, 위험)
    (0, 0, "후퇴/전진", "야외 · 군사 · 1칸 10m", "지뢰 띠 · 매복 적 · 감시 구역과 포격 · 정찰·공격 드론"),
    (1, 0, "화생방", "야외 · 군사 · 1칸 20m", "안 보이는 화학 오염(바람) · 방사능 오염 · 지뢰 띠 · 숨은 적 · 드론"),
    (0, 1, "방사능", "도시 · 민간 · 1칸 10m", "안 보이는 낙진(바람) · 고선량 구역 · 2차 화재 · 길 막는 잔해"),
    (1, 1, "시가전", "도시 · 군사 · 1칸 3m", "모퉁이·건물 안 적 · 높은 곳 감시 · 길목 폭발물 · 잔해 · 드론"),
    (0, 2, "건물 통과 (CQB)", "건물 · 군사 · 1칸 1m · 2~3층", "방 안 적 10 · 순찰 적 3 · 적 시야 100° · 가구·창문 뒤 엄폐"),
    (1, 2, "건물 화재", "건물 · 민간 · 1칸 1m · 3~5층", "불 · 연기 · 안 보이는 유독가스 · 붕괴 · 잠긴 문"),
]
for c, r, name, tag, haz in scen:
    x, y = cols[c][0], 150 + r * 64
    scen_pic(s3, name, x, y + 2, 64, 48)
    text(s3, x + 72, y, 163, 16, name, size=11.5, bold=True)
    text(s3, x + 72, y + 16, 163, 12, tag, size=8.5, bold=True, color=S1)
    text(s3, x + 72, y + 29, 163, 30, haz, size=8.5)
box(s3, 430, 346, 482, 94, fill=HI, line=S2)
text(s3, 442, 354, 460, 16, "처음 보는 조합 · 학습 시나리오에 없던 성분 조합", size=11, bold=True, color=S1)
text(s3, 442, 374, 460, 64,
     [[("화생방 · 방사능 오염  ", {"bold": True}), "안 보임 · 퍼짐 · 고정 · 누적"],
      [("건물 화재 · 붕괴  ", {"bold": True}), "안 보임 · 점 · 고정 · 확률적 치명 · 조건 발생"],
      [("시가전 · 높은 곳 감시  ", {"bold": True}), "위협이 보는 높이가 ‘높은 곳’ (학습 때 없음)"]],
     size=9.5, gap=4)
box(s3, 48, 450, 864, 24, fill=PANEL)
text(s3, 58, 455, 844, 16,
     [[("공통 조건   ", {"bold": True}),
       "시드마다 새로 만드는 판 · 숨은 위협은 가까이 가거나 탐지해야 확인 · 오라클이 살 수 있는 출발지만 · 난이도 Random 성공 40~60% · 시나리오당 평가 판 200개"]],
     size=9.5)
text(s3, 48, 484, 760, 16, "Source: 본 연구 시뮬레이터 · 이미지: Ariadne 시뮬레이터 화면", size=9.5, color=MUTED)
NOTES[3] = """저희는 위험을 지뢰, 화재 같은 이름이 아니라 성분으로 정의했습니다. 보이는지, 한 점인지 퍼지는지, 움직이는지, 어떤 피해를 주는지, 언제 생기는지의 다섯 축입니다.

예를 들어 지뢰는 안 보이고, 한 점이고, 고정되어 있고, 즉사시키고, 처음부터 있습니다. 방사능 낙진은 안 보이고, 퍼지고, 바람을 따라 번지며, 피해가 쌓입니다.

같은 엔진이 이 성분만 보고 모든 시나리오를 처리합니다. 에이전트의 관측에도 위험이나 시나리오의 이름은 들어가지 않고 성분별 채널로만 들어갑니다.

오른쪽 여섯 시나리오는 이 성분들의 조합입니다. 야외, 도시, 건물 판이 두 개씩이고 군사와 민간 상황이 섞여 있습니다. 왼쪽 열의 후퇴/전진, 방사능, CQB로만 학습하고, 오른쪽 열의 화생방, 시가전, 건물 화재는 시험에만 씁니다.

시험 시나리오에는 학습 때 없던 조합이 세 가지 있습니다. 화생방의 고정된 방사능 오염, 건물 화재의 붕괴, 시가전의 높은 곳 감시입니다. 이 조합에서도 판단이 유지되는지가 세 번째 질문입니다."""

# ------------------------------------------------------------------ 4 실험 설계 (옛 3장 고침)
s4 = old[3]
sign(s4, "실험 설계")
set_title(s4, "같은 판·같은 후보 16개에서 고르는 방법만 바꾼 비교")
set_text(shape_named(s4, "TextBox 16"), "방법마다 다른 기준으로 중간목표 하나")
set_text(shape_named(s4, "TextBox 20"), "위험 전개는 시드로 고정 · 모든 방법에 같은 전개")
set_text(shape_named(s4, "TextBox 25"), "비교한 방법과 보는 범위")
drop(s4, "TextBox 39", "TextBox 40", "Rectangle 41", "Rectangle 42", "Rectangle 43", "Rectangle 44", "Connector 45",
     "TextBox 53", "TextBox 54", "Rectangle 55", "Rectangle 56", "Rectangle 57", "Rectangle 58", "Connector 59")
for nm in ("TextBox 46", "TextBox 47", "Rectangle 48", "Rectangle 49", "Rectangle 50", "Rectangle 51", "Connector 52"):
    move(s4, nm, dy=-28)
for nm in ("TextBox 60", "TextBox 61", "Rectangle 62", "Rectangle 63", "Rectangle 64", "Rectangle 65", "Connector 66"):
    move(s4, nm, dy=-56)
set_text(shape_named(s4, "TextBox 33"), "후보 칸의 위험이 가장 낮은 곳 (같으면 목표에 가까운 곳)")
move(s4, "TextBox 33", w=262)
set_text(shape_named(s4, "TextBox 46"), "ChainSurvival")
set_text(shape_named(s4, "TextBox 47"), "후보까지 가는 길 × 후보에서 목표까지 최선의 길을 살아서 지날 확률이 가장 높은 곳")
set_text(shape_named(s4, "TextBox 60"), "EscapeCount")
set_text(shape_named(s4, "TextBox 61"), "ChainSurvival 순위가 같은 후보끼리, 살아남는 다음 선택지의 기대 개수로 선택")
text(s4, 48, 350, 132, 24, "PPO (학습)", size=11, bold=True)
text(s4, 182, 350, 418, 44,
     "같은 관측(성분별 채널)과 후보로 학습 시나리오 3개에서 학습 · 300만 판단 × 학습 시드 3 · 보상: 도착 +1, 사망 −10, 시간 초과 0",
     size=9.5)
hline(s4, 48, 398, 552)
set_text(shape_named(s4, "TextBox 75"), "① 방법 고정")
set_text(shape_named(s4, "TextBox 76"), "규칙: 개발 시드 · PPO: 학습 판·검증 판에서만")
set_text(shape_named(s4, "TextBox 83"), "③ 처음 쓰는 시드로 평가")
set_text(shape_named(s4, "TextBox 84"), "시나리오마다 200판 · 규칙 940000~ · PPO 920000~")
set_text(shape_named(s4, "TextBox 88"), "정확 McNemar 검정 · 판 단위 재표집 95% 구간")
for nm in ("TextBox 73", "Rectangle 74", "TextBox 75", "TextBox 76", "Right Arrow 77", "Rectangle 78", "TextBox 79",
           "TextBox 80", "Right Arrow 81", "Rectangle 82", "TextBox 83", "TextBox 84", "Right Arrow 85", "Rectangle 86",
           "TextBox 87", "TextBox 88"):
    move(s4, nm, dy=-2)
NOTES[4] = """실험 설계입니다. 시드 하나로 지형, 숨은 위협, 출발지, 목표가 정해지고, 위험이 퍼지고 움직이는 전개도 시드로 미리 정해집니다. 그래서 어떤 방법을 넣어도 같은 판에서 같은 위험 전개를 겪습니다.

에이전트는 직접 본 것과 사전 지도로 만든 위험 추정만 받고, 매 판단마다 후보 중간목표 16개 중 하나를 고릅니다. 실제 이동은 길찾기가 하고, 판이 끝나면 오라클이 성공, 사망 원인, 막다른 상태를 판정합니다.

비교한 방법은 네 가지입니다. Greedy는 후보 칸 하나의 위험만 봅니다. ChainSurvival은 후보까지 가는 길과 후보에서 목표까지 이어지는 길을 살아서 지날 확률을 봅니다. 목표까지 이어서 보는 부분이 저희의 가설 H1입니다. EscapeCount는 여기에 살아남는 다음 선택지의 수를 더합니다.

PPO는 같은 관측과 같은 후보로 학습 시나리오 세 개에서 300만 번의 판단을 학습했고, 학습 시드는 세 개입니다. 보상은 도착 +1, 사망 −10, 시간 초과 0입니다.

평가는 방법을 고정한 뒤 판정 기준을 먼저 적고, 처음 쓰는 시드로 시나리오마다 200판씩 쟀습니다. 같은 판끼리 한쪽만 성공한 판을 비교했습니다."""

# ------------------------------------------------------------------ 5 규칙 결과 (옛 5장 고침)
s5 = old[5]
sign(s5, "결과 1 · 규칙 비교와 피해 성분 (Q1)")
set_title(s5, "가는 길의 위험을 따진 규칙이 앞섬, 이득은 누적 피해 성분에 집중")
set_text(shape_named(s5, "TextBox 6"), "성공률, % · 6개 시나리오 1200판 합산 · 시드 940000~940199")
ch = shape_named(s5, "Chart 7")
cd = CategoryChartData(number_format="0.0")
cd.categories = ["EscapeCount", "ChainSurvival", "Greedy"]
cd.add_series("값", [59.9, 58.9, 52.8])
ch.chart.replace_data(cd)
ser = ch.chart.plots[0].series[0]
for dpt in list(ser._element.findall(qn("c:dPt"))):
    ser._element.remove(dpt)
for i, col in enumerate((S1, S1, S2)):
    pt = ser.points[i]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = rgb(col)
move(s5, "Chart 7", y=142, h=112)
drop(s5, "TextBox 12")
text(s5, 48, 262, 580, 16, "사망 원인(피해 성분)별 판 수 · 1200판", size=12)
move(s5, "Rectangle 8", x=48, y=284)
move(s5, "TextBox 9", x=63, y=281, w=80)
move(s5, "Rectangle 10", x=140, y=284)
move(s5, "TextBox 11", x=155, y=281, w=120)
shape_named(s5, "Rectangle 8").fill.fore_color.rgb = rgb(S2)
shape_named(s5, "Rectangle 10").fill.fore_color.rgb = rgb(S1)
set_text(shape_named(s5, "TextBox 9"), "Greedy")
set_text(shape_named(s5, "TextBox 11"), "ChainSurvival")
cd = CategoryChartData(number_format="0")
cd.categories = ["누적 피해 (오염·불·연기 지대)", "즉사 (지뢰·폭발물)", "확률적 치명 (적·드론·포격·붕괴)", "시간 초과"]
cd.add_series("Greedy", [243, 167, 150, 6])
cd.add_series("ChainSurvival", [130, 182, 154, 27])
gf = s5.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, P(40), P(298), P(590), P(150), cd)
c2 = gf.chart
c2.has_legend = False
p2 = c2.plots[0]
p2.gap_width = 45
p2.overlap = 0
p2.has_data_labels = True
for s, col in zip(p2.series, (S2, S1)):
    s.format.fill.solid()
    s.format.fill.fore_color.rgb = rgb(col)
    s.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    s.data_labels.show_value = True
    s.data_labels.font.size = Pt(10)
    s.data_labels.font.bold = True
ca = c2.category_axis
ca.reverse_order = True
ca.major_tick_mark = XL_TICK_MARK.NONE
ca.format.line.color.rgb = rgb(INK)
ca.tick_labels.font.size = Pt(10)
va = c2.value_axis
va.visible = False
va.has_major_gridlines = False
va.maximum_scale = 290
va.minimum_scale = 0
chart_fonts(c2, 10)
text(s5, 48, 452, 580, 26,
     "누적 피해 사망 감소는 방사능(115 → 45)·화생방(41 → 3)에서 발생 · 한 칸에 숨은 즉사 위협은 감소 없음",
     size=10, color=MUTED)
set_text(shape_named(s5, "TextBox 13"), "다음 선택지보다 가는 길의 위험이 생존을 가름")
set_text(shape_named(s5, "TextBox 15"), "ChainSurvival vs Greedy")
set_text(shape_named(s5, "TextBox 16"), "+6.1%p")
set_text(shape_named(s5, "TextBox 17"), "한쪽만 성공한 판 165 : 92 · p < 0.001 · EscapeCount도 +7.1%p")
set_text(shape_named(s5, "TextBox 19"), "다음까지 보기 (H1) · 효과 2%p 이하")
set_text(shape_named(s5, "TextBox 20"), "+1.0%p")
set_text(shape_named(s5, "TextBox 21"), "목표까지 이어서 본 효과, 2400판 95% 구간 [−0.1, +2.1] · 두 규칙이 다르게 끝난 판 7.2%뿐")
set_text(shape_named(s5, "TextBox 23"), "선택지 수 · 미확인")
set_text(shape_named(s5, "TextBox 24"), "p = 0.48")
set_text(shape_named(s5, "TextBox 25"), "EscapeCount vs ChainSurvival 129 : 117 · 판단 시간 15 → 60ms")
set_text(shape_named(s5, "Source"),
         "Source: 본 실험 · 같은 판끼리 정확 McNemar 검정 · \"165 : 92\" = 앞쪽만 성공한 판 : 뒤쪽만 성공한 판 · H1은 1차(930000~)·2차(940000~) 평가 합 2400판, 판 단위 재표집 95% 구간 · 판정 기준은 결과 전 기록")
NOTES[5] = """첫 번째 결과입니다. 6개 시나리오 1200판 성공률은 EscapeCount 59.9%, ChainSurvival 58.9%, Greedy 52.8%였습니다. ChainSurvival은 Greedy보다 6.1%p 높았고, 같은 판에서 한쪽만 성공한 판이 165 대 92로 p는 0.001보다 작습니다.

반면 목표까지 이어서 보는 효과, 즉 가설 H1은 두 번의 평가를 합친 2400판에서 +1.0%p였고, 95% 구간이 −0.1에서 +2.1이었습니다. 있더라도 2%p 안팎으로 작다는 뜻입니다. 두 규칙이 다르게 끝난 판이 7%뿐이었는데, 에이전트가 200m까지만 봐서 목표까지 이어서 봐도 볼 것이 없고, 우회로가 있으면 어느 후보에서든 돌아갈 수 있기 때문입니다. 다음 선택지의 수를 세는 효과도 p 0.48로 확인되지 않았습니다. 생존을 가른 정보는 다음 선택지가 아니라 가는 길의 위험이었습니다.

아래는 사망 원인을 피해 성분별로 나눈 것입니다. 머물수록 피해가 쌓이는 누적 피해 사망은 243판에서 130판으로 거의 절반이 줄었고, 대부분 방사능과 화생방에서 나왔습니다. 반면 지뢰 같은 즉사 위협은 167에서 182로 줄지 않았고 시간 초과는 조금 늘었습니다.

같은 규칙이라도 위험 성분에 따라 효과가 달랐습니다. 넓게 퍼지는 누적 피해에는 강하고, 한 칸에 숨은 즉사 위협에는 효과가 없었습니다."""

# ------------------------------------------------------------------ 6 PPO 트레이드오프 (새로)
s6 = new_slide("결과 2 · 성공·사망 트레이드오프 (Q2)", "PPO는 Greedy보다 덜 죽지만, 시간 초과가 늘어 규칙을 넘지 못함")
text(s6, 48, 124, 580, 16, "판 결과 비율, % · 학습 시나리오(후퇴/전진·방사능·CQB) 600판 · 시드 920000~920199", size=12)
legend(s6, 48, 145, [("성공", S1), ("사망", RED), ("시간 초과", YEL)])
stacked(s6, 40, 166, 590, 214, ["Greedy", "ChainSurvival", "EscapeCount", "PPO"],
        [(56.3, 42.8, 0.8), (63.2, 33.8, 3.0), (62.2, 33.3, 4.5), (50.3, 34.3, 15.4)], label_size=11)
text(s6, 668, 124, 244, 40, "덜 죽는 대신 늦음: 사망과 시간 초과의 맞교환", size=13, bold=True)
blocks = [("PPO vs Greedy · 사망", "42.8% → 34.3%", "차이 −8.6%p, 95% 구간 [−12.3, −4.8]"),
          ("PPO vs Greedy · 시간 초과", "0.8% → 15.4%", "결과적으로 성공 56.3% → 50.3% (−6.0%p)"),
          ("ChainSurvival", "사망 33.8%", "PPO와 비슷한 사망에 성공 63.2%: 사망 감소는 PPO만의 이득이 아님")]
for i, (lab, big, small) in enumerate(blocks):
    y = 166 + i * 72
    hline(s6, 668, y, 244, color=LINE)
    text(s6, 668, y + 7, 244, 14, lab, size=10, bold=True, color=S1)
    text(s6, 668, y + 22, 244, 30, big, size=22, bold=True)
    text(s6, 668, y + 52, 244, 24, small, size=9.5)
text(s6, 48, 392, 864, 16, "보완 시도 · 혼합 검증 판 300판 × 학습 시드 3 · 판정 기준은 학습 전에 기록", size=11, bold=True, color=MUTED)
tries = [("더 오래 학습", "40만 → 300만 판단: 성공 389 → 447판 · 채택"),
         ("보상 바꾸기", "시간 초과 벌점·도착 보상: 줄어든 시간 초과가 성공과 사망으로 반씩 분산"),
         ("입력 더하기", "최근 이동 기록·체력 변화: 학습 시드마다 엇갈려 효과 불확실"),
         ("규칙과 섞기·맡기기", "Greedy보다 나은 몫은 넘겨받는 규칙에서 나옴")]
w5 = (864 - (len(tries) - 1) * 8) / len(tries)
for i, (a, b) in enumerate(tries):
    x = 48 + i * (w5 + 8)
    box(s6, x, 412, w5, 58, line=LINE)
    text(s6, x + 9, 418, w5 - 18, 14, a, size=10, bold=True, color=S1)
    text(s6, x + 9, 434, w5 - 18, 34, b, size=9, name=f"Try {i + 1}")
text(s6, 48, 480, 760, 26,
     "Source: 본 실험 · 시드 920000~920199, 시나리오마다 200판 · PPO = 300만 판단 학습, 학습 시드 3개 평균 · 같은 판끼리 판 단위 재표집 95% 구간 · 4% 미만은 막대 안 숫자 생략",
     size=9.5, color=MUTED)
NOTES[6] = """두 번째 결과는 강화학습입니다. 학습 시나리오 600판에서 성공, 사망, 시간 초과의 비율입니다.

PPO는 Greedy보다 사망이 42.8%에서 34.3%로 줄었습니다. 대신 시간 초과가 0.8%에서 15.4%로 늘어서 성공은 56.3%에서 50.3%로 오히려 낮아졌습니다. 덜 죽는 대신 늦는, 성공과 사망의 트레이드오프입니다.

이것은 보상과 맞아떨어집니다. 사망은 −10, 시간 초과는 0이라서, 위험해 보이면 버티는 것이 보상상 이득입니다.

다만 이 사망 감소가 PPO만의 장점은 아닙니다. ChainSurvival은 사망률이 PPO와 비슷한 33.8%이면서 성공률은 63.2%로 더 높습니다.

아래는 보완 시도입니다. 학습을 300만 판단으로 늘린 것만 확실히 나아졌습니다. 보상을 바꾸면 줄어든 시간 초과가 성공과 사망으로 반씩 나뉘었고, 입력을 더한 것은 효과가 불확실했으며, 규칙과 섞었을 때 나아진 몫은 넘겨받은 규칙에서 나왔습니다."""

# ------------------------------------------------------------------ 7 처음 보는 조합과 배그 (새로)
s7 = new_slide("결과 3 · 처음 보는 조합과 실제 경기 기록 판 (Q3)", "처음 보는 조합과 배그 기록 판에서는 PPO의 사망 감소가 사라짐")
text(s7, 48, 124, 580, 16, "PPO − Greedy, %p · 같은 판끼리 비교 · PPO는 학습 시드 3개 평균", size=12)
legend(s7, 48, 145, [("성공", S1), ("사망", RED), ("시간 초과", YEL)])
cd = CategoryChartData(number_format="0.0")
cd.categories = ["학습 시나리오 (600판)", "처음 보는 시나리오 (600판)", "배그 기록 판 (200판)"]
cd.add_series("성공", [-6.0, -3.6, -10.7])
cd.add_series("사망", [-8.6, -1.8, 1.3])
cd.add_series("시간 초과", [14.6, 5.4, 9.3])
gf = s7.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, P(40), P(166), P(590), P(200), cd)
c7 = gf.chart
c7.has_legend = False
p7 = c7.plots[0]
p7.gap_width = 55
p7.overlap = 0
p7.has_data_labels = True
for s, col in zip(p7.series, (S1, RED, YEL)):
    s.format.fill.solid()
    s.format.fill.fore_color.rgb = rgb(col)
    s.invert_if_negative = False
    dl = s.data_labels
    dl.number_format = '+0.0;"−"0.0;0.0'
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.show_value = True
    dl.font.size = Pt(10)
    dl.font.bold = True
ca = c7.category_axis
ca.reverse_order = True
ca.major_tick_mark = XL_TICK_MARK.NONE
ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
ca.format.line.color.rgb = rgb(INK)
ca.format.line.width = P(1)
ca.tick_labels.font.size = Pt(10.5)
va = c7.value_axis
va.visible = False
va.has_major_gridlines = False
va.minimum_scale = -14
va.maximum_scale = 18
chart_fonts(c7, 10.5)
text(s7, 48, 372, 580, 30,
     "사망 차이 95% 구간: 학습 [−12.3, −4.8] · 처음 보는 [−5.2, +1.6] · 배그 [−3.3, +6.0] · 시간 초과는 세 곳 모두 증가",
     size=10, color=MUTED)
for i, (head, body) in enumerate([
        ("처음 보는 시나리오", "화생방·시가전·건물 화재 · 학습에 없던 성분 조합(방사능 오염, 높은 곳 감시, 붕괴)이 섞인 판"),
        ("배그 기록 판", "에란겔 지도 + 평가용 경기 53개 · 숨은 적 = 실제 킬 위치(킬 1분 전~5분 뒤, 사거리 = 킬 거리) · 목표 = 마지막 원 중심 · 학습 미사용")]):
    x = 48 + i * 296
    box(s7, x, 404, 284, 66, fill=PANEL)
    text(s7, x + 10, 410, 264, 14, head, size=10, bold=True, color=S1)
    text(s7, x + 10, 426, 264, 42, body, size=9)
s7.shapes.add_picture(io.BytesIO(pubg_buf.getvalue()), P(668), P(124), P(244), P(244))
text(s7, 668, 372, 244, 14, "배그 판 예시 · ▲ 실제 킬 위치의 적  ● 착지 지점  ★ 목표", size=8.5, color=MUTED)
text(s7, 668, 392, 244, 14, "배그 판 성공률 (200판)", size=10, bold=True, color=S1)
text(s7, 668, 408, 244, 64,
     [[("Greedy 83.5% · ChainSurvival 83.5%", {"bold": True})],
      "EscapeCount 79.5% · PPO 72.8% · 무작위 61.0%",
      [("적이 96m 안에 와야 보여 미리 추정할 위험이 거의 없음 → ChainSurvival과 Greedy가 199/200판에서 동일",
        {"color": MUTED, "size": 8.5})]],
     size=9.5, gap=2)
text(s7, 48, 480, 760, 26,
     "Source: 본 실험 · 시드 920000~920199(학습·처음 보는 시나리오), 950000~950199(배그) · PUBG 공식 API 경기 기록(평가용 경기, 학습 미사용) · 기록을 시뮬레이터로 옮긴 재현이며 현장 검증 아님",
     size=9.5, color=MUTED)
NOTES[7] = """세 번째 결과는 이 판단이 처음 보는 조합과 외부 기록 판에서도 유지되는지입니다. 막대는 PPO에서 Greedy를 뺀 값입니다.

학습 시나리오에서는 사망이 8.6%p 줄었습니다. 그런데 학습하지 않은 성분 조합이 섞인 시험 시나리오에서는 1.8%p로 작아졌고, 배그 기록 판에서는 오히려 1.3%p 늘었습니다. 반면 시간 초과는 세 곳 모두 늘었습니다. 덜 죽는 판단은 옮겨가지 않고 늦는 판단만 남은 셈입니다.

배그 기록 판은 저희 판 생성기가 아니라 실제 경기 기록으로 만든 판입니다. 에란겔 지도에 평가용 경기 53개의 실제 킬 위치를 숨은 적으로 두고, 그 경기의 마지막 원 중심을 목표로 했습니다. 학습에는 쓰지 않았습니다. 성공률은 Greedy와 ChainSurvival이 83.5%로 같았고 PPO는 72.8%였습니다.

ChainSurvival이 Greedy와 같은 것은, 적이 96m 안에 와야 보여서 미리 추정할 위험이 거의 없기 때문입니다. 규칙의 이득도 위험 성분이 미리 추정 가능한지에 달려 있다는 뜻입니다.

이 판은 현장 검증이 아니라, 판 생성기의 편향을 점검하기 위한 외부 기록 기반 판입니다."""

# ------------------------------------------------------------------ 8 결론 (옛 8장 고침)
s8 = old[8]
sign(s8, "결론 및 한계")
set_title(s8, "생존을 가른 것은 가는 길의 누적 위험, 학습은 덜 죽는 대신 늦음")
set_text(shape_named(s8, "TextBox 6"), "본 연구의 주요 결과", color=ACC)
cards = [("TextBox 8", "TextBox 10", "TextBox 11", "TextBox 12", "Q1 생존을 가르는 정보", "확인",
          "52.8% → 58.9%",
          "Greedy → ChainSurvival 성공률 · 1200판, p < 0.001 · 누적 피해 사망 243 → 130 · 다음까지 보기(H1) 효과는 2%p 이하"),
         ("TextBox 14", "TextBox 16", "TextBox 17", "TextBox 18", "Q2 성공·사망 트레이드오프", "확인",
          "42.8% → 34.3%",
          "Greedy → PPO 사망률(학습 시나리오) · 대신 시간 초과 0.8% → 15.4%, 성공 56.3% → 50.3%"),
         ("TextBox 20", "TextBox 22", "TextBox 23", "TextBox 24", "Q3 처음 보는 조합", "유지 안 됨",
          "−8.6 → +1.3%p",
          "PPO − Greedy 사망 차이(학습 → 배그 기록 판) · 처음 보는 시나리오 −1.8%p · 시간 초과는 모두 증가")]
for head, bad, big, small, a, b, c, d in cards:
    set_text(shape_named(s8, head), a)
    set_text(shape_named(s8, bad), b)
    set_text(shape_named(s8, big), c, size=22)
    set_text(shape_named(s8, small), d)
# 세 번째 카드의 배지를 회색 그대로, 두 번째 카드는 확인 색으로
shape_named(s8, "Rectangle 15").fill.fore_color.rgb = rgb(S1)
for nm in ("Rectangle 9", "Rectangle 15", "Rectangle 21"):
    s = shape_named(s8, nm)
    s.left -= P(8)
    s.width = P(58)
for nm in ("TextBox 10", "TextBox 16", "TextBox 22"):
    s = shape_named(s8, nm)
    s.left -= P(8)
    s.width = P(58)
set_text(shape_named(s8, "TextBox 26"),
         "▶ 위험을 성분으로 나눠 보면 생존을 가른 것은 ‘다음 선택지’보다 ‘가는 길의 누적 위험’, 학습(PPO)이 배운 ‘덜 죽는 대신 늦는’ 판단은 처음 보는 조합으로 옮겨가지 않음")
shape_named(s8, "Rectangle 25").height = P(44)
shape_named(s8, "TextBox 26").height = P(36)
NOTES[8] = """정리하겠습니다.

첫째, 생존을 가른 정보는 다음 선택지가 아니라 가는 길의 누적 위험이었습니다. Greedy 52.8%에서 ChainSurvival 58.9%로 올랐고, 그 이득은 누적 피해 성분에 몰렸습니다. 목표까지 이어서 보는 효과는 있더라도 2%p 이하였습니다.

둘째, 강화학습은 덜 죽는 대신 늦는 판단을 배웠습니다. 사망은 42.8%에서 34.3%로 줄었지만 시간 초과가 늘어 규칙을 넘지 못했습니다.

셋째, 그 덜 죽는 판단은 처음 보는 성분 조합과 배그 기록 판으로 옮겨가지 않았습니다. 사망 차이가 −8.6%p에서 배그 판 +1.3%p가 됐습니다.

한계로, 이것은 시뮬레이션 결과이고 배그 판도 기록을 시뮬레이터로 옮긴 재현입니다. 규칙의 효과도 시나리오에 따라 엇갈렸고, PPO는 학습 시드 세 개의 결과입니다.

후속 연구로는 시간 여유까지 함께 보는 학습, 규칙을 출발점으로 삼는 학습, 그리고 자체 대형 배틀로얄 환경에서의 종합 시험을 하겠습니다.

감사합니다."""

# 한계·후속 연구 줄
rows = [s for s in s8.shapes if s.has_text_frame and s.shape_type == MSO_SHAPE_TYPE.TEXT_BOX]
by_text = {s.text_frame.text: s for s in rows}
limits_new = ["시뮬레이션 결과 · 현장 검증 아님 (배그 판도 기록을 시뮬레이터로 옮긴 재현)",
              "규칙의 효과도 시나리오별로 엇갈림 · 후퇴/전진·CQB에서는 Greedy보다 낮음",
              "PPO는 학습 시드 3개 · 사망 −10, 시간 초과 0인 보상이 버티기를 부름"]
future_new = ["시간 여유까지 함께 보는 학습: 덜 죽으면서 늦지 않는 정책",
              "규칙(ChainSurvival)을 출발점으로 삼는 학습 · 반응형 위협(추격 적)",
              "자체 대형 배틀로얄 환경에서 종합 시험 · 군사↔민간 전이 검증"]
left = sorted([s for s in rows if s.left < P(470) and s.top > P(350) and s.name != "Source"], key=lambda s: s.top)
right = sorted([s for s in rows if s.left > P(470) and s.top > P(350)], key=lambda s: s.top)
for s, t in zip(left, limits_new):
    set_text(s, t)
for s, t in zip(right, future_new):
    set_text(s, t)
for s in rows:
    if s.text_frame.text.strip() in ("한계", "후속 연구"):
        set_text(s, s.text_frame.text.strip(), color=ACC)
set_text(shape_named(s8, "Source"),
         "Source: 본 실험 · 규칙 940000~940199 (H1 1차 930000~930199) · PPO 920000~920199 · 배그 950000~950199 · PPO는 학습 시드 3개 평균")

# ------------------------------------------------------------------ 순서, 지우기, 번호, 노트
order = [old[1], old[2], s3, old[3], old[5], s6, s7, old[8]]
remove = [old[4], old[6], old[7]]
sldIdLst = prs.slides._sldIdLst
ids = {s.slide_id: el for el in sldIdLst for s in prs.slides if s.slide_id == int(el.get("id"))}
for s in remove:
    el = ids[s.slide_id]
    prs.part.drop_rel(el.get(qn("r:id")))
    sldIdLst.remove(el)
for s in order:
    el = ids[s.slide_id]
    sldIdLst.remove(el)
    sldIdLst.append(el)
for n, s in enumerate(order, 1):
    for sh in s.shapes:
        if sh.name.startswith("Slide Number"):
            for t in sh._element.iter(qn("a:t")):
                t.text = str(n)
    i = 2
    for c in s.shapes._spTree.iter(qn("p:cNvPr")):
        c.set("id", str(i))
        i += 1
    if n in NOTES:
        ns = s.notes_slide
        if ns.notes_text_frame is None:
            body = [ph for ph in old[2].notes_slide.placeholders if ph.placeholder_format.type == 2][0]
            ns.shapes._spTree.append(copy.deepcopy(body._element))
        ns.notes_text_frame.text = NOTES[n]
prs.save(OUT)
print("saved", OUT)
