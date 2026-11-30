import csv
from pathlib import Path

import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = ROOT / "reports" / "PM10_next_day_forecast_5min.pptx"
GRAPH_PATH = ROOT / "images" / "juan_pm10_forecast_june_2026.png"
HEATMAP_PATH = ROOT / "images" / "pollutant_correlation_heatmap_jan_may_2026.png"
METRICS_PATH = ROOT / "Predict_data" / "metrics_june_2026.csv"
IMPORTANCE_PATH = ROOT / "Predict_data" / "permutation_importance_june_2026.csv"
MODEL_NAMES = ("ridge", "svr_rbf", "gradient_boosting", "persistence")
MODEL_LABELS = {
    "ridge": "Ridge",
    "svr_rbf": "SVR",
    "gradient_boosting": "Gradient Boosting",
}
FEATURE_LABELS = {
    "lag1_pm10": "전날 PM10",
    "lag1_pm25": "전날 PM2.5",
    "lag1_no2": "전날 NO₂",
}

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

NAVY = RGBColor(31, 41, 55)
BLUE = RGBColor(0, 114, 178)
GREEN = RGBColor(0, 158, 115)
ORANGE = RGBColor(230, 159, 0)
GRAY = RGBColor(75, 85, 99)
LIGHT_GRAY = RGBColor(243, 244, 246)
WHITE = RGBColor(255, 255, 255)


def load_metrics():
    with METRICS_PATH.open(encoding="utf-8-sig", newline="") as metrics_file:
        rows = {row["model"]: row for row in csv.DictReader(metrics_file)}
    missing_models = set(MODEL_NAMES) - rows.keys()
    if missing_models:
        raise ValueError(f"Metrics CSV is missing models: {sorted(missing_models)}")
    return rows


def load_importance(selected_model):
    with IMPORTANCE_PATH.open(encoding="utf-8-sig", newline="") as importance_file:
        rows = list(csv.DictReader(importance_file))
    if not rows:
        raise ValueError("Permutation importance CSV contains no feature rows.")
    if any(row["model"] != selected_model for row in rows):
        raise ValueError(
            f"Permutation importance must use the selected model: {selected_model}"
        )
    missing_features = set(FEATURE_LABELS) - {row["feature"] for row in rows}
    if missing_features:
        raise ValueError(
            f"Permutation importance is missing features: {sorted(missing_features)}"
        )
    return rows


def set_text_style(shape, size=20, color=NAVY, bold=False, align=PP_ALIGN.LEFT):
    shape.text_frame.margin_left = Inches(0.08)
    shape.text_frame.margin_right = Inches(0.08)
    shape.text_frame.margin_top = Inches(0.04)
    shape.text_frame.margin_bottom = Inches(0.04)
    for paragraph in shape.text_frame.paragraphs:
        paragraph.alignment = align
        for run in paragraph.runs:
            run.font.name = "Malgun Gothic"
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.color.rgb = color


def add_header(slide, title, section):
    box = slide.shapes.add_textbox(Inches(0.55), Inches(0.28), Inches(10.8), Inches(0.7))
    box.text = title
    set_text_style(box, 26, NAVY, True)
    tag = slide.shapes.add_textbox(Inches(11.55), Inches(0.34), Inches(1.35), Inches(0.38))
    tag.text = section
    set_text_style(tag, 11, BLUE, True, PP_ALIGN.CENTER)


def add_footer(slide, number):
    line = slide.shapes.add_shape(
        1, Inches(0.55), Inches(7.08), Inches(12.35), Inches(0.012)
    )
    line.fill.solid()
    line.fill.fore_color.rgb = RGBColor(209, 213, 219)
    line.line.fill.background()
    box = slide.shapes.add_textbox(Inches(12.1), Inches(7.12), Inches(0.7), Inches(0.25))
    box.text = str(number)
    set_text_style(box, 9, GRAY, False, PP_ALIGN.RIGHT)


def add_bullet_box(slide, x, y, w, h, title, bullets, accent=BLUE):
    card = slide.shapes.add_shape(
        5, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = RGBColor(229, 231, 235)
    title_box = slide.shapes.add_textbox(Inches(x + 0.25), Inches(y + 0.18), Inches(w - 0.5), Inches(0.45))
    title_box.text = title
    set_text_style(title_box, 18, accent, True)
    body = slide.shapes.add_textbox(Inches(x + 0.25), Inches(y + 0.75), Inches(w - 0.5), Inches(h - 0.9))
    body.text_frame.clear()
    for index, bullet in enumerate(bullets):
        paragraph = body.text_frame.paragraphs[0] if index == 0 else body.text_frame.add_paragraph()
        paragraph.text = bullet
        paragraph.level = 0
        paragraph.space_after = Pt(10)
        paragraph.font.name = "Malgun Gothic"
        paragraph.font.size = Pt(16)
        paragraph.font.color.rgb = NAVY
    body.text_frame.word_wrap = True


def add_title_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    background = slide.background
    background.fill.solid()
    background.fill.fore_color.rgb = WHITE
    bar = slide.shapes.add_shape(1, 0, 0, Inches(0.18), Inches(7.5))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()

    title = slide.shapes.add_textbox(Inches(0.85), Inches(1.55), Inches(11.5), Inches(1.45))
    title.text = "주안 측정소 PM10\n다음 날 예측 분석"
    set_text_style(title, 32, NAVY, True)

    subtitle = slide.shapes.add_textbox(Inches(0.88), Inches(3.35), Inches(10.8), Inches(0.65))
    subtitle.text = "전날 PM10·PM2.5·NO₂를 이용한 회귀 모형 비교"
    set_text_style(subtitle, 20, BLUE, True)

    meta = slide.shapes.add_textbox(Inches(0.88), Inches(5.65), Inches(10.8), Inches(0.8))
    meta.text = "데이터분석 기말 프로젝트\n인하공업전문대학 · 정한빛"
    set_text_style(meta, 15, GRAY)


def add_goal_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "연구 목표와 분석 범위", "INTRO")
    add_bullet_box(slide, 0.65, 1.35, 4.0, 4.85, "문제 제기",
                   ["전날 농도는 다음 날 변화와 연관성이 있다.",
                    "하지만 관측값 그대로만으로는 고농도 변화를 설명하기 어렵다."], BLUE)
    add_bullet_box(slide, 4.8, 1.35, 4.0, 4.85, "본 연구",
                   ["1-5월 자료로 모형을 학습한다.",
                    "6월 다음 날 PM10을 예측한다.",
                    "실제값과 예측 오차를 MAE, RMSE로 비교한다."], GREEN)
    add_bullet_box(slide, 8.95, 1.35, 3.95, 4.85, "모형식",
                   ["독립변수: 전날 PM10·PM2.5·NO₂",
                    "종속변수: 다음 날 PM10",
                    "범위: 주안 측정소 · 1개월 검증"], ORANGE)
    add_footer(slide, 2)


def add_data_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "데이터와 전처리", "DATA")
    add_bullet_box(slide, 0.65, 1.35, 3.75, 5.0, "데이터",
                   ["에어코리아 일평균 자료",
                    "2026년 1-6월",
                    "주안 측정소",
                    "6월 실제값·예측값 26일 비교"], BLUE)
    add_bullet_box(slide, 4.55, 1.35, 3.75, 5.0, "변수",
                   ["독립변수: lag1_pm10",
                    "lag1_pm25, lag1_no2",
                    "종속변수: 다음 날 PM10",
                    "세 입력은 모두 전날 관측값"], GREEN)
    add_bullet_box(slide, 8.45, 1.35, 4.45, 5.0, "결측과 분할",
                   ["결측값을 0으로 대체하지 않는다.",
                    "1-5월 150일 학습",
                    "6월 26일 비교",
                    "22-24일은 결측 처리"], ORANGE)
    add_footer(slide, 3)


def add_method_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "예측 모형과 평가 방법", "METHOD")
    cards = [
        ("Ridge 회귀", "선형 관계 + 규제", BLUE),
        ("RBF 커널 SVR", "비선형 관계", GREEN),
        ("Gradient Boosting", "다수 결정 트리 조합", ORANGE),
    ]
    for i, (title, body, accent) in enumerate(cards):
        add_bullet_box(slide, 0.65 + i * 4.1, 1.35, 3.85, 3.05, title, [body], accent)
    add_bullet_box(slide, 0.65, 4.75, 12.25, 1.65, "평가",
                   ["주 분석은 세 입력 변수를 사용하고, 1-5월 5분할 시계열 CV MAE가 가장 낮은 Ridge를 선택한다.",
                    "6월 실제값과 예측값을 비교하되, 입력 변수 구성 비교에도 사용했으므로 사후·탐색 결과로 해석한다."], NAVY)
    add_footer(slide, 4)


def add_correlation_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "대기오염 변수 간 상관관계", "EDA")
    slide.shapes.add_picture(str(HEATMAP_PATH), Inches(3.2), Inches(1.05), height=Inches(5.35))
    caption = slide.shapes.add_textbox(Inches(1.0), Inches(6.45), Inches(11.3), Inches(0.45))
    caption.text = "1-5월 같은 날짜 관측값의 Pearson 상관계수이며, 예측 효과나 인과관계를 뜻하지 않습니다."
    set_text_style(caption, 12, GRAY, False, PP_ALIGN.CENTER)
    add_footer(slide, 5)


def add_graph_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "전날과 다음 날 PM10 관계", "RESULT")
    slide.shapes.add_picture(str(GRAPH_PATH), Inches(2.1), Inches(1.1), width=Inches(9.8))
    caption = slide.shapes.add_textbox(Inches(2.1), Inches(6.55), Inches(9.8), Inches(0.45))
    caption.text = "검정 점: 실제값  |  파란 점: CV로 선택한 Ridge 예측값  |  점선: 완전 일치 기준"
    set_text_style(caption, 12, GRAY, False, PP_ALIGN.CENTER)
    add_footer(slide, 6)


def add_mae_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "모형별 6월 예측 성능", "RESULT")

    metrics = load_metrics()
    chart_path = ROOT / "images" / "mae_comparison.png"
    names = ["Ridge", "SVR", "Gradient\nBoosting", "Persistence"]
    model_keys = ["ridge", "svr_rbf", "gradient_boosting", "persistence"]
    mae = [float(metrics[name]["mae"]) for name in model_keys]
    selected_model = min(model_keys[:3], key=lambda name: float(metrics[name]["cv_mae"]))
    june_min_model = min(model_keys[:3], key=lambda name: float(metrics[name]["mae"]))
    selected_label = names[model_keys.index(selected_model)].replace("\n", " ")
    june_min_label = names[model_keys.index(june_min_model)].replace("\n", " ")
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    colors = ["#1F2937", "#0072B2", "#009E73", "#CC79A7"]
    bars = ax.bar(names, mae, color=colors, width=0.62)
    ax.set_ylim(0, 11)
    ax.set_ylabel("June MAE (μg/m³)")
    ax.grid(axis="y", color="#E5E7EB")
    ax.spines[["top", "right"]].set_visible(False)
    for bar, value in zip(bars, mae):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.15,
                f"{value:.3f}", ha="center", va="bottom", fontsize=10)
    fig.tight_layout()
    fig.savefig(chart_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    slide.shapes.add_picture(str(chart_path), Inches(0.75), Inches(1.35), width=Inches(7.65), height=Inches(4.8))

    insight = slide.shapes.add_textbox(Inches(8.65), Inches(1.55), Inches(4.1), Inches(4.25))
    insight.text = (
        "모델 선택 및 6월 비교\n\n"
        f"• CV 선택 모델: {selected_label}\n"
        f"  1-5월 CV MAE {float(metrics[selected_model]['cv_mae']):.3f}\n\n"
        f"• 6월 {selected_label}: MAE {float(metrics[selected_model]['mae']):.3f}, "
        f"RMSE {float(metrics[selected_model]['rmse']):.3f}\n\n"
        f"• 6월 MAE 최저는 {june_min_label} "
        f"({float(metrics[june_min_model]['mae']):.3f})\n\n"
        "• 입력 변수 구성 비교에도 6월 자료를 사용했으므로, "
        "독립된 최종 평가가 아닌 사후 비교로 해석\n\n"
        f"• 평가 일수: {int(metrics[selected_model]['n_evaluated'])}일"
    )
    set_text_style(insight, 18, NAVY, True)
    add_footer(slide, 7)


def add_importance_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Ridge 입력 변수 중요도", "RESULT")
    metrics = load_metrics()
    selected_model = min(
        (name for name in MODEL_LABELS),
        key=lambda name: float(metrics[name]["cv_mae"]),
    )
    importance_rows = load_importance(selected_model)
    labels = [FEATURE_LABELS[row["feature"]] for row in importance_rows]
    means = [float(row["mae_increase_mean"]) for row in importance_rows]

    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    bars = ax.bar(
        labels,
        means,
        color=["#1F2937", "#0072B2", "#009E73"],
        width=0.62,
    )
    ax.axhline(0, color="#6B7280", linewidth=1)
    ax.set_ylabel("MAE increase (μg/m³)")
    ax.set_title("Ridge permutation importance | June (26 days, 50 repeats)")
    ax.set_ylim(min(0, min(means) - 0.2), max(0.5, max(means) + 0.25))
    ax.grid(axis="y", color="#E5E7EB")
    ax.spines[["top", "right"]].set_visible(False)
    for bar, value in zip(bars, means):
        positive = value >= 0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.03 if positive else value - 0.03,
            f"{value:.3f}",
            ha="center",
            va="bottom" if positive else "top",
            fontsize=10,
        )
    fig.tight_layout()
    chart_path = ROOT / "images" / "feature_importance_ridge_june_2026.png"
    fig.savefig(chart_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    slide.shapes.add_picture(
        str(chart_path),
        Inches(1.2),
        Inches(1.25),
        width=Inches(10.9),
        height=Inches(4.85),
    )
    caption = slide.shapes.add_textbox(Inches(0.95), Inches(6.2), Inches(11.45), Inches(0.55))
    caption.text = (
        "평가자료의 사후 설명 결과이며 모델 선택에는 사용하지 않았습니다. "
        "평가일 26일과 상관된 입력변수 때문에 중요도 순위는 불확실할 수 있습니다."
    )
    set_text_style(caption, 11, GRAY, False, PP_ALIGN.CENTER)
    add_footer(slide, 8)


def add_conclusion_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "결론과 한계", "CONCLUSION")
    add_bullet_box(slide, 0.65, 1.35, 5.9, 4.9, "결론",
                   ["전날 PM10·PM2.5·NO₂로 하루 앞 PM10을 예측했다.",
                    "교차검증에서 Ridge를 주 분석 모델로 선택했다.",
                    "SVR은 6월 비교에서 더 낮은 오차를 보였지만 선택 기준으로 삼지 않았다.",
                    "다만 한 달 26일 자료이므로 일반적 우수성을 단정할 수 없다."], GREEN)
    add_bullet_box(slide, 6.75, 1.35, 6.15, 4.9, "한계와 개선",
                   ["주안 측정소와 짧은 비교 기간",
                    "6월 자료는 입력 변수 구성 비교에도 사용",
                    "결측일로 인한 평가 제외",
                    "기상 변수는 포함하지 않았으며, 추가 오염 변수는 검토하지 않음",
                    "여러 달과 여러 측정소로 추가 검증 필요"], ORANGE)
    add_footer(slide, 9)


def add_end_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    title = slide.shapes.add_textbox(Inches(0.85), Inches(2.25), Inches(11.5), Inches(0.9))
    title.text = "감사합니다"
    set_text_style(title, 34, NAVY, True, PP_ALIGN.CENTER)
    sub = slide.shapes.add_textbox(Inches(1.1), Inches(3.45), Inches(11), Inches(0.65))
    sub.text = "질문이 있으시면 말씀해 주세요."
    set_text_style(sub, 19, BLUE, False, PP_ALIGN.CENTER)
    add_footer(slide, 10)


def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    add_title_slide(prs)
    add_goal_slide(prs)
    add_data_slide(prs)
    add_method_slide(prs)
    add_correlation_slide(prs)
    add_graph_slide(prs)
    add_mae_slide(prs)
    add_importance_slide(prs)
    add_conclusion_slide(prs)
    add_end_slide(prs)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT_PATH)
    print(OUTPUT_PATH)


if __name__ == "__main__":
    build()
