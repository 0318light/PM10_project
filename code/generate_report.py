import csv
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = ROOT / "reports" / "논문형_보고서.docx"
GRAPH_PATH = ROOT / "images" / "juan_pm10_forecast_june_2026.png"
HEATMAP_PATH = ROOT / "images" / "pollutant_correlation_heatmap_jan_may_2026.png"
IMPORTANCE_CHART_PATH = ROOT / "images" / "feature_importance_ridge_june_2026.png"
METRICS_PATH = ROOT / "Predict_data" / "metrics_june_2026.csv"
IMPORTANCE_PATH = ROOT / "Predict_data" / "permutation_importance_june_2026.csv"
AIRKOREA_URL = "https://www.airkorea.or.kr/web/pastSearch"
MODEL_NAMES = ("ridge", "svr_rbf", "gradient_boosting", "persistence")
MODEL_LABELS = {
    "ridge": "Ridge",
    "svr_rbf": "SVR (RBF)",
    "gradient_boosting": "Gradient Boosting",
}
FEATURE_LABELS = {
    "lag1_pm10": "전날 PM10",
    "lag1_pm25": "전날 PM2.5",
    "lag1_no2": "전날 NO₂",
}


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


def set_korean_font(run, size=11, bold=False):
    run.font.name = "Malgun Gothic"
    run.font.size = Pt(size)
    run.font.bold = bold


def add_heading(doc, text, level):
    heading = doc.add_heading(text, level=level)
    for run in heading.runs:
        set_korean_font(run, 12 + (3 - level) * 2, True)
    return heading


def add_paragraph(doc, text, indent=True):
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.line_spacing = 1.45
    if indent:
        paragraph.paragraph_format.first_line_indent = Inches(0.25)
    run = paragraph.add_run(text)
    set_korean_font(run)
    return paragraph


def add_table(doc, headers, rows):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    for index, header in enumerate(headers):
        cell = table.rows[0].cells[index]
        cell.text = header
        for paragraph in cell.paragraphs:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in paragraph.runs:
                set_korean_font(run, 9, True)
    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row):
            cells[index].text = str(value)
            for paragraph in cells[index].paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in paragraph.runs:
                    set_korean_font(run, 9)


def build():
    metrics = load_metrics()
    model_names = tuple(name for name in MODEL_NAMES if name != "persistence")
    selected_model = min(model_names, key=lambda name: float(metrics[name]["cv_mae"]))
    selected_label = MODEL_LABELS[selected_model]
    june_min_model = min(model_names, key=lambda name: float(metrics[name]["mae"]))
    evaluated_days = int(metrics[selected_model]["n_evaluated"])
    importance_rows = load_importance(selected_model)
    importance_days = int(importance_rows[0]["n_evaluated"])
    importance_repeats = int(importance_rows[0]["n_repeats"])
    for image_path in (GRAPH_PATH, HEATMAP_PATH, IMPORTANCE_CHART_PATH):
        if not image_path.is_file():
            raise FileNotFoundError(f"Required report image not found: {image_path}")
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)

    styles = doc.styles
    styles["Normal"].font.name = "Malgun Gothic"
    styles["Normal"].font.size = Pt(11)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("전날 PM10·PM2.5·NO₂를 이용한\n주안 측정소 다음 날 PM10 예측")
    set_korean_font(run, 18, True)

    author = doc.add_paragraph()
    author.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = author.add_run("정한빛 · 인하공업전문대학")
    set_korean_font(run, 11)

    add_heading(doc, "초록", 1)
    add_paragraph(
        doc,
        "본 연구는 인천 주안 측정소의 일평균 자료에서 전날 PM10, PM2.5, NO₂를 입력해 다음 날 PM10을 예측하였다."
        " 2026년 1-5월 자료로 Ridge 회귀, RBF 커널 SVR, Gradient Boosting Regressor를 학습하고"
        f" 시계열 교차검증으로 모형 설정을 선택하였다. 2026년 6월 중 유효한 {evaluated_days}일의 실제값과 예측값을 비교하였다.",
    )
    add_paragraph(
        doc,
        f"1-5월 교차검증 기준으로 {selected_label}을 최종 모형으로 선택하였다 "
        f"(CV MAE {float(metrics[selected_model]['cv_mae']):.3f} μg/m³). "
        f"6월 비교에서 이 모형의 MAE는 {float(metrics[selected_model]['mae']):.3f} μg/m³, "
        f"RMSE는 {float(metrics[selected_model]['rmse']):.3f} μg/m³였다. "
        f"참고로 6월 표본에서는 {MODEL_LABELS[june_min_model]}의 MAE가 "
        f"{float(metrics[june_min_model]['mae']):.3f} μg/m³로 더 낮았지만, "
        "여러 입력 변수 구성도 같은 6월 자료에서 비교했으므로, 이 결과를 완전히 독립된 최종 평가로 주장하지 않는다. "
        f"Ridge MAE는 {float(metrics['ridge']['mae']):.3f} μg/m³, "
        f"Gradient Boosting MAE는 {float(metrics['gradient_boosting']['mae']):.3f} μg/m³, "
        f"지속성 기준 MAE는 {float(metrics['persistence']['mae']):.3f} μg/m³였다.",
    )

    add_heading(doc, "1. 서론", 1)
    add_heading(doc, "1.1 연구 배경 및 필요성", 2)
    add_paragraph(doc, "미세먼지 농도는 인체 건강과 생활 환경에 영향을 미치는 대기오염 지표이다. 일평균 PM10을 다음 날 미리 예측하면 대기질 변화에 대한 사전 안내와 대응에 활용할 수 있다.")
    add_paragraph(doc, "본 연구의 목적은 주안 측정소의 전날 PM10·PM2.5·NO₂ 관측값으로 다음 날 PM10을 예측하는 것이다. 세 독립변수는 예측 대상 하루 전의 일평균 값이며, 종속변수는 다음 날 일평균 PM10이다.")
    add_paragraph(doc, "본 연구는 기상 변수를 포함하지 않으며 주안 측정소의 짧은 일별 자료만 사용한다.")

    add_heading(doc, "1.2 선행연구 비교", 2)
    add_paragraph(
        doc,
        "선행연구는 대기오염 예측에 통계 모형과 순환신경망을 적용하거나, "
        "예측 결과의 변수 기여도를 설명하였다. 자료 기간·지역·입력 변수와 "
        "검증 설계가 달라 각 연구의 오차를 본 결과와 직접 비교하지 않았다.",
    )
    add_table(
        doc,
        ["연구", "방법 및 주요 결과", "본 연구와의 차이"],
        [
            [
                "An & Lim (2020) [1]",
                "서울 종로구의 일별 PM10 및 기상·대기오염 자료로 통계 모형 9종 비교",
                "주안 측정소 자료에서 전날 PM10·PM2.5·NO₂를 이용한 하루 앞 예측",
            ],
            [
                "Kim (2023) [2]",
                "인천 기상·대기오염 자료에 MLP, RNN, LSTM, GRU, CNN 적용; 초록은 단일층 GRU의 MAE 8.80, RMSE 14.61 보고",
                "세 회귀 모형과 지속성 기준을 시계열 교차검증으로 비교",
            ],
            [
                "Ko et al. (2025) [3]",
                "GRU 기반 PM10 예측에 SHAP을 적용하고 시차 변수가 크게 기여한다고 보고",
                "Ridge permutation importance로 세 전날 입력의 사후 기여를 요약",
            ],
        ],
    )

    add_heading(doc, "2. 연구 방법", 1)
    add_heading(doc, "2.1 데이터", 2)
    add_paragraph(
        doc,
        "한국환경공단 에어코리아 최종확정 측정자료를 사용하였다. 분석 기간은 "
        f"2026년 1월 1일부터 6월 30일까지이며, 자료는 {AIRKOREA_URL}에서 "
        "주안 측정소를 선택해 내려받았다.",
    )
    add_table(
        doc,
        ["항목", "내용"],
        [
            ["측정소", "인천 주안"],
            ["분석 단위", "일평균 PM10, PM2.5, NO₂"],
            ["학습 기간", "2026년 1-5월"],
            ["실제값·예측값 비교 기간", "2026년 6월"],
            ["독립변수", "전날 일평균 PM10, PM2.5, NO₂"],
            ["종속변수", "다음 날 일평균 PM10"],
        ],
    )
    add_paragraph(doc, f"결측값은 0으로 대체하지 않았다. 6월 22-24일의 실제 PM10이 결측되었고, 성능 비교에 필요한 실제값과 세 전날 입력값이 모두 유효한 {evaluated_days}일만 포함하였다.")
    add_paragraph(
        doc,
        "분석 전 날짜순으로 자료를 정리하고 각 오염물질의 하루 전 관측값을 "
        "다음 날 예측 입력으로 만들었다. 예측일의 관측값이 입력에 포함되지 않도록 "
        "시차를 적용했으며, 필요한 실제값이나 입력값이 없는 행은 학습 또는 비교에서 제외하였다.",
    )

    add_heading(doc, "2.2 비교 모형", 2)
    add_table(
        doc,
        ["모형", "설명"],
        [
            ["Ridge 회귀", "선형 회귀에 규제를 적용한 모형"],
            ["RBF 커널 SVR", "커널 함수를 이용한 비선형 모형"],
            ["Gradient Boosting", "약한 예측 모형을 순차적으로 결합한 모형"],
            ["지속성 기준", "전날 PM10을 그대로 다음 날 예측값으로 사용"],
        ],
    )
    add_paragraph(doc, "모형 식은 다음과 같다.")
    add_paragraph(doc, "다음 날 PM10 = f(전날 PM10, 전날 PM2.5, 전날 NO₂)", indent=False)

    add_heading(doc, "2.3 모형 설정과 성능 지표", 2)
    add_paragraph(doc, "모형 설정은 1-5월 자료 안의 5분할 시계열 교차검증으로 선정하였다. 시계열 교차검증은 과거 자료로 학습하고 이후 자료로 검증하므로 미래 데이터 누수를 방지한다.")
    add_paragraph(
        doc,
        "탐색한 하이퍼파라미터는 Ridge의 alpha 0.1, 1, 10, 100; "
        "SVR의 C 0.1, 1, 10, 100, epsilon 0.1, 2, 5, gamma scale 또는 auto; "
        "Gradient Boosting의 n_estimators 50 또는 100, learning_rate 0.03 또는 0.1, "
        "max_depth 1 또는 2, min_samples_leaf 3 또는 5이다. Ridge와 SVR 입력은 "
        "표준화 파이프라인으로 처리하고, 각 모형은 교차검증 MAE가 가장 낮은 설정을 사용하였다.",
    )
    add_paragraph(doc, "성능 지표는 MAE와 RMSE를 사용하였다. MAE는 실제값과 예측값 차이의 절댓값 평균이고 RMSE는 오차 제곱의 평균 제곱근이다. 두 지표 모두 값이 작을수록 예측 오차가 작다.")

    add_heading(doc, "3. 분석 결과", 1)
    add_heading(doc, "3.1 기초 통계", 2)
    add_paragraph(doc, "아래 표는 1-5월 학습 자료의 같은 날짜 일평균 관측값 151건을 요약한 것이다. 단위는 PM10·PM2.5는 μg/m³, 나머지 물질은 ppm이다.")
    add_table(
        doc,
        ["변수", "n", "평균", "표준편차", "최소", "중앙값", "최대"],
        [
            ["PM10", 151, "40.152", "20.256", "5.000", "34.000", "112.000"],
            ["PM2.5", 151, "23.026", "13.518", "2.000", "19.000", "71.000"],
            ["O₃", 151, "0.037", "0.013", "0.009", "0.037", "0.072"],
            ["NO₂", 151, "0.021", "0.009", "0.007", "0.019", "0.053"],
            ["CO", 151, "0.471", "0.106", "0.320", "0.450", "0.860"],
            ["SO₂", 151, "0.003", "0.001", "0.002", "0.003", "0.006"],
        ],
    )
    add_paragraph(doc, "6월 실제값 27건의 평균은 27.926 μg/m³이고 중앙값은 26 μg/m³이었다. 최솟값은 9 μg/m³이고 최댓값은 53 μg/m³였다.")

    add_heading(doc, "3.2 모형별 예측 성능", 2)
    add_table(
        doc,
        ["예측 방법", "교차검증 MAE", "비교일수", "6월 MAE", "6월 RMSE"],
        [
            ["Ridge 회귀", f"{float(metrics['ridge']['cv_mae']):.3f}", evaluated_days, f"{float(metrics['ridge']['mae']):.3f}", f"{float(metrics['ridge']['rmse']):.3f}"],
            ["SVR(RBF)", f"{float(metrics['svr_rbf']['cv_mae']):.3f}", evaluated_days, f"{float(metrics['svr_rbf']['mae']):.3f}", f"{float(metrics['svr_rbf']['rmse']):.3f}"],
            ["Gradient Boosting", f"{float(metrics['gradient_boosting']['cv_mae']):.3f}", evaluated_days, f"{float(metrics['gradient_boosting']['mae']):.3f}", f"{float(metrics['gradient_boosting']['rmse']):.3f}"],
            ["지속성 기준", f"{float(metrics['persistence']['cv_mae']):.3f}", evaluated_days, f"{float(metrics['persistence']['mae']):.3f}", f"{float(metrics['persistence']['rmse']):.3f}"],
        ],
    )
    add_paragraph(
        doc,
        "실제값과 예측값을 비교해 6월 MAE와 RMSE를 계산하는 것은 모델 평가의 "
        "목적이다. 다만 여러 입력변수 구성을 같은 6월 자료에서 비교했으므로, "
        "6월 결과는 사후·탐색적 비교로 제시하며 완전히 독립된 최종 평가라고 "
        "주장하지 않는다. "
        f"최종 모형은 1-5월 시계열 교차검증 MAE가 가장 낮은 {selected_label}로 "
        "선택하였다. 6월 표본에서는 "
        f"{MODEL_LABELS[june_min_model]}의 오차가 더 낮았지만, 평가일이 "
        "26일뿐이므로 이 결과만으로 모델 우열을 일반화하지 않는다.",
    )

    add_heading(doc, "3.3 전날과 다음 날 PM10 관계", 2)
    doc.add_picture(str(GRAPH_PATH), width=Inches(6.2))
    picture = doc.paragraphs[-1]
    picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_paragraph(doc, "검정 점은 관측된 다음 날 PM10을 나타내고 파란 점은 전날 PM10·PM2.5·NO₂를 입력한 Ridge 예측값을 나타낸다. 회색 점선은 예측값과 실제값이 완전히 일치하는 기준선이다.")
    add_paragraph(doc, "가로축은 세 입력 중 전날 PM10이며, 다른 두 입력은 PM2.5와 NO₂이다. 일부 구간에서는 실제값과 예측값의 차이가 커 세 변수만으로 급격한 변화를 충분히 설명하기 어렵다.")

    add_heading(doc, "3.4 Ridge 변수 중요도", 2)
    add_paragraph(doc, f"최종 모형을 Ridge로 고정한 뒤 6월 평가 자료 {importance_days}일에서 permutation importance를 {importance_repeats}회 계산하였다. 값은 해당 변수를 섞었을 때 MAE가 증가한 정도이며, 모델 선택에는 사용하지 않은 사후 설명 결과이다. 작은 평가 표본과 상관된 입력변수의 영향으로 중요도 순위가 불안정할 수 있다.")
    doc.add_picture(str(IMPORTANCE_CHART_PATH), width=Inches(6.2))
    picture = doc.paragraphs[-1]
    picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_paragraph(
        doc,
        "막대와 숫자는 MAE 증가량 평균을 나타내며, 반복 간 표준편차는 아래 표에 "
        "함께 제시하였다. PM2.5의 음수 평균은 이 표본에서 섞은 뒤 오차가 약간 줄었다는 뜻이며, "
        "변수의 인과적 영향이나 일반적 유해성을 뜻하지 않는다.",
    )
    add_table(
        doc,
        ["전날 입력변수", "MAE 증가량 평균", "표준편차"],
        [
            [
                FEATURE_LABELS[row["feature"]],
                f"{float(row['mae_increase_mean']):.3f}",
                f"{float(row['mae_increase_std']):.3f}",
            ]
            for row in importance_rows
        ],
    )

    add_heading(doc, "3.5 대기오염 변수 간 상관관계", 2)
    doc.add_picture(str(HEATMAP_PATH), width=Inches(5.8))
    picture = doc.paragraphs[-1]
    picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_paragraph(doc, "히트맵은 1-5월 같은 날짜에 측정된 여섯 대기오염 항목의 Pearson 상관계수를 나타낸다. 이는 동시점 변수 간 기술적 관계이며, 다음 날 예측 효과나 인과관계를 의미하지 않는다.")

    add_heading(doc, "4. 결론", 1)
    add_paragraph(doc, f"전날 PM10·PM2.5·NO₂를 독립변수로 사용하는 다음 날 예측 모형을 주안 측정소 자료에 적용하였다. 1-5월 교차검증에서 Ridge가 가장 낮은 MAE({float(metrics['ridge']['cv_mae']):.3f} μg/m³)를 보여 주 분석 모델로 선택하였다. 실제값과 예측값을 비교한 6월 Ridge MAE는 {float(metrics['ridge']['mae']):.3f} μg/m³, RMSE는 {float(metrics['ridge']['rmse']):.3f} μg/m³였다.")
    add_paragraph(doc, "6월 자료는 여러 입력 변수 구성 비교에도 사용했으므로 사후·탐색적 비교 결과로 해석한다. 비교일이 26일뿐이고 기상 변수가 포함되지 않았으므로, 다른 지역이나 장기 기간으로 일반화하거나 완전히 독립된 최종 성능으로 주장할 수 없다.")

    add_heading(doc, "4.1 실행 제언", 2)
    recommendations = [
        "실제 활용 전 주안 측정소의 결측과 운영 상태를 확인하고, 결측값을 0으로 대체하지 않으며 제외 날짜와 사유를 기록한다.",
        "예측 설정을 고정한 뒤 7월 이후 여러 달 자료로 시간 순서를 지키는 추가 평가를 수행한다. 변수나 모형을 조정한 경우에는 그 이후의 새 기간을 최종 비교에 사용한다.",
        "운영 시 하루 앞 예측에 실제로 이용 가능한 전날 관측값만 입력하고, Ridge의 MAE·RMSE를 지속성 기준과 함께 주기적으로 점검한다.",
    ]
    for index, recommendation in enumerate(recommendations, 1):
        add_paragraph(doc, f"{index}. {recommendation}", indent=False)

    add_heading(doc, "4.2 연구의 한계", 2)
    add_paragraph(doc, "분석은 한 측정소의 2026년 1-5월 자료와 6월 중 비교 가능한 26일에 한정된다. 입력 변수 구성별 비교에도 6월 자료를 사용했으므로 6월 결과는 독립된 최종 테스트가 아닌 사후 비교로 해석해야 한다. 또한 기상 변수와 시간대별 자료를 포함하지 않아 급격한 농도 변화나 다른 지역에 대한 일반화에는 한계가 있다.")

    add_heading(doc, "5. 참고문헌", 1)
    references = [
        "An, S., & Lim, Y. (2020). Forecasting daily PM10 concentration in Seoul Jong-no District by using various statistical techniques. Journal of the Korean Data & Information Science Society, 31(1), 187-198. https://doi.org/10.7465/jkdi.2020.31.1.187",
        "Kim, S. (2023). A study on PM10 forecasting model using machine learning. Journal of the Korean Data & Information Science Society, 34(5), 763-773. https://doi.org/10.7465/jkdi.2023.34.5.763",
        "Ko, B., Lee, C., Kang, T., & Choi, J. E. (2025). SHAP explanation of machine learning forecasting of PM10 concentration. Korean Journal of Applied Statistics, 38(1), 79-88. https://doi.org/10.5351/kjas.2025.38.1.079",
        f"한국환경공단. (2026). 「에어코리아 최종확정 측정자료」. {AIRKOREA_URL} (2026년 11월 30일 접속).",
    ]
    for index, reference in enumerate(references, 1):
        add_paragraph(doc, f"{index}. {reference}", indent=False)

    add_heading(doc, "생성형 AI 활용 내역", 1)
    add_table(
        doc,
        ["AI 이름", "활용 내용"],
        [["Claude Code", "엑셀 데이터 취합 및 추천 모델 생성 보조"]],
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT_PATH)
    print(OUTPUT_PATH)


if __name__ == "__main__":
    build()
