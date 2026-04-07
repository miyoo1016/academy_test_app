"""
AI 시험지 기반 유사 문제 생성기
학원 강사를 위한 스마트 문제 생성 도구 (Powered by Google Gemini)
"""

import json
import re
import time
import io

import streamlit as st
import google.generativeai as genai
from PIL import Image
import fitz  # PyMuPDF

# ─────────────────────────────────────────────────────────────────────────────
# 설정 상수
# ─────────────────────────────────────────────────────────────────────────────

FLASH_MODEL   = "gemini-2.0-flash-lite"
PRO_MODEL     = "gemini-2.0-flash"
PRO_RPM_DELAY = 32          # 무료 티어 2 RPM → 30초 간격 + 2초 안전 버퍼
MAX_TEMPERATURE = 0.1       # 할루시네이션 억제

SCHOOL_LEVELS = ["초등학교", "중학교", "고등학교"]
SUBJECTS      = ["국어", "영어", "수학", "과학", "사회", "역사"]

DIFFICULTY_ICON = {"상": "🔴", "중": "🟡", "하": "🟢"}
DIFFICULTY_DESC = {
    "하": "기본 개념 확인 / 단순 암기·계산",
    "중": "개념 적용 / 2단계 이내 추론",
    "상": "복합 개념 통합 / 심층 추론 / 고차원적 사고",
}

# ─────────────────────────────────────────────────────────────────────────────
# 시스템 프롬프트 (할루시네이션 통제 + 해설 논리 구조 지정)
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_INSTRUCTION = """
당신은 대한민국 초·중·고등학교 교육 전문가이자 전문 문제 출제자입니다.

[절대 원칙]
1. 모든 분석과 문제는 반드시 교육부 교육과정·교과서 내용(팩트)에만 근거합니다.
2. 추측, 불확실한 내용, 교육과정 범위를 벗어난 개념은 절대 포함하지 마세요.
3. 해설은 반드시 아래 3단계 논리 구조를 따르세요:
   ▸ 가정(Assumption): 해당 개념의 핵심 원리·정의·조건을 명확히 제시
   ▸ 영향(Impact): 그 원리가 해당 문제 풀이에 어떻게 직접 작용하는지 분석
   ▸ 반증(Counterexample): 각 오답 선지가 왜 틀렸는지 구체적 팩트로 반드시 반증
4. 단순 풀이 나열 금지. 오답 선지 반증이 없는 해설은 불완전합니다.
5. JSON 출력 시 JSON 외 다른 텍스트(마크다운 코드펜스 등)는 포함하지 마세요.
"""

# ─────────────────────────────────────────────────────────────────────────────
# Gemini 모델 팩토리
# ─────────────────────────────────────────────────────────────────────────────

def get_gemini_model(model_name: str) -> genai.GenerativeModel:
    """선택된 모델 이름으로 GenerativeModel 인스턴스 생성"""
    return genai.GenerativeModel(
        model_name=model_name,
        system_instruction=SYSTEM_INSTRUCTION,
        generation_config=genai.GenerationConfig(
            temperature=MAX_TEMPERATURE,
            max_output_tokens=65536, 
        ),
    )


# ─────────────────────────────────────────────────────────────────────────────
# 파일 처리 유틸리티
# ─────────────────────────────────────────────────────────────────────────────

def pdf_to_images(pdf_bytes: bytes, dpi: int = 150) -> list[Image.Image]:
    """PDF 바이트 → PIL Image 리스트 (각 페이지)"""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    images = []
    for page in doc:
        pix = page.get_pixmap(dpi=dpi)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        images.append(img)
    doc.close()
    return images


def load_images_from_upload(uploaded_file) -> list[Image.Image]:
    """업로드된 파일 → PIL Image 리스트"""
    file_bytes = uploaded_file.read()
    ext = uploaded_file.name.rsplit(".", 1)[-1].lower()
    if ext == "pdf":
        return pdf_to_images(file_bytes)
    else:
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        return [img]


# ─────────────────────────────────────────────────────────────────────────────
# JSON 파싱 헬퍼
# ─────────────────────────────────────────────────────────────────────────────

def parse_json_response(raw: str) -> dict | list:
    """응답 텍스트에서 JSON 블록을 추출하여 파싱"""
    try:
        match = re.search(r"(\{.*\}|\[.*\])", raw, re.DOTALL)
        if match:
            json_str = match.group(0)
        else:
            json_str = raw.strip()

        json_str = re.sub(r"^```json\s*", "", json_str)
        json_str = re.sub(r"^```\s*", "", json_str)
        json_str = re.sub(r"\s*```$", "", json_str)

        return json.loads(json_str)
    except json.JSONDecodeError as e:
        raise e


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 ─ 문제 추출 및 참조 텍스트 추출
# ─────────────────────────────────────────────────────────────────────────────

EXTRACT_PROMPT = """
업로드된 시험지 이미지에서 모든 문제를 빠짐없이 추출하여 JSON으로 반환하세요.
출력 형식은 {"questions": [{"number": 1, "question_text": "...", "choices": [...], "answer_hint": "..."}]} 구조여야 합니다.
JSON 외 다른 텍스트를 출력하지 마세요.
"""

def extract_text_from_reference(images: list[Image.Image], model_name: str) -> str:
    """참조 파일(정답지/지문 등)에서 텍스트를 추출하여 반환"""
    model = get_gemini_model(model_name)
    prompt = "이 이미지/PDF에서 텍스트 내용을 한 토씨도 빠뜨리지 말고 모두 정교하게 읽어서 텍스트로 반환하세요."
    parts: list = [prompt] + images[:15] # 참조 데이터는 조금 더 많이 허용
    response = model.generate_content(parts)
    return response.text if response.text else ""

def extract_questions_from_images(images: list[Image.Image], model_name: str) -> tuple[dict, str]:
    model = get_gemini_model(model_name)
    parts: list = [EXTRACT_PROMPT] + images[:10]
    response = model.generate_content(parts)
    
    if not response.candidates or response.candidates[0].finish_reason != 1:
        reason = response.candidates[0].finish_reason if response.candidates else "No candidates"
        raw_text = f"API 호출이 완료되지 않았습니다. (사유: {reason})\n응답 내용: {response.text if hasattr(response, 'text') else '없음'}"
        return {}, raw_text

    raw_text = response.text
    return parse_json_response(raw_text), raw_text


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 ─ 난이도·특성 분석
# ─────────────────────────────────────────────────────────────────────────────

def build_analyze_prompt(school_level: str, subject: str, questions: list, ref_data: str = "") -> str:
    q_json = json.dumps(questions, ensure_ascii=False, indent=2)
    ref_section = f"\n[참고 데이터 (Source of Truth)]\n{ref_data}\n" if ref_data else ""
    
    return f"""
다음은 {school_level} {subject} 시험지에서 추출된 문제 목록입니다.
{ref_section}
{q_json}

각 문제를 분석하여 아래 JSON 형식으로 반환하세요.
(출력 JSON 예시: {{"analyzed": [{{"number": 1, "intent": "...", "concepts": [], "difficulty": "...", "difficulty_reason": "...", "question_type": "..."}}]}})
{ref_section if ref_data else ""}
분석 시 주의사항:
1. 참고 데이터가 제공된 경우, 이미지 추출 결과보다 참고 데이터를 우선적인 '정답 기준'으로 삼으세요.
2. 빈칸이 뚫린 문항은 참고 데이터를 통해 원래 어떤 내용이었는지 파악하여 'intent'와 'concepts'에 반영하세요.
"""

def analyze_questions(school_level: str, subject: str, questions: list, model_name: str, ref_data: str = "") -> tuple[dict, str]:
    model = get_gemini_model(model_name)
    prompt = build_analyze_prompt(school_level, subject, questions, ref_data)
    response = model.generate_content(prompt)

    if not response.candidates or response.candidates[0].finish_reason != 1:
        reason = response.candidates[0].finish_reason if response.candidates else "No candidates"
        raw_text = f"API 호출이 완료되지 않았습니다. (사유: {reason})\n응답 내용: {response.text if hasattr(response, 'text') else '없음'}"
        return {}, raw_text

    raw_text = response.text
    return parse_json_response(raw_text), raw_text


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 ─ 유사 문제 생성
# ─────────────────────────────────────────────────────────────────────────────

def build_generate_prompt(
    original: dict, analysis: dict, school_level: str, subject: str, ref_data: str = ""
) -> str:
    has_choices = bool(original.get("choices"))
    ref_section = f"\n[참고 데이터 (정답 기준)]\n{ref_data}\n" if ref_data else ""
    choice_rule = (
        "5지선다 객관식으로 출제하고 choices 배열에 ①~⑤ 형식 선지를 포함하세요."
        if has_choices
        else "choices는 빈 배열로 두고 서술형/주관식으로 출제하세요."
    )

    is_context_subject = subject in ["국어", "영어"]
    if is_context_subject:
        context_rule = "[강력 원칙] 원본 문제의 지문(Passage)을 단 한 단어, 마침표 하나도 바꾸지 말고 100% 동일하게 복사하여 문제의 시작 부분에 배치하세요. AI가 지문을 요약, 수정, 창작하는 것을 절대 엄금합니다."
        change_rule = "지문은 100% 동일하게 유지하되, 질문의 의도(예: 주제 찾기 -> 문맥상 의미 찾기)나 선지(choices) 내용을 새롭게 변형하여 '쌍둥이 문제'를 만드세요."
    else:
        context_rule = "원본 문제의 소재와 개념을 바탕으로 하되 상황을 새롭게 구성하세요."
        change_rule = "소재(지문, 수치, 상황, 인물 등)는 반드시 새롭게 변경하여 원본과 차별화되게 하세요."

    return f"""
[원본 문제]
{json.dumps(original, ensure_ascii=False, indent=2)}
[분석 결과]
{json.dumps(analysis, ensure_ascii=False, indent=2)}
{ref_section}

위 원본 문제와 동일한 구조·난이도를 가진 유사 문제를 1개 생성하세요.

생성 조건:
1. {context_rule}
2. {change_rule}
3. {choice_rule}
4. 'question_text'에는 반드시 지문 전체를 제일 먼저 포함시킨 뒤 문제를 작성하세요. (참고 데이터가 있다면 빈칸 등을 채운 상태로 제시)
5. 정답 및 3단계 해설(가정->영향->반증)을 포함하세요.

출력 JSON 형식: {{"generated_question": {{"question_text": "...", "choices": [], "answer": "...", "explanation": {{"assumption": "...", "impact": "...", "counterexample": "..."}}}}}}
"""

def generate_similar_problem(
    original: dict, analysis: dict, school_level: str, subject: str, model_name: str, ref_data: str = ""
) -> dict:
    global _last_pro_call_ts
    if model_name == PRO_MODEL:
        elapsed = time.time() - _last_pro_call_ts
        if elapsed < PRO_RPM_DELAY:
            time.sleep(PRO_RPM_DELAY - elapsed)
        _last_pro_call_ts = time.time()

    try:
        model = get_gemini_model(model_name)
        prompt = build_generate_prompt(original, analysis, school_level, subject, ref_data)
        response = model.generate_content(prompt)
        return parse_json_response(response.text)
    except Exception as e:
        if "429" in str(e) or "Quota" in str(e):
            st.error("🚨 API 사용량(Quota)을 모두 소진했습니다. 내일 다시 시도하거나 다른 모델 설정을 확인해주세요.")
            st.stop()
        raise e


# ─────────────────────────────────────────────────────────────────────────────
# Streamlit UI
# ─────────────────────────────────────────────────────────────────────────────

def render_sidebar():
    config = {}
    with st.sidebar:
        st.header("⚙️ 설정")
        config["api_key"] = st.text_input("Gemini API Key", type="password", value="AIzaSyAWdPFlWip8UMEWBCj6rKiOtrINqpdDmJQ")
        st.divider()
        config["school_level"] = st.selectbox("학교급 선택", SCHOOL_LEVELS, index=1)
        config["subject"] = st.selectbox("과목 선택", SUBJECTS, index=1)
        st.divider()
        mdl_opts = [FLASH_MODEL, PRO_MODEL]
        config["model_extract"] = st.selectbox("텍스트 추출", mdl_opts, index=0)
        config["model_analyze"] = st.selectbox("난이도 분석", mdl_opts, index=0)
        config["model_gen_low"] = st.selectbox("문제 생성(하·중)", mdl_opts, index=0)
        config["model_gen_high"] = st.selectbox("문제 생성(상)", mdl_opts, index=1)
        
        st.divider()
        st.markdown("#### 📚 참고용 데이터")
        
        # 파일 업로더 추가
        ref_file = st.file_uploader("참조 파일 업로드 (정답지/지문)", type=["jpg","jpeg","png","pdf"], key="ref_uploader")
        if ref_file:
            config["ref_file"] = ref_file

        config["ref_data"] = st.text_area(
            "원문/지문/정답 데이터", 
            value=st.session_state.get("ref_text", ""),
            placeholder="직접 입력하거나 파일을 업로드하면 자동 추출됩니다.", 
            height=200,
            key="ref_text_area"
        )
    return config

def render_question_card(q, analysis, school_level, subject, idx, config):
    num = q.get("number", idx + 1)
    diff = analysis.get("difficulty", "중")
    label = f"{DIFFICULTY_ICON.get(diff, '🟡')} 문제 {num}번 | 난이도: {diff}"

    with st.expander(label):
        st.write(q.get("question_text", ""))
        for c in q.get("choices", []): st.write(c)
        st.divider()

        result_key = f"result_{num}"
        if st.button("✨ 유사 문제 생성", key=f"btn_{num}", type="primary"):
            with st.spinner("생성 중..."):
                gen_model = config["model_gen_high"] if diff == "상" else config["model_gen_low"]
                res = generate_similar_problem(q, analysis, school_level, subject, gen_model, config.get("ref_data", ""))
                st.session_state[result_key] = res

        if result_key in st.session_state:
            res = st.session_state[result_key].get("generated_question", {})
            st.markdown("#### 생성된 유사 문제")
            st.info(res.get("question_text", ""))
            for c in res.get("choices", []): st.write(c)
            with st.expander("정답 및 해설"):
                st.write(f"**정답:** {res.get('answer', '')}")
                exp = res.get("explanation", {})
                st.write(f"- [가정] {exp.get('assumption','')}")
                st.write(f"- [영향] {exp.get('impact','')}")
                st.write(f"- [반증] {exp.get('counterexample','')}")

def render_full_exam_view(questions, analysis_map, results_state):
    """생성된 모든 문제를 하나의 시험지 형태로 렌더링"""
    st.markdown("### 📄 통합 시험지 미리보기")
    st.caption("아래 내용을 복사하여 한글(HWP)이나 워드에 붙여넣으세요.")
    
    full_text = ""
    for i, q in enumerate(questions):
        num = q.get("number", i + 1)
        res = results_state.get(f"result_{num}", {}).get("generated_question", {})
        
        if not res:
            continue
            
        # 문제 및 지문
        st.markdown(f"**[문제 {num}]**")
        st.info(res.get("question_text", ""))
        
        gen_choices = res.get('choices', [])
        if gen_choices:
            for choice in gen_choices:
                st.write(choice)
        
        # 정답 및 해설 (일체형)
        with st.expander(f"📌 {num}번 정답 및 해설 확인", expanded=True):
            st.markdown(f"**정답:** `{res.get('answer', '')}`")
            exp = res.get("explanation", {})
            st.markdown(f"**[가정]** {exp.get('assumption', '')}")
            st.markdown(f"**[영향]** {exp.get('impact', '')}")
            st.markdown(f"**[반증]** {exp.get('counterexample', '')}")
        
        st.divider()
        full_text += f"Problem {num} included\n"
    
    if not full_text:
        st.warning("아직 생성된 유사 문제가 없습니다. [전체 일괄 생성] 버튼을 누르거나 개별 생성을 진행해 주세요.")

def main():
    st.set_page_config(page_title="AI 유사 문제 생성기", layout="wide")
    st.title("📝 AI 시험지 기반 유사 문제 생성기")
    
    config = render_sidebar()
    api_key      = config["api_key"]
    
    if not api_key: st.stop()
    genai.configure(api_key=api_key)

    if "extracted" not in st.session_state: st.session_state.extracted = None
    if "analyzed" not in st.session_state: st.session_state.analyzed = None
    if "ref_text" not in st.session_state: st.session_state.ref_text = ""

    # 참조 파일 처리 로직
    if "ref_file" in config and config["ref_file"]:
        # 세션 상태와 비교하여 새로운 파일일 때만 실습 
        file_id = f"{config['ref_file'].name}_{config['ref_file'].size}"
        if st.session_state.get("last_ref_id") != file_id:
            with st.spinner("참조 파일에서 텍스트를 추출하는 중..."):
                try:
                    ref_imgs = load_images_from_upload(config["ref_file"])
                    extracted_text = extract_text_from_reference(ref_imgs, config["model_extract"])
                    st.session_state.ref_text = extracted_text
                    st.session_state.last_ref_id = file_id
                    st.rerun() # 텍스트 영역 갱신을 위해 재실행
                except Exception as e:
                    st.error(f"참조 데이터 추출 실패: {e}")

    uploaded_file = st.file_uploader("시험지 업로드", type=["jpg","jpeg","png","pdf"])
    if not uploaded_file: st.stop()

    images = load_images_from_upload(uploaded_file)
    st.success(f"로드 완료: {len(images)}페이지")

    if st.button("분석 시작", type="primary"):
        with st.spinner("추출 중..."):
            ext, raw = extract_questions_from_images(images, config["model_extract"])
            st.session_state.extracted = ext
        if st.session_state.extracted:
            with st.spinner("분석 중..."):
                qs = st.session_state.extracted.get("questions", [])
                ans, raw = analyze_questions(config["school_level"], config["subject"], qs, config["model_analyze"], config.get("ref_data",""))
                st.session_state.analyzed = ans

    if st.session_state.extracted:
        qs = st.session_state.extracted.get("questions", [])
        ans_list = st.session_state.analyzed.get("analyzed", []) if st.session_state.analyzed else []
        ans_map = {a.get("number", i+1): a for i, a in enumerate(ans_list)}

        if st.button("🧪 모든 유사 문제 일괄 생성", use_container_width=True):
            status = st.empty()
            for i, q in enumerate(qs):
                num = q.get("number", i+1)
                status.write(f"⏳ {num}번 생성 중...")
                diff = ans_map.get(num, {}).get("difficulty", "중")
                gen_mdl = config["model_gen_high"] if diff == "상" else config["model_gen_low"]
                st.session_state[f"result_{num}"] = generate_similar_problem(q, ans_map.get(num,{}), config["school_level"], config["subject"], gen_mdl, config.get("ref_data",""))
            status.success("완료!")
            st.rerun()

        for i, q in enumerate(qs):
            num      = q.get("number", i + 1)
            analysis = ans_map.get(num, {"difficulty": "중", "number": num})
            render_question_card(q, analysis, config["school_level"], config["subject"], i, config)

    # 전체 시험지 뷰어 (하단 Tab 구조)
    if st.session_state.extracted:
        st.divider()
        tab1, tab2 = st.tabs(["🔍 개별 문항 상세보기", "📄 통합 시험지 모아보기"])
        
        with tab1:
            st.info("위의 각 문항 카드에서 상세 내용을 확인하세요.")
            
        with tab2:
            render_full_exam_view(qs, ans_map, st.session_state)

_last_pro_call_ts = 0.0
if __name__ == "__main__": main()
