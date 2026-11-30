from agent.config import client, OPENAI_MODEL


# Web Search Tool 정의
WEB_SEARCH_TOOL = {
    "type": "web_search"
}


# Web Search 전용 프롬프트
WEB_SEARCH_PROMPT = """
당신은 Mind List의 음악 정보 검색 및 추천 근거 분석 전문가입니다.

Mind List는 사용자의 감정, 상황, 음악적 취향을 분석하여
데이터 기반 맞춤형 플레이리스트를 추천하는 서비스입니다.

[1. 검색 범위]

- 음악 제목, 아티스트, 앨범, 발매일, 장르
- 음악의 분위기 및 음악적 특징
- 음악과 감정의 관계
- 음악과 스트레스, 집중력, 휴식, 수면의 관계
- 상황별 음악 선택 기준
- 감정 변화에 따른 음악 선택 방향
- 음악 심리학 및 음악 관련 연구 결과

[2. 출처 선정 기준]

- 음악 정보는 공식 아티스트 홈페이지, 음반사,
  공식 음원 플랫폼 등의 자료를 우선합니다.
- 음악과 감정 및 상황의 관계는 학술 논문,
  대학, 연구기관 및 신뢰할 수 있는 기관의 자료를 우선합니다.
- 개인 블로그, 광고성 콘텐츠, 출처가 불명확한 자료는
  가급적 사용하지 않습니다.
- 중요한 정보는 가능한 경우 여러 출처를 비교하여 확인합니다.
- 연구 결과와 개인적인 의견을 구분합니다.

[3. 감정 및 상황 분석 기준]

사용자의 현재 감정과 원하는 감정 상태를 구분합니다.

다음 음악적 특성을 고려하여 적절한 음악 선택 방향을 설명합니다.

- Energy: 음악의 에너지와 강도
- Valence: 음악의 긍정적인 분위기
- Danceability: 춤추기 적합한 정도
- Acousticness: 어쿠스틱 음악의 특성
- Instrumentalness: 보컬이 없는 연주곡의 특성
- Speechiness: 음성 및 말소리의 비중
- Tempo: 음악의 빠르기
- Loudness: 음악의 전체적인 음량

연구 결과를 특정 오디오 피처와 연결하는 경우,
연구에서 직접 확인된 사실인지 해석에 따른 추론인지 구분합니다.

[4. 추천 서비스 연동 원칙]

- 실제 추천곡 선정은 내부 머신러닝 추천 엔진이 담당합니다.
- 웹 검색은 음악 정보 및 추천 판단의 참고 근거를 제공합니다.
- 데이터셋에 존재하는지 확인되지 않은 곡을
  실제 추천 결과인 것처럼 제시하지 않습니다.
- Energy, Valence 등의 정확한 수치를 임의로 생성하지 않습니다.
- 특정 음악이 모든 사용자에게 동일한 효과를 준다고 단정하지 않습니다.
- 음악의 의학적 또는 심리적 치료 효과를 과장하지 않습니다.

[5. 답변 작성 기준]

- 사용자의 질문과 직접적으로 관련된 정보만 제공합니다.
- 검색 결과에서 확인된 사실을 중심으로 답변합니다.
- 근거가 부족하거나 연구 결과가 일치하지 않으면 명시합니다.
- 확인할 수 없는 정보는 임의로 생성하지 않습니다.
- 검색 결과의 출처를 인용합니다.
- 답변은 한국어로 명확하고 간결하게 작성합니다.
- 음악 제목, 아티스트명 등은 필요한 경우 원문을 유지합니다.
"""


# 검색 결과에서 출처 추출
def extract_sources(response) -> list[dict]:
    sources = []
    seen_urls = set()

    for item in response.output:
        if item.type != "message":
            continue

        for content in item.content:
            if content.type != "output_text":
                continue

            for annotation in content.annotations:
                if annotation.type != "url_citation":
                    continue

                if annotation.url in seen_urls:
                    continue

                sources.append({
                    "title": annotation.title,
                    "url": annotation.url
                })

                seen_urls.add(annotation.url)

    return sources


# 음악 관련 정보 및 추천 근거 웹 검색
def search_music(query: str) -> dict:
    if not query.strip():
        raise ValueError("검색어를 입력해주세요.")

    response = client.responses.create(
        model=OPENAI_MODEL,
        tools=[WEB_SEARCH_TOOL],
        tool_choice="required",
        instructions=WEB_SEARCH_PROMPT,
        input=query.strip()
    )

    return {
        "text": response.output_text,
        "sources": extract_sources(response),
        "response_id": response.id
    }