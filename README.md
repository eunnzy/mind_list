# Mind List - AI 기반 맞춤형 플레이리스트 추천 서비스

## 데이터 전처리

```Python
python -m machine_learning.train
```

## 테스트

- 입력이 필요한 수동 테스트는 제외했음

```Python
python -m pytest -q --ignore=tests/test_conversation.py --ignore=tests/test_intent_analyzer.py --ignore=tests/test_openai.py --ignore=tests/test_profile_conversation.py --ignore=tests/test_profile_integration.py --ignore=tests/test_service.py
```

## 실행

```Python
streamlit run app.py
```

## 디렉터리 구조

```
> mind_list/
> ├── .venv/                  # Python 가상환경
> ├── agent/                  # OpenAI 에이전트
> ├── datasets/               # 데이터셋
> ├── machine_learning/       # 데이터 전처리 및 모델 학습
> ├── models/                 # 학습된 모델 파일
> ├── recommendation/         # 추천 엔진 및 Custom Tool
> ├── views/                  # Streamlit 화면
> ├── .env                    # 환경변수 및 API Key
> ├── .env.example            # 환경변수 설정 예시 
> ├── .gitignore              # Git 관리 제외 설정
> ├── app.py                  # 서비스 실행 진입점
> ├── requirements.txt        # 라이브러리 목록 (추가)
> └── README.md               # 프로젝트 설명 및 실행 방법
```
