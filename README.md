# Mind List - AI 기반 맞춤형 플레이리스트 추천 서비스

## 모델 학습 (최초에 한번 실행)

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


## 환경변수

`.env.example`을 복사해 `.env`를 만들고 값을 채웁니다. (`copy .env.example .env`, macOS/Linux: `cp`)

| 변수 | 필수 | 설명 |
|---|---|---|
| `OPENAI_API_KEY` | ✅ | OpenAI API 키 |
| `OPENAI_MODEL` | ✅ | 사용할 모델 (팀 기본값 `gpt-5.5`) |
| `SPOTIFY_CLIENT_ID`, `SPOTIFY_CLIENT_SECRET` | | 비워 두면 oEmbed로 앨범 사진만 가져옵니다 |
| `SPOTIFY_MARKET` | | 기본값 `KR`. 이 국가에서 재생 가능한 곡만 추천합니다 |
| `SPOTIFY_REDIRECT_URI` | | 플레이리스트 내보내기(OAuth)용. Spotify 대시보드에 같은 주소를 등록해야 합니다 |
| `YOUTUBE_API_KEY` | | 비워 두면 YouTube 검색 링크로 대체합니다 |

> ⚠️ 실제 키가 들어간 `.env`는 커밋하지 않습니다(`.gitignore` 처리됨).

## 데이터 출처

- **Spotify Tracks Dataset** (Kaggle, maharshipandya), BSD 라이선스: https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset
  114,000곡을 정제해 78,671곡을 사용합니다. 2022년 10월까지 수집된 데이터입니다.
- **ReccoBeats API**: 최신 K-pop·J-pop·한국 인디·발라드·트로트 9,217곡의 음악 특성값 보강과, 데이터셋에 없는 곡의 실시간 조회에 사용합니다.
- 곡 재생과 앨범 사진은 Spotify 임베드·oEmbed, 영상 링크는 YouTube Data API를 사용합니다.
