"""사용자 선호 조건: 선호/제외 장르, 선호 아티스트.

C팀 에이전트가 만드는 preferred_genres / excluded_genres / preferred_artists 를
카탈로그의 실제 장르·아티스트 이름에 맞춰서 곡을 걸러내거나 가산점을 준다.

- 장르 : 영어/한글 이름을 카탈로그 장르(예: k-pop, hip-hop)로 바꾸고, rock 처럼 계열이 있으면
         hard-rock, j-rock 등도 함께 본다. 곡에는 장르가 여러 개 붙어 있으니 하나라도 맞으면 통과.
         못 찾은 장르(예: 아직 라벨이 없는 트로트)는 무시하고 경고를 남기며,
         결과의 preferences["unknown_genres"] 에도 그 이름이 담겨 에이전트가 '없다'고 안내할 수 있다.
- 아티스트 : 카탈로그에서 그 아티스트의 곡을 찾는다. feedback.recommend_with_feedback 이 이 곡들을
             (아티스트당 곡 수 제한 없이) 먼저 채우고, 모자란 자리만 분위기가 맞는 다른 가수 곡으로 채운다.
"""
import pandas as pd

# 한글/자주 쓰는 표현 -> 카탈로그 장르 (비어 있는 목록은 카탈로그에 없는 장르라는 뜻)
GENRE_ALIASES = {
    "케이팝": ["k-pop"], "k팝": ["k-pop"], "kpop": ["k-pop"],
    # 한국 곡 전체: A팀 장르 보강(12/1)으로 한국 인디(k-indie)·한국 발라드(k-ballad) 추가
    "한국": ["k-pop", "k-indie", "k-ballad"], "한국노래": ["k-pop", "k-indie", "k-ballad"],
    "한국-노래": ["k-pop", "k-indie", "k-ballad"], "가요": ["k-pop", "k-indie", "k-ballad"],
    "한국-인디": ["k-indie"], "한국인디": ["k-indie"], "k인디": ["k-indie"], "korean-indie": ["k-indie"],
    "발라드": ["k-ballad"], "한국-발라드": ["k-ballad"], "한국발라드": ["k-ballad"],
    # 트로트: 전처리(A)에서 trot 라벨이 붙으면 찾아진다. 라벨이 없으면 '카탈로그에 없는 장르'로 보고된다
    "트로트": ["trot"], "트롯": ["trot"], "한국-트로트": ["trot"], "한국트로트": ["trot"], "k-trot": ["trot"],
    "제이팝": ["j-pop"], "jpop": ["j-pop"], "j팝": ["j-pop"], "일본": ["j-pop", "j-rock", "j-dance", "j-idol", "anime"],
    "팝": ["pop"], "팝송": ["pop"], "락": ["rock"], "록": ["rock"], "메탈": ["metal"],
    "힙합": ["hip-hop"], "랩": ["hip-hop"], "hiphop": ["hip-hop"],
    "알앤비": ["r-n-b"], "r&b": ["r-n-b"], "rnb": ["r-n-b"], "rb": ["r-n-b"],
    "재즈": ["jazz"], "클래식": ["classical"], "인디": ["indie"], "일렉": ["electronic"],
    "일렉트로닉": ["electronic"], "하우스": ["house"], "테크노": ["techno"], "포크": ["folk"],
    "컨트리": ["country"], "블루스": ["blues"], "레게": ["reggae"], "라틴": ["latin"],
    "소울": ["soul"], "펑크": ["punk"], "디스코": ["disco"], "애니": ["anime"], "애니메이션": ["anime"],
    "어쿠스틱": ["acoustic"], "피아노": ["piano"], "앰비언트": ["ambient"], "뉴에이지": ["new-age"],
    "오페라": ["opera"],
}


def _norm(name) -> str:
    return str(name).strip().lower().replace(" ", "-").replace("_", "-")


def catalog_genres(cat: pd.DataFrame) -> list:
    '''카탈로그에 있는 모든 장르 이름(정렬)을 반환합니다.'''
    return sorted({g for gs in cat["genres"] for g in gs})


def _family(key: str, vocab: set) -> set:
    '''이름과 같은 장르 + 그 이름이 붙은 계열 장르를 찾습니다. (rock -> rock, hard-rock, j-rock, rockabilly ...)'''
    return {
        g for g in vocab
        if g == key
        or key in g.split("-")
        or (len(key) >= 4 and g.startswith(key))
    }


def resolve_genres(names, vocab) -> tuple:
    '''
    장르 이름 목록을 (카탈로그 장르 목록, 못 찾은 이름 목록) 으로 바꿉니다.
    1) 별칭표(한글 등)  2) 이름이 같거나 그 이름이 붙은 계열 장르(rock -> hard-rock 등)
    3) 그래도 없으면 이름이 들어간 장르
    '''
    vocab = set(vocab)
    found, unknown = set(), []
    for raw in names:
        key = _norm(raw)
        if not key:
            continue
        targets = GENRE_ALIASES.get(key, [key])
        hit = set()
        for t in targets:
            hit |= _family(t, vocab)
        if not hit and key not in GENRE_ALIASES and len(key) >= 3:
            hit = {g for g in vocab if key in g}
        if hit:
            found |= hit
        else:
            unknown.append(str(raw))
    return sorted(found), unknown


def genre_mask(cat: pd.DataFrame, genres) -> pd.Series:
    '''장르가 하나라도 겹치는 곡이면 True.'''
    wanted = set(genres)
    return cat["genres"].map(lambda gs: bool(wanted.intersection(gs)))


def apply_genre_filters(cat: pd.DataFrame, preferred, excluded) -> tuple:
    '''
    선호/제외 장르를 적용한 카탈로그와 정보를 반환합니다.
    반환: (걸러낸 카탈로그, 적용 정보, 경고 목록)
      적용 정보 = {"genres": 찾은 선호 장르, "excluded_genres": 찾은 제외 장르,
                   "unknown_genres": 카탈로그에 없는 선호 장르 이름, "unknown_excluded_genres": 없는 제외 장르 이름}
    선호 장르를 전부 못 찾으면 장르 제한 없이 진행합니다. (unknown_genres 로 '없다'는 사실을 알 수 있습니다)
    '''
    warnings = []
    vocab = catalog_genres(cat)
    pref, pref_unknown = resolve_genres(preferred, vocab)
    excl, excl_unknown = resolve_genres(excluded, vocab)
    if pref_unknown:
        if pref:
            warnings.append(f"카탈로그에서 찾지 못한 선호 장르는 무시했습니다: {pref_unknown}")
        else:
            warnings.append(f"요청한 장르 {pref_unknown}는 카탈로그에 없어 장르 조건 없이 추천합니다")
    if excl_unknown:
        warnings.append(f"카탈로그에서 찾지 못한 제외 장르는 무시했습니다: {excl_unknown}")
    out = cat
    if pref:
        out = out[genre_mask(out, pref)]
    if excl:
        out = out[~genre_mask(out, excl)]
    return out, {"genres": pref, "excluded_genres": excl,
                 "unknown_genres": pref_unknown, "unknown_excluded_genres": excl_unknown}, warnings


def find_artist_tracks(cat: pd.DataFrame, names) -> tuple:
    '''
    선호 아티스트의 곡을 카탈로그에서 찾습니다. (이름 정확히 일치 우선, 없으면 부분 일치)
    반환: (곡 표, 찾은 이름 목록, 못 찾은 이름 목록)
    '''
    lowered = cat["artists"].str.lower()
    padded = ";" + lowered + ";"
    mask = pd.Series(False, index=cat.index)
    found, missing = [], []
    for raw in names:
        key = str(raw).strip().lower()
        if not key:
            continue
        hit = padded.str.contains(";" + key + ";", regex=False)
        if not hit.any() and len(key) >= 3:
            hit = lowered.str.contains(key, regex=False)
        if hit.any():
            mask |= hit
            found.append(str(raw))
        else:
            missing.append(str(raw))
    return cat[mask], found, missing