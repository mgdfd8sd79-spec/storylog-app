from __future__ import annotations

import json
import os
import time
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components
from openai import OpenAI
from dotenv import load_dotenv


# ローカル保存用のJSONファイル
DATA_FILE = Path("storylog_data.json")
ENV_FILE = Path(".env")
UI_STATE_FILE = Path("storylog_ui_state.json")  # 追加: オンボーディング状態の保存先

# アプリ起動時にフォルダ内の .env を読み込む
load_dotenv(dotenv_path=ENV_FILE)

# 感情候補と、雰囲気調整に使う説明文
EMOTION_OPTIONS = {
    "嬉しい": "喜びや軽やかさがにじむ雰囲気",
    "普通": "穏やかで自然体な雰囲気",
    "悲しい": "切なさを受け止めつつ、やさしく意味づけする雰囲気",
    "イライラ": "揺れる気持ちを整理し、前に進める雰囲気",
    "達成感": "努力の積み重ねが伝わる誇らしい雰囲気",
    "不安": "不安を抱えながらも希望を見つける雰囲気",
    "感謝": "温かさや人とのつながりが伝わる雰囲気",
    "安心": "肩の力が抜けるような安堵がにじむ雰囲気",  # 追加
    "焦り": "揺れる気持ちの奥に前進の意志が見える雰囲気",  # 追加
    "ワクワク": "期待や新鮮さがきらめく雰囲気",  # 追加
    "充実感": "静かな満足と手応えが残る雰囲気",  # 追加
    "迷い": "答えの途中にいる繊細さが伝わる雰囲気",  # 追加
    "孤独": "ひとりの時間に潜む深さをすくう雰囲気",  # 追加
}

# モデルは環境変数で差し替え可能
DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

FALLBACK_QUOTES = {
    "嬉しい": "日々の小さな歩みが、明日の景色を変える。",
    "普通": "静かな一日ほど、次の変化の土台になる。",
    "悲しい": "揺れる心を抱えた日も、やがて優しさの深さになる。",
    "イライラ": "乱れた心を見つめた時間が、次の落ち着きを育てる。",
    "達成感": "積み重ねた努力は、気づかぬうちに未来の輪郭を描く。",
    "不安": "不安の中で続けた一歩が、未来の安心をつくっていく。",
    "感謝": "受け取った温かさは、明日の自分を静かに支えていく。",
}


def build_fallback_daily_quote(entry: dict[str, Any]) -> str:
    """# 追加: 古い履歴データに格言がない場合の補完文を返す。"""
    emotion = str(entry.get("emotion", "")).strip()
    return FALLBACK_QUOTES.get(emotion, "今日の一歩が、まだ見ぬ明日の輪郭をつくっていく。")


def normalize_entry(entry: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """# 追加: 古い保存データを現在の表示仕様に合わせて補完する。"""
    changed = False
    normalized = dict(entry)

    if not str(normalized.get("title", "")).strip():
        normalized["title"] = f"{format_display_date(normalized['date'])}の記録"
        changed = True
    if not str(normalized.get("daily_quote", "")).strip():
        normalized["daily_quote"] = build_fallback_daily_quote(normalized)
        changed = True
    if "follow_up_answers" not in normalized:
        normalized["follow_up_answers"] = []
        changed = True
    if "revision_history" not in normalized:
        normalized["revision_history"] = []
        changed = True
    if not str(normalized.get("event", "")).strip() and str(normalized.get("input", "")).strip():
        normalized["event"] = normalized["input"]
        changed = True
    if not str(normalized.get("input", "")).strip() and str(normalized.get("event", "")).strip():
        normalized["input"] = normalized["event"]
        changed = True
    if not str(normalized.get("daily_quote", "")).strip() and str(normalized.get("quote", "")).strip():
        normalized["daily_quote"] = normalized["quote"]
        changed = True
    if not str(normalized.get("quote", "")).strip() and str(normalized.get("daily_quote", "")).strip():
        normalized["quote"] = normalized["daily_quote"]
        changed = True
    if not str(normalized.get("future_comment", "")).strip() and str(normalized.get("future", "")).strip():
        normalized["future_comment"] = normalized["future"]
        changed = True
    if not str(normalized.get("future", "")).strip() and str(normalized.get("future_comment", "")).strip():
        normalized["future"] = normalized["future_comment"]
        changed = True

    return normalized, changed


def load_entries() -> dict[str, Any]:
    """# 修正: users単位のJSON構造で保存済みデータを読み込む。"""
    if not DATA_FILE.exists():
        return {"users": {}}

    try:
        with DATA_FILE.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("users"), dict):
            normalized_users: dict[str, list[dict[str, Any]]] = {}
            changed = False
            for username, entries in data["users"].items():
                normalized_entries: list[dict[str, Any]] = []
                if not isinstance(entries, list):
                    changed = True
                    entries = []
                for item in entries:
                    if not isinstance(item, dict):
                        changed = True
                        continue
                    normalized, item_changed = normalize_entry(item)
                    normalized_entries.append(normalized)
                    changed = changed or item_changed
                normalized_users[str(username)] = normalized_entries
            app_data = {"users": normalized_users}
            if changed:
                save_entries(app_data)
            return app_data

        # 追加: 旧フラット配列形式から users 構造へ移行する
        if isinstance(data, list):
            migrated_users: dict[str, list[dict[str, Any]]] = {}
            for item in data:
                if not isinstance(item, dict):
                    continue
                normalized, _ = normalize_entry(item)
                username = str(item.get("username", "")).strip() or "default"
                migrated_users.setdefault(username, []).append(normalized)
            app_data = {"users": migrated_users}
            save_entries(app_data)
            return app_data
    except (json.JSONDecodeError, OSError):
        pass
    return {"users": {}}


def save_entries(entries: dict[str, Any]) -> None:
    """# 修正: users単位のJSON構造で保存する。"""
    with DATA_FILE.open("w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)

def get_user_entries(app_data: dict[str, Any], username: str) -> list[dict[str, Any]]:
    """# 追加: ログイン中ユーザーの記録一覧を返す。"""
    users = app_data.setdefault("users", {})
    return users.setdefault(username, [])


def create_user_if_missing(app_data: dict[str, Any], username: str) -> tuple[bool, str]:
    """# 追加: 新規ユーザーを作成する。"""
    normalized_username = username.strip()
    if not normalized_username:
        return False, "ユーザー名を入力してください。"
    users = app_data.setdefault("users", {})
    if normalized_username in users:
        return False, "そのユーザー名はすでに存在します。"
    users[normalized_username] = []
    save_entries(app_data)
    return True, "ユーザーを作成しました。"


def user_exists(app_data: dict[str, Any], username: str) -> bool:
    """# 追加: ログイン対象のユーザーが存在するか判定する。"""
    return username.strip() in app_data.get("users", {})


def persist_current_user_entries() -> None:
    """# 追加: ログイン中ユーザーの記録だけを保存する。"""
    current_user = st.session_state.current_user
    st.session_state.app_data.setdefault("users", {})[current_user] = st.session_state.current_entries
    save_entries(st.session_state.app_data)


def load_ui_state() -> dict[str, Any]:
    """# 追加: オンボーディングなどの軽量UI状態をJSONから読み込む。"""
    if not UI_STATE_FILE.exists():
        return {"onboarding_completed": False}

    try:
        with UI_STATE_FILE.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    except (json.JSONDecodeError, OSError):
        pass
    return {"onboarding_completed": False}


def save_ui_state(state: dict[str, Any]) -> None:
    """# 追加: UI状態をJSON形式で保存する。"""
    with UI_STATE_FILE.open("w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def get_client() -> OpenAI | None:
    """フォルダ内の .env または環境変数にAPIキーがあればOpenAIクライアントを返す。"""
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return None
    return OpenAI(api_key=key)


def extract_response_text(response: Any) -> str:
    """Responses API / Chat Completions API の返却差異を吸収して本文を取り出す。"""
    output_text = getattr(response, "output_text", None)
    if output_text:
        return output_text.strip()

    # 念のため Chat Completions 互換の形も扱う
    try:
        return response.choices[0].message.content.strip()
    except (AttributeError, IndexError, KeyError, TypeError):
        return ""


def parse_json_object(text: str) -> dict[str, Any]:
    """# 追加: モデル返答からJSONオブジェクトを取り出す。"""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.replace("json\n", "", 1).replace("json\r\n", "", 1)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or start >= end:
        raise ValueError("JSON形式の応答を取得できませんでした。")
    return json.loads(cleaned[start : end + 1])


def build_generation_context(
    event_date: date,
    event_text: str,
    emotion: str,
    note: str,
    follow_up_answers: list[dict[str, str]] | None = None,
) -> str:
    """# 追加: 各生成タスクで共通利用する入力文脈を整える。"""
    follow_up_block = "なし"
    if follow_up_answers:
        follow_up_lines = [
            f"- 質問: {item['question']} / 回答: {item['answer']}" for item in follow_up_answers if item.get("answer")
        ]
        if follow_up_lines:
            follow_up_block = "\n".join(follow_up_lines)
    return f"""
入力情報:
- 日付: {event_date.isoformat()}
- 今日の出来事: {event_text}
- 感情: {emotion}
- 一言メモ: {note if note else "なし"}
- 補足情報:
{follow_up_block}
""".strip()


def apply_global_style() -> None:
    """# 追加: 夜の利用を意識した落ち着いたUI。"""
    st.markdown(
        """
        <style>
        :root {
            --bg-main: #0f131a;
            --bg-card: #171d27;
            --bg-soft: #1f2734;
            --line: rgba(210, 220, 235, 0.10);
            --text-main: #eef3fb;
            --text-sub: #aab6c8;
            --accent: #d6b17a;
            --accent-soft: rgba(214, 177, 122, 0.14);
        }
        html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background: #0c1016 !important;
            color: var(--text-main) !important;
            color-scheme: dark;
        }
        .stApp {
            background:
                radial-gradient(circle at top right, rgba(214, 177, 122, 0.10), transparent 28%),
                linear-gradient(180deg, #0c1016 0%, var(--bg-main) 100%);
            color: var(--text-main);
        }
        section.main, .main, .block-container, [data-testid="stMainBlockContainer"] {
            background: transparent !important;
            color: var(--text-main) !important;
        }
        .main .block-container {
            max-width: 760px;
            padding-top: 1.2rem;
            padding-bottom: 4rem;
            padding-left: 1rem;
            padding-right: 1rem;
        }
        .stApp h1, .stApp h2, .stApp h3, .stApp label, .stApp p, .stApp li, .stMarkdown, .stCaption,
        .stApp span, .stApp div, .stApp textarea, .stApp input {
            color: var(--text-main);
        }
        .stTextInput input, .stTextArea textarea, .stDateInput input, div[data-baseweb="select"] > div, .stRadio {
            background: #161c26 !important;
            border: 1px solid rgba(210, 220, 235, 0.16) !important;
            color: #eef3fb !important;
            -webkit-text-fill-color: #eef3fb !important;
            caret-color: #eef3fb !important;
            border-radius: 14px !important;
        }
        .stTextInput input::placeholder, .stTextArea textarea::placeholder {
            color: #aab6c8 !important;
            opacity: 1 !important;
            -webkit-text-fill-color: #aab6c8 !important;
        }
        .stTextInput input:-webkit-autofill,
        .stTextInput input:-webkit-autofill:hover,
        .stTextInput input:-webkit-autofill:focus,
        .stDateInput input:-webkit-autofill,
        .stDateInput input:-webkit-autofill:hover,
        .stDateInput input:-webkit-autofill:focus {
            -webkit-text-fill-color: #eef3fb !important;
            -webkit-box-shadow: 0 0 0px 1000px #161c26 inset !important;
            box-shadow: 0 0 0px 1000px #161c26 inset !important;
            transition: background-color 5000s ease-in-out 0s;
        }
        div[data-baseweb="popover"], div[data-baseweb="select"] ul, div[role="listbox"] {
            background: var(--bg-card) !important;
            color: var(--text-main) !important;
        }
        div[role="option"] {
            background: var(--bg-card) !important;
            color: var(--text-main) !important;
        }
        div[data-testid="stForm"], div[data-testid="stVerticalBlock"] > div:has(> div[data-testid="stMetric"]) {
            border-radius: 18px;
        }
        div[data-testid="stMetric"] {
            background: var(--accent-soft);
            border: 1px solid rgba(214, 177, 122, 0.18);
            padding: 0.8rem 1rem;
            border-radius: 16px;
        }
        div[data-testid="stSidebar"] {
            background: #0b1017 !important;
            border-right: 1px solid var(--line) !important;
            color: var(--text-main) !important;
        }
        div[data-testid="stSidebar"] * {
            color: var(--text-main) !important;
        }
        div[data-testid="stButton"] button {
            border-radius: 999px;
            border: 1px solid rgba(210, 220, 235, 0.16) !important;
            min-height: 3.4rem;
            font-size: 1rem;
            font-weight: 600;
            background: #161c26 !important;
            color: #eef3fb !important;
            -webkit-text-fill-color: #eef3fb !important;
        }
        button, input[type="button"], input[type="submit"] {
            background: #161c26 !important;
            color: #eef3fb !important;
            -webkit-text-fill-color: #eef3fb !important;
        }
        div[data-testid="stButton"] button:hover,
        div[data-testid="stButton"] button:focus,
        div[data-testid="stButton"] button:active {
            background: #1b2230 !important;
            color: #eef3fb !important;
            border-color: rgba(214, 177, 122, 0.32) !important;
        }
        div[data-testid="stButton"] button:disabled,
        div[data-testid="stFormSubmitButton"] button:disabled,
        .stButton button:disabled,
        .stFormSubmitButton button:disabled,
        button:disabled,
        input[type="submit"]:disabled,
        input[type="button"]:disabled {
            background: #1a2230 !important;
            color: #cfd8e6 !important;
            -webkit-text-fill-color: #cfd8e6 !important;
            border-color: rgba(210, 220, 235, 0.16) !important;
            opacity: 1 !important;
            box-shadow: none !important;
        }
        button[kind="primary"], .stButton button[kind="primary"] {
            background: #1e2635 !important;
            color: #eef3fb !important;
        }
        [data-baseweb="tab-list"] {
            background: #10151e !important;
            border-radius: 14px !important;
            padding: 0.2rem !important;
        }
        [data-baseweb="tab"] {
            color: #eef3fb !important;
            background: transparent !important;
        }
        [aria-selected="true"][data-baseweb="tab"] {
            background: #1a2230 !important;
            border-radius: 10px !important;
        }
        div[data-testid="stRadio"] label, div[role="radiogroup"] label, div[role="radiogroup"] * {
            color: #eef3fb !important;
        }
        div[data-testid="stExpander"] summary, div[data-testid="stExpander"] summary * {
            color: #eef3fb !important;
            background: transparent !important;
        }
        div[data-testid="stAlert"] {
            background: #141b25 !important;
            color: #eef3fb !important;
        }
        .storylog-hero, .storylog-onboarding {
            background: linear-gradient(180deg, rgba(255,255,255,0.03), rgba(255,255,255,0.015));
            border: 1px solid var(--line);
            border-radius: 24px;
            padding: 1.3rem 1.4rem;
            box-shadow: 0 24px 60px rgba(0, 0, 0, 0.18);
        }
        .storylog-onboarding {
            text-align: center;
            padding: 4rem 2rem;
            max-width: 680px;
            margin: 10vh auto 0 auto;
        }
        .storylog-kicker {
            color: var(--accent);
            letter-spacing: 0.08em;
            text-transform: uppercase;
            font-size: 0.8rem;
        }
        .storylog-sub {
            color: var(--text-sub);
            font-size: 1rem;
        }
        .future-note {
            background: rgba(214, 177, 122, 0.08);
            border-left: 3px solid var(--accent);
            padding: 0.9rem 1rem;
            border-radius: 14px;
            margin-top: 0.8rem;
        }
        .reflection-box {
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid var(--line);
            padding: 0.8rem 1rem;
            border-radius: 14px;
            margin-top: 0.3rem;
        }
        .compact-meta {
            color: var(--text-sub);
            font-size: 0.92rem;
            margin-top: 0.35rem;
            margin-bottom: 0.15rem;
        }
        div[data-testid="stExpander"] {
            border: 1px solid var(--line);
            border-radius: 16px;
            background: rgba(255, 255, 255, 0.02);
            overflow: hidden;
            margin-top: 0.55rem;
        }
        div[data-testid="stExpander"] summary {
            padding-top: 0.05rem;
            padding-bottom: 0.05rem;
        }
        .streak-box {
            background: rgba(214, 177, 122, 0.09);
            border: 1px solid rgba(214, 177, 122, 0.18);
            color: var(--text-main);
            padding: 0.95rem 1rem;
            border-radius: 16px;
            margin: 0.8rem 0 1.2rem 0;
            font-size: 1rem;
        }
        @media (max-width: 768px) {
            .main .block-container {
                max-width: 100%;
                padding-left: 0.9rem;
                padding-right: 0.9rem;
            }
            .stApp h1 {
                font-size: 1.8rem !important;
            }
            .stApp h2 {
                font-size: 1.3rem !important;
            }
            .stApp h3, .stMarkdown, .stCaption, .stApp label, .stApp p {
                font-size: 1rem !important;
            }
            .storylog-hero, .storylog-onboarding {
                padding: 1.1rem 1rem;
                border-radius: 20px;
            }
            div[data-testid="column"] {
                width: 100% !important;
                flex: 1 1 100% !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_streak_box(streak_days: int) -> None:
    """# 追加: ストリーク表示を1カラムの流れに馴染む形で描画する。"""
    streak_text = f"{streak_days}日連続記録中🔥" if streak_days > 0 else "今日の記録で、新しい流れを始めましょう"
    st.markdown(f"<div class='streak-box'>{streak_text}</div>", unsafe_allow_html=True)


def render_copy_button(story: str, quote: str, key: str) -> None:
    """# 追加: 共有用テキストをコピーするボタンを表示する。"""
    share_text = f"【今日の物語】\n{story}\n\n【今日の格言】\n{quote}"
    escaped_text = json.dumps(share_text, ensure_ascii=False)
    components.html(
        f"""
        <button
            style="
                width: 100%;
                min-height: 54px;
                border-radius: 999px;
                border: 1px solid rgba(210,220,235,0.10);
                background: rgba(255,255,255,0.03);
                color: #eef3fb;
                font-size: 16px;
                font-weight: 600;
                cursor: pointer;
            "
            onclick='navigator.clipboard.writeText({escaped_text}).then(() => this.innerText = "コピーしました")'
        >
            コピー
        </button>
        """,
        height=64,
    )


def render_generated_result(entry: dict[str, Any]) -> None:
    """# 追加: 最新生成結果を入力フォーム直下に表示する。"""
    with st.container(border=True):
        st.markdown("### 生成結果")
        st.write(entry["story"])
        if entry.get("daily_quote"):
            st.markdown(
                f"<div class='reflection-box'>{entry['daily_quote']}</div>",
                unsafe_allow_html=True,
            )
        if entry.get("future_comment"):
            st.markdown(
                f"<div class='reflection-box'>{entry['future_comment']}</div>",
                unsafe_allow_html=True,
            )
        if entry.get("reflection_question"):
            st.markdown(
                f"<div class='reflection-box'>{entry['reflection_question']}</div>",
                unsafe_allow_html=True,
            )
        render_copy_button(entry["story"], entry.get("daily_quote", ""), entry["id"])


def render_onboarding() -> bool:
    """# 追加: 初回起動時のみオンボーディングを表示する。"""
    ui_state = st.session_state.ui_state
    if ui_state.get("onboarding_completed"):
        return False

    st.markdown(
        """
        <div class="storylog-onboarding">
            <div class="storylog-kicker">StoryLog</div>
            <h1>あなたの毎日を“物語”に変えます</h1>
            <p class="storylog-sub">1日30秒でOKです</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("はじめる", use_container_width=True, type="primary"):
        st.session_state.ui_state["onboarding_completed"] = True
        save_ui_state(st.session_state.ui_state)
        st.rerun()
    return True


def render_auth_screen() -> bool:
    """# 修正: パスワード不要の簡易ログイン画面を表示する。"""
    if st.session_state.get("current_user"):
        return False

    st.markdown(
        """
        <div class="storylog-onboarding">
            <div class="storylog-kicker">StoryLog Login</div>
            <h1>自分の物語にログインする</h1>
            <p class="storylog-sub">ユーザーごとに記録を分けて使えます。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    login_tab, register_tab = st.tabs(["ログイン", "新規登録"])  # 追加

    with login_tab:
        with st.form("login_form"):
            login_username = st.text_input("ユーザー名", key="login_username")
            login_submitted = st.form_submit_button("ログイン", use_container_width=True)

        if login_submitted:
            if user_exists(st.session_state.app_data, login_username):
                st.session_state.current_user = login_username.strip()
                st.success("ログインしました。")
                st.rerun()
            else:
                st.error("そのユーザー名は存在しません。新規登録してください。")

    with register_tab:
        with st.form("register_form"):
            new_username = st.text_input("新しいユーザー名", key="register_username")
            register_submitted = st.form_submit_button("登録する", use_container_width=True)

        if register_submitted:
            success, message = create_user_if_missing(st.session_state.app_data, new_username)
            if success:
                st.session_state.current_user = new_username.strip()
                st.success(message)
                st.rerun()
            else:
                st.error(message)

    return True


def compute_streak(entries: list[dict[str, Any]]) -> int:
    """# 追加: 今日まで連続して記録できている日数を計算する。"""
    if not entries:
        return 0

    recorded_dates = sorted(
        {
            datetime.strptime(entry["date"], "%Y-%m-%d").date()
            for entry in entries
            if entry.get("date")
        },
        reverse=True,
    )
    if not recorded_dates or recorded_dates[0] != date.today():
        return 0

    streak = 0
    expected_date = date.today()
    for recorded_date in recorded_dates:
        if recorded_date == expected_date:
            streak += 1
            expected_date -= timedelta(days=1)
        elif recorded_date < expected_date:
            break
    return streak


def build_story_prompt(
    event_date: date,
    event_text: str,
    emotion: str,
    note: str,
    style: str,
    follow_up_answers: list[dict[str, str]] | None = None,
) -> str:
    """日々の記録からストーリー生成用プロンプトを作る。"""
    mood = EMOTION_OPTIONS.get(emotion, "感情の機微が自然に伝わる雰囲気")
    context_block = build_generation_context(event_date, event_text, emotion, note, follow_up_answers)
    return f"""
あなたは優秀な小説家です。
ユーザーの何気ない一日を、意味のある物語として再構成してください。
以下の条件で、ストーリー本文のみを返してください。

条件:
- 主人公は記録した本人
- 文体は「{style}」
- 文字数は200〜400文字程度
- 小説風の静かな語り口にする
- トーンは全体としてポジティブ寄り
- 多少ネガティブな要素があっても、その経験に小さな意味や前向きな余韻を持たせる
- 日常の小さな出来事にも意味を見出す
- 成長や変化を感じられる表現を入れる
- 読後に少し前向きになる内容にする
- 直接的に褒めない
- 肯定は間接的ににじませる
- 説明ではなく描写を優先する
- 出来事をそのまま繰り返さない
- なぜそれが意味を持つのかをにじませる
- 成長や変化の兆しを含める
- 今日の感情に合わせて「{mood}」を自然に反映する
- 出力は本文のみ

{context_block}
""".strip()


def generate_story(
    client: OpenAI,
    model: str,
    event_date: date,
    event_text: str,
    emotion: str,
    note: str,
    style: str,
    follow_up_answers: list[dict[str, str]] | None = None,
) -> dict[str, str]:
    """# 修正: ストーリー、格言、未来コメント、問いかけを順に生成する。"""
    context_block = build_generation_context(event_date, event_text, emotion, note, follow_up_answers)

    story_prompt = build_story_prompt(event_date, event_text, emotion, note, style, follow_up_answers)
    story_response = client.responses.create(
        model=model,
        input=[
            {
                "role": "system",
                "content": "あなたは、やさしさと文学性を両立しながら、日常に意味を見出す日本語ライターです。",
            },
            {"role": "user", "content": story_prompt},
        ],
    )
    story = extract_response_text(story_response)
    if not story:
        raise ValueError("ストーリー本文を取得できませんでした。")

    quote_prompt = f"""
あなたは哲学的な視点を持つ作家です。
以下の情報をもとに、「今日の格言」を1つ生成してください。

条件:
- 1文のみ（30〜60文字）
- 抽象度は中程度
- 今日の出来事とゆるく関連
- 人生・変化・気づきを含む
- 説教しない
- 余韻を残す
- 一般的すぎる格言を避ける
- 直接的な褒め言葉を避ける
- 説明文にしない
- 出力は格言のみ

{context_block}
""".strip()
    quote_response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": "あなたは余韻のある短い格言を書く日本語作家です。"},
            {"role": "user", "content": quote_prompt},
        ],
    )
    daily_quote = extract_response_text(quote_response)
    if not daily_quote:
        raise ValueError("今日の格言を取得できませんでした。")

    future_prompt = f"""
あなたは少し未来の自分の視点から短いコメントを書く作家です。
以下の情報をもとに、未来の自分コメントを1〜2文で書いてください。

条件:
- 少し未来の視点から語る
- 意味深で余韻がある
- ユーザーを肯定するが、直接褒めすぎない
- 出力はコメント本文のみ

{context_block}

生成済みストーリー:
{story}
""".strip()
    future_response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": "あなたは静かで余韻のある未来コメントを書く日本語作家です。"},
            {"role": "user", "content": future_prompt},
        ],
    )
    future_comment = extract_response_text(future_response)
    if not future_comment:
        raise ValueError("未来コメントを取得できませんでした。")

    reflection_prompt = f"""
以下の情報をもとに、自己内省を促す問いかけを1つだけ作ってください。

条件:
- 1文だけ
- 自己内省を促す
- 説教しない
- 出力は問いかけのみ

{context_block}

生成済みストーリー:
{story}
""".strip()
    reflection_response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": "あなたは静かな自己対話を促す問いを作る日本語編集者です。"},
            {"role": "user", "content": reflection_prompt},
        ],
    )
    reflection_question = extract_response_text(reflection_response)
    if not reflection_question:
        raise ValueError("問いかけを取得できませんでした。")

    title_prompt = f"""
以下の情報をもとに、短い日本語タイトルを1つだけ作ってください。

条件:
- 20文字前後まで
- 今日の出来事の空気感が伝わる
- 出力はタイトルのみ

{context_block}

生成済みストーリー:
{story}
""".strip()
    title_response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": "あなたは短く余韻のあるタイトルを作る日本語編集者です。"},
            {"role": "user", "content": title_prompt},
        ],
    )
    title = extract_response_text(title_response)
    if not title:
        raise ValueError("タイトルを取得できませんでした。")

    return {
        "title": title.strip(),
        "story": story.strip(),
        "future_comment": future_comment.strip(),
        "daily_quote": daily_quote.strip(),
        "reflection_question": reflection_question.strip(),
    }


def build_follow_up_questions_prompt(
    event_date: date, event_text: str, emotion: str, note: str
) -> str:
    """初回入力から、精度向上に必要な最小限の補足質問を作る。"""
    return f"""
あなたは、日常の出来事を物語として再構成する前に、必要最低限の補足情報だけを確認する編集者です。
次の記録を読み、より良いストーリーにするために本当に必要な質問だけを考えてください。

条件:
- 質問数は0〜3個
- すでに十分な情報があるなら空配列を返す
- 質問は短く具体的にする
- 回答しやすい自然な日本語にする
- 感情の背景、印象に残った瞬間、変化のきっかけなど、物語の精度を上げる情報を優先する
- 一言メモ欄は存在しない前提で、必要な補足は質問で自然に拾う
- 冗長な質問や、なくても困らない質問はしない
- 出力はJSON配列のみ
- 各要素は {{ "id": "q1", "question": "..." }} の形式にする

記録内容:
- 日付: {event_date.isoformat()}
- 今日の出来事: {event_text}
- 感情: {emotion}
- 一言メモ: {note if note else "なし"}
""".strip()


def parse_follow_up_questions(text: str) -> list[dict[str, str]]:
    """AIが返したJSON文字列から補足質問を取り出す。"""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("補足質問の解析に失敗しました。") from exc

    if not isinstance(data, list):
        raise ValueError("補足質問の形式が不正です。")

    questions: list[dict[str, str]] = []
    for index, item in enumerate(data[:3], start=1):
        if not isinstance(item, dict):
            continue
        question = str(item.get("question", "")).strip()
        if not question:
            continue
        question_id = str(item.get("id", f"q{index}")).strip() or f"q{index}"
        questions.append({"id": question_id, "question": question})
    return questions


def generate_follow_up_questions(
    client: OpenAI,
    model: str,
    event_date: date,
    event_text: str,
    emotion: str,
    note: str,
) -> list[dict[str, str]]:
    """初回入力をもとに補足質問を生成する。"""
    prompt = build_follow_up_questions_prompt(event_date, event_text, emotion, note)
    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "system",
                "content": "あなたは、物語の精度を高めるために最小限の確認質問だけを返す日本語編集者です。",
            },
            {"role": "user", "content": prompt},
        ],
    )
    text = extract_response_text(response)
    if not text:
        return []
    return parse_follow_up_questions(text)


def build_revision_prompt(entry: dict[str, Any], additional_context: str, revision_note: str) -> str:
    """# 変更: 既存ストーリーと未来コメント・問いかけをまとめて再構成する。"""
    mood = EMOTION_OPTIONS.get(entry.get("emotion", ""), "感情の機微が自然に伝わる雰囲気")
    follow_up_answers = entry.get("follow_up_answers", [])
    follow_up_block = "なし"
    if follow_up_answers:
        follow_up_lines = [
            f"- 質問: {item['question']} / 回答: {item['answer']}" for item in follow_up_answers if item.get("answer")
        ]
        if follow_up_lines:
            follow_up_block = "\n".join(follow_up_lines)
    return f"""
あなたは、日常の記録を短い物語として自然に編集し直す日本語ライターです。
以下の既存内容を、追加情報を反映した新しい完成版に書き直し、JSONオブジェクトを1つだけ返してください。

条件:
- 主人公は記録した本人
- 文体は「{entry.get('style', '小説風')}」
- 文字数は200〜400文字程度
- 小説風の静かな語り口にする
- トーンは全体としてポジティブ寄り
- 多少ネガティブな要素があっても、その経験に意味や前向きな余韻を持たせる
- 日常の小さな出来事にも意味を見出す
- 成長や変化を感じられる表現を入れる
- 読後に少し前向きになる内容にする
- 「追加した内容」を不自然に列挙せず、物語の流れに溶け込ませる
- 感情に応じて「{mood}」を自然に反映する
- 直接的に褒めない
- 肯定は間接的ににじませる
- 説明ではなく描写を優先する
- 出来事をそのまま繰り返さない
- なぜそれが意味を持つのかをにじませる
- 成長や変化の兆しを含める
- future_comment は1〜2文
- title は短い日本語タイトルにする
- daily_quote は哲学的な視点を持つ作家として書く
- daily_quote は「今日の格言」として1文のみ、30〜60文字程度で表現する
- daily_quote の抽象度は中程度にする
- daily_quote は今日の出来事とゆるく関連させる
- daily_quote は人生・変化・気づきを含む
- daily_quote は説教しない
- daily_quote は余韻を残す
- daily_quote では一般的すぎる格言を避ける
- daily_quote では直接的な褒め言葉を避ける
- daily_quote では説明文にしない
- reflection_question は1文だけ
- JSON以外の説明は出力しない
- 返却形式は以下:
  {{
    "title": "...",
    "story": "...",
    "future_comment": "...",
    "daily_quote": "...",
    "reflection_question": "..."
  }}

元の記録:
- 日付: {entry['date']}
- 今日の出来事: {entry['event']}
- 感情: {entry['emotion']}
- 一言メモ: {entry.get('note') or 'なし'}
- 補足情報:
{follow_up_block}

既存ストーリー:
{entry['story']}

既存タイトル:
{entry.get('title', 'なし')}

既存の未来コメント:
{entry.get('future_comment', 'なし')}

既存の格言風まとめ:
{entry.get('daily_quote', 'なし')}

既存の問いかけ:
{entry.get('reflection_question', 'なし')}

追加したい内容:
{additional_context}

修正の意図:
{revision_note or '追加内容を自然に反映して、より完成度の高いストーリーに整える'}
""".strip()


def generate_revised_story(
    client: OpenAI,
    model: str,
    entry: dict[str, Any],
    additional_context: str,
    revision_note: str,
) -> dict[str, str]:
    """# 変更: 追加内容をもとに既存ストーリー一式を修正する。"""
    prompt = build_revision_prompt(entry, additional_context, revision_note)
    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "system",
                "content": "あなたは、日常の記録を温かく洗練された物語へ磨き上げる日本語ライターです。",
            },
            {"role": "user", "content": prompt},
        ],
    )
    payload_text = extract_response_text(response)
    if not payload_text:
        raise ValueError("修正版ストーリー本文を取得できませんでした。")

    payload = parse_json_object(payload_text)
    title = str(payload.get("title", "")).strip()
    story = str(payload.get("story", "")).strip()
    future_comment = str(payload.get("future_comment", "")).strip()
    daily_quote = str(payload.get("daily_quote", "")).strip()
    reflection_question = str(payload.get("reflection_question", "")).strip()
    if not title or not story or not future_comment or not daily_quote or not reflection_question:
        raise ValueError("修正版の形式が不完全でした。")
    return {
        "title": title,
        "story": story,
        "future_comment": future_comment,
        "daily_quote": daily_quote,
        "reflection_question": reflection_question,
    }


def build_weekly_prompt(entries: list[dict[str, Any]], style: str) -> str:
    """週まとめストーリー生成用プロンプトを作る。"""
    sorted_entries = sorted(entries, key=lambda x: x["date"])
    weekly_lines = []
    for entry in sorted_entries:
        weekly_lines.append(
            f"- {entry['date']} / 感情: {entry['emotion']} / 出来事: {entry['event']} / メモ: {entry.get('note') or 'なし'}"
        )

    joined_entries = "\n".join(weekly_lines)
    return f"""
以下はある1週間の出来事の記録です。
これらをもとに、主人公本人の1週間を振り返る短いストーリーを日本語で作ってください。

条件:
- 文体は「{style}」
- 文字数は300〜500文字程度
- ただの要約ではなく、1週間の流れや変化が感じられる内容にする
- 日常の小さな出来事にも意味を見出す
- 読後に少し前向きになる内容にする
- タイトル不要
- 出力は本文のみ

記録一覧:
{joined_entries}
""".strip()


def generate_weekly_story(
    client: OpenAI, model: str, entries: list[dict[str, Any]], style: str
) -> str:
    """指定した週の複数記録をまとめて1本のストーリーにする。"""
    prompt = build_weekly_prompt(entries, style)
    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "system",
                "content": "あなたは日常の記録を希望のある物語に編み直す日本語ライターです。",
            },
            {"role": "user", "content": prompt},
        ],
    )
    story = extract_response_text(response)
    if not story:
        raise ValueError("週まとめストーリー本文を取得できませんでした。")
    return story


def format_display_date(date_text: str) -> str:
    """保存済みの日付文字列を画面表示用に整える。"""
    return datetime.strptime(date_text, "%Y-%m-%d").strftime("%Y年%m月%d日")


def render_card(entry: dict[str, Any], index: int, model: str) -> None:
    """履歴1件分のカードUIを描画する。"""
    with st.container(border=True):
        story_text = entry["story"]
        entry_title = entry.get("title") or f"{format_display_date(entry['date'])}の記録"  # 追加: 旧データ用フォールバック
        st.markdown(f"### {format_display_date(entry['date'])}")  # 変更: 履歴カード先頭は日付のみ表示
        if entry.get("daily_quote"):
            st.markdown(
                f"<div class='reflection-box'>{entry['daily_quote']}</div>",
                unsafe_allow_html=True,
            )
        st.markdown(
            f"<div class='compact-meta'>感情: {entry['emotion']} / 文体: {entry.get('style', '小説風')}</div>",
            unsafe_allow_html=True,
        )

        with st.expander("記録の詳細を見る"):
            st.write(f"**タイトル**: {entry_title}")
            st.write(f"**今日の出来事**: {entry['event']}")
            if entry.get("note"):
                st.write(f"**一言メモ**: {entry['note']}")
            st.markdown("**ストーリー全文**")
            st.write(story_text)
            if entry.get("reflection_question"):
                st.markdown("**今日の問いかけ**")
                st.markdown(
                    f"<div class='reflection-box'>{entry['reflection_question']}</div>",
                    unsafe_allow_html=True,
                )

        with st.expander("操作"):
            regenerate_key = f"regenerate_{entry['id']}"
            if st.button("この記録を再生成", key=regenerate_key, use_container_width=True):
                client = get_client()
                if client is None:
                    st.error("フォルダ内の .env に OpenAI APIキーを設定すると再生成できます。")
                    return

                try:
                    with st.spinner("あなたの1日を振り返っています..."):
                        time.sleep(1.2)  # 追加: ローディング演出
                        generated = generate_story(
                            client=client,
                            model=model,
                            event_date=datetime.strptime(entry["date"], "%Y-%m-%d").date(),
                            event_text=entry["event"],
                            emotion=entry["emotion"],
                            note=entry.get("note", ""),
                            style=entry.get("style", "小説風"),
                            follow_up_answers=entry.get("follow_up_answers"),
                        )
                    st.session_state.current_entries[index]["story"] = generated["story"]
                    st.session_state.current_entries[index]["title"] = generated["title"]
                    st.session_state.current_entries[index]["future_comment"] = generated["future_comment"]
                    st.session_state.current_entries[index]["future"] = generated["future_comment"]  # 追加
                    st.session_state.current_entries[index]["daily_quote"] = generated["daily_quote"]
                    st.session_state.current_entries[index]["quote"] = generated["daily_quote"]  # 追加
                    st.session_state.current_entries[index]["reflection_question"] = generated["reflection_question"]
                    persist_current_user_entries()
                    st.session_state.latest_generated_entry_id = st.session_state.current_entries[index]["id"]  # 追加
                    st.success("ストーリーを再生成しました。")
                    st.rerun()
                except Exception as exc:
                    st.error(f"再生成に失敗しました: {exc}")

            delete_key = f"delete_{entry['id']}"
            if st.button("この記録を削除", key=delete_key, type="secondary", use_container_width=True):
                deleted_date = st.session_state.current_entries[index]["date"]
                del st.session_state.current_entries[index]
                persist_current_user_entries()
                st.success(f"{format_display_date(deleted_date)} の記録を削除しました。")
                st.rerun()
            st.caption("あとから思い出した出来事や補足を加えて、既存ストーリーを自然に書き直せます。")
            revise_form_key = f"revise_form_{entry['id']}"
            with st.form(revise_form_key):
                additional_context = st.text_area(
                    "追加内容を入れてストーリーを修正",
                    key=f"additional_context_{entry['id']}",
                    placeholder="例: 実は帰り道で友人から励ましの連絡が来て、気持ちが少し軽くなった。",
                    height=120,
                )
                revision_note = st.text_input(
                    "修正メモ（任意）",
                    key=f"revision_note_{entry['id']}",
                    placeholder="例: 終盤をもう少し希望のある雰囲気にしたい",
                )
                revise_submitted = st.form_submit_button("追記して修正", use_container_width=True)

            if revise_submitted:
                if not additional_context.strip():
                    st.warning("修正するには「追加内容を入れてストーリーを修正」を入力してください。")
                    return

                client = get_client()
                if client is None:
                    st.error("フォルダ内の .env に OpenAI APIキーを設定すると修正できます。")
                    return

                try:
                    with st.spinner("あなたの1日を振り返っています..."):
                        time.sleep(1.2)  # 追加: ローディング演出
                        revised_bundle = generate_revised_story(
                            client=client,
                            model=model,
                            entry=entry,
                            additional_context=additional_context.strip(),
                            revision_note=revision_note.strip(),
                        )

                    revision_history = st.session_state.current_entries[index].get("revision_history", [])
                    revision_history.append(
                        {
                            "updated_at": datetime.now().isoformat(timespec="seconds"),
                            "additional_context": additional_context.strip(),
                            "revision_note": revision_note.strip(),
                            "previous_story": st.session_state.current_entries[index]["story"],
                        }
                    )
                    st.session_state.current_entries[index]["title"] = revised_bundle["title"]
                    st.session_state.current_entries[index]["story"] = revised_bundle["story"]
                    st.session_state.current_entries[index]["future_comment"] = revised_bundle["future_comment"]
                    st.session_state.current_entries[index]["future"] = revised_bundle["future_comment"]  # 追加
                    st.session_state.current_entries[index]["daily_quote"] = revised_bundle["daily_quote"]
                    st.session_state.current_entries[index]["quote"] = revised_bundle["daily_quote"]  # 追加
                    st.session_state.current_entries[index]["reflection_question"] = revised_bundle["reflection_question"]
                    st.session_state.current_entries[index]["revision_history"] = revision_history
                    st.session_state.current_entries[index]["updated_at"] = datetime.now().isoformat(timespec="seconds")
                    persist_current_user_entries()
                    st.session_state.latest_generated_entry_id = st.session_state.current_entries[index]["id"]  # 追加
                    st.success("追加内容を反映してストーリーを修正しました。")
                    st.rerun()
                except Exception as exc:
                    st.error(f"ストーリー修正に失敗しました: {exc}")

        if entry.get("revision_history"):
            latest_revision = entry["revision_history"][-1]
            st.caption(
                f"最終修正: {latest_revision['updated_at']} / 追記: {latest_revision['additional_context']}"
            )


def main() -> None:
    st.set_page_config(
        page_title="StoryLog",
        page_icon="📖",
        layout="centered",  # 変更: スマホ向けに1カラムへ寄せる
        initial_sidebar_state="collapsed",  # 修正: スマホで崩れやすいサイドバーを初期非表示
    )
    apply_global_style()  # 追加: 全体UIスタイルを適用

    if "app_data" not in st.session_state:
        st.session_state.app_data = load_entries()  # 修正: users構造のJSONを読み込む
    if "ui_state" not in st.session_state:
        st.session_state.ui_state = load_ui_state()  # 追加: オンボーディング状態
    if "current_user" not in st.session_state:
        st.session_state.current_user = ""  # 追加: ログイン中ユーザー
    if "follow_up_questions" not in st.session_state:
        st.session_state.follow_up_questions = []
    if "follow_up_answers" not in st.session_state:
        st.session_state.follow_up_answers = {}
    if "follow_up_context_key" not in st.session_state:
        st.session_state.follow_up_context_key = ""
    if "latest_generated_entry_id" not in st.session_state:
        st.session_state.latest_generated_entry_id = ""  # 追加: 直近生成結果の表示用

    if render_auth_screen():  # 追加: 未ログイン時は認証画面を表示
        return

    if render_onboarding():  # 追加: 初回起動時のみ通常画面の前に表示
        return

    current_username = st.session_state.current_user
    st.session_state.current_entries = get_user_entries(st.session_state.app_data, current_username)  # 追加
    current_user_entries = st.session_state.current_entries
    streak_days = compute_streak(current_user_entries)  # 修正: ログイン中ユーザーの記録のみ対象

    st.markdown(
        """
        <div class="storylog-hero">
            <div class="storylog-kicker">StoryLog</div>
            <h1>日常をストーリーに変える記録アプリ</h1>
            <p class="storylog-sub">眠る前の数十秒で、その日の出来事にやさしい意味を与えるための場所です。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_streak_box(streak_days)  # 変更: ストリークを全体タイトル直下へ移動
    st.caption(f"これまでの記録数: {len(current_user_entries)}")  # 修正: ログイン中ユーザーの件数だけ表示

    current_page = st.radio(  # 修正: サイドバーではなくメイン画面で切り替え
        "画面",
        ["今日の記録", "週まとめストーリー", "記録の履歴"],
        key="current_page",
        horizontal=True,
    )

    with st.expander("設定"):
        st.caption(f"ログイン中: {current_username}")  # 追加
        model = st.text_input(
            "利用モデル",
            value=DEFAULT_MODEL,
            help="必要に応じて利用するOpenAIモデル名を変更できます。",
        )
        api_key_configured = bool(os.getenv("OPENAI_API_KEY"))
        st.caption(
            "APIキー取得元: フォルダ内の `.env`"
            if api_key_configured
            else "APIキー未設定: フォルダ内の `.env` に `OPENAI_API_KEY=...` を追加してください"
        )
        st.markdown(
            """
**使い方**
1. 今日の出来事を入力
2. 必要なら「補足質問を作成」で情報を追加
3. 「ストーリーを生成」を押す
4. ストーリー、今日の格言、問いかけを振り返る
"""
        )
        if st.button("ログアウト", use_container_width=True, type="secondary"):  # 追加
            st.session_state.current_user = ""
            st.session_state.follow_up_questions = []
            st.session_state.follow_up_answers = {}
            st.session_state.follow_up_context_key = ""
            st.rerun()

    if current_page == "今日の記録":
        st.subheader("今日を記録する")  # 変更: 1カラムレイアウト
        top_left, top_right = st.columns(2)  # 修正: 日付と文体を横並び
        with top_left:
            event_date = st.date_input("日付", value=date.today(), key="draft_event_date")
        with top_right:
            style = st.radio(
                "文体",
                options=["小説風", "ナレーション風"],
                horizontal=True,
                key="draft_style",
            )
        event_text = st.text_area(
            "今日の出来事",
            placeholder="例: 仕事で気になっていたタスクを片付けた。帰りにお気に入りのカフェに寄った。",
            height=180,
            key="draft_event_text",
        )
        emotion = st.selectbox("感情", list(EMOTION_OPTIONS.keys()), index=0, key="draft_emotion")
        note = ""  # 修正: 一言メモ欄は廃止し、必要な情報は補足質問で拾う

        current_context_key = "||".join(
            [event_date.isoformat(), event_text.strip(), emotion, note.strip(), style]
        )
        if (
            st.session_state.follow_up_context_key
            and st.session_state.follow_up_context_key != current_context_key
        ):
            st.session_state.follow_up_questions = []
            st.session_state.follow_up_answers = {}
            st.session_state.follow_up_context_key = ""

        ask_follow_up = st.button("補足質問を作成", use_container_width=True)
        submitted = st.button("ストーリーを生成", type="primary", use_container_width=True)

        if ask_follow_up:
            if not event_text.strip():
                st.warning("先に「今日の出来事」を入力してください。")
            else:
                client = get_client()
                if client is None:
                    st.error("フォルダ内の `.env` に OpenAI APIキーを設定してください。")
                else:
                    try:
                        with st.spinner("必要な補足質問を考えています..."):
                            questions = generate_follow_up_questions(
                                client=client,
                                model=model,
                                event_date=event_date,
                                event_text=event_text.strip(),
                                emotion=emotion,
                                note=note.strip(),
                            )
                        st.session_state.follow_up_questions = questions
                        st.session_state.follow_up_answers = {
                            question["id"]: st.session_state.follow_up_answers.get(question["id"], "")
                            for question in questions
                        }
                        st.session_state.follow_up_context_key = current_context_key
                        if questions:
                            st.success("補足質問を用意しました。短く答えるだけでストーリーの精度が上がります。")
                        else:
                            st.info("今回は追加質問なしでも十分に生成できると判断しました。")
                    except Exception as exc:
                        st.error(f"補足質問の生成に失敗しました: {exc}")

        if st.session_state.follow_up_questions:
            st.markdown("**ストーリー精度を上げるための追加質問**")
            st.caption("必要最低限の質問だけ表示しています。分かる範囲で短く答えてください。")
            for question in st.session_state.follow_up_questions:
                answer_key = f"follow_up_answer_{question['id']}"
                existing_value = st.session_state.follow_up_answers.get(question["id"], "")
                answer = st.text_input(
                    question["question"],
                    key=answer_key,
                )
                if not answer and existing_value:
                    answer = existing_value
                st.session_state.follow_up_answers[question["id"]] = answer

        if submitted:
            if not event_text.strip():
                st.warning("「今日の出来事」を入力してください。")
            else:
                client = get_client()
                if client is None:
                    st.error("フォルダ内の `.env` に OpenAI APIキーを設定してください。")
                else:
                    unanswered_questions = [
                        question["question"]
                        for question in st.session_state.follow_up_questions
                        if not st.session_state.follow_up_answers.get(question["id"], "").strip()
                    ]
                    if unanswered_questions:
                        st.warning("補足質問が未回答です。回答してから生成するか、入力内容を見直して再度質問を作成してください。")
                    else:
                        try:
                            follow_up_answers = [
                                {
                                    "question": question["question"],
                                    "answer": st.session_state.follow_up_answers.get(question["id"], "").strip(),
                                }
                                for question in st.session_state.follow_up_questions
                            ]
                            with st.spinner("あなたの1日を振り返っています..."):
                                time.sleep(1.2)  # 追加: ローディング演出
                                generated = generate_story(
                                    client=client,
                                    model=model,
                                    event_date=event_date,
                                    event_text=event_text.strip(),
                                    emotion=emotion,
                                    note=note.strip(),
                                    style=style,
                                    follow_up_answers=follow_up_answers,
                                )

                            entry = {
                                "id": str(uuid.uuid4()),
                                "date": event_date.isoformat(),
                                "event": event_text.strip(),
                                "input": event_text.strip(),  # 追加: 新しい保存形式の入力キー
                                "emotion": emotion,
                                "note": note.strip(),
                                "style": style,
                                "title": generated["title"],  # 追加
                                "story": generated["story"],
                                "future_comment": generated["future_comment"],  # 追加
                                "future": generated["future_comment"],  # 追加: 新しい保存形式の未来キー
                                "daily_quote": generated["daily_quote"],  # 追加
                                "quote": generated["daily_quote"],  # 追加: 新しい保存形式の格言キー
                                "reflection_question": generated["reflection_question"],  # 追加
                                "created_at": datetime.now().isoformat(timespec="seconds"),
                                "revision_history": [],
                                "follow_up_answers": follow_up_answers,
                            }
                            st.session_state.current_entries.insert(0, entry)
                            persist_current_user_entries()
                            st.session_state.latest_generated_entry_id = entry["id"]  # 追加
                            st.session_state.follow_up_questions = []
                            st.session_state.follow_up_answers = {}
                            st.session_state.follow_up_context_key = ""
                            st.success("ストーリーを保存しました。")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"ストーリー生成に失敗しました: {exc}")

        latest_generated_entry = next(
            (entry for entry in current_user_entries if entry["id"] == st.session_state.latest_generated_entry_id),
            None,
        )
        if latest_generated_entry:
            render_generated_result(latest_generated_entry)  # 追加: 入力→生成→表示の縦導線

    elif current_page == "週まとめストーリー":
        st.subheader("週まとめストーリー")
        today = date.today()
        default_start = today - timedelta(days=today.weekday())
        week_start = st.date_input("集計開始日", value=default_start, key="week_start")
        week_end = week_start + timedelta(days=6)
        st.caption(f"対象期間: {week_start.isoformat()} 〜 {week_end.isoformat()}")

        if st.button("週まとめを生成", use_container_width=True):
            client = get_client()
            if client is None:
                st.error("フォルダ内の `.env` に OpenAI APIキーを設定すると週まとめを生成できます。")
            else:
                weekly_entries = [
                    entry
                    for entry in current_user_entries
                    if week_start.isoformat() <= entry["date"] <= week_end.isoformat()
                ]
                if not weekly_entries:
                    st.warning("対象期間の記録がありません。")
                else:
                    try:
                        with st.spinner("週まとめストーリーを生成しています..."):
                            weekly_story = generate_weekly_story(
                                client=client,
                                model=model,
                                entries=weekly_entries,
                                style="ナレーション風",
                            )
                        with st.container(border=True):
                            st.markdown("**今週のストーリー**")
                            st.write(weekly_story)
                    except Exception as exc:
                        st.error(f"週まとめ生成に失敗しました: {exc}")

    else:
        st.subheader("記録の履歴")
        if not current_user_entries:
            st.info("まだ記録がありません。『今日の記録』画面から最初のストーリーを作成してみましょう。")
        else:
            for index, entry in enumerate(current_user_entries):
                render_card(entry, index, model)


if __name__ == "__main__":
    main()
