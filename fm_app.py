import re
from typing import Dict, List, Tuple
import math

import pandas as pd
import streamlit as st
from bs4 import BeautifulSoup
import plotly.graph_objects as go
import yaml
import json
import os

# Valgfri Supabase-integrasjon (autentisering + lagring av preferanser)
try:
    from supabase import create_client  # type: ignore
    HAS_SUPABASE = True
except Exception:
    HAS_SUPABASE = False
from role_config import stat_mapping
try:
    from streamlit_plotly_events import plotly_events  # type: ignore
    HAS_PLOTLY_EVENTS = True
except Exception:  # lib ikke installert – lag fallback
    HAS_PLOTLY_EVENTS = False
    def plotly_events(fig, click_event=False, hover_event=False, select_event=False, key=None):
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        return []

# Valgfri MadsBall-modul (rollevekting og scoring)
try:
    from madsball_role_config import (
        stat_mapping as MB_ROLE_WEIGHTS,
        role_aliases as MB_ROLE_ALIASES,
        score_player as mb_score_player,
    )
    HAS_MADSBALL = True
except Exception:
    HAS_MADSBALL = False


@st.cache_data(show_spinner=False)
def load_html_file(file_bytes: bytes) -> BeautifulSoup:
    html_text = file_bytes.decode("utf-8", errors="ignore")
    return BeautifulSoup(html_text, "lxml")


def parse_players_from_soup(soup: BeautifulSoup) -> List[Dict]:
    table = soup.find("table")
    if table is None:
        return []

    # Header row
    header_tr = table.find("tr")
    headers = [h.get_text(strip=True) for h in header_tr.find_all("th")]

    def col_index(name: str) -> int:
        try:
            return headers.index(name)
        except ValueError:
            return -1

    idx_name = col_index("Name")
    idx_pos = col_index("Position")
    idx_left_foot = col_index("Left Foot")
    idx_right_foot = col_index("Right Foot")

    attribute_keys = [
        "1v1","Acc","Aer","Agg","Agi","Ant","Bal","Bra","Cmd","Cnt","Cmp","Cro","Dec","Det",
        "Dri","Fin","Fir","Fla","Han","Hea","Jum","Kic","Ldr","Lon","Mar","OtB","Pac","Pas",
        "Pos","Ref","Sta","Str","Tck","Tea","Tec","Thr","TRO","Vis","Wor","Cor"
    ]
    attr_idx: Dict[str, int] = {}
    for k in attribute_keys:
        ci = col_index(k)
        if ci >= 0:
            attr_idx[k] = ci

    def parse_foot_strength(raw: str) -> float:
        txt = (raw or "").strip().lower()
        if not txt:
            return 0.0
        # tall?
        try:
            return float(int(re.findall(r"\d+", txt)[0]))
        except Exception:
            pass
        # tekstverdier fra FM
        mapping = {
            "very strong": 2.0,
            "strong": 1.5,
            "fairly strong": 1.2,
            "reasonable": 1.0,
            "weak": 0.5,
            "very weak": 0.2,
        }
        for key, val in mapping.items():
            if key in txt:
                return val
        return 0.0

    players: List[Dict] = []
    for tr in table.find_all("tr")[1:]:
        tds = tr.find_all("td")
        if not tds:
            continue
        name = tds[idx_name].get_text(strip=True) if idx_name >= 0 else ""
        position = tds[idx_pos].get_text(strip=True) if idx_pos >= 0 else ""
        if not name:
            continue
        attributes: Dict[str, int] = {}
        for k, i in attr_idx.items():
            raw = tds[i].get_text(strip=True) if i < len(tds) else ""
            m = re.findall(r"-?\d+", raw)
            v = int(m[0]) if m else 0
            attributes[k] = v
        left_foot_raw = tds[idx_left_foot].get_text(strip=True) if idx_left_foot >= 0 and idx_left_foot < len(tds) else ""
        right_foot_raw = tds[idx_right_foot].get_text(strip=True) if idx_right_foot >= 0 and idx_right_foot < len(tds) else ""
        left_score = parse_foot_strength(left_foot_raw)
        right_score = parse_foot_strength(right_foot_raw)
        players.append({
            "name": name,
            "position": position,
            "attributes": attributes,
            "left_foot": left_score,
            "right_foot": right_score,
        })
    return players


FORMATIONS: Dict[str, List[str]] = {
    # Venstre -> høyre rekkefølge per ledd
    "433dm": ["GK","DL","DCL","DCR","DR","DM","MCL","MCR","AML","AMR","ST"],
    "4231": ["GK","DL","DCL","DCR","DR","DML","DMR","AML","AMC","AMR","ST"],
    "442": ["GK","DL","DCL","DCR","DR","ML","MR","MCL","MCR","ST","ST2"],
    "352": ["GK","DCL","DC","DCR","DM","ML","MR","MCL","MCR","AMC","ST"],
}


def role_weights(slot: str) -> Dict[str, float]:
    if slot == "GK":
        return {"Ref":0.25,"Han":0.2,"1v1":0.2,"Kic":0.1,"Cmd":0.1,"Aer":0.1,"Thr":0.05}
    if slot in {"DCR","DC","DCL"}:
        return {"Tck":0.18,"Mar":0.15,"Pos":0.12,"Hea":0.12,"Jum":0.1,"Str":0.1,"Cmp":0.08,"Acc":0.05,"Pac":0.05,"Dec":0.05}
    if slot in {"DR","DL"}:
        return {"Pac":0.14,"Acc":0.12,"Tck":0.12,"Mar":0.1,"Sta":0.1,"Cro":0.1,"Tec":0.08,"Pas":0.08,"Dec":0.06,"Wor":0.1}
    if slot in {"DM","DMR","DML"}:
        return {"Pos":0.16,"Tck":0.14,"Dec":0.12,"Ant":0.1,"Pas":0.1,"Tec":0.08,"Str":0.08,"Cmp":0.08,"Vis":0.07,"Wor":0.07}
    if slot in {"MCR","MCL"}:
        return {"Sta":0.14,"Wor":0.12,"Pas":0.1,"Tec":0.1,"Dec":0.1,"Ant":0.08,"Acc":0.08,"Pac":0.08,"Fir":0.1,"Cmp":0.1}
    if slot in {"MR","ML","AMR","AML","AMC"}:
        return {"Acc":0.16,"Pac":0.16,"Dri":0.14,"Fir":0.1,"Tec":0.1,"Dec":0.08,"Vis":0.08,"Fin":0.08,"Cro":0.1}
    if slot in {"ST","ST2"}:
        return {"Fin":0.2,"Cmp":0.15,"Acc":0.12,"Pac":0.12,"Fir":0.1,"Hea":0.08,"Jum":0.05,"Dec":0.08,"Str":0.1}
    return {}


def slot_category(slot: str) -> str:
    if slot == "GK":
        return "GK"
    if slot in {"DCR","DC","DCL"}:
        return "DC"
    if slot in {"DR","DL"}:
        return "FB"
    if slot in {"DM","DMR","DML"}:
        return "DM"
    if slot in {"MCR","MCL"}:
        return "MC"
    if slot in {"MR","ML","AMR","AML"}:
        return "Wide"
    if slot in {"AMC"}:
        return "AMC"
    if slot in {"ST","ST2"}:
        return "ST"
    return "Generic"


def _snake(s: str) -> str:
    s_low = s.lower()
    s_low = re.sub(r"[^a-z0-9]+", "_", s_low)
    s_low = re.sub(r"_+", "_", s_low).strip("_")
    return s_low


# Normaliser FM-koder som avviker i datasettet
ABBR_CODE_FIX: Dict[str, str] = {"Otb": "OtB", "Tro": "TRO"}


def build_yaml_attr_to_abbr_map() -> Dict[str, str]:
    # Basert på role_config.stat_mapping
    base = {}
    for abbr, full_name in stat_mapping.items():
        key = _snake(full_name)
        code = ABBR_CODE_FIX.get(abbr, abbr)
        base[key] = code
    # Legg til synonymer brukt i YAML
    synonyms = {
        "jumping": "jumping_reach",
        "command_area": "command_of_area",
        "one_on_ones": "one_on_ones",
        "long_shots": "long_shots",
        "long_throws": "long_throws",
        "penalty_taking": "penalty_taking",
    }
    for k, v in synonyms.items():
        ref = base.get(v)
        if ref:
            base[k] = ref
    return base


YAML_ATTR_TO_ABBR = build_yaml_attr_to_abbr_map()


@st.cache_data(show_spinner=False)
def load_roles_yaml() -> Dict:
    try:
        with open("roles.yaml", "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


# ----------------------------
# PERSIST: manuelle valg (slots/roller/duty)
# ----------------------------
PERSIST_FILE = "manual_state.json"

def load_persisted_manual() -> Dict[str, List[str]]:
    try:
        if os.path.exists(PERSIST_FILE):
            with open(PERSIST_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
    except Exception:
        pass
    return {}

def save_persisted_manual(slots: List[str], roles: List[str], duties: List[str]) -> None:
    try:
        data = {"manual_slots": slots, "manual_roles": roles, "manual_duties": duties}
        with open(PERSIST_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


# ----------------------------
# Supabase helpers
# ----------------------------
def _get_env_secret(key: str) -> str | None:
    try:
        return st.secrets.get(key)  # type: ignore
    except Exception:
        return os.environ.get(key)

def get_supabase_client():
    if not HAS_SUPABASE:
        return None
    if "_sb_client" in st.session_state:
        return st.session_state["_sb_client"]
    url = _get_env_secret("SUPABASE_URL")
    anon = _get_env_secret("SUPABASE_ANON_KEY")
    if not url or not anon:
        return None
    try:
        client = create_client(url, anon)
        st.session_state["_sb_client"] = client
        return client
    except Exception:
        return None

def get_current_user_id() -> str | None:
    sb = get_supabase_client()
    if not sb:
        return None
    try:
        data = sb.auth.get_user()  # requires a valid session cookie/token
        user = getattr(data, "user", None)
        return user.id if user else None
    except Exception:
        return None

def supabase_login_ui() -> None:
    with st.sidebar.expander("Innlogging", expanded=False):
        if not HAS_SUPABASE or not get_supabase_client():
            st.info("Supabase ikke konfigurert. Sett SUPABASE_URL og SUPABASE_ANON_KEY i miljø/secrets.")
            return
        if st.session_state.get("_sb_logged_in"):
            uid = st.session_state.get("_sb_uid")
            st.success(f"Innlogget")
            if st.button("Logg ut"):
                try:
                    sb = get_supabase_client()
                    if sb:
                        sb.auth.sign_out()
                except Exception:
                    pass
                st.session_state["_sb_logged_in"] = False
                st.session_state.pop("_sb_uid", None)
                st.rerun()
            return
        tab_login, tab_signup = st.tabs(["Logg inn", "Registrer"])
        with tab_login:
            email = st.text_input("E-post", key="sb_login_email")
            pwd = st.text_input("Passord", type="password", key="sb_login_pwd")
            if st.button("Logg inn", key="sb_login_btn"):
                try:
                    sb = get_supabase_client()
                    if sb:
                        sb.auth.sign_in_with_password({"email": email, "password": pwd})
                        user_id = get_current_user_id()
                        if user_id:
                            st.session_state["_sb_logged_in"] = True
                            st.session_state["_sb_uid"] = user_id
                            st.success("Innlogget")
                            st.rerun()
                        else:
                            st.error("Innlogging feilet.")
                except Exception as e:
                    st.error("Innlogging feilet.")
        with tab_signup:
            email_s = st.text_input("E-post", key="sb_reg_email")
            pwd_s = st.text_input("Passord", type="password", key="sb_reg_pwd")
            if st.button("Registrer", key="sb_reg_btn"):
                try:
                    sb = get_supabase_client()
                    if sb:
                        sb.auth.sign_up({"email": email_s, "password": pwd_s})
                        st.success("Registrert. Sjekk e-post for verifisering.")
                except Exception:
                    st.error("Registrering feilet.")

def load_prefs_supabase(user_id: str) -> dict:
    sb = get_supabase_client()
    if not sb:
        return {}
    try:
        res = sb.table("user_preferences").select("manual_slots,manual_roles,manual_duties").eq("user_id", user_id).limit(1).execute()
        data = (res.data or [])
        return data[0] if data else {}
    except Exception:
        return {}

def save_prefs_supabase(user_id: str, slots: List[str], roles: List[str], duties: List[str]) -> None:
    sb = get_supabase_client()
    if not sb:
        return
    payload = {
        "user_id": user_id,
        "manual_slots": slots,
        "manual_roles": roles,
        "manual_duties": duties,
    }
    try:
        sb.table("user_preferences").upsert(payload, on_conflict="user_id").execute()
    except Exception:
        pass


CAT_TO_YAML_KEY: Dict[str, str] = {
    "GK": "gk_families",
    "DC": "cd_families",
    "FB": "fb_families",
    "DM": "dm_families",
    "MC": "m_families",
    "Wide": "winger_families",
    "AMC": "amc_families",
    "ST": "st_families",
}


def get_roles_for_category(cat: str) -> Dict[str, Dict[str, float]]:
    data = load_roles_yaml()
    yaml_key = CAT_TO_YAML_KEY.get(cat)
    if not yaml_key:
        return {}
    fam = data.get(yaml_key, {}) or {}
    # duties for weight deltas
    duty_changes: Dict[str, Dict[str, float]] = {}
    duties_section = data.get("duties", {}) or {}
    for duty_code, duty_meta in duties_section.items():
        wc = (duty_meta or {}).get("weight_changes") or {}
        # normaliser tegn +0.02 til float
        parsed: Dict[str, float] = {}
        for k, v in wc.items():
            try:
                parsed[k] = float(str(v))
            except Exception:
                # håndter "+0.02" uten casting
                try:
                    parsed[k] = float(str(v).replace("+", ""))
                except Exception:
                    pass
        if parsed:
            duty_changes[duty_code] = parsed
    result: Dict[str, Dict[str, float]] = {}
    for role_name, meta in fam.items():
        weights = (meta or {}).get("base_weights") or {}
        converted: Dict[str, float] = {}
        for attr_name, w in weights.items():
            abbr = YAML_ATTR_TO_ABBR.get(attr_name)
            if not abbr:
                # prøv å normalisere nøkkelen fra YAML
                abbr = YAML_ATTR_TO_ABBR.get(_snake(attr_name))
            if abbr:
                try:
                    converted[abbr] = float(w)
                except Exception:
                    pass
        if converted:
            result[role_name] = converted
    return result

DEFAULT_ROLE_FOR_SLOT: Dict[str, str] = {
    "GK": "GK",
    "DCR": "CD", "DC": "CD", "DCL": "CD",
    "DR": "FB", "DL": "FB",
    "DM": "Anchor", "DMR": "Anchor", "DML": "Anchor",
    "MCR": "CM", "MCL": "CM",
    "MR": "Winger", "ML": "Winger", "AMR": "Winger", "AML": "Winger",
    "AMC": "AM",
    "ST": "AF", "ST2": "AF",
}

def get_role_weights_for_slot(slot: str, role_name: str | None, duty_name: str | None = None) -> Dict[str, float]:
    cat = slot_category(slot)
    yaml_roles = get_roles_for_category(cat)
    # base weights
    if role_name and role_name in yaml_roles:
        base_weights = dict(yaml_roles[role_name])
    elif yaml_roles:
        base_weights = dict(next(iter(yaml_roles.values())))
    else:
        base_weights = dict(role_weights(slot))

    # apply duty deltas hvis tilgjengelig
    if duty_name:
        # Normaliser duty til YAML-nøkkel (D, S, A)
        up = str(duty_name).strip().upper()
        if up in {"DEFEND", "DEFENDING"}: dkey = "D"
        elif up in {"SUPPORT"}: dkey = "S"
        elif up in {"ATTACK", "ATTACKING"}: dkey = "A"
        else: dkey = up
        data = load_roles_yaml()
        duties_section = data.get("duties", {}) or {}
        duty_meta = duties_section.get(dkey) or {}
        wc = (duty_meta or {}).get("weight_changes") or {}
        for attr_name, delta in wc.items():
            abbr = YAML_ATTR_TO_ABBR.get(attr_name)
            if not abbr:
                abbr = YAML_ATTR_TO_ABBR.get(_snake(attr_name))
            try:
                d = float(str(delta).replace("+", ""))
            except Exception:
                continue
            if abbr:
                base_weights[abbr] = base_weights.get(abbr, 0.0) + d
    return base_weights


def is_eligible(position_text: str, slot: str) -> bool:
    if not position_text:
        return False
    if slot == "GK":
        return bool(re.search(r"\bGK\b", position_text))
    # GK kan ikke spille ute
    if re.search(r"\bGK\b", position_text) and slot != "GK":
        return False
    if slot in {"DCR","DC","DCL"}:
        return bool(re.search(r"\bD \(C\)", position_text))
    if slot == "DR":
        return bool(re.search(r"(D|WB) \(R\)|D/WB \(R\)|D/AM \(R\)", position_text))
    if slot == "DL":
        return bool(re.search(r"(D|WB) \(L\)|D/WB \(L\)|D/AM \(L\)", position_text))
    if slot in {"DM","DMR","DML"}:
        return bool(re.search(r"\bDM\b", position_text))
    if slot in {"MCR","MCL","MR","ML"}:
        return bool(re.search(r"\bM \((C|R|L)\)", position_text))
    if slot in {"AMC","AMR","AML"}:
        return bool(re.search(r"\bAM \((C|R|L)\)", position_text))
    if slot in {"ST","ST2"}:
        return bool(re.search(r"\bST \(C\)", position_text))
    return False


def score_for_slot(attributes: Dict[str, int], slot: str, role_name: str | None = None, duty_name: str | None = None) -> float:
    weights = get_role_weights_for_slot(slot, role_name, duty_name)
    total_weight = 0.0
    weighted_sum = 0.0
    for key, weight in weights.items():
        value = float(attributes.get(key, 0))
        weighted_sum += weight * value
        total_weight += weight
    base = (weighted_sum / total_weight) if total_weight > 0 else 0.0
    return base


def compute_foot_bonus(player: Dict, slot: str, role_name: str | None) -> float:
    data = load_roles_yaml()
    cat = slot_category(slot)
    yaml_key = CAT_TO_YAML_KEY.get(cat)
    fam = (data.get(yaml_key, {}) or {})
    role_meta = fam.get(role_name or "", {}) if role_name else {}
    foot_pref = (role_meta or {}).get("foot_pref")
    foot_bonus_max = float((role_meta or {}).get("foot_bonus_max") or 0.0)
    # Finn side for slot
    if slot.endswith("L"):
        side = "L"
    elif slot.endswith("R"):
        side = "R"
    else:
        side = "C"
    if not foot_pref or side == "C" or foot_bonus_max <= 0:
        return 0.0
    left = float(player.get("left_foot", 0.0))
    right = float(player.get("right_foot", 0.0))
    if foot_pref == "same":
        target_strength = left if side == "L" else right
    elif foot_pref == "opposite":
        target_strength = right if side == "L" else left
    else:
        return 0.0
    # Normaliser antatt skala 0.0–2.0
    norm = max(0.0, min(1.0, target_strength / 2.0))
    return foot_bonus_max * norm


def score_for_player(player: Dict, slot: str, role_name: str | None = None, duty_name: str | None = None) -> float:
    attributes = player.get("attributes", {})
    base = score_for_slot(attributes, slot, role_name, duty_name)
    bonus = compute_foot_bonus(player, slot, role_name)
    return base * (1.0 + bonus)


def pick_starting_xi(players: List[Dict], formation_id: str, slot_to_role: Dict[str, str], slot_to_duty: Dict[str, str]) -> Tuple[List[Dict], set]:
    slots = FORMATIONS.get(formation_id, FORMATIONS["433dm"])
    assignments: List[Dict] = []
    used_names: set = set()
    for slot in slots:
        best_player = None
        best_score = -1.0
        for p in players:
            if p["name"] in used_names:
                continue
            if not is_eligible(p["position"], slot):
                continue
            s = score_for_player(p, slot, slot_to_role.get(slot), slot_to_duty.get(slot))
            if s > best_score:
                best_score = s
                best_player = p
        assignments.append({"slot": slot, "player": best_player, "score": max(best_score, 0.0)})
        if best_player is not None:
            used_names.add(best_player["name"])
    return assignments, used_names


def pick_bench(players: List[Dict], used_names: set, formation_id: str, bench_size: int, slot_to_role: Dict[str, str], slot_to_duty: Dict[str, str]) -> List[Dict]:
    if bench_size <= 0:
        return []
    slots = FORMATIONS.get(formation_id, FORMATIONS["433dm"])
    candidates = [p for p in players if p["name"] not in used_names]
    bench: List[Dict] = []

    # Finn beste GK først
    gks = [p for p in candidates if re.search(r"\bGK\b", p["position"]) ]
    if gks:
        gk_best = max(gks, key=lambda p: score_for_player(p, "GK", slot_to_role.get("GK"), slot_to_duty.get("GK")))
        bench.append({"role": "GK", "player": gk_best, "score": score_for_player(gk_best, "GK", slot_to_role.get("GK"), slot_to_duty.get("GK"))})

    def coverage_score(p: Dict) -> float:
        max_score = 0.0
        cover = 0
        for slot in slots:
            if is_eligible(p["position"], slot):
                cover += 1
                s = score_for_player(p, slot, slot_to_role.get(slot), slot_to_duty.get(slot))
                if s > max_score:
                    max_score = s
        return max_score + 0.1 * cover

    remaining = [p for p in candidates if all(b["player"]["name"] != p["name"] for b in bench)]
    remaining.sort(key=coverage_score, reverse=True)

    for p in remaining:
        if len(bench) >= bench_size:
            break
        if re.search(r"\bGK\b", p["position"]) and any(b["role"] == "GK" for b in bench):
            continue
        bench.append({"role": "ANY", "player": p, "score": coverage_score(p)})

    return bench[:bench_size]


def compute_depth(players: List[Dict], formation_id: str, slot_to_role: Dict[str, str], slot_to_duty: Dict[str, str]) -> pd.DataFrame:
    slots = FORMATIONS.get(formation_id, FORMATIONS["433dm"])
    kinds = list(dict.fromkeys([re.sub(r"\d+$", "", s) for s in slots]))
    rows = []
    # velg rolle/duty for hver kind basert på første forekomst i slots
    kind_to_role: Dict[str, str] = {}
    kind_to_duty: Dict[str, str] = {}
    for slot in slots:
        kind = re.sub(r"\d+$", "", slot)
        if kind not in kind_to_role and slot in slot_to_role:
            kind_to_role[kind] = slot_to_role[slot]
        if kind not in kind_to_duty and slot in slot_to_duty:
            kind_to_duty[kind] = slot_to_duty[slot]
    for kind in kinds:
        eligibility_kind = "DC" if kind == "DC" else kind
        scoring_kind = "DCR" if kind == "DC" else kind
        eligible = [p for p in players if is_eligible(p["position"], eligibility_kind)]
        role_for_kind = kind_to_role.get(kind)
        duty_for_kind = kind_to_duty.get(kind)
        scored = sorted(
            (
                {
                    "name": p["name"],
                    "score": score_for_player(p, scoring_kind, role_for_kind, duty_for_kind),
                }
                for p in eligible
            ), key=lambda x: x["score"], reverse=True
        )
        top3 = scored[:3]
        avg_top3 = sum(x["score"] for x in top3) / len(top3) if top3 else 0.0
        top_str = ", ".join(f"{x['name']} ({x['score']:.2f})" for x in top3)
        rows.append({
            "Posisjon": kind,
            "Valgt rolle": role_for_kind or "(standard)",
            "Antall": len(eligible),
            "Snitt top3": round(avg_top3, 2),
            "Topp": top_str,
        })
    return pd.DataFrame(rows)


def _normalize_manual_slot(slot: str, occurrence_map: Dict[str, int]) -> str:
    s = slot.strip().upper()
    # Normaliser generiske til konkrete
    if s == "MC":
        s = "MCR"
    if s == "AM":
        s = "AMC"
    # Håndter ST duplikat som ST2
    cnt = occurrence_map.get(s, 0) + 1
    occurrence_map[s] = cnt
    if s == "ST" and cnt >= 2:
        return "ST2"
    return s


def pick_manual_xi(players: List[Dict], manual_slots: List[str], manual_roles: List[str], manual_duties: List[str]) -> Tuple[List[Dict], set]:
    assignments: List[Dict] = []
    used_names: set = set()
    occ: Dict[str, int] = {}
    for i, raw_slot in enumerate(manual_slots[:11]):
        slot = _normalize_manual_slot(str(raw_slot or "").strip(), occ)
        role_name = manual_roles[i] if i < len(manual_roles) else None
        duty_name = manual_duties[i] if i < len(manual_duties) else None
        best_player = None
        best_score = -1.0
        for p in players:
            if p.get("name") in used_names:
                continue
            if not is_eligible(p.get("position", ""), slot):
                continue
            s = score_for_player(p, slot, role_name, duty_name)
            if s > best_score:
                best_score = s
                best_player = p
        assignments.append({"slot": slot, "player": best_player, "score": max(best_score, 0.0), "role": role_name, "duty": duty_name})
        if best_player is not None:
            used_names.add(best_player["name"])
    return assignments, used_names


def pick_bench_manual(
    players: List[Dict],
    used_names: set,
    manual_slots: List[str],
    manual_roles: List[str],
    manual_duties: List[str],
    bench_size: int,
) -> List[Dict]:
    if bench_size <= 0:
        return []
    # Bygg mapping for manuelle slots → (rolle, duty)
    occ: Dict[str, int] = {}
    norm_slots: List[str] = []
    slot_to_role: Dict[str, str] = {}
    slot_to_duty: Dict[str, str] = {}
    for i, raw in enumerate(manual_slots[:11]):
        s = _normalize_manual_slot(str(raw or "").strip(), occ)
        norm_slots.append(s)
        if i < len(manual_roles) and manual_roles[i]:
            slot_to_role[s] = manual_roles[i]
        if i < len(manual_duties) and manual_duties[i]:
            slot_to_duty[s] = manual_duties[i]

    candidates = [p for p in players if p.get("name") not in used_names]
    bench: List[Dict] = []

    # Prioriter beste GK først
    gk_role = slot_to_role.get("GK")
    gk_duty = slot_to_duty.get("GK")
    gks = [p for p in candidates if re.search(r"\bGK\b", p.get("position", ""))]
    if gks:
        gk_best = max(gks, key=lambda p: score_for_player(p, "GK", gk_role, gk_duty))
        bench.append({"role": "GK", "player": gk_best, "score": score_for_player(gk_best, "GK", gk_role, gk_duty)})

    def coverage_score(p: Dict) -> float:
        max_score = 0.0
        cover = 0
        for s in norm_slots:
            if is_eligible(p.get("position", ""), s):
                cover += 1
                role_name = slot_to_role.get(s)
                duty_name = slot_to_duty.get(s)
                sc = score_for_player(p, s, role_name, duty_name)
                if sc > max_score:
                    max_score = sc
        return max_score + 0.1 * cover

    remaining = [p for p in candidates if all(b["player"]["name"] != p.get("name") for b in bench)]
    remaining.sort(key=coverage_score, reverse=True)
    for p in remaining:
        if len(bench) >= bench_size:
            break
        if re.search(r"\bGK\b", p.get("position", "")) and any(b["role"] == "GK" for b in bench):
            continue
        bench.append({"role": "ANY", "player": p, "score": coverage_score(p)})

    return bench[:bench_size]


def compute_depth_manual(
    players: List[Dict],
    manual_slots: List[str],
    manual_roles: List[str],
    manual_duties: List[str],
) -> pd.DataFrame:
    # Bygg unike "kinds" fra manuelle slots
    occ: Dict[str, int] = {}
    norm_slots: List[str] = []
    for raw in manual_slots[:11]:
        s = _normalize_manual_slot(str(raw or "").strip(), occ)
        norm_slots.append(s)

    def kind_of(slot: str) -> str:
        if slot in {"DCL", "DCR", "DC"}:
            return "DC"
        # Strip ST2 -> ST
        base = re.sub(r"\d+$", "", slot)
        return base

    kinds = []
    for s in norm_slots:
        k = kind_of(s)
        if k and k not in kinds:
            kinds.append(k)

    # Rolle/duty per kind fra første forekomst
    role_for_kind: Dict[str, str] = {}
    duty_for_kind: Dict[str, str] = {}
    for i, s in enumerate(norm_slots):
        k = kind_of(s)
        if not k:
            continue
        if k not in role_for_kind and i < len(manual_roles):
            role_for_kind[k] = manual_roles[i]
        if k not in duty_for_kind and i < len(manual_duties):
            duty_for_kind[k] = manual_duties[i]

    rows = []
    for k in kinds:
        eligibility_kind = "DC" if k == "DC" else k
        scoring_kind = "DCR" if k == "DC" else k
        eligible = [p for p in players if is_eligible(p.get("position", ""), eligibility_kind)]
        role_k = role_for_kind.get(k)
        duty_k = duty_for_kind.get(k)
        scored = sorted(
            (
                {
                    "name": p["name"],
                    "score": score_for_player(p, scoring_kind, role_k, duty_k),
                }
                for p in eligible
            ), key=lambda x: x["score"], reverse=True
        )
        top3 = scored[:3]
        avg_top3 = sum(x["score"] for x in top3) / len(top3) if top3 else 0.0
        top_str = ", ".join(f"{x['name']} ({x['score']:.2f})" for x in top3)
        rows.append({
            "Posisjon": k,
            "Valgt rolle": role_k or "(standard)",
            "Antall": len(eligible),
            "Snitt top3": round(avg_top3, 2),
            "Topp": top_str,
        })
    return pd.DataFrame(rows)


def main() -> None:
    st.set_page_config(page_title="FM App - XI, Benk, Dybde", layout="wide")
    st.title("Football Manager – XI, benk og dybde fra HTML")

    col_left, col_right = st.columns([2, 1])
    with col_right:
        st.markdown("**Kilde**: Velg `Untitled.html` (standard) eller last opp en annen HTML.")
        default_path = "Untitled.html"
        uploaded = st.file_uploader("Last opp HTML (valgfritt)", type=["html", "htm"])
        file_bytes = None
        if uploaded is not None:
            file_bytes = uploaded.getvalue()
        else:
            try:
                with open(default_path, "rb") as f:
                    file_bytes = f.read()
            except FileNotFoundError:
                st.error("Fant ikke Untitled.html. Last opp HTML-filen eller plasser den i samme mappe.")
                return

        # Supabase-login (valgfritt)
        supabase_login_ui()

        # Fjernet 'Formasjon', 'Auto XI' og 'Roller per posisjon' etter ønske
        bench_size = st.slider("Benkstørrelse", 0, 12, 7)
        mode = "Blank start (manuell)"

        # (Fjernet 'Roller per posisjon' i manuell modus)
    
    # Hvis vi er utenfor expander-blokken, hent valgene fra session_state
    # Ikke bruk formasjon/roller-per-posisjon i manuell modus
    slot_to_role = {}

    with st.spinner("Parser data..."):
        soup = load_html_file(file_bytes)
        players = parse_players_from_soup(soup)
        if not players:
            st.error("Fant ingen spillere i HTML-tabellen.")
            return

    # Bygg duty-mapping fra session_state (bruk override om satt)
    slot_to_duty: Dict[str, str] = {}
    # Ikke bruk formasjon/roller-per-posisjon i manuell modus
    slot_to_duty = {}

    is_manual = (mode.startswith("Blank"))
    if True:  # alltid manuell modus nå
        # Manual modus – bygg valgene og tilby knapp for generering
        assignments = []
        bench = []
        depth_df = pd.DataFrame()

    with col_left:
        if is_manual:
            st.subheader("Blank XI – velg posisjoner, roller og duty")
            # Sett opp 11 tomme slots som brukeren kan fylle
            default_slots = ["GK","DL","DCL","DCR","DR","DM","MCL","MCR","AML","AMR","ST"]
            # Last preferanser: Supabase per bruker > lokal JSON fallback
            persisted = {}
            uid = get_current_user_id()
            if uid:
                persisted = load_prefs_supabase(uid) or {}
            if not persisted:
                persisted = load_persisted_manual()
            manual_slots: List[str] = st.session_state.get("manual_slots", persisted.get("manual_slots", default_slots))
            manual_roles: List[str] = st.session_state.get("manual_roles", persisted.get("manual_roles", [""]*11))
            manual_duties: List[str] = st.session_state.get("manual_duties", persisted.get("manual_duties", ["support"]*11))
            manual_players: List[str] = st.session_state.get("manual_players", [""]*11)

            for i in range(11):
                c1, c2, c3, c4 = st.columns([1, 2, 2, 3])
                with c1:
                    st.markdown(f"**#{i+1}**")
                with c2:
                    manual_slots[i] = st.selectbox(
                        f"Posisjon {i+1}",
                        ["GK","DL","DCL","DC","DCR","DR","DML","DM","DMR","ML","MCL","MC","MCR","MR","AML","AM","AMC","AMR","ST","ST2"],
                        index=(["GK","DL","DCL","DCR","DR","DM","MCL","MCR","AML","AMR","ST"].index(default_slots[i]) if i < len(default_slots) else 0),
                        key=f"ms_{i}"
                    )
                with c3:
                    cat = slot_category(manual_slots[i])
                    role_opts = list(get_roles_for_category(cat).keys()) or [DEFAULT_ROLE_FOR_SLOT.get(manual_slots[i], "")]
                    manual_roles[i] = st.selectbox(f"Rolle {i+1}", role_opts, index=0 if not manual_roles[i] or manual_roles[i] not in role_opts else role_opts.index(manual_roles[i]), key=f"mr_{i}")
                with c4:
                    manual_duties[i] = st.selectbox(f"Duty {i+1}", ["defend","support","attack"], index=["defend","support","attack"].index(manual_duties[i]) if manual_duties[i] in ["defend","support","attack"] else 1, key=f"md_{i}")

            st.session_state["manual_slots"] = manual_slots
            st.session_state["manual_roles"] = manual_roles
            st.session_state["manual_duties"] = manual_duties
            # Autolagre ved endringer (Supabase hvis innlogget, ellers lokal fil)
            if uid:
                save_prefs_supabase(uid, manual_slots, manual_roles, manual_duties)
            else:
                save_persisted_manual(manual_slots, manual_roles, manual_duties)

            cgen1, cgen2, cgen3 = st.columns([2,2,3])
            with cgen1:
                if st.button("Generer XI fra valg"):
                    man_slots = st.session_state.get("manual_slots", [])
                    man_roles = st.session_state.get("manual_roles", [])
                    man_duties = st.session_state.get("manual_duties", [])
                    gen_assignments, gen_used = pick_manual_xi(players, man_slots, man_roles, man_duties)
                    st.session_state["manual_assignments"] = gen_assignments
                    st.session_state["manual_used"] = gen_used
                    if uid:
                        save_prefs_supabase(uid, man_slots, man_roles, man_duties)
                    else:
                        save_persisted_manual(man_slots, man_roles, man_duties)
            with cgen2:
                if st.button("Tilbakestill XI"):
                    st.session_state.pop("manual_assignments", None)
                    st.session_state.pop("manual_used", None)
            with cgen3:
                if HAS_MADSBALL and st.button("Autofyll MadsBall 4-2-3-1"):
                    target_slots = ["GK","DL","DCL","DCR","DR","DML","DMR","AML","AMC","AMR","ST"]
                    slot_to_role_map = {
                        "GK": ("SK", "support"),
                        "DL": ("WB", "support"),
                        "DR": ("FB", "support"),
                        "DCL": ("CD", "defend"),
                        "DCR": ("CD", "defend"),
                        "DML": ("DLP", "defend"),
                        "DMR": ("DM", "support"),
                        "AML": ("IF", "attack"),
                        "AMC": ("AM", "support"),
                        "AMR": ("W", "attack"),
                        "ST": ("DLF", "support"),
                    }
                    new_roles = []
                    new_duties = []
                    for s in target_slots:
                        r, d = slot_to_role_map.get(s, ("", "support"))
                        new_roles.append(r)
                        new_duties.append(d)
                    st.session_state["manual_slots"] = target_slots
                    st.session_state["manual_roles"] = new_roles
                    st.session_state["manual_duties"] = new_duties
                    # Persist valg
                    if uid:
                        save_prefs_supabase(uid, target_slots, new_roles, new_duties)
                    else:
                        save_persisted_manual(target_slots, new_roles, new_duties)
                    st.rerun()
            # Viser generert XI hvis tilgjengelig
            # Ingen direkte tabell her; vises under Startellever og Benk
        else:
            xs, ys, labels = _ensure_grid_state(assignments)
            st.markdown("#### Rutenett (stabil modus)")
            render_button_grid_ui(xs, ys, labels)
        st.caption(" ")
        st.subheader("Data")
        st.caption("Antall spillere: %d" % len(players))
        if st.checkbox("Vis råposisjoner og navn"):
            df_players = pd.DataFrame([{ "Navn": p["name"], "Posisjoner": p["position"] } for p in players])
            st.dataframe(df_players, use_container_width=True, hide_index=True)

        # MadsBall-seksjon
        st.subheader("MadsBall score (4-2-3-1)")
        if not HAS_MADSBALL:
            st.info("MadsBall-modul ikke tilgjengelig.")
        else:
            # Rollevalg: aliaser + eksplisitte nøkler
            mb_roles_all = sorted(set(list(MB_ROLE_WEIGHTS.keys()) + list(MB_ROLE_ALIASES.keys())))
            sel_role = st.selectbox("Velg MadsBall-rolle", mb_roles_all, index=mb_roles_all.index("RW") if "RW" in mb_roles_all else 0)
            top_n = st.slider("Vis topp N", 1, min(50, len(players)), 10)
            # Map rolle → slot for eligibility
            role_key = MB_ROLE_ALIASES.get(sel_role, sel_role)
            MB_ROLE_TO_SLOT: Dict[str, str] = {
                "GK:SK-S": "GK",
                "RB:FB-S": "DR",
                "RCB:CD-D": "DCR",
                "LCB:CD-C": "DCL",
                "LB:WB-S": "DL",
                "DMR:BWM-S": "DMR",
                "DML:DLP-D": "DML",
                "RW:W-A": "AMR",
                "CAM:AM-S": "AMC",
                "LW:IF-A": "AML",
                "ST:CF-S": "ST",
                "ST:AF-A": "ST",
            }
            slot_for_role = MB_ROLE_TO_SLOT.get(role_key)
            eligible = [p for p in players if (slot_for_role and is_eligible(p.get("position", ""), slot_for_role))]
            scored = [
                {
                    "Spiller": p["name"],
                    "Pos": p.get("position", ""),
                    "Score": mb_score_player(p.get("attributes", {}), sel_role),
                }
                for p in eligible
            ]
            scored.sort(key=lambda x: x["Score"], reverse=True)
            st.dataframe(pd.DataFrame(scored[:top_n]), use_container_width=True, hide_index=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Startellever")
        gen_assignments = st.session_state.get("manual_assignments") if is_manual else None
        if is_manual and gen_assignments:
            df_xi = pd.DataFrame([
                {
                    "Posisjon": (
                        "GK" if a.get("slot") == "GK" else
                        "CD" if a.get("slot") in {"DCR","DC","DCL"} else
                        "FB" if a.get("slot") in {"DR","DL"} else
                        "DM" if a.get("slot") in {"DM","DMR","DML"} else
                        "CM" if a.get("slot") in {"MCR","MCL"} else
                        "W" if a.get("slot") in {"MR","ML","AMR","AML"} else
                        "AMC" if a.get("slot") == "AMC" else
                        "ST" if a.get("slot") in {"ST","ST2"} else a.get("slot")
                    ),
                    "Rolle": a.get("role"),
                    "Duty": a.get("duty"),
                    "Spiller": (a["player"]["name"] if a.get("player") else "—"),
                    "Score": (round(a.get("score", 0.0), 2)),
                } for a in gen_assignments
            ])
            st.dataframe(df_xi, use_container_width=True, hide_index=True)
        elif is_manual:
            st.info("Blank start: velg posisjon, rolle og duty i venstre kolonne, og trykk 'Generer XI fra valg'.")
        else:
            # Vis og la bruker endre valgt rolle pr. posisjon
            df_xi = pd.DataFrame([
                {
                    "Posisjon": (
                        "GK" if a["slot"] == "GK" else
                        "CD" if a["slot"] in {"DCR","DC","DCL"} else
                        "FB" if a["slot"] in {"DR","DL"} else
                        "DM" if a["slot"] in {"DM","DMR","DML"} else
                        "CM" if a["slot"] in {"MCR","MCL"} else
                        "W" if a["slot"] in {"MR","ML","AMR","AML"} else
                        "AMC" if a["slot"] == "AMC" else
                        "ST" if a["slot"] in {"ST","ST2"} else a["slot"]
                    ),
                    "Rolle": slot_to_role.get(a["slot"], DEFAULT_ROLE_FOR_SLOT.get(a["slot"], "")),
                    "Duty": slot_to_duty.get(a["slot"], "support"),
                    "Spiller": (a["player"]["name"] if a["player"] else "—"),
                    "Score": (round(a["score"], 2) if a["player"] else 0.0),
                } for a in assignments
            ])

            st.dataframe(df_xi, use_container_width=True, hide_index=True)

        st.caption("Endre rolle og duty per posisjon:")
        duty_map = {"D": "defend", "S": "support", "A": "attack"}
        data_yaml = load_roles_yaml()
        def _on_change_role(slot: str, formation_id: str) -> None:
            sel = st.session_state.get(f"edit_role_{formation_id}_{slot}")
            if sel:
                st.session_state[f"override_role_{formation_id}_{slot}"] = sel
        def _on_change_duty(slot: str, formation_id: str) -> None:
            sel = st.session_state.get(f"edit_duty_{formation_id}_{slot}")
            if sel:
                st.session_state[f"override_duty_{formation_id}_{slot}"] = sel
        for a in (assignments if not is_manual else []):
            slot = a["slot"]
            cat = slot_category(slot)
            roles_for_cat = list(get_roles_for_category(cat).keys())
            if not roles_for_cat:
                roles_for_cat = [DEFAULT_ROLE_FOR_SLOT.get(slot, "")]
            # Nåværende (effektive) verdier
            override_role_key = f"override_role_{formation_id}_{slot}"
            base_role_key = f"role_{formation_id}_{slot}"
            current_role = st.session_state.get(override_role_key, st.session_state.get(base_role_key, roles_for_cat[0] if roles_for_cat else ""))
            try:
                default_index = roles_for_cat.index(current_role)
            except ValueError:
                default_index = 0
            c1, c2, c3, c4, c5 = st.columns([1,2,2,3,2])
            with c1:
                st.markdown(f"**{slot}**")
            with c2:
                st.selectbox(
                    f"Rolle {slot}", roles_for_cat, index=default_index,
                    key=f"edit_role_{formation_id}_{slot}", on_change=_on_change_role, args=(slot, formation_id))
            # Duty opsjoner basert på (potensielt) valgt rolle
            selected_role_for_opts = st.session_state.get(f"edit_role_{formation_id}_{slot}", current_role)
            yaml_key = CAT_TO_YAML_KEY.get(cat)
            fam = (data_yaml.get(yaml_key, {}) or {})
            role_meta = fam.get(selected_role_for_opts, {}) if selected_role_for_opts else {}
            duties_codes = role_meta.get("eligible_duties", []) or ["D","S","A"]
            duty_opts = [duty_map.get(d, d) for d in duties_codes if d in duty_map]
            if not duty_opts:
                duty_opts = ["defend","support","attack"]
            override_duty_key = f"override_duty_{formation_id}_{slot}"
            base_duty_key = f"duty_{formation_id}_{slot}"
            current_duty = st.session_state.get(override_duty_key, st.session_state.get(base_duty_key, "support"))
            if current_duty not in duty_opts:
                current_duty = duty_opts[0]
            try:
                duty_index = duty_opts.index(current_duty)
            except ValueError:
                duty_index = 0
            with c3:
                st.selectbox(
                    f"Duty {slot}", duty_opts, index=duty_index,
                    key=f"edit_duty_{formation_id}_{slot}", on_change=_on_change_duty, args=(slot, formation_id))
            with c4:
                st.markdown(a["player"]["name"] if a["player"] else "—")
            with c5:
                st.markdown(f"{(round(a['score'],2) if a['player'] else 0.0):.2f}")

    with col2:
        st.subheader("Benk")
        if is_manual:
            gen_assignments = st.session_state.get("manual_assignments")
            if gen_assignments:
                used = {a["player"]["name"] for a in gen_assignments if a.get("player")}
                man_slots = st.session_state.get("manual_slots", [])
                man_roles = st.session_state.get("manual_roles", [])
                man_duties = st.session_state.get("manual_duties", [])
                bench_manual = pick_bench_manual(players, used, man_slots, man_roles, man_duties, bench_size)
                df_bench = pd.DataFrame([
                    {"Type": b["role"], "Spiller": b["player"]["name"], "Score": round(b["score"], 2)} for b in bench_manual
                ])
                st.dataframe(df_bench, use_container_width=True, hide_index=True)
            else:
                st.info("Blank start: benk genereres etter at XI er generert.")
        else:
            df_bench = pd.DataFrame([
                {
                    "Type": b["role"],
                    "Spiller": b["player"]["name"],
                    "Score": round(b["score"], 2),
                } for b in bench
            ])
            st.dataframe(df_bench, use_container_width=True, hide_index=True)

    st.subheader("Dybde per posisjon/rolle")
    if True:  # manuell modus
        man_slots = st.session_state.get("manual_slots", [])
        man_roles = st.session_state.get("manual_roles", [])
        man_duties = st.session_state.get("manual_duties", [])
        depth_manual = compute_depth_manual(players, man_slots, man_roles, man_duties)
        st.dataframe(depth_manual, use_container_width=True, hide_index=True)


    # Små metrikker
    valid_scores = [a["score"] for a in assignments if a["player"]]
    if valid_scores:
        st.metric("Snittscore XI", f"{sum(valid_scores)/len(valid_scores):.2f}")

def build_formation_figure(assignments: List[Dict], formation_id: str) -> go.Figure:
    # Skalert til offisielle mål: lengde 105m, bredde 68m
    L = 105.0
    W = 68.0

    slot_to_xy: Dict[str, Tuple[float, float]] = {}
    # Rader per formasjon (fra bunn til topp) – y-koordinater i meter
    if formation_id == "433dm":
        rows = [ ( ["GK"], 5 ), ( ["DL","DCL","DCR","DR"], 20 ), ( ["DM"], 35 ), ( ["MCL","MCR"], 52 ), ( ["AML","AMR"], 75 ), ( ["ST"], 92 ) ]
    elif formation_id == "4231":
        rows = [ ( ["GK"], 5 ), ( ["DL","DCL","DCR","DR"], 20 ), ( ["DML","DMR"], 38 ), ( ["AML","AMC","AMR"], 62 ), ( ["ST"], 92 ) ]
    elif formation_id == "442":
        rows = [ ( ["GK"], 5 ), ( ["DL","DCL","DCR","DR"], 20 ), ( ["ML","MR"], 45 ), ( ["MCL","MCR"], 62 ), ( ["ST","ST2"], 92 ) ]
    else:  # 352
        rows = [ ( ["GK"], 5 ), ( ["DCL","DC","DCR"], 22 ), ( ["DM"], 38 ), ( ["ML","MR"], 60 ), ( ["MCL","MCR"], 70 ), ( ["AMC"], 86 ), ( ["ST"], 98 ) ]

    def spread_x(slots: List[str]) -> List[float]:
        n = len(slots)
        if n == 1:
            return [W/2]
        if n == 2:
            return [W*0.35, W*0.65]
        if n == 3:
            return [W*0.2, W*0.5, W*0.8]
        if n == 4:
            return [W*0.1, W*0.35, W*0.65, W*0.9]
        # fallback: evenly space
        step = W/(n+1)
        return [step*(i+1) for i in range(n)]

    for slot_list, y in rows:
        xs = spread_x(slot_list)
        for s, x in zip(slot_list, xs):
            slot_to_xy[s] = (x, y)

    # Banetegning i skala (68x105), hvite linjer
    fig = go.Figure()
    # Ytre ramme
    fig.add_shape(type="rect", x0=0, y0=0, x1=W, y1=L, line=dict(color="#eaeaea", width=2))
    # Midtlinje
    fig.add_shape(type="line", x0=0, y0=L/2, x1=W, y1=L/2, line=dict(color="#eaeaea", width=2))
    # Midtsirkel
    cc_r = 9.15
    fig.add_shape(type="circle", x0=W/2-cc_r, y0=L/2-cc_r, x1=W/2+cc_r, y1=L/2+cc_r, line=dict(color="#eaeaea", width=2))
    # Straffeområde og femmeter (begge ender)
    pa_w = 40.32
    pa_d = 16.5
    ga_w = 18.32
    ga_d = 5.5
    # Nederst
    fig.add_shape(type="rect", x0=(W-pa_w)/2, y0=0, x1=(W+pa_w)/2, y1=pa_d, line=dict(color="#eaeaea", width=2))
    fig.add_shape(type="rect", x0=(W-ga_w)/2, y0=0, x1=(W+ga_w)/2, y1=ga_d, line=dict(color="#eaeaea", width=2))
    # Øverst
    fig.add_shape(type="rect", x0=(W-pa_w)/2, y0=L-pa_d, x1=(W+pa_w)/2, y1=L, line=dict(color="#eaeaea", width=2))
    fig.add_shape(type="rect", x0=(W-ga_w)/2, y0=L-ga_d, x1=(W+ga_w)/2, y1=L, line=dict(color="#eaeaea", width=2))
    # Straffemerker
    def dot(x, y):
        fig.add_shape(type="circle", x0=x-0.2, y0=y-0.2, x1=x+0.2, y1=y+0.2, fillcolor="#eaeaea", line=dict(color="#eaeaea"))
    dot(W/2, 11)
    dot(W/2, L-11)
    # D'er (straffebuer) som scatter-linjer
    def arc_points(cx: float, cy: float, r: float, a0: float, a1: float, step_deg: float = 2.0):
        pts_x, pts_y = [], []
        a = a0
        while a <= a1:
            rad = math.radians(a)
            pts_x.append(cx + r*math.cos(rad))
            pts_y.append(cy + r*math.sin(rad))
            a += step_deg
        return pts_x, pts_y
    # Nederst: bue vendt mot midten, kun delen utenfor 16 (≈37°–143°)
    x_d, y_d = arc_points(W/2, 11, 9.15, 37, 143, 2)
    fig.add_trace(go.Scatter(x=x_d, y=y_d, mode="lines", line=dict(color="#eaeaea", width=2), hoverinfo="skip"))
    # Øverst: bue vendt mot midten, kun delen utenfor 16 (≈217°–323°)
    x_u, y_u = arc_points(W/2, L-11, 9.15, 217, 323, 2)
    fig.add_trace(go.Scatter(x=x_u, y=y_u, mode="lines", line=dict(color="#eaeaea", width=2), hoverinfo="skip"))
    # Hjørnebuer (radius 1m)
    def corner(cx, cy, start, end):
        x, y = arc_points(cx, cy, 1.0, start, end, 4)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color="#eaeaea", width=2), hoverinfo="skip"))
    corner(0,0,0,90)
    corner(W,0,90,180)
    corner(0,L,270,360)
    corner(W,L,180,270)

    # Spillernoder
    names = []
    xs = []
    ys = []
    texts = []
    # Hjelper: hent etternavn
    particles = {"da","de","del","della","der","van","von","di","la","le","du","dos","das","do","af","ibn","bin","al","el"}
    def last_name(full: str) -> str:
        if not full:
            return "—"
        parts = [p for p in full.strip().replace("  ", " ").split(" ") if p]
        for tok in reversed(parts):
            low = tok.lower().strip("-'")
            if low not in particles and len(low.replace('.', '')) > 1:
                return tok
        return parts[-1]

    for a in assignments:
        slot = a["slot"]
        player = a["player"]
        x, y = slot_to_xy.get(slot, (W/2, 5))
        xs.append(x)
        ys.append(y)
        label = last_name(player["name"]) if player else "—"
        names.append(label)
        texts.append(f"{slot}<br>{label}")

    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="markers+text",
        marker=dict(size=22, color="#3fa34d", line=dict(color="#0b5d1e", width=2)),
        text=names, textposition="top center", textfont=dict(size=12, color="#eaeaea"),
        hovertext=texts, hoverinfo="text"
    ))

    fig.update_xaxes(range=[0,W], showgrid=False, zeroline=False, visible=False)
    fig.update_yaxes(range=[0,L], showgrid=False, zeroline=False, visible=False, scaleanchor="x", scaleratio=1)
    fig.update_layout(height=560, margin=dict(l=0,r=0,t=0,b=0), paper_bgcolor="#0f0f0f", plot_bgcolor="#0f0f0f")
    return fig


def build_slot_grid() -> Tuple[List[float], List[float]]:
    # 1-5-5-5-5-3 rader fra bunn til topp
    L = 105.0
    W = 68.0
    rows_def = [1,5,5,5,5,3]
    # y-koordinater for raders sentre – sentrert rundt midtbanen
    total_rows = len(rows_def)
    span = 50.0  # total høyde dekkes av rutenettet
    start_y = (L/2) - (span/2)
    step = span / (total_rows - 1)
    ys = [start_y + i*step for i in range(total_rows)]
    xs_all: List[float] = []
    ys_all: List[float] = []
    def spread(n: int) -> List[float]:
        if n == 1: return [W/2]
        if n == 3: return [W*0.2, W*0.5, W*0.8]
        if n == 5: return [W*0.1, W*0.3, W*0.5, W*0.7, W*0.9]
        # fallback
        step = W/(n+1)
        return [step*(i+1) for i in range(n)]
    for n, y in zip(rows_def, ys):
        xs = spread(n)
        xs_all.extend(xs)
        ys_all.extend([y]*n)
    return xs_all, ys_all


def get_formation_rows(formation_id: str) -> List[List[str]]:
    # Må matche rad-oppbygning i build_formation_figure
    if formation_id == "433dm":
        return [["GK"], ["DL","DCL","DCR","DR"], ["DM"], ["MCL","MCR"], ["AML","AMR"], ["ST"]]
    if formation_id == "4231":
        return [["GK"], ["DL","DCL","DCR","DR"], ["DML","DMR"], ["AML","AMC","AMR"], ["ST"], []]
    if formation_id == "442":
        return [["GK"], ["DL","DCL","DCR","DR"], ["ML","MR"], ["MCL","MCR"], ["ST","ST2"], []]
    # 352
    return [["GK"], ["DCL","DC","DCR"], ["DM"], ["ML","MR"], ["MCL","MCR"], ["AMC","ST"]]


def center_row(total_slots: int, slots: List[str]) -> List[str]:
    if not slots:
        return [""] * total_slots
    n = len(slots)
    if n >= total_slots:
        return slots[:total_slots]
    pad_left = (total_slots - n) // 2
    pad_right = total_slots - n - pad_left
    return ([""] * pad_left) + slots + ([""] * pad_right)


def _ensure_grid_state(assignments: List[Dict]) -> Tuple[List[float], List[float], List[str]]:
    # Velg 11 første fra assignments som har spiller
    xi = [a for a in assignments if a["player"]][:11]
    labels = [a["player"]["name"] for a in xi]
    xs, ys = build_slot_grid()
    seed = "|".join(labels)
    if st.session_state.get("grid_seed") != seed:
        st.session_state["grid_seed"] = seed
        st.session_state["grid_player_pos"] = list(range(min(11, len(xs))))
        st.session_state["grid_selected_idx"] = None
    return xs, ys, labels


def build_clickable_grid_figure(xs: List[float], ys: List[float], labels: List[str], positions: List[int], selected_idx: int | None) -> go.Figure:
    L = 105.0
    W = 68.0
    fig = go.Figure()
    # Ren bane uten ekstra spor (hjørnebuer/straffebuer)
    fig.add_shape(type="rect", x0=0, y0=0, x1=W, y1=L, line=dict(color="#eaeaea", width=2), layer="below")
    fig.add_shape(type="line", x0=0, y0=L/2, x1=W, y1=L/2, line=dict(color="#eaeaea", width=2), layer="below")
    fig.add_shape(type="circle", x0=W/2-9.15, y0=L/2-9.15, x1=W/2+9.15, y1=L/2+9.15, line=dict(color="#eaeaea", width=2), layer="below")

    # Usynlig bakgrunnsheatmap for å fange klikk overalt (trace 0)
    fig.add_trace(go.Heatmap(x=[0, W], y=[0, L], z=[[0,0],[0,0]], showscale=False, opacity=0.0, hoverinfo="skip", name="bg"))
    # Slots som klikkbare punkter (trace 1)
    fig.add_trace(go.Scatter(
        x=xs,
        y=ys,
        mode="markers",
        marker=dict(size=10, color="#2a2a2a", line=dict(color="#3a3a3a", width=1)),
        hoverinfo="skip",
        name="slots",
    ))

    # Spillere (trace 2)
    px, py, texts, colors = [], [], [], []
    for i, label in enumerate(labels):
        idx = positions[i] if i < len(positions) else i
        idx = max(0, min(idx, len(xs)-1))
        px.append(xs[idx])
        py.append(ys[idx])
        texts.append(label)
        colors.append("#22c55e" if (selected_idx is not None and selected_idx == i) else "#3fa34d")
    fig.add_trace(go.Scatter(
        x=px,
        y=py,
        mode="markers+text",
        marker=dict(size=24, color=colors, line=dict(color="#0b5d1e", width=2)),
        text=[t.split(" ")[-1] if t else "—" for t in texts],
        textposition="top center",
        textfont=dict(size=12, color="#eaeaea"),
        hoverinfo="text",
        name="players",
    ))

    fig.update_xaxes(range=[0, W], visible=False, showgrid=False, zeroline=False)
    fig.update_yaxes(range=[0, L], visible=False, showgrid=False, zeroline=False, scaleanchor="x", scaleratio=1)
    fig.update_layout(
        showlegend=False,
        height=600,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="#0f0f0f",
        plot_bgcolor="#0f0f0f",
        dragmode="zoom",
        clickmode="event+select",
        uirevision="grid",
        transition_duration=0,
        autosize=False,
        hovermode="closest",
    )
    return fig


def _short_label(name: str) -> str:
    if not name:
        return "—"
    parts = [p for p in name.replace("  ", " ").strip().split(" ") if p]
    return parts[-1] if parts else name


def render_button_grid_ui(xs: List[float], ys: List[float], labels: List[str]) -> None:
    # Stabil rutenett-UI uten Plotly. Bruker knapper som slots.
    positions: List[int] = st.session_state.get("grid_player_pos", list(range(min(11, len(xs)))))
    selected_idx = st.session_state.get("grid_selected_idx")
    occupant_by_slot = {positions[i]: i for i in range(len(labels)) if i < len(positions)}
    rows_def = [1,5,5,5,5,3]
    offset = 0
    for count in rows_def:
        cols = st.columns(count, gap="small")
        for j in range(count):
            idx = offset + j
            occ = occupant_by_slot.get(idx)
            label = _short_label(labels[occ]) if occ is not None else "—"
            btn_key = f"slot_btn_{idx}"
            is_selected_target = False
            if occ is not None and selected_idx is not None and occ == selected_idx:
                is_selected_target = True
            clicked = cols[j].button(label if label else "—", key=btn_key)
            if clicked:
                if selected_idx is None:
                    # velg spiller i denne slotten (om noen)
                    if occ is not None:
                        st.session_state["grid_selected_idx"] = occ
                else:
                    # flytt valgt spiller hit (swap hvis opptatt)
                    try:
                        other = positions.index(idx)
                    except ValueError:
                        other = None
                    if other is not None and other != selected_idx:
                        positions[other], positions[selected_idx] = positions[selected_idx], positions[other]
                    else:
                        positions[selected_idx] = idx
                    st.session_state["grid_player_pos"] = positions
                    st.session_state["grid_selected_idx"] = None
        offset += count
    st.markdown(":small_orange_diamond: Velg spiller under, eller klikk på en spiller i rutenettet for å markere den.")
    # Spillerknapper
    player_cols = st.columns(min(11, len(labels)) or 1, gap="small")
    for i, name in enumerate(labels):
        lab = _short_label(name)
        key = f"pick_player_{i}"
        if player_cols[i % len(player_cols)].button(lab, key=key):
            st.session_state["grid_selected_idx"] = i
    # Nullstill valg
    st.button("Tøm valg", key="clear_sel", on_click=lambda: st.session_state.update({"grid_selected_idx": None}))


if __name__ == "__main__":
    main()

