from __future__ import annotations

from typing import Dict
import re

# Bruk eksisterende forkortelser→fulle navn fra role_config for robust normalisering
try:
	from role_config import stat_mapping as ABBR_TO_FULL  # type: ignore
except Exception:
	ABBR_TO_FULL = {}


def _norm_key(s: str) -> str:
	return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _build_abbr_lookup() -> Dict[str, str]:
	lookup: Dict[str, str] = {}
	for abbr, full_name in (ABBR_TO_FULL or {}).items():
		lookup[_norm_key(abbr)] = full_name
		# kjente variasjoner i casing (OtB, TRO etc.)
		lookup[_norm_key(abbr.lower())] = full_name
	# Manuelle aliaser og synonymer
	manual: Dict[str, str] = {
		"otb": "Off The Ball",
		"offtheball": "Off The Ball",
		"rushingout": "Rushing Out",
		"rushingouttendency": "Rushing Out",
		"jumping": "Jumping Reach",
		"longshots": "Long Shots",
		"longthrows": "Long Throws",
		"commandofarea": "Command Of Area",
		"workrate": "Work Rate",
		"oneonones": "One On Ones",
		"1v1": "One On Ones",
	}
	for k, v in manual.items():
		lookup[_norm_key(k)] = v
	return lookup


_ABBR_LOOKUP = _build_abbr_lookup()


# ---- ROLE WEIGHTINGS (0.0–1.0) ----
# MadsBall 4-2-3-1 (vertikal, adaptiv, midtblokk – «Simeone DNA»)
stat_mapping: Dict[str, Dict[str, float]] = {
	# GK: Sweeper Keeper (Support) – hurtig distribusjon, ikke hyper-aggressiv
	"GK:SK-S": {
		"Reflexes": 0.18, "One On Ones": 0.14, "Handling": 0.10, "Aerial Reach": 0.06,
		"Kicking": 0.08, "Throwing": 0.06, "Rushing Out": 0.05, "Communication": 0.04,
		"Anticipation": 0.05, "Positioning": 0.08, "Decisions": 0.08, "Composure": 0.08,
	},

	# RB: Full-Back (Support) – solid først, overlap når mulig
	"RB:FB-S": {
		"Positioning": 0.10, "Tackling": 0.10, "Marking": 0.08,
		"Acceleration": 0.10, "Pace": 0.10, "Stamina": 0.08, "Work Rate": 0.08,
		"Crossing": 0.07, "First Touch": 0.05, "Passing": 0.06,
		"Teamwork": 0.05, "Anticipation": 0.05, "Decisions": 0.08,
	},

	# RCB: Central Defender (Defend) – kriger
	"RCB:CD-D": {
		"Positioning": 0.14, "Tackling": 0.12, "Marking": 0.12,
		"Strength": 0.10, "Jumping Reach": 0.08, "Heading": 0.08,
		"Aggression": 0.07, "Bravery": 0.08, "Anticipation": 0.07, "Concentration": 0.07,
		"Pace": 0.05,
	},

	# LCB: Central Defender (Cover) – fart til å rydde bak
	"LCB:CD-C": {
		"Acceleration": 0.12, "Pace": 0.12, "Positioning": 0.12, "Anticipation": 0.10,
		"Tackling": 0.10, "Marking": 0.08, "Concentration": 0.08,
		"Strength": 0.06, "Jumping Reach": 0.06, "Heading": 0.06, "Composure": 0.10,
	},

	# LB: Wing-Back (Support) – bredde uten hasardiøshet
	"LB:WB-S": {
		"Acceleration": 0.12, "Pace": 0.12, "Stamina": 0.10, "Work Rate": 0.08,
		"Positioning": 0.08, "Tackling": 0.08, "Marking": 0.06,
		"Crossing": 0.10, "Dribbling": 0.07, "First Touch": 0.05,
		"Passing": 0.07, "Decisions": 0.07,
	},

	# DM (R): Ball-Winning Midfielder (Support) – vinn → slå vertikalt
	"DMR:BWM-S": {
		"Aggression": 0.12, "Bravery": 0.10, "Work Rate": 0.10, "Stamina": 0.10,
		"Tackling": 0.14, "Positioning": 0.10, "Anticipation": 0.10,
		"Pace": 0.06, "Acceleration": 0.06, "Passing": 0.06, "Decisions": 0.06,
	},

	# DM (L): Deep-Lying Playmaker (Defend) – første vertikale pasning
	"DML:DLP-D": {
		"Passing": 0.16, "Vision": 0.12, "Decisions": 0.12,
		"First Touch": 0.08, "Technique": 0.08,
		"Positioning": 0.10, "Anticipation": 0.08, "Composure": 0.10,
		"Strength": 0.04, "Balance": 0.04, "Teamwork": 0.08,
	},

	# RW: Winger (Attack) – direkte og nådeløs
	"RW:W-A": {
		"Acceleration": 0.14, "Pace": 0.14, "Dribbling": 0.14,
		"Off The Ball": 0.10, "First Touch": 0.08,
		"Crossing": 0.08, "Technique": 0.08,
		"Composure": 0.06, "Finishing": 0.06, "Decisions": 0.06, "Flair": 0.06,
	},

	# CAM: Attacking Midfielder (Support) – link + sene løp
	"CAM:AM-S": {
		"First Touch": 0.12, "Passing": 0.12, "Vision": 0.12, "Technique": 0.10,
		"Decisions": 0.10, "Off The Ball": 0.10, "Composure": 0.08,
		"Acceleration": 0.06, "Pace": 0.06, "Work Rate": 0.04, "Finishing": 0.10,
	},

	# LW: Inside Forward (Attack) – fart, skjær inn, mål
	"LW:IF-A": {
		"Acceleration": 0.14, "Pace": 0.14, "Dribbling": 0.12,
		"Off The Ball": 0.10, "First Touch": 0.08, "Technique": 0.08,
		"Finishing": 0.10, "Composure": 0.08, "Long Shots": 0.06, "Decisions": 0.10,
	},

	# ST: Complete Forward (Support) – link + avslutte
	"ST:CF-S": {
		"Off The Ball": 0.12, "Finishing": 0.12, "First Touch": 0.10,
		"Pace": 0.10, "Acceleration": 0.08, "Strength": 0.08, "Balance": 0.06,
		"Technique": 0.08, "Passing": 0.08, "Composure": 0.10, "Decisions": 0.08,
	},

	# Alternativ: mer direkte i bakrom
	"ST:AF-A": {
		"Acceleration": 0.14, "Pace": 0.14, "Off The Ball": 0.14,
		"Finishing": 0.12, "Composure": 0.10, "First Touch": 0.10,
		"Anticipation": 0.08, "Strength": 0.06, "Technique": 0.06, "Decisions": 0.06,
	},
}


# ---- ROLE ALIASES ----
role_aliases: Dict[str, str] = {
	"GK": "GK:SK-S",
	"RB": "RB:FB-S",
	"RCB": "RCB:CD-D",
	"LCB": "LCB:CD-C",
	"LB": "LB:WB-S",
	"DMR": "DMR:BWM-S",
	"DML": "DML:DLP-D",
	"RW": "RW:W-A",
	"CAM": "CAM:AM-S",
	"LW": "LW:IF-A",
	"ST": "ST:CF-S",
	"ST:Direct": "ST:AF-A",
}


def _normalize_attrs(attrs: Dict[str, float]) -> Dict[str, float]:
	"""Gjør attrs robuste:
	- Forkortelser (Acc, 1v1, Tro, OtB) → fulle navn
	- Casing/tegnsetting ignoreres
	- Synonymer samles (jumping → Jumping Reach, work_rate → Work Rate, etc.)
	"""
	normed: Dict[str, float] = {}
	for raw_key, value in (attrs or {}).items():
		if raw_key is None:
			continue
		# map abbr til fulle navn ved behov
		abbr_full = _ABBR_LOOKUP.get(_norm_key(str(raw_key)), str(raw_key))
		sig = _norm_key(abbr_full)
		normed[sig] = float(value)
	return normed


def _normalize_weights(weights: Dict[str, float]) -> Dict[str, float]:
	"""Normaliser vektingsnøkler til signaturer for effektiv matching."""
	normed: Dict[str, float] = {}
	for k, w in (weights or {}).items():
		normed[_norm_key(k)] = float(w)
	return normed


# Forhånds-normaliser alle rollevekter for rask scoring
_NORMALIZED_ROLE_WEIGHTS: Dict[str, Dict[str, float]] = {
	role: _normalize_weights(wts) for role, wts in stat_mapping.items()
}


def score_player(attrs: Dict[str, float], role: str) -> float:
	"""Beregn en 0–100 score for en spiller i en gitt rolle (eller alias).

	attrs: mapping av attributter – støtter både fulle navn ("Acceleration") og forkortelser ("Acc", "1v1").
	role: nøkkel i stat_mapping (f.eks. "RW:W-A") eller alias (f.eks. "RW").
	"""
	role_key = role_aliases.get(role, role)
	weights = _NORMALIZED_ROLE_WEIGHTS.get(role_key)
	if not weights:
		raise ValueError(f"Unknown role '{role}'. Available: {list(stat_mapping.keys())}")

	attrs_n = _normalize_attrs(attrs)

	# Vektet sum av (attr/20) * vekt
	raw = 0.0
	max_possible = 0.0
	for sig, w in weights.items():
		val = float(attrs_n.get(sig, 0.0))
		# Hvis attrs var forkortelser, er de allerede normalisert via _ABBR_LOOKUP
		raw += (val / 20.0) * w
		max_possible += 1.0 * w

	role_score = 100.0 * (raw / max_possible if max_possible > 0 else 0.0)

	# Mentalitetstillegg (Simeone-DNA): Determination, Work Rate, Teamwork, Aggression
	det = attrs_n.get(_norm_key("Determination"), 0.0)
	wrk = attrs_n.get(_norm_key("Work Rate"), 0.0)
	tmw = attrs_n.get(_norm_key("Teamwork"), 0.0)
	agg = attrs_n.get(_norm_key("Aggression"), 0.0)
	mentality_raw = (det + wrk + tmw + agg) / 80.0  # 0–1
	mentality_boost = 5.0 * mentality_raw

	# Disiplin-tillegg for bakre femmer
	back_roles = {"GK:SK-S", "RB:FB-S", "RCB:CD-D", "LCB:CD-C", "LB:WB-S"}
	if role_key in back_roles:
		conc = attrs_n.get(_norm_key("Concentration"), 0.0) / 20.0
		posi = attrs_n.get(_norm_key("Positioning"), 0.0) / 20.0
		discipline_boost = 2.5 * (0.5 * conc + 0.5 * posi)
	else:
		discipline_boost = 0.0

	final = max(0.0, min(100.0, role_score + mentality_boost + discipline_boost))
	return round(final, 2)


__all__ = [
	"stat_mapping",
	"role_aliases",
	"score_player",
]
