# FM App (Python + Streamlit)

Denne appen leser `Untitled.html` (FM-eksport) og beregner:
- Startellever for valgt formasjon
- Benk (inkluderer én keeper og dekning)
- Dybde per rolle (antall + snitt av topp 3)

## Kom i gang

1. Opprett og aktiver et virtuelt miljø (valgfritt):
```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Installer avhengigheter:
```bash
pip install -r requirements.txt
```

3. Start appen:
```bash
streamlit run fm_app.py
```

Appen forsøker å lese `Untitled.html` fra samme mappe. Du kan også laste opp en HTML-fil i UI-et.

## Notater
- Keeper-regel: GKs kan kun spille GK, og utespillere ikke GK.
- Vekter per rolle er fornuftige standarder; si fra om du vil finjustere etter FM-roller (BPD, IF, IW, DLP, etc.).
- Dybde-tabellen viser snitt av topp 3 spillere som kan spille rollen.
