# DL rész: vércukor-trajektória jóslás + MPC-szerű bázisadagolás

1. **Prediktor:** a múlt 1 óra és a **tervezett bázis** alapján megjósolja a valós vércukrot a
   következő **3 órában** (60 lépés × 3 perc). 3 óra, mert a bázisinzulin hatása 2–3 óra múlva jelenik meg.
2. **Policy (következő lépés):** jelölt bázisszorzókat (0 / 0,5 / 1 / 1,5 / 2) végigjósol, és azt választja,
   amelyiknél a görbe a legjobban a 70–180 mg/dL sávban marad. A framework `evaluate.py`-jával fut.

## Mappaszerkezet

Mint egy C# solution: minden mappa egy „projekt” egy felelősséggel; a `scripts/` a belépési pontok
(`Program.cs`), minden más könyvtárkód, amit csak importálni lehet.

```
DL/
├── config.py            közös beállítások: útvonalak, ablakméretek, jellemzők (minden innen olvas)
├── data_pipeline/       adat: szimuláció, betöltés, ablakozás, SplitData, adatjelentés
├── models/              hálók: közös váz (backbone) + kódolók (mlp, cnn, lstm, gru) + registry
├── training/            TrainSettings, Keras tréner, numpy baseline-ok, kísérleti fázisok
├── evaluation/          mérőszámok, RunResult (eredményfájl), összehasonlító táblázat
├── scripts/             parancssori belépési pontok (csak argumentum-feldolgozás + hívás)
├── tests/               unit tesztek (adat-igazítás, bontás, mérőszámok)
├── notebooks/           felfedezés, ábrák (nem része a pipeline-nak)
├── data/                generált adat (gitignore)  ·  results/  eredmény-json-ok (gitben)
└── saved_models/        betanított modellek (gitignore)
```

Szabályok: függőség csak „lefelé” mehet (`scripts → training → models / evaluation → data_pipeline → config`);
a `data_pipeline` és az `evaluation` nem importál Kerast, így numpy-val is futnak és tesztelhetők.
Minden adat típusos `dataclass` (`SplitData`, `TrainSettings`, `EvaluationResult`, `RunResult`), nem laza dict.

## Telepítés

```powershell
pip install -e .           # framework + függőségek (a repó gyökeréből)
pip install keras torch    # DL; előtte --dry-run: ha numpy-t / setuptools-t cserélne, állj meg
python -m pytest -q        # framework tesztek
python -m pytest DL/tests -q   # DL tesztek
```

## Futtatás (a repó gyökeréből)

```powershell
python DL/scripts/generate_data.py          # 10 felnőtt × 100 nap (megszakítható, folytatható)
python DL/scripts/analyze_data.py           # adatjelentés -> DL/data/report_raw.md
python DL/scripts/prepare_data.py           # ablakok -> DL/data/processed/
python DL/scripts/run_baselines.py          # persistence + lineáris
python DL/scripts/train.py --model gru     # egyetlen tanítás, kézi kísérletezéshez
python DL/scripts/optimize.py               # teljes tanítás + optimalizálás, szakaszonként (megszakítható)
python DL/scripts/optimize.py --dry-run     # csak kiírja, mi van még hátra
python DL/scripts/compare_runs.py           # táblázat -> DL/results/summary_val.md
```

## Modellezési terv

**Kimenet:** a teljes 3 órás görbe, célként `(BG_jövő − CGM_most) / 50` (0 = „marad, ahol van”).

**Architektúra** (`models/backbone.py`): csak a múlt kódolója különbözik a modellek között. A tervezett bázis
egy lineáris ágon közvetlenül a kimenetre is megy, különben a háló a bázist figyelmen kívül hagyhatja:
pontos lenne, de adagolásra használhatatlan.

**Mérés** (`evaluation/metrics.py`): RMSE 30/60/120/180 percre (étkezés nélküli ablakokra külön is),
hipó-felismerés az első órában, és **bázishatás** (2× vs 0,5× bázis 3 órára: negatívnak kell lennie).
Választás a val halmazon; a test csak a végén, a kiválasztott modellre.

**Tanítás és optimalizálás** (`training/optimization.py`, futtatás: `scripts/optimize.py`). Minden szakasz
az előző győzteséből indul, egy dolgot változtat, és minden beállítás 3 seeddel fut:

| Szakasz | Mit változtat | Kimenet |
|---|---|---|
| 0 | minden modell 1 epoch, a napok 5%-án, mentés nélkül | elszáll-e valami (pár perc) |
| 1 | MLP, CNN, LSTM, GRU | legjobb modell |
| 2 | alap / Huber loss / hipó-súlyozás / statikus bemenet | legjobb változat |
| 3 | Adam, AdamW, RMSprop, SGD | legjobb optimalizáló |
| 4 | a train napok 5–100%-a | tanulási görbe: elég-e az adat |

Választási szabály: a legkisebb val RMSE 180 percre, de csak azok közül, ahol a bázishatás az ablakok
legalább 90%-ában helyes irányú (a bázist figyelmen kívül hagyó modell adagolásra használhatatlan).
A győztes a `results/best_after_stage_<n>.json`-be kerül (kézzel felülírható), a legutóbbi a
`results/best_settings.json`-be; ebben a `best_run_name` az a modell, amit a policy majd betölt.

**Baseline-ok** (1000 nap, val): persistence 18,5 / 28,1 / 41,1 / 48,1; lineáris 13,4 / 19,4 / 27,6 / 29,9 mg/dL
(30/60/120/180 perc), lineáris hipó recall 0,62, bázishatás −20 mg/dL.

## Adat: döntések

| Döntés | Miért |
|---|---|
| Minden (páciens, nap) saját seed | a régi adatban 100 helyett csak 10 egyedi nap volt |
| Bázis tartása 30 perc – 3 óra | a lassú bázishatás csak így tanulható |
| 20% nyugalmi, 5% leállított, a többi log-egyenletes [1/3, 3] | a policy jelöltjei is ebből jönnek |
| Napok ~50%-án safety layer | a kiértékelés is azzal fut |
| Napok szerinti bontás (70/15/15, páciensenként) | ablakonkénti bontásnál adatszivárgás lenne |
| Csak futás közben is elérhető bemenetek (bolus nincs) | a policy-nek ugyanezt kell látnia |

Kipróbálva és elvetve (lineáris modellel, 3 órás RMSE): COB jellemző −0,2; 2 órás múlt −0,8;
páciens-azonosító −0,9 mg/dL. Korlát: a horizonton belüli jövőbeli étkezést a modell nem láthatja.
