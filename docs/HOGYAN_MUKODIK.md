# Hogyan működik a glucoframe

> **A 0.2.0 óta elavult.** Ez az útmutató a 0.1.x-et írja le, ahol a megoldás a **bázist** szabályozza,
> és a keretrendszer adja az étkezési bólust. A 0.2.0 óta alapértelmezésben fordítva van: a megoldás
> **bólust ad egységben (U)**, a keretrendszer pedig a nyugalmi bázist. Az alábbiak `control="basal"`
> beállítással továbbra is érvényesek. Mi változott: [BOLUS_CONTROL.md](BOLUS_CONTROL.md).

Ez a dokumentum elmagyarázza, mit csinál a program, hogyan illeszkednek egymáshoz a részei,
hogyan kell hozzá környezetet létrehozni, és hogyan lehet lépésről lépésre kipróbálni.
A **0.1.1**-es verziót írja le.

English version: [HOW_IT_WORKS.md](HOW_IT_WORKS.md). Rövid használati összefoglaló:
[README.md](../README.md). Tervezési döntések és simglucose-buktatók: [CLAUDE.md](../CLAUDE.md).

**Tartalom**

1. Az ötlet egy bekezdésben
2. Szükséges háttérismeretek
3. A nagy kép
4. Egy lépés részletesen
5. A keretrendszer által betartatott szabályok
6. Mit lát és mit ad vissza egy szabályzó
7. Jutalom és metrikák
8. Hogyan csatlakoznak az egyes megoldások
9. Seedek és reprodukálhatóság
10. Fájlról fájlra
11. A környezet létrehozása
12. Tesztelési útmutató lépésről lépésre
13. Hibaelhárítás

---

## 1. Az ötlet egy bekezdésben

Három csapattag három különböző szabályzót épít egy virtuális, 1-es típusú cukorbeteghez: egy
megerősítéses tanulással (RL) tanított ügynököt, egy neurális hálót és egy nagy nyelvi modellt (LLM).
Ahhoz, hogy igazságosan össze lehessen őket hasonlítani, mindegyiknek pontosan ugyanazokkal a
betegekkel, ugyanazokkal a napokkal, ugyanazokkal az étkezésekkel és ugyanazzal a pontozással kell
szembenéznie. A glucoframe az a réteg, amely ezt garantálja. Egy szabályzó három szimulált percenként
egyetlen kérdésre válaszol — *mennyi bázisinzulin menjen most?* —, minden mást a glucoframe végez:
futtatja a szimulátort, beadja az étkezési inzulint, biztonsági hálót alkalmaz, naplóz, és kiszámolja
a klinikai mutatókat.

## 2. Szükséges háttérismeretek

| Fogalom | Jelentése itt |
|---|---|
| **BG** | A valódi vércukorszint mg/dL-ben. Csak a szimulátor ismeri. Egészséges tartomány: 70–180. |
| **CGM** | A szenzor által mért glükózérték: BG plusz zaj. A szabályzó ezt látja. |
| **Bázis (basal)** | A lassú, folyamatos inzulinadagolás, **U/perc sebességként** megadva. Ezt állítja be a szabályzó. |
| **Bólus (bolus)** | Egyszeri inzulinadag étkezéshez. A keretrendszer automatikusan beadja. |
| **Hipoglikémia** | 70 alatti BG. Gyorsan veszélyessé válik; 54 alatt súlyos. Túl sok inzulin okozza. |
| **Hiperglikémia** | 180 feletti BG. Hosszú távon káros. Túl kevés inzulin okozza. |
| **`basal_ss`** | A beteg *nyugalmi* (steady-state) bázisa: az a sebesség, amely étkezés nélkül szinten tartja a vércukrát. Az `adult#001` betegnél kb. 0,021 U/perc. A glucoframe-ben minden adag ehhez viszonyítva van kifejezve. |
| **IOB** | Insulin on board, azaz aktív inzulin: a már beadott, de még ható inzulin. |
| **Hibrid zárt hurok** | A szabályzó a bázist kezeli; az étkezéseket bejelentik, és külön bólus jár hozzájuk. A kereskedelmi pumpák így működnek, és a glucoframe is. |

Az alatta futó szimulátor a [simglucose](https://github.com/jxx123/simglucose), az UVA/Padova modell
nyílt forráskódú megvalósítása 30 virtuális beteggel (10 gyerek, 10 serdülő, 10 felnőtt).
A glucoframe a felnőtteket használja.

## 3. A nagy kép

```
RL-megoldás ──► gym_env.py   (GlucoEnv: Gymnasium-adapter, folyamaton belül) ──┐
NN-megoldás ──► baseline.py  (tanító CSV)  +  evaluate.py ─────────────────────┤
LLM-megoldás ─► client.py ──HTTP/JSON──► api/main.py (FastAPI) ─────────────────┤
                                                                                ▼
                                  core/   session.py · rewards.py · metrics.py
                                                                                ▼
                                                                           simglucose
```

Három réteg van.

- **Core** (`glucoframe/core/`). Egyetlen osztály, a `SimSession`, valamint a jutalom- és
  metrikafüggvények. Minden szabály, amelynek az összes megoldásnál azonosnak kell lennie, itt él,
  így egyik megoldás sem tudja megkerülni. A core semmit nem importál a felette lévő rétegekből.
- **Adapterek** (`gym_env.py`, `api/main.py`, `client.py`). Csak formát fordítanak: egy [-1, 1]
  közötti számot bázissebességgé, egy Python-szótárat JSON-ná, és így tovább. Adagolási logika
  nincs bennük.
- **Eszközök** (`baseline.py`, `evaluate.py`, `policies.py`). Parancssori programok, amelyek teljes
  epizódokat futtatnak, és CSV-fájlokat írnak.

Bármelyik ajtón jön be egy megoldás, ugyanabban a hívásban végzi: `SimSession.step(basal)`.

## 4. Egy lépés részletesen

Egy `SimSession` egy virtuális beteg egy epizódja (alapértelmezésben 24 óra, éjféltől indulva).
Az idő **3 perces lépésekben** halad, mert a szimulált Dexcom-szenzor ilyen gyakran ad értéket.
Egy nap 480 lépés.

Amikor egy szabályzó meghívja a `session.step(basal)` metódust, sorrendben ez történik:

1. **Bemenet ellenőrzése.** A `basal` lebegőpontos számmá alakul. NaN vagy végtelen esetén
   `ValueError` keletkezik, így a hibás szabályzó hangosan bukik el. A negatív érték 0-ra vágódik,
   ahogy egy valódi pumpánál is.
2. **Elutasítás, ha az epizód véget ért.** Leállás vagy az időkorlát elérése után a `step()`
   `RuntimeError`-t dob, amíg nem hívunk `reset()`-et.
3. **Étkezési bólus kiszámítása.** Ha a `hybrid_bolus` be van kapcsolva, a simglucose basal-bolus
   szabályzója megnézi az *előző* lépést. Ha a beteg evett, a szénhidrátmennyiségből és a beteg
   szénhidrátarányából számolt bólust ad vissza, plusz korrekciót, ha a glükóz 150 felett van.
   Mivel az étkezés 5 g/perc sebességgel, több lépésen át zajlik, a bólus részletekben érkezik,
   egy lépéssel az evés mögött. Ez szándékos.
4. **Biztonsági réteg.** Ha a `safety` be van kapcsolva, a bázis legfeljebb 5 × `basal_ss` lehet,
   és 0-ra áll, ha a CGM 30 perces lineáris előrejelzése 80 mg/dL alá esik (lásd 5. fejezet).
5. **A szimulátor léptetése.** A simglucose 3 percig integrálja a betegmodellt ezzel a bázissal és
   bólussal, majd visszaadja az új CGM-értéket, a valódi BG-t és egy jutalmat.
6. **Könyvelés frissítése.** A `t` lépésszámláló eggyel nő. A CGM-érték és a beadott inzulin
   bekerül a megfelelő előzménylistába.
7. **Naplósor írása**: idő, BG, CGM, elfogyasztott szénhidrát, bázis, bólus, jutalom, kockázat,
   közbelépett-e a biztonsági réteg, és az IOB.
8. **Döntés az epizód végéről.** A `terminated` igaz, ha a BG elhagyta a túlélhető tartományt
   (10 alatt vagy 600 felett). A `truncated` igaz, ha a beállított óraszám letelt.
9. **Visszatérés**: `(megfigyelés, jutalom, terminated, truncated, info)` — ugyanaz az öt érték,
   amit egy Gymnasium-környezet ad vissza.

## 5. A keretrendszer által betartatott szabályok

### Étkezési bólus (hibrid hurok)

A szabályzónak soha nem kell kitalálnia az étkezéseket. A keretrendszer a simglucose szabványos
szabályával ad rájuk bólust. Ezért teljesít jól már a referenciaszabályzó is, amely egyszerűen a
`basal_ss` értéket adja vissza: az automatikus bólussal együtt ez *maga* a klasszikus basal-bolus
terápia. A `hybrid_bolus=False` beállítással kikapcsolható, ha teljesen zárt hurkot akarunk vizsgálni.

### Biztonsági réteg

Alapértelmezésben be van kapcsolva, a `safety=False` kapcsolja ki. Két szabály:

- **Plafon**: a bázis soha nem haladhatja meg az 5 × `basal_ss` értéket.
- **Előrejelző leállítás**: az utolsó két CGM-értékre illesztett egyenest 30 perccel előre
  meghosszabbítjuk, és ha 80 mg/dL alá ér, ebben a lépésben nem megy bázis.

A réteg szándékosan óvatos. Sima nyugalmi bázis mellett is a lépések nagyjából 5%-ában leállít,
főleg akkor, amikor a glükóz étkezés után esik. Ez a baseline-on kb. fél százalékpont
céltartományban töltött időbe kerül, cserébe megfelezi a 70 alatt töltött időt. Ha egy szabályzó
durván túladagol, a különbség nagy (ezt a 6. tesztlépésben magad is látni fogod). A végső
eredményeket a réteggel és nélküle is közöljük, így a réteg nem tudja eltakarni a rossz szabályzót.

### Aktív inzulin (IOB)

Az `iob` egyszerű becslés: minden beadott egység (bázis és bólus) eleinte teljes súllyal számít,
majd 4 óra alatt lineárisan nullára cseng le. Az előzmény nyugalmi bázissal feltöltve indul, ezért
az IOB a nyugalmi szintjéről kezd (`adult#001` esetén kb. 2,5 U), nem nulláról kúszik fel. Ami e
szint felett van, az azt jelenti, hogy többletinzulin hat még.

### Időkorlát és leállás

A simglucose magától soha nem áll meg. A glucoframe adja hozzá az időkorlátot, és lezárja a
sessiont, amikor véget ér, hogy minden eredmény pontosan ugyanazt az időablakot fedje.

### Relatív adagolás

A szimulátor inzulinpumpája 30 U/percig fogad el értéket, ami egy felnőtt bázisának kb. 1400-szorosa.
Tanuló ügynök ezt a tartományt soha nem látja. Az RL-adapter az akciót a `basal_ss` harmada és
háromszorosa közé képezi le, a biztonsági plafon pedig az ötszörösénél van.

## 6. Mit lát és mit ad vissza egy szabályzó

Minden lépés után a szabályzó egy **megfigyelést** kap, egy ötkulcsos szótárat:

| Kulcs | Mértékegység | Jelentés |
|---|---|---|
| `cgm_history` | mg/dL, 20 elemű lista | az utolsó egy óra szenzorértékei, a legrégebbi elöl; a nap elején az első értékkel feltöltve |
| `iob` | U | aktív inzulin |
| `cho` | g | az utolsó lépésben elfogyasztott szénhidrát; ha nem nulla, étkezés zajlik |
| `minute_of_day` | 0–1439 | a szimulált óra |
| `basal_ss` | U/perc | a beteg nyugalmi bázisa |

Visszaad **egyetlen lebegőpontos számot: a bázist U/percben**. Ennyi a teljes szerződés:

```python
def policy(obs: dict) -> float:
    return obs["basal_ss"]
```

Figyelem: a szabályzó soha nem látja a valódi BG-t, csak a zajos CGM-et — ahogy a valóságban is.

## 7. Jutalom és metrikák

Ez két különböző dolog, és könnyű összekeverni.

A **jutalom** (reward) egy szám, amelyet minden lépés visszaad. Csak az RL-ügynök használja,
tanulásra. A **CGM-ből** számolódik. Kétféle van, sessiononként választható:

- `risk_diff` (alapértelmezett): előző kockázat mínusz jelenlegi kockázat. Pozitív, ha a beteg a
  biztonság felé mozdult. Gyengéje: egy napra összegezve nagyjából a *kezdő kockázat − záró
  kockázat* értékre esik össze.
- `tir`: +1 a céltartományban, −1 180 felett, −5 70 alatt.

A **metrikák** alapján ítéljük meg az összes megoldást. A végén számolódnak, a **valódi BG-ből**:

| Metrika | Jelentés | Klinikai cél |
|---|---|---|
| `TIR` | a 70–180 között töltött idő %-a | > 70% |
| `TBR70` | a 70 alatt töltött idő %-a | < 4% |
| `TBR54` | az 54 alatt töltött idő %-a | < 1% |
| `TAR180` | a 180 felett töltött idő %-a | < 25% |
| `TAR250` | a 250 felett töltött idő %-a | |
| `mean_bg` | átlagos glükóz | |
| `CV` | változékonyság, szórás / átlag %-ban | ≤ 36% |
| `LBGI`, `HBGI`, `RI` | alacsony, magas és teljes kockázati index | minél kisebb, annál jobb |

A célértékek a CGM-metrikákról szóló 2019-es nemzetközi konszenzusból származnak.

## 8. Hogyan csatlakoznak az egyes megoldások

### Megerősítéses tanulás — `GlucoEnv`

A `GlucoEnv` szabványos Gymnasium-környezetnek mutatja a sessiont, így a stable-baselines3 tanítani
tud rajta. Ugyanabban a folyamatban fut, mint a core (HTTP nélkül), ezért gyors.

- **Akció**: egy `a` szám a [-1, 1] tartományból, amelyből `bázis = basal_ss × 3^a` lesz.
  A 0 tehát azt jelenti: „a beteg saját bázisa".
- **Megfigyelés**: a szótár 24 lebegőpontos számmá lapítva — a 20 CGM-érték 100-zal osztva, az
  `iob`, a `cho` 10-zel osztva, és a napszak szinuszként és koszinuszként (így a 23:57 és a 00:00
  szomszédok).
- **Minden epizód új nap**: minden `reset()` egy seedet sorsol egy készletből (alapértelmezés:
  0–99), és friss sessiont épít. Enélkül az ügynök egyetlen napot tanulna meg kívülről.
- Az **`as_policy(model)`** a betanított modellt `policy(obs)` alakba csomagolja, hogy a közös
  kiértékelő pontozni tudja.

### Neurális háló — `baseline.py`

A háló nem jutalomból tanul, hanem adatból. A `baseline.py --explore` állítja elő ezt az adatot:
olyan napokat futtat, amelyeken a bázis 30 percenként a `basal_ss` harmada és háromszorosa közötti
véletlen értékre áll, kikapcsolt biztonsági réteggel, és minden lépést CSV-be naplóz. A csapattag
ezen a CSV-n tanít egy glükóz-előrejelzőt, egy adagolási szabállyal `policy(obs)` függvénnyé
csomagolja, majd kiértékeli.

### LLM — a REST API és a `GlucoClient`

Az `api/main.py` HTTP-n keresztül teszi elérhetővé a sessiont: létrehozás, léptetés, metrikák és
előzmény lekérdezése, törlés. A sessionök a szerver memóriájában, egy szótárban élnek, ezért a
szervert egyetlen workerrel kell futtatni. A `GlucoClient` ezeket a hívásokat csomagolja be, így a
csapattag Pythont ír, nem HTTP-t.

### Mindenki — `evaluate.py`

A közös kiértékelő bármilyen `policy(obs)` függvényt lefuttat a rögzített tesztkészleten:
1–10. felnőtt × 100, 101, 102 seed × 24 óra = 30 szimulált nap. Naponként egy metrikasort ír.
A `--decision-every 10` csak 30 percenként kérdezi meg a szabályzót, közben tartja a válaszát —
az LLM-et így kell futtatni.

## 9. Seedek és reprodukálhatóság

Egy session `seed` értéke két dolgot határoz meg: a véletlen étkezési rendet és a szenzorzajt.
Ugyanaz a beteg ugyanazzal a seeddel mindig pontosan ugyanazt a napot adja. Ettől lesz értelmes a
szabályzók összehasonlítása: az eredmény bármilyen eltérése a szabályzóból fakad.

A **100, 101 és 102 seedek a kiértékelőnek vannak fenntartva**. Ezeken tanítani vagy hangolni
ugyanolyan csalás lenne, mint a teszthalmazon tanítani, ezért a `GlucoEnv` és a `baseline.py`
elutasítja őket.

Minden session éjfélkor indul, mert a szimulátor az étkezéseket éjféltől számított percekben ütemezi.

## 10. Fájlról fájlra

| Fájl | Mi van benne |
|---|---|
| `glucoframe/core/session.py` | `SimSession` (a teljes szimulációs ciklus a szabályaival), `run_episode` (egy epizódot futtat egy policyval), és a konstansok: beteglista, biztonsági határok, fenntartott seedek |
| `glucoframe/core/rewards.py` | `tir_reward` és a `REWARDS` szótár |
| `glucoframe/core/metrics.py` | `glucose_metrics(bg)` |
| `glucoframe/gym_env.py` | `GlucoEnv`, `as_policy` |
| `glucoframe/api/main.py` | FastAPI-alkalmazás, a `CreateSession` és `StepRequest` kérésmodellek, nyolc végpont |
| `glucoframe/client.py` | `GlucoClient` |
| `glucoframe/baseline.py` | baseline- és explore-adatgenerátor (CLI) |
| `glucoframe/evaluate.py` | közös kiértékelő (CLI) |
| `glucoframe/policies.py` | referenciaszabályzók: `steady` és `zero` |
| `tests/` | 27 automatikus teszt (ebből 4-hez kell az RL-kiegészítő) |
| `examples/` | kiinduló szkriptek az RL-megoldáshoz: `train_ppo.py`, `ppo_policy.py` |
| `first_sim.py` | nyers simglucose-futtatás glucoframe nélkül, összehasonlításhoz |

---

## 11. A környezet létrehozása

**Python 3.11** kell. Ellenőrzés Windowson: `py -0` (kilistázza a telepített verziókat),
Linuxon/macOS-en: `python3.11 --version`.

### Windows (PowerShell)

A projektmappából futtasd:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .
```

Ha az aktiválást a PowerShell a végrehajtási házirendre (execution policy) hivatkozva letiltja,
futtasd le ezt egyszer ugyanabban az ablakban, majd próbáld újra:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

A prompt ezután `(.venv)`-vel kezdődik. Minden új terminálban újra kell az `Activate.ps1` sor.

### Linux / macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

### Megjegyzések

- A `pip install -e .` *szerkeszthető* módban telepíti a glucoframe-et a függőségeivel együtt.
  A kód módosításai azonnal érvényesülnek, újratelepítés nélkül.
- **Megerősítéses tanuláshoz** a `python -m pip install -e .[rl]` parancsot használd. Ez hozzáadja a
  stable-baselines3-at és a PyTorch-ot (nagy letöltés).
- **Soha ne telepítsd önmagában a stable-baselines3-at vagy a torch-ot.** Az a setuptoolst 80 fölé
  frissíti, és a simglucose nem importálható többé. Mindig a `.[rl]`-en keresztül telepíts.
- **OneDrive**: ezt a projektmappát a OneDrive szinkronizálja, egy `.venv` pedig több tízezer apró
  fájlból áll. Ha a szinkronizálás lelassul, vagy fájlok zárolódnak, hozd létre a környezetet
  máshol, és onnan telepítsd a projektet:

  ```powershell
  py -3.11 -m venv C:\venvs\glucoframe
  C:\venvs\glucoframe\Scripts\Activate.ps1
  python -m pip install -e .
  ```

- VS Code-ban a *Python: Select Interpreter* paranccsal válaszd ki a `.venv`-ben lévő értelmezőt.
- A `.venv/`, `data/` és `results/` szerepel a `.gitignore`-ban, így az alább generált fájlok nem
  kerülnek commitba.

---

## 12. Tesztelési útmutató lépésről lépésre

Sorrendben haladj, aktivált környezettel, a projektmappából. Minden lépésnél szerepel, mit futtass,
és mit kell látnod. A számok Windowson, Python 3.11-gyel lettek mérve, és reprodukálhatók; a futási
idő a gépedtől függ (kb. 9 másodperc egy szimulált nap).

### 1. lépés — Az automatikus tesztek

```powershell
python -m pytest -q
```

**Várt eredmény:** `23 passed, 1 skipped`, kb. 10 másodperc alatt, vagy `27 passed` kb. 25 másodperc alatt, ha a `.[rl]`-t telepítetted. Két figyelmeztetés a végtelen megfigyelési
térről normális.

Ha `ModuleNotFoundError: No module named 'pkg_resources'` hibával elszáll, lásd a 13. fejezetet.

### 2. lépés — A nyers szimulátor, glucoframe nélkül

```powershell
python first_sim.py
```

**Várt eredmény:** egy kis statisztikai táblázat, a végén `TIR %: 88.1`. Ez bizonyítja, hogy maga a
simglucose működik.

### 3. lépés — Egy nap a core-on keresztül

Hozz létre egy `try_it.py` fájlt a projektmappában ezzel a tartalommal:

```python
from glucoframe.core.session import SimSession

s = SimSession("adult#001", seed=0, hours=24)
obs = s.reset()
print("observation keys:", sorted(obs))
print("iob at start:", round(obs["iob"], 2), "| basal_ss:", round(obs["basal_ss"], 4))

done = False
while not done:
    obs, reward, terminated, truncated, info = s.step(obs["basal_ss"])
    done = terminated or truncated

print("steps:", s.t, "| terminated:", terminated, "| truncated:", truncated)
print({k: round(v, 1) for k, v in s.metrics().items()})

log = s.history()
print("log rows:", len(log), "| safety suspends:", int(log.safety_triggered.sum()),
      "| bolus total U:", round(log.bolus.sum(), 1), "| carbs g:", round(log.cho.sum(), 1))
log.to_csv("data_try.csv", index=False)

try:
    s.step(0.02)
except RuntimeError as e:
    print("stepping a finished episode ->", e)
```

```powershell
python try_it.py
```

**Várt eredmény:**

```
observation keys: ['basal_ss', 'cgm_history', 'cho', 'iob', 'minute_of_day']
iob at start: 2.5 | basal_ss: 0.0211
steps: 480 | terminated: False | truncated: True
{'TIR': 96.9, 'TBR70': 0.0, 'TBR54': 0.0, 'TAR180': 3.1, 'TAR250': 0.0, 'mean_bg': 132.3, 'CV': 17.0, 'LBGI': 0.4, 'HBGI': 2.2, 'RI': 2.6}
log rows: 480 | safety suspends: 39 | bolus total U: 29.5 | carbs g: 221.0
stepping a finished episode -> Az epizód véget ért, előbb reset() kell
```

Mit mutat ez: a nap végigfutott mind a 480 lépésen, és az időkorlát miatt ért véget; a keretrendszer
221 g szénhidrátra 29,5 U étkezési bólust adott anélkül, hogy a szabályzó kérte volna; a biztonsági
réteg 39-szer lépett közbe; és egy befejezett sessiont nem lehet tovább léptetni.

Nyisd meg a `data_try.csv` fájlt Excelben vagy VS Code-ban a lépésenkénti naplóért.
**Futtasd le a szkriptet másodszor is**: minden számnak azonosnak kell lennie. Ez a reprodukálhatóság.

### 4. lépés — Más seeddel ugyanaz a nap más nap

A `try_it.py`-ban írd át a `seed=0`-t `seed=1`-re, és futtasd újra.

**Várt eredmény:** más metrikák és más szénhidrát-összeg. Írd vissza, és visszajönnek az eredeti számok.

### 5. lépés — Az érvénytelen bemenet elutasítása

Tedd ezeket a sorokat a `try_it.py` végére, és futtasd:

```python
s.reset()
try:
    s.step(float("nan"))
except ValueError as e:
    print("NaN ->", e)
s.step(-1.0)
print("negative basal was logged as:", s.history().basal.iloc[-1])
try:
    SimSession("adult#099")
except ValueError as e:
    print("unknown patient ->", e)
```

**Várt eredmény:** `ValueError` üzenet a NaN-ra, `negative basal was logged as: 0.0`, és `ValueError`
az ismeretlen betegre.

### 6. lépés — Nézd meg, mit ér a biztonsági réteg

Cseréld le a `try_it.py` tartalmát erre:

```python
from glucoframe.core.session import SimSession

for safety in (True, False):
    s = SimSession("adult#001", seed=0, hours=12, safety=safety)
    obs = s.reset()
    done = False
    while not done:
        obs, _, terminated, truncated, _ = s.step(3 * obs["basal_ss"])   # szándékos túladagolás
        done = terminated or truncated
    log = s.history()
    print("safety", safety, "| time below 70:", round(s.metrics()["TBR70"], 1), "%",
          "| lowest BG:", round(log.bg.min(), 1), "| suspends:", int(log.safety_triggered.sum()))
```

**Várt eredmény:**

```
safety True | time below 70: 8.8 % | lowest BG: 59.1 | suspends: 70
safety False | time below 70: 22.5 % | lowest BG: 36.5 | suspends: 0
```

Az a szabályzó, amely megháromszorozza a bázist, a biztonsági réteg nélkül 36 mg/dL-ig viszi le a
beteget. A réteggel a mélypont jóval enyhébb. Ezért is közöljük az eredményeket mindkét módon.

### 7. lépés — A baseline-adatgenerátor

```powershell
python -m glucoframe.baseline --patients adult#001 --seeds 0 --hours 2 --out data/try.csv
```

**Várt eredmény:** az `adult#001 0 TIR=100.0% TBR70=0.0%` sor, és két új fájl: `data/try.csv`
(40 sor, oszlopok: `time, bg, cgm, cho, basal, bolus, reward, risk, safety_triggered, iob, patient,
seed, controller`) és `data/try_metrics.csv`.

Most az explore mód, amelyen a neurális háló tanul:

```powershell
python -m glucoframe.baseline --explore --patients adult#001 --seeds 0 --hours 6 --out data/try_explore.csv
```

**Várt eredmény:** a `data/try_explore.csv`-ben a `basal` oszlop 10 soronként változik, a
`controller` oszlopban pedig `explore` áll.

És a fenntartott seedek védelme:

```powershell
python -m glucoframe.baseline --seeds 100
```

**Várt eredmény:** elutasítja, a hibaüzenet vége: `... a tesztkészletnek vannak fenntartva (evaluate.py)`.

### 8. lépés — A Gymnasium-környezet

Cseréld le a `try_it.py` tartalmát erre:

```python
from glucoframe.gym_env import GlucoEnv

env = GlucoEnv(seed=0, hours=1)
for _ in range(3):
    vec, info = env.reset()
    print(vec.shape, info)

vec, reward, terminated, truncated, info = env.step(env.action_space.sample())
print("after one step:", vec.shape, "| time:", info["time"])

try:
    GlucoEnv(seed_pool=[100])
except ValueError as e:
    print("reserved seed ->", e)
```

**Várt eredmény:**

```
(24,) {'patient': 'adult#001', 'seed': 85}
(24,) {'patient': 'adult#001', 'seed': 63}
(24,) {'patient': 'adult#001', 'seed': 51}
after one step: (24,) | time: 2026-01-01T00:03:00
reserved seed -> A seed_pool üres, vagy tesztre fenntartott seedet tartalmaz: [100]
```

Három reset, három különböző nap. Futtasd újra, és megint 85, 63, 51 jön, mert a sorsolást a
`seed=0` seedeli.

*Csak ha a `.[rl]`-t telepítetted:* kétperces tanítási füstteszt. Cseréld le a fájlt erre:

```python
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from glucoframe.gym_env import GlucoEnv, as_policy
from glucoframe import evaluate

check_env(GlucoEnv(hours=2))
model = PPO("MlpPolicy", GlucoEnv(seed=0, reward="tir"), n_steps=500, batch_size=100, seed=0, verbose=1)
model.learn(total_timesteps=2000)
print(evaluate.evaluate(as_policy(model), "ppo-smoke", patients=["adult#001"], seeds=[5], hours=6))
```

**Várt eredmény:** az SB3 tanítási táblázatai, hiba nélkül, a végén egy egysoros eredménytáblával.
2000 lépés messze kevés ahhoz, hogy bármit megtanuljon; a lényeg, hogy a teljes folyamat végigfut.

### 9. lépés — A REST API

Indítsd el a szervert, és hagyd futni:

```powershell
uvicorn glucoframe.api.main:app --port 8000 --workers 1
```

**Várt eredmény:** `Uvicorn running on http://127.0.0.1:8000`.

Nyisd meg böngészőben: <http://localhost:8000/docs>. Ez az interaktív Swagger-oldal. Próbáld ki sorban:

1. `GET /health` → **Execute** → `{"status": "ok", "sessions": 0}`.
2. `GET /patients` → egy 30 nevet tartalmazó lista.
3. `POST /sessions` az alapértelmezett törzzsel → másold ki a válaszból a `session_id`-t.
4. `POST /sessions/{session_id}/step` a `{"basal": 0.02}` törzzsel → megfigyelés, jutalom és
   `"truncated": false`.
5. Ugyanez a hívás `{"basal": -1}` törzzsel → **422**-es státusz (validációs hiba).
6. `GET /sessions/{session_id}/metrics` → a metrikaszótár.
7. `DELETE /sessions/{session_id}` → utána a `GET /health` újra `"sessions": 0`-t mutat.

Ezután a Python-kliens. Nyiss egy **második** terminált, aktiváld a környezetet, és cseréld le a
`try_it.py`-t erre:

```python
from glucoframe.client import GlucoClient

client = GlucoClient("http://localhost:8000")
print(len(client.patients()), "patients")
metrics = client.run_episode(lambda obs: obs["basal_ss"], patient="adult#001", seed=0, hours=6)
print({k: round(v, 1) for k, v in metrics.items()})
```

**Várt eredmény:** `30 patients`, majd néhány másodperc múlva
`{'TIR': 100.0, 'TBR70': 0.0, 'TBR54': 0.0, 'TAR180': 0.0, 'TAR250': 0.0, 'mean_bg': 139.3, 'CV': 0.5, 'LBGI': 0.0, 'HBGI': 1.6, 'RI': 1.6}`.

Állítsd le a szervert az első terminálban `Ctrl+C`-vel.

### 10. lépés — A közös kiértékelő a teljes tesztkészleten

Ez az éles futás: 30 szimulált nap. Kb. 5 percig tart.

```powershell
python -m glucoframe.evaluate glucoframe.policies:steady --name baseline --out results/baseline.csv
```

**Várt eredmény:**

```
TIR       94.10
TBR70      0.31
TBR54      0.00
TAR180     5.59
CV        17.41
RI         3.98
```

és a `results/baseline.csv` 30 sorral, betegenként és seedenként eggyel. Ha pontosan ezeket a számokat
kapod, a telepítésed ugyanúgy viselkedik, mint mindenki másé.

Ugyanez a biztonsági réteg nélkül:

```powershell
python -m glucoframe.evaluate glucoframe.policies:steady --name baseline --no-safety --out results/baseline_nosafety.csv
```

**Várt eredmény:** `TIR 94.72`, `TBR70 0.64`, `TBR54 0.00`, `TAR180 4.65`, `CV 18.50`, `RI 4.19`.

### 11. lépés — Takarítás

Töröld a `try_it.py` és a `data_try.csv` fájlt. A `data/` és `results/` mappát a git figyelmen kívül
hagyja; törölheted vagy megtarthatod. Ellenőrizd, hogy nem maradt véletlen változás:

```powershell
git status --short
```

**Várt eredmény:** nincs kimenet, kivéve a szándékosan módosított fájlokat.

### Ellenőrzőlista

- [ ] 1. lépés: minden teszt átmegy (23 + 1 kihagyva, vagy 27 a `.[rl]`-lel)
- [ ] 2. lépés: a nyers szimulátor TIR 88.1-et ad
- [ ] 3. lépés: egy nap TIR 96.9-et ad, kétszer egymás után
- [ ] 4. lépés: más seed más napot ad
- [ ] 5. lépés: a NaN, a negatív bázis és az ismeretlen beteg kezelve van
- [ ] 6. lépés: a biztonsági réteg a 70 alatti időt 22,5%-ról 8,8%-ra csökkenti
- [ ] 7. lépés: a baseline és az explore CSV elkészült; a 100-as seed elutasítva
- [ ] 8. lépés: három reset három különböző napot ad
- [ ] 9. lépés: az API válaszol Swaggerben és a kliensen keresztül
- [ ] 10. lépés: a baseline a tesztkészleten TIR 94.10-et ad

---

## 13. Hibaelhárítás

| Tünet | Ok | Megoldás |
|---|---|---|
| `ModuleNotFoundError: No module named 'pkg_resources'` | 81-es vagy újabb setuptools van telepítve; a simglucose-nak a régebbi kell | `python -m pip install "setuptools<81"` |
| `ModuleNotFoundError: No module named 'glucoframe'` | a környezet nincs aktiválva, vagy kimaradt a telepítés | aktiváld, majd `python -m pip install -e .` |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | PowerShell végrehajtási házirend | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` |
| A `python` a Microsoft Store-t nyitja meg, vagy 3.10-es verziójú | a környezet nincs aktiválva | aktiváld; ellenőrzés: `python --version` (3.11-et kell írnia) |
| `RuntimeError: Az epizód véget ért, előbb reset() kell` | a `step()` az epizód vége után lett meghívva | hívj `reset()`-et, vagy állítsd le a ciklust `terminated or truncated` esetén |
| `ValueError: A bázis nem véges szám` | a szabályzó NaN-t vagy végtelent adott vissza | javítsd a szabályzót; ez az ő hibája |
| `ODE solver failed`, majd összeomlás | szélsőséges bemenet jutott el a szimulátorig | a `SimSession`-ön keresztül nem fordulhat elő; jelezd a beteggel, a seeddel és a bázisértékkel együtt |
| Az API **409**-et ad léptetéskor | a session epizódja véget ért | `POST /sessions/{id}/reset`, vagy hozz létre új sessiont |
| Az API **404**-et ad | ismeretlen session-azonosító, például szerver-újraindítás után (a sessionök memóriában élnek) | hozz létre új sessiont |
| Az API **500**-at ad a `GET /metrics`-re | a metrikákat az első lépés előtt kérték le (ismert hiba, a v0.2-ben javul) | előbb léptess legalább egyet |
| „Address already in use" az uvicorn indításakor | egy másik szerver még fut a 8000-es porton | állítsd le, vagy használd a `--port 8001`-et, és ezt az URL-t add a `GlucoClient`-nek |
| Minden lassú, vagy fájlok zárolódnak | a OneDrive a `.venv`-et szinkronizálja | tedd a környezetet a OneDrive-on kívülre (lásd 11. fejezet) |
