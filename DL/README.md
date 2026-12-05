# DL rész

Vércukor-előrejelzés 3 órára neurális hálóval, és erre épülő bázisinzulin-adagolás (MPC policy) a glucoframe keretrendszerben. A teljes munka a DL_Projekt.ipynb notebookban van, fejezetenként: adat, feltárás, vágás, ablakok, modellek, kiértékelés, policy, eredmény a frameworkön.

## Fájlok

| Fájl | Mi van benne |
|---|---|
| DL_Projekt.ipynb | a saját megoldás: a teljes projekt (futtatás eredményekkel együtt mentve) |
| DL_Cikk_Transformer.ipynb | a konzulens cikkének (Simon és mtsai., IEEE SMC 2025) Transformer modellje a projekt adatán, összevetve a saját megoldással |
| generate_data.py | a tanítóadat generálása a szimulátorral (data/raw) |
| trajectory_net.py | a háló (TrajectoryNet), a notebook és a policy is ezt használja |
| policy.py | az MPC policy a framework evaluate.py-jához |
| output/ | a DL_Projekt.ipynb kimenete: a kiválasztott modell (model.pt), a policy beállításai (model_config.json) és a framework eredménye (framework_results.csv) |
| data/raw/ | a generált napok (gitben nincs, a generate_data.py újra előállítja) |
| data/trainData.csv | a régi tanítóadat, csak az összehasonlításhoz (DL_Projekt.ipynb, 2.3) |

## Telepítés

A repó gyökeréből, a .venv-ben:

```
pip install -e .[dl]
pip install scikit-learn ipykernel
```

A torch-ot csak a `.[dl]` extrán keresztül szabad telepíteni, mert külön telepítve felhúzza a setuptools-t, és a simglucose nem indul el.

## Futtatás

```
python DL/generate_data.py
```

Utána a DL_Projekt.ipynb felülről lefuttatva (kb. 70 perc CPU-n, a tanítás és a framework kiértékelése a hosszú). A DL_Cikk_Transformer.ipynb ezután futtatható (kb. 20 perc), mert az összevetéshez a DL_Projekt által mentett modellt (output/model.pt) használja. Mindkét notebook a DL mappából és a repó gyökeréből is fut.

A policy a framework kiértékelőjével, a notebook nélkül is futtatható (a repó gyökeréből):

```
python -m glucoframe.evaluate DL.policy:policy --name dl --out DL/output/framework_dl.csv
python -m glucoframe.evaluate DL.policy:policy_no_safety --name dl --no-safety --out DL/output/framework_dl_no_safety.csv
```
