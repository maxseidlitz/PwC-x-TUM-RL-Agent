# Fix-Plan: Data Leakage & vermeintliches Overfitting

**Stand:** 2026-08-04
**Branch:** `Max-feat_FixDataLeakageXOverfitting`
**Grundlage:** Analyse von `FittingTest.py`, `inventory_ppo.py`, `fitting_tests/2026-08-04_103942/`

---

## Ausgangslage in einem Satz

Der Fitting-Test meldet `VERDICT: OVERFITTING` — das ist ein **False Positive**. Die echten
Probleme sind ein **Feature-Leak im Environment** (der Agent sieht die exakte Zukunft),
eine **als realisierbar deklarierte Oracle-Baseline** und **Trainingsdivergenz ab ~1M Steps**.

### Beweis, dass kein Overfitting vorliegt

Gegen-Test mit einer **festen, nicht lernenden** Base-Stock-Policy auf exakt denselben
Train/Test-Subsets (`split_seed=7`, `final_sample=555`):

| Policy | Train | Test | Gap |
|---|---|---|---|
| PPO nach 5M Steps | 206.903 € | 207.870 € | **+0,47 %** |
| Fixe Base-Stock S=120 | 204.226 € | 206.428 € | **+1,08 %** |
| Fixe Base-Stock S=100 | 299.644 € | 303.228 € | **+1,20 %** |

Eine Policy, die per Definition nicht overfitten *kann*, zeigt den doppelten Gap.
Zweitbeleg aus `learning_curve.csv`: Der Gap liegt bei 250k Steps schon bei 0,45 % und
wächst über 5M Steps nicht. Der Gap ist Rauschen zwischen den beiden Subsets.

### Was stattdessen passiert

`learning_curve.csv`, Seed 42 — **Train- und Testkosten steigen gemeinsam**:

| Steps | Train | Test |
|---|---|---|
| 500k | 184.841 € | 185.584 € |
| 1M | 185.109 € | 185.878 € |
| 3M | 196.125 € | 197.767 € |
| 5M | 206.601 € | 208.069 € |

Das beste Modell liegt bei ~500k–1M Steps. Ab dort wird 12 % Performance weggetrainiert.

---

## Fix 1 — Forecast-Leak im Environment schließen

**Priorität: Kritisch** · Aufwand: M · Risiko: Hoch (alle Zahlen ändern sich)

### Problem

[`inventory_ppo.py:280`](inventory_ppo.py:280)

```python
self.demand_data   = self._demand_scenarios[idx]
self.forecast_data = self._demand_scenarios[idx]   # <-- identisch
```

[`_get_obs`](inventory_ppo.py:284) liefert dem Agenten damit `demand[t] … demand[t+3]`
**exakt** — inklusive der Nachfrage der laufenden Woche, *bevor* er bestellt. Null
Forecast-Fehler. In der Realität existiert diese Beobachtung nicht.

Der Leak ist mit dem CSV-Szenario-Modus entstanden. Der Legacy-Excel-Pfad
([`load_data`](inventory_ppo.py:397)) liest ein **eigenes Forecast-Sheet** und hat das
Problem nicht — dort ist `forecast != demand`.

### Zielzustand

Neuer Parameter `forecast_mode` auf `SingleEchelonEnv` und `TrainingConfig`:

| Modus | Verhalten | Zweck |
|---|---|---|
| `ewma` | Kausale EWMA aus realisierter Historie (α=0.3) | **Neuer Default** |
| `noisy` | `demand * (1 + ε)`, ε wächst mit Horizont | Realistischeres Szenario |
| `perfect` | Heutiges Verhalten | Nur noch als Ablation / Upper Bound |

**Empfehlung `ewma` als Default:** Die vorhandene Funktion
[`_ewma_forecast_series`](inventory_ppo.py:641) ist bereits kausal implementiert und
dokumentiert („no lookahead"). Sie wird von der `ewma_order_up_to`-Baseline genutzt.
Wenn der Agent dieselbe Forecast-Quelle bekommt, ist der Vergleich RL vs. Baseline zum
ersten Mal auf **identischem Informationsstand** — das ist die sauberste Aussage, die
wir gegenüber PwC/TUM treffen können.

### Umsetzung

1. `SingleEchelonEnv.__init__`: Parameter `forecast_mode='ewma'`, `forecast_noise_sigma=0.0`.
2. `reset()` ([Zeile 277-280](inventory_ppo.py:277)): Forecast pro Episode aus dem gezogenen
   Szenario **ableiten** statt zuzuweisen. EWMA einmal pro Szenario vorberechnen und cachen
   (2.778 Szenarien × 64 Wochen — Vorberechnung beim Env-Aufbau, nicht pro Reset).
3. `TrainingConfig`: Feld `forecast_mode: str = 'ewma'` + Kommentar mit Begründung.
4. `run_training_pipeline` ([Zeile 1208](inventory_ppo.py:1208)): durchreichen.
5. `FittingTest.build_env`: durchreichen, CLI-Flag `--forecast-mode`.
6. UI ([`ui/app.py:275`](ui/app.py:275) Umfeld): Selectbox neben „Forecast horizon".
7. `run_future_projection` ([Zeile 994](inventory_ppo.py:994)): Hier ist
   `demand_data=forecast_data=padded` **korrekt** — das ist die echte Zukunftsprognose ohne
   bekannte Realisierung. Nicht anfassen, aber Kommentar ergänzen, damit es nicht als
   derselbe Bug gelesen wird.

### Akzeptanzkriterium

- Ablation `perfect` vs. `ewma` über 5 Seeds; die Kostendifferenz beziffert den
  **Wert perfekter Information** — das ist ein eigenständig verwertbares Ergebnis.
- Erwartung: Kosten unter `ewma` steigen deutlich. Das ist kein Rückschritt, sondern
  die erste ehrliche Zahl.

---

## Fix 2 — Trainingsdivergenz stoppen (Best-Checkpoint + Early Stopping)

**Priorität: Hoch** · Aufwand: S · Risiko: Niedrig

### Problem

Weder [`run_training_pipeline`](inventory_ppo.py:1273) noch
[`run_single_seed`](FittingTest.py:211) haben Early Stopping oder Best-Checkpoint-Logik.
`model.learn(total_timesteps=...)` läuft durch, verwendet wird immer das **letzte** Modell —
nachweislich das schlechteste (siehe Tabelle oben, +12 % gegenüber dem Optimum bei ~500k).

### Umsetzung

1. Callback `BestCostCallback`: evaluiert alle `eval_every` Steps auf einem festen
   Validierungs-Subset, speichert `model.get_parameters()` beim bisherigen Minimum
   der **realen Kosten aus `info['reward']`** (nicht des shaped Rewards).
2. Nach `learn()`: bestes Parameterset zurückladen.
3. Patience-basiertes Early Stopping (z. B. 4 Checkpoints ohne Verbesserung → Abbruch).
   Spart zusätzlich Laufzeit — der aktuelle Test brauchte 10.213 s für 5 Seeds.
4. `TrainingConfig.timesteps`: Default-Empfehlung auf ~1.000.000 senken, sobald der
   Best-Checkpoint greift.

### Root-Cause separat prüfen (nicht Teil dieses Fixes)

Kandidaten für das Divergieren: konstante `ent_coef=0.01` ohne Decay, konstante
Learning Rate ohne Schedule, kein `target_kl`. Als eigenes Experiment nach Fix 1
aufsetzen — mit Best-Checkpoint ist das Symptom entschärft, die Ursache aber offen.

### Akzeptanzkriterium

Finale Testkosten ≤ Minimum der Lernkurve. Kein monotoner Anstieg der Testkosten
über die zweite Trainingshälfte.

---

## Fix 3 — Baseline `forecast_order_up_to` als theoretisch markieren

**Priorität: Hoch** · Aufwand: S · Risiko: Niedrig (Zahlen in Reports verschieben sich)

### Problem

[`inventory_ppo.py:830-832`](inventory_ppo.py:830)

```python
elif spec['kind'] == 'forecast':
    order_rule   = lambda step, pos, fc: _order_up_to_rule(step, pos, fc, lead_time + 1)
    forecast_arr = demand_arr          # <-- perfekte Voraussicht
```

Die Policy bestellt gegen die **echte künftige Nachfrage**, ist aber
[Zeile 813](inventory_ppo.py:813) als `theoretical: False` deklariert. Damit gilt sie als
„realisierbar" und ist in [`FittingTest.py:313-314`](FittingTest.py:313) die Referenz für
das Underfitting-Urteil (184.452 €).

Dieselbe Zeile betrifft auch die Base-Stock-Tiers (`forecast_arr = demand_arr`,
[Zeile 829](inventory_ppo.py:829)) — dort allerdings **folgenlos**, weil die
`order_rule` das `fc`-Argument ignoriert. Nur der Vollständigkeit halber im Code
klarstellen.

### Umsetzung

1. [Zeile 813](inventory_ppo.py:813): `'theoretical': True`.
2. [`BS_THEORETICAL`](inventory_ppo.py:63): auf `{'oracle', 'forecast_order_up_to'}` erweitern
   — sonst rendern alte `runs/*/records.json` über den Fallback in
   [`ui/dashboard.py:130`](ui/dashboard.py:130) weiterhin falsch.
3. Label schärfen: `'Forecast Order-up-to (perfect foresight)'` in
   [`BS_VARIANT_LABELS`](inventory_ppo.py:54).
4. Base-Stock-Zweig: `forecast_arr = demand_arr` → `None` oder Kommentar, dass es
   ungenutzt ist.

### Folge

Die beste **realisierbare** Baseline wird künftig `ewma_order_up_to` oder ein
Base-Stock-Tier. Deren Kosten sind noch nicht gemessen — `excess_vs_baseline_pct`
(aktuell +9,76 %) muss neu erhoben werden und wird sich vermutlich **zugunsten des
Agenten** verschieben.

---

## Fix 4 — Train/Test-Split in die Produktiv-Pipeline

**Priorität: Hoch** · Aufwand: M · Risiko: Mittel (Artefakt-Schema ändert sich)

### Problem

[`run_training_pipeline`](inventory_ppo.py:1209) trainiert auf allen 2.778 Szenarien:

```python
demand_scenarios=demand_arrays,          # Zeile 1209 — alle Szenarien
...
scenario_inputs = [(sc['id'], sc['demand'], week_labels) for sc in csv_scenarios]   # Zeile 1281 — dieselben
```

Alles in `runs/`, im Streamlit-UI und im Excel-Export ist damit **in-sample**. Ein
Split existiert ausschließlich in `FittingTest.py`.

### Umsetzung

1. `TrainingConfig`: Felder `test_fraction: float = 0.2`, `split_seed: int = 7` —
   identische Defaults wie `FittingTest.py`, damit beide Pfade dieselbe Aufteilung
   erzeugen.
2. Split direkt nach dem Laden ([Zeile 1182](inventory_ppo.py:1182)).
3. Training nur auf `train_arrays`.
4. `_project_scenarios` **zweimal** laufen lassen (train/test), beide KPI-Sätze in
   `RunResult` und `records.json` ablegen.
5. UI/Export: Test-KPIs als Headline-Zahl, Train-KPIs sekundär.
6. `test_fraction=0.0` als Opt-out für Deployment-Runs auf voller Datenbasis beibehalten.

### Migration

Alte `runs/*` haben die neuen Felder nicht. `deserialize_base_stock_results`
([Zeile 730](inventory_ppo.py:730)) ist bereits tolerant gebaut — dasselbe Muster für
die neuen KPI-Felder anwenden, damit das Dashboard alte Runs weiter öffnet.

---

## Fix 5 — Overfitting-Kriterium reparieren

**Priorität: Mittel** · Aufwand: S · Risiko: Niedrig

### Problem

[`FittingTest.py:337-338`](FittingTest.py:337)

```python
gap_se  = np.std(gaps_abs, ddof=1) / np.sqrt(len(gaps_abs))
overfit = bool(len(gaps_abs) > 1 and mean_gap > 2 * gap_se)
```

Reiner Signifikanztest ohne Effektgrößen-Schwelle. Bei 5 sehr konsistenten Seeds wird
der SE winzig (±55 € bei 835 € Gap) → **jeder** systematische Offset wird „signifikant".
Gemessen wird die Konsistenz zwischen den Seeds, nicht die Stärke des Effekts.

### Umsetzung

1. **Null-Modell-Kontrolle:** Den Gap einer festen Base-Stock-Policy auf denselben
   Subsets mitberechnen (`_simulate_policy` ist dafür schon da). Das ist der Gap, den
   die Aufteilung selbst erzeugt — gemessen +1,08 % bei S=120.
2. Kriterium umstellen auf: `overfit = (mean_gap > 2*gap_se) AND (gap_pct > null_gap_pct + margin)`.
3. Zusätzliche Mindestschwelle `OVERFIT_MIN_PCT = 2.0`, damit ökonomisch irrelevante
   Gaps nie als Befund durchgehen.
4. **Trendkriterium ergänzen:** Echtes Overfitting zeigt sich als *wachsender* Gap.
   Steigung des Gaps über die Lernkurve regressieren und mitreporten — bei uns ist sie
   flach, das ist die aussagekräftigste Einzelzahl.
5. Null-Gap und Trend in `summary.json` und in die Konsolenausgabe aufnehmen.

---

## Fix 6 — Zeitliches Holdout statt Szenario-Split

**Priorität: Mittel** · Aufwand: L · Risiko: Mittel · **Konzeptentscheidung nötig**

### Problem

2.778 i.i.d.-Ziehungen aus demselben Generator, alle über dieselben 64 Wochen
(`18.2026` … `29.2027`). Kein zeitliches Holdout, kein Distribution-Shift. Ein zufälliger
Szenario-Split misst nur Memorisierung einzelner Rausch-Realisierungen — bei zufälliger
Szenario-Ziehung pro Reset praktisch ausgeschlossen. **Der Test kann strukturell nichts
finden**, unabhängig davon, wie das Kriterium kalibriert ist.

### Optionen

| Option | Was es testet | Aufwand |
|---|---|---|
| **A** Wochen-Split (Woche 1–48 train / 49–64 test) | Saisonale Generalisierung | M |
| **B** Stress-Szenarien (Level-Shift, Volatilitäts-Spike) | Robustheit bei Shift | M |
| **C** Cross-Location (Lissabon train → Basel test) | Transfer über SKU/Standort | L |

**Empfehlung: B**, ggf. kombiniert mit A. Option B beantwortet die Frage, die einen
Praxis-Stakeholder tatsächlich interessiert („was passiert, wenn die Nachfrage anzieht?"),
und braucht keine neue Datenerhebung — nur einen Generator für verschobene Szenarien.

Option A hat eine Falle: 64 Wochen sind ~1,2 Jahre. Ein Split bei Woche 48 legt Test
komplett in eine andere Jahreszeit als Train. Das misst dann Saisonalitäts-Extrapolation,
nicht Generalisierung — muss man bewusst so wollen und sauber benennen.

---

## Fix 7 — Konfig-Drift zwischen Test und Pipeline

**Priorität: Niedrig** · Aufwand: S · Risiko: Niedrig

`FittingTest.py` und `TrainingConfig` driften auseinander:

| Parameter | `FittingTest.py` | `TrainingConfig` |
|---|---|---|
| `order_smoothing_penalty` | `0` ([Zeile 68](FittingTest.py:68)) | `50.0` ([Zeile 124](inventory_ppo.py:124)) |
| `timesteps` | `5_000_000` | `10_000` |
| `gamma`, `gae_lambda`, `clip_range`, `ent_coef` | nicht gesetzt (SB3-Defaults) | explizit gesetzt |

Der letzte Commit (`991964a`) hat `order_smoothing` „for testing purposes" auf 0 gesetzt
und so belassen. **Der Test misst nicht die Konfiguration, die produktiv läuft** —
insbesondere laufen die PPO-Hyperparameter im Test auf SB3-Defaults statt auf euren Werten.

**Umsetzung:** `FittingTest.py` seine Defaults aus `TrainingConfig()` ziehen lassen, nur
`timesteps`/`seeds` eigenständig. Abweichungen dann nur noch explizit per CLI-Flag.

---

## Ergebnisse Phase 1 (gemessen 2026-08-04)

5 Seeds × 5M Steps, identische Konfiguration bis auf `forecast_mode`
(Artefakte: `fitting_tests/2026-08-04_153558` = ewma, `fitting_tests/2026-08-04_171116` = perfect):

| | `ewma` (ehrlich) | `perfect` (Ablation) |
|---|---|---|
| Median held-out | **210.367 €** | 192.828 € |
| Median-Gap | +1,19 % | +0,39 % |
| vs. Baseline (206.309 €) | +2,0 % | −6,5 % |

- **Wert perfekter Information: +9,1 % (Median)**, paarweise pro Seed +1,7 % bis +33,0 %.
  Die alten Zahlen waren also im Schnitt um diese Größenordnung geschönt.
- Ehrliche Referenz-Baseline ist jetzt Base Stock 99.9 % SL mit 206.309 € (vorher
  „Forecast Order-up-to" 184.452 € — als theoretisch reklassifiziert).
- Gap unter `ewma` (+1,19 %) ≈ Null-Modell-Gap der festen Base-Stock-Policy (+1,08 %):
  weiterhin kein Hinweis auf echtes Overfitting. Das formale `OVERFITTING`-Urteil beider
  Läufe ist der bekannte False-Positive des Kriteriums → Fix 5.
- Beide Läufe **ohne** Checkpoint-Auswahl (Fix 2), messen also noch das übertrainierte
  5M-Modell. Erwartung: Mit Fix 2 fällt `ewma` unter die Baseline (Smoke-Test: −3,4 %).

## Status (2026-08-04)

| Fix | Stand |
|---|---|
| 1 Forecast-Leak | ✅ implementiert, gemessen |
| 2 Best-Checkpoint | ✅ implementiert, Smoke-Test |
| 3 Baseline-Flag | ✅ implementiert, gemessen |
| 4 Split in Pipeline | ✅ implementiert, Smoke-Test |
| 5 Overfit-Kriterium | ✅ implementiert, Smoke-Test |
| 6 Stress-Holdout (Option B) | ✅ implementiert — level ±30 %, Volatilität +50 % |
| 7 Konfig-Drift | ✅ implementiert |

Tests: 34 in `tests/` (7 Kausalität, 9 Checkpoint, 10 Split/Kriterium, 8 Stress).

**Schlussmessung abgeschlossen** (`fitting_tests/2026-08-05_074613`, 5 Seeds × 5M, 34 min):

| | Wert |
|---|---|
| Median Held-out | **197.558 €** |
| vs. ehrliche Baseline (206.309 €) | **−4,2 %** |
| Gap | −0,42 % (Null-Modell −0,21 %) |
| Trend | +0,24 pp/1M, Gap durchgehend negativ |
| Seed-Streuung | 5,8 % (vorher 29,1 %) |
| Urteil | `HEALTHY FIT` |

Alle 5 Seeds mit Early Stop zwischen 0,5M und 1,75M. Checkpoint-Auswahl allein bringt
6,1 % gegenüber dem sonst identischen Lauf ohne sie (210.367 € → 197.558 €).
Stress: Level-Shifts gut (agent/ref 0,94 bzw. 1,01), Volatilität +50 % schwach (1,08).

## Reihenfolge

```
Phase 1  (Korrektheit — Zahlen werden ehrlich)
  Fix 3  Baseline-Flag             ~30 min, sofort
  Fix 7  Konfig-Drift              ~30 min, sofort
  Fix 1  Forecast-Leak             Kernstück
  -> Fitting-Test neu, 5 Seeds     (Referenzpunkt auf ehrlicher Basis)

Phase 2  (Performance)
  Fix 2  Best-Checkpoint + Early Stopping
  -> Ablation perfect vs. ewma, 5 Seeds

Phase 3  (Methodik)
  Fix 5  Overfit-Kriterium + Null-Modell
  Fix 4  Split in Produktiv-Pipeline

Phase 4  (nach Konzeptentscheidung)
  Fix 6  Zeitliches / Stress-Holdout
```

Fix 3 und 7 zuerst, weil billig und weil sie die Baseline für alles Weitere korrigieren.
Fix 1 vor Fix 2, weil sich mit ehrlichem Forecast auch das Divergenzverhalten ändern
kann — möglicherweise ist ein Teil der Divergenz eine Folge davon, dass die Policy die
perfekte Information überanpasst.

---

## Offene Entscheidungen — alle getroffen (2026-08-04)

1. **Fix 1 — Default-Forecast-Modus:** `ewma`. ✅
2. **Fix 6 — Holdout-Konzept:** Option B (Stress-Szenarien). ✅
3. **README:** wird nach der Schlussmessung mit den finalen Zahlen neu geschrieben. ⏳
4. **Alte Runs:** die 44 Vor-Fix-Runs liegen in `archive/leaked-runs/` (mit README zur
   Begründung); `runs/` enthält nur noch Nach-Fix-Runs. UI und Excel-Export kennzeichnen
   KPIs jetzt als „Held-out" bzw. „In-sample". ✅

---

## Was sich in den Kennzahlen ändern wird

Nach Phase 1 sind die Zahlen **schlechter, aber erstmals belastbar**:

- Agentenkosten steigen (kein perfekter Forecast mehr).
- Referenz-Baseline wechselt von 184.452 € (`forecast_order_up_to`, geleakt) auf einen
  noch zu messenden EWMA-/Base-Stock-Wert.
- `excess_vs_baseline_pct` (aktuell +9,76 %) verschiebt sich vermutlich zugunsten des
  Agenten, weil die bisherige Referenz unfair stark war.
- Das `OVERFITTING`-Urteil sollte verschwinden.

Das ist gegenüber Stakeholdern aktiv zu kommunizieren: Die bisherigen Zahlen waren
optimistisch verzerrt, die neuen sind vergleichbar.
