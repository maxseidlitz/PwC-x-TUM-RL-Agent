# Plan: KPI „Cost per Unit" einführen

Status: **Entwurf — noch nicht umgesetzt.** Grundlage: Notiz „Integrate KPI Cost per unit /
Could help with analyzing further on the reason why Policy reacts to that / Ordering one
unit more — how much would that cost".

---

## 1. Bewertung: sinnvoll, aber nicht für den genannten Zweck

Kurzfassung: **Ja einbauen — aber die Kennzahl beantwortet nicht die Frage, für die sie in
der Notiz gedacht ist.** Die Notiz vermischt zwei ökonomisch verschiedene Größen:

| | Frage | Größe |
|---|---|---|
| A | „Was kostet mich eine Einheit im Schnitt?" | **Durchschnittskosten** |
| B | „Was kostet eine Einheit *mehr*?" | **Grenzkosten** |

Nur B erklärt das Politikverhalten. A ist eine Vergleichskennzahl.

### 1.1 Der Fallstrick bei A

Innerhalb eines Laufs ist die Nachfrage über alle Policies **konstant** (2.414 Einheiten).
Cost per Unit ist damit `Total Cost / Konstante` — eine reine Umskalierung, die die Policies
**exakt gleich rangiert** wie Total Cost:

| Policy | Total Cost | /Nachfrage | steuerbar/Einheit |
|---|---:|---:|---:|
| PPO Agent | 233.988 | 96,95 | 35,17 |
| Base Stock (90 % SL) | 332.619 | 137,81 | 79,28 |
| Base Stock (99,9 % SL) | 208.353 | 86,32 | 25,50 |
| Forecast Order-up-to | 186.464 | 77,26 | 16,87 |
| Oracle [theoretisch] | 149.485 | 61,93 | 4,24 |

→ Als *zusätzliche Spalte in der Policy-Vergleichstabelle* bringt A keinen neuen
Informationsgehalt. Es verlängert die Tabelle ohne Erkenntnisgewinn.

### 1.2 Wo A echten Wert hat: SKU-übergreifender Vergleich

Hier zahlt es sich aus. Absolute Kosten sind zwischen Produkten unvergleichbar, weil die
Volumina differieren:

| Produkt | Nachfrage | Total Cost | **Total/Einheit** | steuerbar/E | SL |
|---|---:|---:|---:|---:|---:|
| Ice Cream Strawberry | 2.414 | 233.988 | **96,95** | 35,17 | 99,84 % |
| Ice Cream Chocolate | 1.302 | 109.497 | **84,10** | 31,50 | 88,24 % |

Strawberry kostet absolut mehr als das Doppelte — pro Einheit aber nur 15 % mehr. Das ist
die Aussage, die ohne Normierung verloren geht, und der eigentliche Grund für den Einbau.

### 1.3 Was die Frage aus der Notiz wirklich beantwortet (B)

„Ordering one unit more — how much would that cost" ist eine Grenzkostenfrage:

- **Kosten** einer zusätzlichen Einheit: 60 € Bestellkosten + 13 €/Woche Lagerung
- **Nutzen**: verhindert sie einen Stockout, spart sie 2.500 €

Break-even bei ~1 Woche Lagerdauer:

```
60 + 13 = 2.500 × P(verhindert Stockout)
→ P ≈ 2,9 %
```

**Schon bei knapp 3 % Wahrscheinlichkeit lohnt sich die zusätzliche Einheit.** Das ist die
präzise Antwort darauf, warum die Politik so vorsichtig disponiert und ~89 statt 37 Einheiten
Bestand hält — es ist ökonomisch rational, nicht ein Lernfehler.

Diese Logik steckt bereits im Code: `compute_base_stock_baselines()` berechnet
`cost_ratio = lost_sales / (lost_sales + holding)` = **99,48 %** — genau die Baseline
„Base Stock (Cost-Optimal, 99,5 % SL)". Das Newsvendor-Verhältnis *ist* die Grenzkostenantwort.

---

## 2. Definition (Festlegung erforderlich)

Nenner-Varianten, gemessen am selben Lauf:

| Nenner | PPO | BS 90 % | Bewertung |
|---|---:|---:|---|
| Nachfrage (konstant) | 96,95 | 137,81 | **Empfohlen** — policy-unabhängig, robust |
| gelieferte Menge | 97,10 | 141,82 | Ökonomisch auch sinnvoll, aber instabil bei SL→0 |
| bestellte Menge | 94,17 | 141,28 | Verzerrt: wer weniger bestellt, sieht besser aus |

**Empfehlung: Nachfrage als Nenner.** Der Nenner ist damit eine externe Größe, die die
Politik nicht beeinflussen kann — methodisch sauber. Bei „gelieferte Menge" könnte eine
Politik ihre Kennzahl verbessern, indem sie weniger ausliefert.

Zwei Kennzahlen statt einer:

```
Total Cost per Unit       = Gesamtkosten / Gesamtnachfrage
Controllable Cost per Unit = (Lager + Fehlmenge) / Gesamtnachfrage
```

Die zweite ist die diagnostisch wertvollere: Sie blendet die ~60 €/Einheit Beschaffung aus,
die jede Politik zahlt, und zeigt den Dispositionsanteil isoliert (PPO 35,17 € vs.
Heuristik 16,87 € — Faktor 2,1).

---

## 3. Umsetzung

### Schritt 1 — Kernberechnung (`inventory_ppo.py`)
`compute_kpis()` um zwei Felder erweitern: `total_cost_per_unit`, `controllable_cost_per_unit`.
Nachfrage wird dort bereits als `demand` aggregiert. Division gegen 0 absichern.

### Schritt 2 — KPI-Kachel (`ui/app.py`, Current Run)
Eine Metric-Kachel „Cost per Unit" ergänzen. Achtung: Die Zeile hat aktuell schon 5 Spalten
(`k1..k5`); eine sechste macht die Kacheln schmal. Alternative: Zweizeilige Anordnung.

### Schritt 3 — Kostenaufschlüsselungstabelle (`ui/dashboard.py`)
`build_cost_breakdown_df()` um Spalte `€/Einheit (steuerbar)` erweitern. Das ist die
sinnvollste Stelle, weil dort der steuerbare Anteil bereits im Fokus steht.

### Schritt 4 — Compare-Tab (`compute_comparison_kpis`)
**Hier liegt der eigentliche Nutzen** (Abschnitt 1.2): Zeile „Cost per Unit" ergänzen, damit
Läufe unterschiedlicher Produkte vergleichbar werden.

### Bewusst NICHT
Keine zusätzliche Spalte in `build_policy_comparison_df()` — dort wäre sie laut Abschnitt 1.1
eine redundante Umskalierung von Total Cost.

### Optional (Schritt 5) — die eigentliche „Warum"-Antwort
Break-even-Wahrscheinlichkeit aus Abschnitt 1.3 als Caption unter der Kostentabelle
einblenden, z. B.: *„Eine zusätzliche Einheit kostet 73 € und verhindert 2.500 € Fehlmenge —
sie lohnt sich ab 2,9 % Stockout-Wahrscheinlichkeit."* Berechnet sich vollständig aus
vorhandenen Config-Parametern, kein neuer Datenpfad nötig.

---

## 4. Aufwand und Risiko

| | |
|---|---|
| Aufwand | Gering — reine Ableitung aus vorhandenen Aggregaten, keine neue Datenquelle |
| Risiko | Gering — keine Änderung an Env, Reward oder Trainingspfad |
| Altlasten | `runs/*/records.json` enthalten alle nötigen Rohdaten; Kennzahl ist rückwirkend für gespeicherte Läufe berechenbar |
| Testbarkeit | Direkt gegen die Zahlen in Abschnitt 1.1/1.2 verifizierbar |

---

## 5. Offene Entscheidungen

1. **Nenner**: Nachfrage (Empfehlung) oder gelieferte Menge?
2. **Beide Kennzahlen** (Total + steuerbar) oder nur eine?
3. **KPI-Kachel**: sechste Spalte akzeptieren oder auf zwei Zeilen umbrechen?
4. **Schritt 5** (Grenzkosten-Caption) mitnehmen? — beantwortet die Ausgangsfrage der Notiz
   direkter als die Durchschnittskennzahl selbst.
