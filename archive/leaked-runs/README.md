# Archivierte Runs (vor den Leakage-Fixes vom 2026-08-04)

Alle 44 Runs in diesem Verzeichnis wurden **vor** den Fixes aus
`fix_plan_leakage_overfitting.md` trainiert. Ihre Kennzahlen sind aus zwei Gründen nicht
mit neueren Runs vergleichbar:

1. **Forecast-Leak:** Das Environment übergab dem Agenten die realisierte Nachfrage als
   Forecast (`forecast_data = demand_data`) — der Agent sah die Nachfrage der aktuellen
   und der nächsten 3 Wochen exakt, bevor er bestellte. Gemessener Effekt: im Median
   **+9,1 %** zu optimistische Kosten (Ablation `perfect` vs. `ewma`, 5 Seeds,
   `fitting_tests/2026-08-04_153558` vs. `..._171116`).
2. **In-sample-KPIs:** Trainiert und evaluiert wurde auf denselben 2.778 Szenarien —
   es gab keinen Train/Test-Split in der Pipeline.

Zusätzlich wurde stets das Modell nach dem letzten Trainingsschritt exportiert; die
Lernkurven zeigen, dass das bei 5M Steps ~12 % schlechter ist als das beste Zwischenmodell.

Die Runs bleiben zur Nachvollziehbarkeit erhalten. Für Vergleiche und Reports
ausschließlich Runs aus `runs/` mit `"kpis_are_held_out": true` in der `config.json`
verwenden. (Hinweis: Einige im Code zitierte historische Runs wie `runs/2026-07-25_*`
wurden bereits vor dieser Archivierung gelöscht und liegen auch hier nicht.)
