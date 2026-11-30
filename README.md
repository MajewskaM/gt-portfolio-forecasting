# gt-portfolio-forecasting

## Etap 2 - model autoregresyjny

```
python -m scripts.step2_autoregressive --all-presets
```

## Etap 3 - kolejne modele

```
python -m scripts.run_model --model ar --synthetic        # szybki test na danych sztucznych
python -m scripts.run_model --model NAZWA --all-presets   # model z pliku src/models/NAZWA.py
python -m scripts.collect_step3                           # wszystkie modele razem + porównanie z AR
```

Nowy model: skopiuj `src/models/ar.py` do `src/models/NAZWA.py` i zmień `name`, `grid` i `make_estimator`.
Wyniki zapisują się w `results/step3/NAZWA/`.
