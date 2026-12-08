# verify_rate.py — verificarea numerică a teoremei generale a ratei (decizia D2)

Verifică pe jocuri de producție liniară generate aleator ce afirmă nota
`needs_budget_solution\paper1\notes\note-general-rate.pdf`.
Un joc de producție liniară e o asociere în care membrii își pun resursele în comun și produc împreună. Comunitățile de energie sunt un caz particular.

| Verificare | Ce testează | Ce ar trebui să vezi |
|---|---|---|
| `lemma` | Formula prin prețuri-umbră (prețurile duale ale programului liniar) a surplusului pivot (Lema 1), comparată cu calculul direct prin programare liniară | diferență sub 1e-8, `OK` |
| `scaling` | Cum scade surplusul pivot Π când comunitatea crește | în cazul degenerat, `sqrt(n)*Pr` aproximativ constant (legea n^(-1/2)); în cazul nedegenerat, `Pr(Pi>0)` = 0 |
| `markets` | Multe piețe separate, cu dezechilibre răspândite, ca orele unei comunități de energie | `n*Pi/V/sqrt(ln n)` rămâne mărginit; poate chiar să scadă, pentru că teorema dă doar o limită superioară |
| `budget` | Bugetul de nevoi F calculat exact, cu toate grupurile, pentru n mic | `F*L - 2*Pi` ≤ 0 (`OK`); la piața „glove”, `E F` aproape de `sqrt(2/(pi n))` |

O piață „glove” e o piață cu două tipuri de membri care contează doar în perechi, aici producători și consumatori de câte o unitate.

## Utilizare

```powershell
cd ""
python tools\verify_rate.py --quick      # aproximativ un minut, pentru o primă probă
python tools\verify_rate.py              # verificarea completă, 5–15 minute
python tools\verify_rate.py scaling      # o singură verificare
```

Rezultatele sunt scrise în `tools\output\verify_rate\`: câte un `.csv` pe verificare și `summary.txt`, pe care i-l trimiți lui the assistant.

## Dependențe

numpy și scipy, deja instalate pentru calibrare.
