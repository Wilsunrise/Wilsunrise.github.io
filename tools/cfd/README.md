# Page `cfd/` : reconstruire

Données (calculs OpenFOAM déjà faits, rien n'est recalculé) : export du dépôt Wilsunrise, branche `live-assets`, dossier `cfd/`.

```sh
python tools/cfd/build_data.py --src CHEMIN/live-assets/cfd --out cfd/data   # numpy
cd tools/cfd && npm ci && npm run build                                      # three.js 0.187.0 → cfd/app.js
```

`cfd/data/car.bin.gz` est dérivé de DrivAerML (N. Ashton et al.), sous licence CC BY-SA 4.0 : maillage et lignes allégés.
`cfd/data/plane.bin.gz` est dérivé du NASA Common Research Model (géométrie publique).
Polices : IBM Plex (SIL OFL 1.1, `cfd/fonts/OFL.txt`).
