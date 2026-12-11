#!/bin/sh
# Downloads the four public Kaggle datasets used in this project and unzips each into its own folder.
cd "$(dirname "$0")"
for d in deepcontractor/monkeypox-dataset-daily-updated \
         aravindas01/monkeypox-cases-countrywise-data \
         nafin59/monkeypox-skin-lesion-dataset \
         vencerlanz09/monkeypox-tweets; do
  n=${d#*/}
  echo "== $n"
  curl -fL -o "$n.zip" "https://www.kaggle.com/api/v1/datasets/download/$d" || { echo "download failed: $d"; exit 1; }
  mkdir -p "$n" && unzip -q -o "$n.zip" -d "$n"
done
echo "done"
