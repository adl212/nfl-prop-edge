# Prizepicks Line Edge Model

## Steps to reproduce

### Get Projections
* Go to [the api](https://api.prizepicks.com/projections?league_id=7&per_page=250&single_stat=false) and copy the json data
* Paste it into `league_projections.json`
* Run `projections.py` to generate `projections.csv` with sufficient Prizepick line data

### Run jupyter notebook on Kaggle
* Upload projections.csv to [the Kaggle dataset](https://www.kaggle.com/datasets/adl212/nfl-prizepicks) as a new version
* Open [the notebook](https://www.kaggle.com/code/adl212/nfl-prizepicks-line-edge)
* Hit "check for updates" under the dataset
* Run all the cells

### Extra notes
* `Fantasy score` projections are ignored currently (too many variables)
