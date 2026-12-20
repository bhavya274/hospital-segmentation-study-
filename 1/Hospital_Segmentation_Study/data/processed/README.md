# Processed large files are not stored in the repo (too large for GitHub's web upload)

Rebuilt by the notebook (about 10 seconds, fixed seed 42):

```bash
cd notebooks
python 00_generate_raw_data.py      # writes opd_visits, admissions, lab_tests, billing, validation labels here
```
Then run `01_Hospital_Segmentation_Analysis.ipynb`, which also rebuilds `data/processed/`.
