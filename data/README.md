# EPL dataset

Source: https://www.football-data.co.uk/englandm.php
Fair usage: https://football-data.co.uk/contact.php

For personal academic research, download the six E0 CSV files manually or use the cached downloader once. Do not repeatedly refresh or redistribute raw data. Raw and processed data are gitignored.

```bash
python -m pip install -e ".[dev]"
python scripts/prepare_data.py --download
pytest
```

For manual downloads, save each season as data/raw/E0_2020-21.csv through E0_2025-26.csv, then run the script without --download.
Outputs: matches_all.csv (audited complete matches), train.csv, validation.csv, test.csv, rejected.csv, audit.json.
All splits use a common eligible cohort. Invalid shot/goal counts are recorded, not imputed. Shots on target are optional. The audit records source hashes, match counts, exclusions and unseen teams. No model is fitted.
