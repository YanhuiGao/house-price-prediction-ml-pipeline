# Data files

[Raw records](raw/real_estate.csv) contain 24 columns for 1,883 sales from 1993 through 2016. [The supplied PDF](real-estate-data-dictionary.pdf) defines their units. [The input guide](../docs/data_dictionary.md) maps columns to roles. The raw file fingerprint is in [study.json](../reports/study.json). Confirm redistribution rights before publishing.

The application reads six small CSVs in [app](app). Development contains the 1,304 cleaned training rows. Profile summarizes raw fields. Examples supplies three editable records. Comparison holds selection and validation results. Python_metrics and errors support the test summaries and diagnostics. Model fitting never reads these display tables.

The [training preparation script](../src/prepare_sales.py) reads the original file. Keep its order unchanged because the seeded split depends on row order.
