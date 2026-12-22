# UCR classification examples

The TSML Archive Maintainers distribute [GunPoint](https://doi.org/10.5281/zenodo.11191244),
[ECG200](https://doi.org/10.5281/zenodo.11186675) and
[ArrowHead](https://doi.org/10.5281/zenodo.11185163) under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

We loaded the original train and test splits using aeon 1.7.0 and converted
them to headerless TSV. Each row starts with a zero-based class ID followed
by the samples in their original order. Training rows come first. No rows
were shuffled, resampled or normalized during conversion.

| File | Training rows | Test rows | Samples | Original labels in ID order |
|---|---:|---:|---:|---|
| GunPoint.tsv | 50 | 150 | 150 | 1, 2 |
| ECG200.tsv | 100 | 100 | 96 | −1, 1 |
| ArrowHead.tsv | 36 | 175 | 251 | 0, 1, 2 |
