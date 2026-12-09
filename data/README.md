# Dataset Instructions

This project uses **BANKING77**: 13,083 English banking customer queries labelled with 77 intents.

- Dataset page: https://huggingface.co/datasets/PolyAI/banking77
- Original repository: https://github.com/PolyAI-LDN/task-specific-datasets
- Paper: https://arxiv.org/abs/2003.04807
- License: Creative Commons Attribution 4.0 International (CC BY 4.0)

The CSV files are **not** stored in this repository. Follow the license's attribution requirements when you use or redistribute the data.

## Get the data

```bash
banking77 download        # downloads to data/raw/ and verifies SHA-256
banking77 validate-data   # schema, labels, row counts, overlap report
```

To download manually instead, take `train.csv` and `test.csv` from the `banking_data` directory of the PolyAI repository and save them as:

- `data/raw/train.csv` — 10,003 rows, SHA-256 `b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b`
- `data/raw/test.csv` — 3,080 rows, SHA-256 `d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d`

Every pipeline stage refuses files whose checksum differs. See [`docs/data_card.md`](../docs/data_card.md) for statistics and known issues.
