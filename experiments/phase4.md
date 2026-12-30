# Phase 4 — data acquisition, before training

Backlog: REL-006–009, IN PROGRESS. Reviewed source(s): https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py; https://zenodo.org/records/11471504.

## Plan
Pin published source URI, publisher-checksum and download size ceiling. Verify MD5 against source metadata, record local SHA-256, refuse corrupt existing files and require explicit data-terms confirmation. All datasets stay in ignored local data directories. Official clean NPZ is checked against published MD5 and split counts. The official MedMNIST-C archives can be downloaded and verified but are not yet parsed or benchmarked. Do not mix custom corruptions with published ones.

## Reproduce
Review source terms and original source attribution before confirming:

```bash
python -m medical_reliability.acquire breastmnist --confirm-data-terms
```

If network access fails, download the original file from the provider on your own machine and add `--local-file /path/to/original-file`. Only a matching published checksum will be accepted. For clean MedMNIST, the alternate dataset name is `pneumoniamnist` where applicable.

After verification, the next local pilot command is:
```bash
rel run image --dataset data/breastmnist/breastmnist.npz --sha256 <printed-sha256> --confirm-data-terms --output runs/breast
```

Replace the SHA-256 placeholder with the printed hash if applicable. These are pilot baselines, not clinical validation.

## Verification and adversarial review
Local fixture tests: 14 passed. Real data not acquired in this environment; no measured medical results. At least one official Zenodo request returned HTTP 403. MD5 is only for publisher integrity matching, not cryptographic authenticity; SHA-256 records the local bytes. Official split counts and exact duplicate screening do not establish patient independence. Terms confirmation is an explicit human decision; original dataset sources and attribution requirements still apply. Avoid clinical conclusions, treat unseen labels and external evaluation as separate gates. Complete real-data runs and inspect failures before progressing.

For official corruption archive acquisition: `python -m medical_reliability.acquire breastmnist-c --confirm-data-terms`. The evaluation adapter remains pending.
