#!/usr/bin/env python3
"""
This script compares the tensors between two GGUF models.

Usage:

	podman run --rm -it --network=none --userns=keep-id \
		-v /path/to/models:/data \
		-v "$(pwd)/bin:/srv/bin:ro" \
		--entrypoint= \
		ghcr.io/ggml-org/llama.cpp:full \
		python3 /srv/bin/compare_gguf_tensors.py \
		--model1 Model1 \
		--file1 /data/path/to/model1.gguf \
		--model2 Model2 \
		--file2 /data/path/to/model2.gguf
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import TypedDict

from gguf import GGUFReader

NORMALIZE_FIELDS = {
	# 'input_scale': 'input_global_scale',
	# 'weight': 'weight_packed',
	# 'weight_scale_2': 'weight_global_scale',
}
NORMALIZE_FIELDS |= {v: v for v in NORMALIZE_FIELDS.values()}


class TensorDict(TypedDict):
	type: str
	shape: list[int]


def read_gguf_tensors(path: Path) -> dict[str, TensorDict]:
	r = GGUFReader(path)
	return {t.name: TensorDict(type=t.tensor_type.name, shape=list(t.shape)) for t in r.tensors}


def main() -> int:
	# Parse args.
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument('--model1', required=True, metavar='<name>')
	parser.add_argument('--file1', required=True, metavar='<gguf>')
	parser.add_argument('--model2', required=True, metavar='<name>')
	parser.add_argument('--file2', required=True, metavar='<gguf>')

	args = parser.parse_args()
	model1_name = args.model1
	model2_name = args.model2
	model1_file = Path(args.file1)
	model2_file = Path(args.file2)
	norm = False

	model1_index = read_gguf_tensors(model1_file)
	model2_index = read_gguf_tensors(model2_file)

	all_key_set = set(model1_index) | set(model2_index)

	# Normalize keys.
	norm_keys: dict[str, set[str]] = defaultdict(set)
	if norm:
		for k in all_key_set.copy():
			bf, sf = k.rsplit('.', 1)
			if (nf := NORMALIZE_FIELDS.get(sf)) is not None:
				k2 = f"{bf}.{nf}"
				norm_keys[k2].add(k2)
				norm_keys[k2].add(k)

				all_key_set.add(k2)
				if sf != nf:
					all_key_set.remove(k)

	all_keys = sorted(all_key_set)

	print(f"{'Tensor':<40} {f'{model1_name} type':<16} {f'{model2_name} type':<16} {'Shape match'}")
	print('-' * 110)
	mismatches = []
	for k in all_keys:
		m1: TensorDict | None = None
		m2: TensorDict | None = None
		if k in norm_keys:
			for kk in norm_keys[k]:
				if m1 is None:
					m1 = model1_index.get(kk)
				if m2 is None:
					m2 = model2_index.get(kk)
		else:
			m1 = model1_index.get(k)
			m2 = model2_index.get(k)

		m1_dtype = m1['type'] if m1 else 'MISSING'
		m2_dtype = m2['type'] if m2 else 'MISSING'
		m1_shape = m1['shape'] if m1 else None
		m2_shape = m2['shape'] if m2 else None
		shape_ok = '✓' if m1_shape == m2_shape else f'✗ {m1_shape} vs {m2_shape}'
		if m1_dtype != m2_dtype or m1_shape != m2_shape:
			mismatches.append((k, m1_dtype, m2_dtype, shape_ok))
		print(f'{k:<40} {m1_dtype:<16} {m2_dtype:<16} {shape_ok}')

	print(f'\n{len(mismatches)} tensors differ, {len(all_keys)} total')

	return 0


if __name__ == '__main__':
	sys.exit(main())
