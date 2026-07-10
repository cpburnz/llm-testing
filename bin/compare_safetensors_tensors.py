#!/usr/bin/env python3
"""
This script compares the tensors between two safetensors models.

Usage:

	./bin/compare_safetensors_tensors.py \
		--model1 Model1 \
		--dir1 /path/to/model1/safetensors/ \
		--model2 Model2 \
		--dir2 /path/to/model1/safetensors/ \
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import TypedDict

NORMALIZE_FIELDS = {
	'input_scale': 'input_global_scale',
	'weight': 'weight_packed',
	'weight_scale_2': 'weight_global_scale',
}
NORMALIZE_FIELDS |= {v: v for v in NORMALIZE_FIELDS.values()}


class TensorDict(TypedDict):
	dtype: str
	shape: list[int]


def index_model(model_dir: Path) -> dict[str, TensorDict]:
	"""
	Read all shard headers and merge into one tensor map.
	"""
	index_file = model_dir / 'model.safetensors.index.json'
	if index_file.exists():
		idx = json.loads(index_file.read_text())
		shards = set(idx['weight_map'].values())
	else:
		shards = ['model.safetensors']

	tensors: dict[str, TensorDict] = {}
	for shard in shards:
		hdr = read_st_header(model_dir / shard)
		for name, meta in hdr.items():
			if name == '__metadata__':
				continue
			tensors[name] = meta  # {'dtype': ..., 'shape': [...], 'data_offsets': [...]}

	return tensors


def read_st_header(path: Path) -> dict[str, TensorDict]:
	with path.open('rb') as fh:
		n = struct.unpack('<Q', fh.read(8))[0]
		return json.loads(fh.read(n))


def main() -> int:
	# Parse args.
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument('--model1', required=True, metavar='<name>')
	parser.add_argument('--dir1', required=True, metavar='<dir>')
	parser.add_argument('--model2', required=True, metavar='<name>')
	parser.add_argument('--dir2', required=True, metavar='<dir>')
	parser.add_argument('--norm', action='store_true')

	args = parser.parse_args()
	model1_name = args.model1
	model2_name = args.model2
	model1_dir = Path(args.dir1)
	model2_dir = Path(args.dir2)
	norm = args.norm

	model1_index = index_model(model1_dir)
	model2_index = index_model(model2_dir)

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

	print(f"{'Tensor':<100} {f'{model1_name} dtype':<16} {f'{model2_name} dtype':<16} {'Shape match'}")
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

		m1_dtype = m1['dtype'] if m1 else 'MISSING'
		m2_dtype = m2['dtype'] if m2 else 'MISSING'
		m1_shape = m1['shape'] if m1 else None
		m2_shape = m2['shape'] if m2 else None
		shape_ok = '✓' if m1_shape == m2_shape else f'✗ {m1_shape} vs {m2_shape}'
		if m1_dtype != m2_dtype or m1_shape != m2_shape:
			mismatches.append((k, m1_dtype, m2_dtype, shape_ok))
			print(f'{k:<100} {m1_dtype:<16} {m2_dtype:<16} {shape_ok}')

	print(f'\n{len(mismatches)} tensors differ, {len(all_keys)} total')

	return 0


if __name__ == '__main__':
	sys.exit(main())
