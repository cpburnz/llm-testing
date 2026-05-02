#!/usr/bin/env python3
"""
This script is a wrapper around "hf" to download Hugging Face models using the
convenient format "<owner>/<model>:<quant>".
"""

import argparse
import re
import sys

from huggingface_hub import (
	hf_hub_download,
	list_repo_files)


def main() -> int:
	"""
	Runs the script.
	"""
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("model", nargs='+', help=(
		"Hugging Face user, model and quant."
	), metavar="<user>/<model>:<quant>")
	args = parser.parse_args()

	# Process input quants.
	input_quants: list[str] = args.model
	repo_to_files: dict[str, list[str]] = {}
	for input_quant in input_quants:
		repo, quant = input_quant.split(':')

		# Fetch files.
		if repo in repo_to_files:
			files = repo_to_files[repo]
		else:
			files = list_repo_files(repo)
			repo_to_files[repo] = files

		# Find quant.
		quant_file: str
		for name in files:
			if re.search('[-.]' + re.escape(quant) + '.gguf', name, re.I) is not None:
				quant_file = name
				break
		else:
			sys.exit(f"Failed to find quant {quant!r} in {repo!r}.")

		# Download quant.
		local_file = hf_hub_download(repo_id=repo, filename=quant_file, repo_type='model')
		print(f"{quant_file}: {local_file}")

	return 0


if __name__ == "__main__":
	sys.exit(main())
