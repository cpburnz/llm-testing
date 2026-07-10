#
# This justfile manages this project.
#

# Display available recipes.
help:
	@just -l

# Build the lm-eval container.
build-lm-eval:
	podman build -t localhost/lm-eval lm-eval

# Build the Hugging Face container.
build-hf:
	podman build -t localhost/huggingface huggingface

# Build the llama.cpp ZAYA1 container.
build-llama-cpp-zaya1:
	podman build -t localhost/llama-cpp-zaya1 llama-cpp-zaya1
