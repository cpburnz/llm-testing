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
