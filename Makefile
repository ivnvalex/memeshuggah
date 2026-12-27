# memeshuggah: meme text in, a sung djent clip out.
#
# Run from an activated `memeshuggah` conda env, or pass PY=/path/to/python.

PY ?= $(if $(CONDA_PREFIX),$(CONDA_PREFIX)/bin/python,python)

# The installer writes ~/.local/bin/acemusic and does not change PATH.
ACEMUSIC ?= $(shell command -v acemusic 2>/dev/null || echo $(HOME)/.local/bin/acemusic)
ACE_MODEL ?= checkpoints/hf/ace-music-v1-flash
ACE_OUT ?= outputs/acemusic
ACE_LORA ?= checkpoints/flash-lora-rft/epoch-2
ACE_ADAPTER_REPO ?= ivnvalex/memeshuggah

.PHONY: help model-ace ace-setup adapter-ace ace-service memeshuggah ace-stop stop samples-ace demo test

help:
	@sed -n 's/^## //p' Makefile

model-ace:  ## Flash weights for this computer's GPU
	$(ACEMUSIC) download --models $(abspath $(ACE_MODEL))

ace-setup:  ## the service's own uv-managed Python environment; finds the weights above, downloads nothing
	$(ACEMUSIC) setup --models $(abspath $(ACE_MODEL))

adapter-ace:  ## download the memeshuggah LoRA adapter from Hugging Face
	hf download $(ACE_ADAPTER_REPO) --local-dir $(ACE_LORA)

ace-service memeshuggah:  ## start the service with the memeshuggah adapter; returns once the models are loaded
	$(ACEMUSIC) service start --models $(abspath $(ACE_MODEL)) --out $(abspath $(ACE_OUT)) --lora $(abspath $(ACE_LORA)) --lora-scale 1

ace-stop stop:  ## stop the service
	$(ACEMUSIC) service stop

samples-ace:  ## sung 20 s clips for the sample meme prompts
	head -8 data/memes/sample_prompts.txt | tr '\n' '\0' | xargs -0 $(PY) -m memeshuggah.cli generate -o outputs/samples-ace

demo:  ## Gradio UI
	$(PY) app.py

test:  ## run the release tests
	$(PY) -m pytest -q tests/test_ace_music.py
