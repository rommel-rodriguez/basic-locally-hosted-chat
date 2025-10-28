## TODO: Set Pytorch environment variable, with the settings to fit my 2GB VRAM.

ENV_FILE ?= "environment.yml"
# LOCK_PREFIX = "envlock_"
# LOCK_SUFIX = ".yml"

.PHONY: expenv
expenv:
	conda env export --from-history > "$(ENV_FILE)" 
	conda run -n base conda-lock lock --mamba --file "$(ENV_FILE)" --platform linux-64 --filename-template '{platform}' 
	conda run -n base conda-lock lock --mamba --file "$(ENV_FILE)" --platform win-64 --filename-template '{platform}' 
.PHONY: updenv
updenv:
	conda env update --file environment.yml --prune

