# make fast   : whole pipeline in small, about five minutes on a CPU (numbers have no meaning)
# make full   : everything behind the report, from scratch (GPU, several hours)
# make figures: every figure and table, from saved outputs. One target per figure below.
CONFIG ?= configs/full.yaml
SEEDS  ?= 0 1 2
PY     := uv run python
RUN    := $(PY) -m voldiff.pipeline
FIGS   := for_slides market trajectory rollout law arbitrage hedging reweighting drift loss tables

# the main variant is written once, in the configuration. The levels version (base) always goes with it
MAIN   := $(shell sed -n 's/^main: *//p' $(CONFIG))
JUDGED := $(sort base $(MAIN))
MODELS := $(foreach v,$(JUDGED) s10 authors,$(foreach s,$(SEEDS),$(v)_$(s)))
TUNED  := $(foreach v,$(JUDGED),$(foreach s,$(SEEDS),$(v)_$(s)_ft-physical)) $(foreach s,$(SEEDS),$(MAIN)_$(s)_ft-standardised)
GEN    := $(MODELS) $(TUNED)
REFS   := $(foreach r,pca-var historical oracle,$(r) $(r)_1 $(r)_2)
MAINS  := $(foreach v,$(JUDGED),$(foreach s,$(SEEDS),$(v)_$(s)))

.PHONY: slides setup test lint toy data sweep train finetune sample evaluate figures full fast notebook report $(addprefix fig-,$(FIGS) toy sweep)

# The stages depend on each other: never run them in parallel, even with make -j.
.NOTPARALLEL:
# Fixed creation date written inside the PDF files, so that a rebuilt figure is identical to the committed one.
export SOURCE_DATE_EPOCH := 1797980400

setup:
	uv sync

test:
	uv run pytest -n 4

lint:
	uv run ruff check .

# --- experiments, in order ------------------------------------------------------------
toy:
	$(PY) scripts/toy.py

data:
	$(RUN) data --config $(CONFIG)

sweep:
	$(PY) scripts/sweep.py --config $(CONFIG)

train:
	$(RUN) train --config $(CONFIG) --tags $(MODELS)

finetune:
	$(RUN) finetune --config $(CONFIG) --tags $(TUNED)

sample:
	$(RUN) sample --config $(CONFIG) --tags $(GEN)
	$(RUN) rollout --config $(CONFIG) --tags $(MAIN)_0

evaluate:
	$(RUN) law --config $(CONFIG) --tags pca-var historical $(GEN)
	$(RUN) hedge --config $(CONFIG) --tags unhedged delta delta-vega oracle-exact $(REFS) $(GEN)
	$(RUN) hedge --config $(CONFIG) --tags $(foreach m,pca-var oracle $(MAINS),$(m)+rw $(m)+a0 $(m)+a0+rw) historical+a0
	$(RUN) table --config $(CONFIG)
	$(PY) scripts/verdict.py --config $(CONFIG)
	$(PY) scripts/checks.py --config $(CONFIG)
	$(PY) scripts/drift.py run --config $(CONFIG)
	$(PY) scripts/drift.py table --config $(CONFIG)
	$(PY) scripts/quote_error.py --config $(CONFIG)
	$(PY) scripts/jumps.py --config $(CONFIG)
	$(PY) scripts/report_numbers.py --config $(CONFIG)

# --- figures and tables ---------------------------------------------------------------
fig-toy:
	$(PY) scripts/figures.py toy

$(addprefix fig-,$(FIGS)):
	$(PY) scripts/figures.py $(@:fig-%=%) --config $(CONFIG)

fig-sweep:
	$(PY) scripts/figures.py sweep --config $(CONFIG)

figures: fig-toy fig-sweep $(addprefix fig-,$(FIGS))

full: toy data sweep train finetune sample evaluate figures

fast:
	$(MAKE) data train finetune sample evaluate $(addprefix fig-,$(FIGS)) CONFIG=configs/fast.yaml SEEDS=0

notebook:
	uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.record_timing=False notebooks/main.ipynb

report:
	cd report && tectonic main.tex && tectonic supplement.tex

slides:
	cd slides && tectonic main.tex
