# make          numbers, figures, check, phase1_interim.pdf   (fails while a source file lacks a `pass` row in evidence/CONFORMANCE.md)
# make draft    the same with conformance problems as warnings; phase1_interim_draft.pdf carries a DRAFT mark
# make numbers | figures | check | clean
# Uses local latexmk and matplotlib when present, else the image of ./Dockerfile (built once, tagged by its hash).
SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := all
.NOTPARALLEL:

ROOT := $(abspath ../../..)
HERE := docs/Latex/phase1_interim
PYTHON ?= python3
# 2026-12-26T00:00:00Z: date on the title page and in the PDF metadata
export SOURCE_DATE_EPOCH ?= 1798243200
export FORCE_SOURCE_DATE := 1

IMAGE := dpod-paper:$(shell sha256sum Dockerfile | cut -c1-12)
HAVE_TEX := $(shell command -v latexmk >/dev/null 2>&1 && command -v pdflatex >/dev/null 2>&1 && echo yes)
HAVE_MPL := $(shell $(PYTHON) -c 'import matplotlib' >/dev/null 2>&1 && echo yes)
# In rootless docker the container's root is the calling user; otherwise files must be written with the caller's id.
IN_IMAGE = $$(docker info -f '{{.SecurityOptions}}' | grep -q rootless || echo "-u $$(id -u):$$(id -g)")
RUN = docker run --rm --network none --cpus 2 --memory 4g $(IN_IMAGE) -e SOURCE_DATE_EPOCH -e FORCE_SOURCE_DATE \
	-e HOME=/tmp -e MPLCONFIGDIR=/tmp/mpl -v "$(ROOT)":/w -w /w/$(HERE) $(IMAGE)
LATEXMK = latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error

.PHONY: all draft numbers figures check check-draft image clean
all: numbers figures check
	$(call latex,phase1_interim,)
	@if grep -E 'undefined (references|citations)|(Citation|Reference) .* undefined' build/phase1_interim.log; then echo "ERROR: unresolved references"; exit 1; fi
	cp build/phase1_interim.pdf phase1_interim.pdf

draft: numbers figures check-draft
	$(call latex,phase1_interim_draft,-usepretex='\def\dpodDraft{1}')
	cp build/phase1_interim_draft.pdf phase1_interim_draft.pdf

numbers:
	$(PYTHON) $(ROOT)/scripts/paper/build_numbers.py

check:
	$(PYTHON) $(ROOT)/scripts/paper/check_numbers.py

check-draft:
	$(PYTHON) $(ROOT)/scripts/paper/check_numbers.py --draft

ifeq ($(HAVE_MPL),yes)
figures: numbers
	$(PYTHON) $(ROOT)/scripts/paper/make_figures.py
else
figures: numbers image
	$(RUN) python3 /w/scripts/paper/make_figures.py
endif

# $(1) job name, $(2) extra latexmk options
ifeq ($(HAVE_TEX),yes)
define latex
	$(LATEXMK) -outdir=build -jobname=$(1) $(2) main.tex
endef
else
all draft: image
define latex
	$(RUN) $(LATEXMK) -outdir=build -jobname=$(1) $(2) main.tex
endef
endif

image:
	@docker image inspect $(IMAGE) >/dev/null 2>&1 || docker build -t $(IMAGE) - < Dockerfile

clean:
	rm -rf build figures phase1_interim_draft.pdf
