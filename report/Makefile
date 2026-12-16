LATEXMK ?= latexmk
PANDOC ?= pandoc
BUILD_DIR ?= build
LATEX_FLAGS = -xelatex -interaction=nonstopmode -halt-on-error -file-line-error -outdir="$(BUILD_DIR)"
SLIDES = $(BUILD_DIR)/qwen3-4b-awq.pptx

.PHONY: all report slides deliverables clean
all: report

report:
	$(LATEXMK) $(LATEX_FLAGS) main.tex

slides: $(SLIDES)

deliverables: report slides

$(SLIDES): slides.md | $(BUILD_DIR)
	$(PANDOC) $< --slide-level=1 -o $@

$(BUILD_DIR):
	mkdir -p "$@"

clean:
	$(LATEXMK) $(LATEX_FLAGS) -C main.tex
	$(RM) "$(SLIDES)"
