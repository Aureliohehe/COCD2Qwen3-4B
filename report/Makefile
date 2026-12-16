LATEXMK ?= latexmk
PANDOC ?= pandoc
BUILD_DIR ?= build
LATEX_FLAGS = -xelatex -interaction=nonstopmode -halt-on-error -file-line-error -outdir="$(BUILD_DIR)"
SLIDES = $(BUILD_DIR)/qwen3-4b-awq.pptx

.PHONY: all report slides deliverables check-public public-deliverables clean
all: report

report:
	$(LATEXMK) $(LATEX_FLAGS) main.tex

slides: $(SLIDES)

deliverables: report slides

check-public:
	bash check-public-release.sh "$(PANDOC)"

public-deliverables: check-public
	$(MAKE) deliverables
	cd "$(BUILD_DIR)" && sha256sum main.pdf qwen3-4b-awq.pptx > SHA256SUMS

$(SLIDES): slides.md | $(BUILD_DIR)
	$(PANDOC) $< --strip-comments --slide-level=1 -o $@

$(BUILD_DIR):
	mkdir -p "$@"

clean:
	$(LATEXMK) $(LATEX_FLAGS) -C main.tex
	$(RM) "$(SLIDES)" "$(BUILD_DIR)/SHA256SUMS"
