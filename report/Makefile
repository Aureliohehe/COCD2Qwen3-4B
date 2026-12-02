LATEXMK ?= latexmk
LATEX_FLAGS = -xelatex -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build

.PHONY: all clean
all:
	$(LATEXMK) $(LATEX_FLAGS) main.tex

clean:
	$(LATEXMK) $(LATEX_FLAGS) -C main.tex
