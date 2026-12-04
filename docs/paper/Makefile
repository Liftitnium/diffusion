PAPER = paper

.PHONY: all figures clean

all: figures $(PAPER).pdf

# Convert SVG figures to PDF for pdflatex.
# Requires: brew install librsvg
figures:
	mkdir -p figures
	for f in ../../figures/*.svg; do \
	  base=$$(basename $$f .svg); \
	  rsvg-convert -f pdf -o figures/$$base.pdf $$f; \
	done

$(PAPER).pdf: $(PAPER).tex $(PAPER).bib
	pdflatex $(PAPER)
	bibtex $(PAPER)
	pdflatex $(PAPER)
	pdflatex $(PAPER)

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.pdf
	rm -rf figures/
