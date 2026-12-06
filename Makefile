# Commandes de reproduction (D09). Sous Windows sans make : lancer directement les
# commandes `python -m ...` écrites ci-dessous, elles sont identiques.
PYTHON ?= python

.PHONY: help install torch environnement test verifier manifeste reconstruire tout

help:
	@echo "make install        dependances figees (requirements.txt)"
	@echo "make torch          PyTorch CPU (a part, cf. requirements.txt)"
	@echo "make environnement  versions installees contre requirements.txt"
	@echo "make test           suite de tests complete"
	@echo "make verifier       integrite du depot (manifeste D09)"
	@echo "make manifeste      cree le manifeste D09 (une fois)"
	@echo "make reconstruire   rejoue les notebooks 02 a 06 dans une copie et compare"
	@echo "make tout           environnement + verifier + test"

install:
	$(PYTHON) -m pip install -r requirements.txt

torch:
	$(PYTHON) -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0

environnement:
	$(PYTHON) -m src.reproductibilite environnement

test:
	DEMO_MODE=1 $(PYTHON) -m pytest -q

verifier:
	$(PYTHON) -m src.reproductibilite verifier

manifeste:
	$(PYTHON) -m src.reproductibilite manifeste

reconstruire:
	$(PYTHON) -m src.reproductibilite reconstruire

tout: environnement verifier test
