"""Formato de números en los textos: punto decimal, coherente con la SPA."""
from __future__ import annotations

import json
import re

from strategies import catalog
from strategies.text import fnum, fpct, fsigned


class TestFormato:
    def test_punto_decimal_sin_separador_de_miles(self):
        assert fnum(1.8) == "1.80"
        assert fnum(1234.5, 1) == "1234.5"
        assert fpct(0.35) == "0.35 %"
        assert fsigned(1.2) == "+1.20"
        assert fsigned(-0.4) == "-0.40"

    def test_faltantes(self):
        for v in (None, float("nan"), float("inf")):
            assert fnum(v) == "—"
            assert fpct(v) == "—"
            assert fsigned(v) == "—"


def test_el_catalogo_no_tiene_comas_decimales():
    """Descripciones, etiquetas y notas del catálogo: ``2.5``, nunca ``2,5``."""
    text = json.dumps(catalog(), ensure_ascii=False)
    # Los valores numéricos del JSON van como ``1,2`` (lista) o ``1.5``; una coma
    # decimal solo puede estar DENTRO de un string: se revisan solo los strings.
    strings = re.findall(r'"(?:[^"\\]|\\.)*"', text)
    bad = [s for s in strings if re.search(r"\d,\d", s)]
    assert not bad, bad[:5]
