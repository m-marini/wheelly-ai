import pytest


def somma(a, b):
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        raise TypeError("Servono numeri")
    return a + b


@pytest.mark.parametrize("a,b,atteso", [(2, 3, 5), (-1, 1, 0), (0, 0, 0)])
def test_somma(a, b, atteso):
    assert somma(a, b) == atteso


def test_errore_tipo():
    with pytest.raises(TypeError):
        somma("2", 3)
